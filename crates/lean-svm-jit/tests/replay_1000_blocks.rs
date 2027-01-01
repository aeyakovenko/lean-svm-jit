//! Real 1,000-Block Solana Mainnet Replay, Differential Parity & CoW Latency Harness
//!
//! Loads `/tmp/mainnet_1000block_sample/` (1,000 real mainnet transactions across slots
//! `476752112..476753111`, 120 real ELFs: 95 sBPF v0 + 25 sBPF v3, 5,259 accounts) and replays
//! ALL 1,000 transactions side-by-side through:
//!   1. Real Agave SVM (`litesvm 0.18.5` / `solana-sbpf`)
//!   2. `lean-svm-jit` `SbpfCompiledProgram` **Lazy (CoW Direct-Mapping)**
//!   3. `lean-svm-jit` `SbpfCompiledProgram` **Eager (CoW Direct-Mapping)**
//!
//! Gracefully skips if `/tmp/mainnet_1000block_sample/manifest.bin` is absent so CI stays green.
//! Run with:
//!   `cargo test --release --test replay_1000_blocks -- --ignored --nocapture`

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::path::Path;

/// Ultra-fast zero-dependency identity hasher for 32-byte cryptographic Solana pubkeys.
#[derive(Default)]
struct PubkeyHasher(u64);
impl Hasher for PubkeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() >= 8 {
            self.0 = u64::from_ne_bytes(bytes[0..8].try_into().unwrap());
        } else {
            for &b in bytes {
                self.0 = self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(b as u64);
            }
        }
    }
}
#[derive(Default, Clone, Copy)]
struct PubkeyBuildHasher;
impl BuildHasher for PubkeyBuildHasher {
    type Hasher = PubkeyHasher;
    #[inline]
    fn build_hasher(&self) -> PubkeyHasher {
        PubkeyHasher(0)
    }
}
type PubkeyMap<V> = HashMap<[u8; 32], V, PubkeyBuildHasher>;
use std::sync::Arc;
use std::time::Instant;

use lean_svm_jit::builtins::{
    execute_builtin_with_full_context, is_builtin_program, BPF_LOADER_UPGRADEABLE_ID, COMPUTE_BUDGET_PROGRAM_ID, ED25519_PROGRAM_ID,
    SPL_TOKEN_2022_PROGRAM_ELF, SPL_TOKEN_2022_PROGRAM_ID, SPL_TOKEN_PROGRAM_ID, SYSVAR_CLOCK_ID,
    SYSVAR_RENT_ID,
};
const SYSVAR_INSTRUCTIONS_ID: [u8; 32] =
    Address::from_str_const("Sysvar1nstructions1111111111111111111111111").to_bytes();
const PINOCCHIO_TOKEN_ELF: &[u8] = include_bytes!("../programs/pinocchio_token_program.so");
use lean_svm_jit::crypto::{fnv1a64, Sha256};
use lean_svm_jit::sealevel::{build_sealevel_dag, execute_dag_parallel, TxLocks};
use lean_svm_jit::jit::{ExitCode, JitRegion};
use lean_svm_jit::memory::{
    deserialize_parameters, scrub_serialized_input_for_reuse, serialize_parameters_zeroed_buf,
    InvokeAccount, RuntimeAccount, MAX_CALL_DEPTH, MM_HEAP_START, MM_INPUT_START, MM_STACK_START,
    STACK_FRAME_SIZE,
};
use lean_svm_jit::runtime::{DEFAULT_COMPUTE_BUDGET, DEFAULT_HEAP_SIZE, MAX_COMPUTE_BUDGET};
use lean_svm_jit::sbpf::{parse_elf_shared_text, LoadedElfShared};
#[cfg(all(target_arch = "aarch64", unix))]
use lean_svm_jit::aarch64_jit::Aarch64CompiledProgram;
#[cfg(not(all(target_arch = "aarch64", unix)))]
use lean_svm_jit::sbpf_jit::SbpfCompiledProgram;
use lean_svm_jit::sbpf_jit::{
    small_tlb_bucket, tlb_bucket, SbpfCompileConfig, SbpfExitCode, SbpfJitContext, TlbEntry,
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, CB_KIND_SYSCALL,
};
use lean_svm_jit::syscalls::{syscall_trampoline, ClockData, RentData, SyscallState, SYSCALL_HASHES};

use solana_account::Account;
use solana_address::Address;
use solana_clock::Clock;
use solana_instruction::{AccountMeta, Instruction};
use solana_message::Message;
use solana_transaction::Transaction;

const SAMPLE_DIR: &str = "/tmp/mainnet_1000block_sample";

// ============================================================================
// Binary Manifest Parser (`LSVMSMP1`)
// ============================================================================

struct ProgramEntry {
    pubkey: Address,
    _elf_size: u32,
    rel_path: String,
}

struct TxRecord {
    slot: u64,
    block_time: i64,
    _mainnet_cu: u64,
    _mainnet_ok: bool,
    category_tag: u8,
    payer: Address,
    _program_indices: Vec<u32>,
    account_indices: Vec<u32>,
    pre_balances: Vec<u64>,
    instructions: Vec<Instruction>,
}

fn read_u8(buf: &[u8], off: &mut usize) -> u8 {
    let v = buf[*off];
    *off += 1;
    v
}
fn read_u32(buf: &[u8], off: &mut usize) -> u32 {
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    v
}
fn read_u64(buf: &[u8], off: &mut usize) -> u64 {
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}
fn read_i64(buf: &[u8], off: &mut usize) -> i64 {
    let v = i64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}
fn read_addr(buf: &[u8], off: &mut usize) -> Address {
    let mut b = [0u8; 32];
    b.copy_from_slice(&buf[*off..*off + 32]);
    *off += 32;
    Address::new_from_array(b)
}
fn read_bytes(buf: &[u8], off: &mut usize) -> Vec<u8> {
    let len = read_u32(buf, off) as usize;
    let out = buf[*off..*off + len].to_vec();
    *off += len;
    out
}

fn load_manifest(dir: &Path) -> (Vec<ProgramEntry>, Vec<(Address, Account)>, Vec<TxRecord>) {
    let buf = std::fs::read(dir.join("manifest.bin")).expect("read manifest.bin");
    let mut off = 0usize;
    assert_eq!(&buf[off..off + 8], b"LSVMSMP1");
    off += 8;
    let _ver = read_u32(&buf, &mut off);
    let (_slot_min, _slot_max) = (read_u64(&buf, &mut off), read_u64(&buf, &mut off));
    let (_spanned, _fetched) = (read_u32(&buf, &mut off), read_u32(&buf, &mut off));

    let n_progs = read_u32(&buf, &mut off) as usize;
    let mut programs = Vec::with_capacity(n_progs);
    for _ in 0..n_progs {
        let pubkey = read_addr(&buf, &mut off);
        let elf_size = read_u32(&buf, &mut off);
        let rel_path = String::from_utf8(read_bytes(&buf, &mut off)).unwrap();
        programs.push(ProgramEntry {
            pubkey,
            _elf_size: elf_size,
            rel_path,
        });
    }

    let n_accts = read_u32(&buf, &mut off) as usize;
    let mut accounts = Vec::with_capacity(n_accts);
    for _ in 0..n_accts {
        let pk = read_addr(&buf, &mut off);
        let lamports = read_u64(&buf, &mut off);
        let owner = read_addr(&buf, &mut off);
        let executable = read_u8(&buf, &mut off) != 0;
        let data = read_bytes(&buf, &mut off);
        accounts.push((
            pk,
            Account {
                lamports,
                data,
                owner,
                executable,
                rent_epoch: 0,
            },
        ));
    }

    let n_txs = read_u32(&buf, &mut off) as usize;
    let mut txs = Vec::with_capacity(n_txs);
    for _ in 0..n_txs {
        let slot = read_u64(&buf, &mut off);
        let block_time = read_i64(&buf, &mut off);
        let mainnet_cu = read_u64(&buf, &mut off);
        let mainnet_ok = read_u8(&buf, &mut off) != 0;
        let category_tag = read_u8(&buf, &mut off);
        let payer = read_addr(&buf, &mut off);
        let n_tp = read_u32(&buf, &mut off) as usize;
        let program_indices = (0..n_tp).map(|_| read_u32(&buf, &mut off)).collect();
        let n_ta = read_u32(&buf, &mut off) as usize;
        let account_indices = (0..n_ta).map(|_| read_u32(&buf, &mut off)).collect();
        let pre_balances = (0..n_ta).map(|_| read_u64(&buf, &mut off)).collect();
        let n_ixs = read_u32(&buf, &mut off) as usize;
        let mut instructions = Vec::with_capacity(n_ixs);
        for _ in 0..n_ixs {
            let program_id = read_addr(&buf, &mut off);
            let n_metas = read_u32(&buf, &mut off) as usize;
            let mut metas = Vec::with_capacity(n_metas);
            for _ in 0..n_metas {
                metas.push(AccountMeta {
                    pubkey: read_addr(&buf, &mut off),
                    is_signer: read_u8(&buf, &mut off) != 0,
                    is_writable: read_u8(&buf, &mut off) != 0,
                });
            }
            let data = read_bytes(&buf, &mut off);
            instructions.push(Instruction {
                program_id,
                accounts: metas,
                data,
            });
        }
        txs.push(TxRecord {
            slot,
            block_time,
            _mainnet_cu: mainnet_cu,
            _mainnet_ok: mainnet_ok,
            category_tag,
            payer,
            _program_indices: program_indices,
            account_indices,
            pre_balances,
            instructions,
        });
    }
    assert_eq!(off, buf.len());
    (programs, accounts, txs)
}

// ============================================================================
// Realistic Agave Per-Account CoW Direct-Mapping State & Trampoline
// ============================================================================

#[derive(Clone, Copy)]
struct CowSlice {
    vaddr_start: u64,
    len: u64,
    host_ptr: u64,
    lamports_off: usize,
    materialized: bool,
}

#[derive(Default)]
struct CowFrame {
    slices: Vec<CowSlice>,
    materializations: u64,
    /// 4 KiB page-granular dirty bitmask for demand-zeroed heap (`64 * 4 KiB = 256 KiB` exact!).
    heap_dirty_mask: u64,
    /// Set if any non-CoW write (metadata store or syscall write into `MM_INPUT_START`) occurred.
    full_input_scrub: bool,
}

#[inline]
fn full_heap_pages_mask(heap_size: usize) -> u64 {
    let pages = heap_size.div_ceil(4096).min(64);
    if pages >= 64 {
        u64::MAX
    } else {
        (1u64 << pages) - 1
    }
}

thread_local! {
    static COW_STACK: RefCell<Vec<CowFrame>> = const { RefCell::new(Vec::new()) };
    static TOTAL_COW_MATS: RefCell<u64> = const { RefCell::new(0) };
    static PROF_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PROF_SER_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_DESER_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_BUF_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_CTX_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_JIT_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_TRAMP_COW_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_TRAMP_SYS_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_INVOKES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_CPI_CLONE_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_SYS_PDA_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_SYS_LOG_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_SYS_MEM_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_SYS_HASH_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_SYS_OTHER_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_TOP_JIT_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_ALL_CPI_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn known_syscall_hashes() -> HashSet<u32> {
    let h = &SYSCALL_HASHES;
    [
        h.abort,
        h.sol_panic,
        h.sol_log,
        h.sol_log_64,
        h.sol_log_cu,
        h.sol_log_pubkey,
        h.sol_log_data,
        h.sol_memcpy,
        h.sol_memmove,
        h.sol_memset,
        h.sol_memcmp,
        h.sol_sha256,
        h.sol_keccak256,
        h.sol_sha512,
        h.sol_secp256k1_recover,
        h.sol_curve_validate_point,
        h.sol_curve_group_op,
        h.sol_curve_multiscalar_mul,
        h.sol_poseidon,
        h.sol_alt_bn128_group_op,
        h.sol_alt_bn128_compression,
        h.sol_get_clock,
        h.sol_get_rent,
        h.sol_get_epoch_schedule,
        h.sol_get_epoch_rewards,
        h.sol_get_last_restart_slot,
        h.sol_get_sysvar,
        h.sol_get_processed_sibling_ix,
        h.sol_create_pda,
        h.sol_try_find_pda,
        h.sol_set_return_data,
        h.sol_get_return_data,
        h.sol_get_stack_height,
        h.sol_alloc_free,
        h.sol_invoke_signed_c,
        h.sol_invoke_signed_rust,
    ]
    .into_iter()
    .collect()
}

unsafe extern "C" fn cow_mainnet_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let kind = ctx.cb_kind as i32;
    let prof = PROF_ENABLED.with(|p| p.get());

    if kind == CB_KIND_SYSCALL {
        let t0 = if prof { Some(Instant::now()) } else { None };
        let h_sys = ctx.syscall_or_op as u32;
        let is_cpi = h_sys == SYSCALL_HASHES.sol_invoke_signed_rust
            || h_sys == SYSCALL_HASHES.sol_invoke_signed_c;
        // Sound geometric stack growth, demand-zeroed heap tracking, and zero-invariant input scrub
        // across syscalls — tracking ONLY actual write destinations (not read-only source pointers!).
        let h = &SYSCALL_HASHES;
        let full_stack = ctx.regions[0].len;
        let active_stack = ctx.fixed_regions[2].write_len;
        if active_stack < full_stack {
            let mut max_stack_end = active_stack;
            if ctx.regs[10] > MM_STACK_START {
                let sp_off = (ctx.regs[10] - MM_STACK_START).min(full_stack);
                if sp_off > max_stack_end {
                    max_stack_end = sp_off;
                }
            }
            let extra = ctx.regs[3].min(full_stack);
            for &r in &ctx.regs[1..=5] {
                if r >= MM_STACK_START && r < MM_STACK_START + full_stack {
                    let off = r - MM_STACK_START;
                    let end = off
                        .saturating_add(extra.max(STACK_FRAME_SIZE as u64))
                        .min(full_stack);
                    if end > max_stack_end {
                        max_stack_end = end;
                    }
                }
            }
            if max_stack_end > active_stack {
                let next_len = max_stack_end
                    .next_power_of_two()
                    .max(4 * STACK_FRAME_SIZE as u64)
                    .min(full_stack);
                ctx.fixed_regions[2].read_len = next_len;
                ctx.fixed_regions[2].write_len = next_len;
            }
        }

        // Exact destination pointer(s) & max write length for every write-capable syscall:
        let (dst1, w1, dst2, w2): (u64, u64, u64, u64) = if h_sys == h.sol_memcpy
            || h_sys == h.sol_memmove
            || h_sys == h.sol_memset
        {
            (ctx.regs[1], ctx.regs[3], 0, 0)
        } else if h_sys == h.sol_memcmp {
            (ctx.regs[4], 4, 0, 0)
        } else if h_sys == h.sol_sha256 || h_sys == h.sol_keccak256 {
            (ctx.regs[3], 32, 0, 0)
        } else if h_sys == h.sol_sha512 {
            (ctx.regs[3], 64, 0, 0)
        } else if h_sys == h.sol_create_pda {
            (ctx.regs[4], 32, 0, 0)
        } else if h_sys == h.sol_try_find_pda {
            (ctx.regs[4], 32, ctx.regs[5], 1)
        } else if h_sys == h.sol_get_return_data {
            (ctx.regs[1], ctx.regs[2].min(1024), ctx.regs[3], 32)
        } else if h_sys == h.sol_get_clock || h_sys == h.sol_get_epoch_schedule {
            (ctx.regs[1], 40, 0, 0)
        } else if h_sys == h.sol_get_rent {
            (ctx.regs[1], 24, 0, 0)
        } else if h_sys == h.sol_get_last_restart_slot {
            (ctx.regs[1], 8, 0, 0)
        } else if h_sys == h.sol_get_epoch_rewards {
            (ctx.regs[1], 96, 0, 0)
        } else if h_sys == h.sol_get_sysvar {
            (ctx.regs[2], ctx.regs[4], 0, 0)
        } else if h_sys == h.sol_secp256k1_recover {
            (ctx.regs[4], 64, 0, 0)
        } else if h_sys == h.sol_curve_group_op || h_sys == h.sol_curve_multiscalar_mul {
            (ctx.regs[5], 32, 0, 0)
        } else if h_sys == h.sol_poseidon {
            (ctx.regs[5], 32, 0, 0)
        } else if h_sys == h.sol_alt_bn128_group_op || h_sys == h.sol_alt_bn128_compression {
            (ctx.regs[4], 128, 0, 0)
        } else if is_cpi {
            // CPI can update `AccountInfo` slice structs (`r2`) in caller memory!
            (ctx.regs[2], ctx.regs[3].saturating_mul(64), 0, 0)
        } else {
            (0, 0, 0, 0)
        };

        let full_heap = ctx.regions[2].len;
        let mark_dst = |d: u64, w: u64, ctx: &mut SbpfJitContext| {
            if d == 0 || w == 0 {
                return;
            }
            if d >= MM_HEAP_START && d < MM_HEAP_START + full_heap {
                let off = d - MM_HEAP_START;
                let eff_w = w.min(full_heap - off);
                if eff_w > 0 {
                    let p0 = (off / 4096) as usize;
                    let p1 = ((off + eff_w - 1) / 4096) as usize;
                    COW_STACK.with(|st| {
                        if let Some(frame) = st.borrow_mut().last_mut() {
                            for p in p0..=p1.min(63) {
                                frame.heap_dirty_mask |= 1u64 << p;
                            }
                        }
                    });
                }
            } else if d >= MM_INPUT_START && !is_cpi {
                COW_STACK.with(|st| {
                    if let Some(frame) = st.borrow_mut().last_mut() {
                        let mut hit = false;
                        if w != u64::MAX {
                            for sl in &mut frame.slices {
                                if d >= sl.vaddr_start
                                    && d - sl.vaddr_start <= sl.len
                                    && sl.len - (d - sl.vaddr_start) >= w
                                {
                                    sl.materialized = true;
                                    hit = true;
                                    break;
                                }
                            }
                        }
                        if !hit {
                            frame.full_input_scrub = true;
                        }
                    }
                });
            }
            let _ = ctx;
        };
        mark_dst(dst1, w1, ctx);
        mark_dst(dst2, w2, ctx);
        let rc = syscall_trampoline(ctx_ptr);
        if rc != 0 {
            ctx.exit_code = match ExitCode::from_u32(ctx.exit_code) {
                ExitCode::Ok => SbpfExitCode::Ok as u32,
                ExitCode::OutOfCompute => SbpfExitCode::OutOfCompute as u32,
                ExitCode::DivByZeroOrOverflow => SbpfExitCode::DivideByZero as u32,
                ExitCode::AccessViolation => SbpfExitCode::AccessViolation as u32,
                ExitCode::CallDepthExceeded => SbpfExitCode::CallDepthExceeded as u32,
                ExitCode::InvalidCallTarget => SbpfExitCode::CallOutsideTextSegment as u32,
                ExitCode::ExecutionOverrun => SbpfExitCode::ExecutionOverrun as u32,
                ExitCode::SyscallAbort => SbpfExitCode::SyscallError as u32,
            };
        }
        if let Some(t) = t0 {
            let dt = t.elapsed().as_nanos() as u64;
            if is_cpi {
                PROF_ALL_CPI_NS.with(|c| c.set(c.get() + dt));
            } else {
                PROF_TRAMP_SYS_NS.with(|c| c.set(c.get() + dt));
                if h_sys == h.sol_try_find_pda || h_sys == h.sol_create_pda {
                    PROF_SYS_PDA_NS.with(|c| c.set(c.get() + dt));
                } else if h_sys == h.sol_log || h_sys == h.sol_log_64 || h_sys == h.sol_log_pubkey || h_sys == h.sol_log_data || h_sys == h.sol_log_cu {
                    PROF_SYS_LOG_NS.with(|c| c.set(c.get() + dt));
                } else if h_sys == h.sol_memcpy || h_sys == h.sol_memmove || h_sys == h.sol_memset || h_sys == h.sol_memcmp {
                    PROF_SYS_MEM_NS.with(|c| c.set(c.get() + dt));
                } else if h_sys == h.sol_sha256 || h_sys == h.sol_keccak256 || h_sys == h.sol_sha512 {
                    PROF_SYS_HASH_NS.with(|c| c.set(c.get() + dt));
                } else {
                    PROF_SYS_OTHER_NS.with(|c| c.set(c.get() + dt));
                }
            }
        }
        return rc;
    }

    let t_cow = if prof { Some(Instant::now()) } else { None };
    let addr = ctx.slow_mem_addr;
    let is_store = ((ctx.syscall_or_op >> 8) & 1) != 0;
    let width = (ctx.syscall_or_op & 0xFF) as u64;

    if kind == CB_KIND_RESOLVE_ADDR {
        ctx.slow_mem_calls = ctx.slow_mem_calls.wrapping_add(1);
        // Check CoW account slices first for stores into input region (`0x4_0000_0000+`).
        if is_store && (addr >> 32) >= 4 {
            let mut cow_hit: Option<(u64, TlbEntry)> = None;
            COW_STACK.with(|st| {
                let mut stack = st.borrow_mut();
                if let Some(frame) = stack.last_mut() {
                    for sl in &mut frame.slices {
                        if addr >= sl.vaddr_start
                            && addr - sl.vaddr_start <= sl.len
                            && sl.len - (addr - sl.vaddr_start) >= width
                        {
                            if !sl.materialized {
                                sl.materialized = true;
                                frame.materializations += 1;
                            }
                            let entry = TlbEntry {
                                vaddr: sl.vaddr_start,
                                read_len: sl.len,
                                write_len: sl.len,
                                host_ptr: sl.host_ptr,
                            };
                            cow_hit = Some((sl.host_ptr.wrapping_add(addr - sl.vaddr_start), entry));
                            break;
                        }
                    }
                }
            });
            if let Some((hptr, entry)) = cow_hit {
                // Install materialized writable slice into L2 `small_tlb` using exact 128-byte
                // stride across the touched 4 KiB window so consecutive writes hit L2 in-JIT!
                let win_start = (addr & !4095u64).max(entry.vaddr);
                let win_end = (win_start + 4096).min(entry.vaddr + entry.read_len);
                let mut va = win_start & !127u64;
                while va < win_end {
                    ctx.small_tlb[small_tlb_bucket(va)] = entry;
                    va += 128;
                }
                ctx.small_tlb[small_tlb_bucket(addr)] = entry;
                ctx.slow_mem_val = hptr;
                if let Some(t) = t_cow {
                    PROF_TRAMP_COW_NS.with(|c| c.set(c.get() + t.elapsed().as_nanos() as u64));
                }
                return 0;
            }
        }
        for r in &ctx.regions {
            if r.len == 0 {
                continue;
            }
            if addr >= r.vaddr && addr - r.vaddr <= r.len && r.len - (addr - r.vaddr) >= width {
                if is_store && r.writable == 0 {
                    ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
                    return 1;
                }
                let wlen = if r.writable == 1 { r.len } else { 0 };
                let entry = TlbEntry {
                    vaddr: r.vaddr,
                    read_len: r.len,
                    write_len: wlen,
                    host_ptr: r.host_ptr,
                };
                if (addr >> 32) == 2 && r.vaddr == MM_STACK_START {
                    // Geometric stack growth (+1 frame headroom so `StackSpanMiss` spans stay covered!)
                    let needed = (addr - MM_STACK_START + width + STACK_FRAME_SIZE as u64)
                        .max(ctx.fixed_regions[2].write_len);
                    let next_len = needed
                        .next_power_of_two()
                        .max(4 * STACK_FRAME_SIZE as u64)
                        .min(r.len);
                    ctx.fixed_regions[2].read_len = next_len;
                    ctx.fixed_regions[2].write_len = next_len;
                }
                if (addr >> 32) == 3 && r.vaddr == MM_HEAP_START {
                    ctx.fixed_regions[3].read_len = r.len;
                    if is_store {
                        let p0 = ((addr - MM_HEAP_START) / 4096) as usize;
                        let p1 = ((addr + width - 1 - MM_HEAP_START) / 4096) as usize;
                        let mut promote_full = false;
                        COW_STACK.with(|st| {
                            if let Some(frame) = st.borrow_mut().last_mut() {
                                for p in p0..=p1.min(63) {
                                    frame.heap_dirty_mask |= 1u64 << p;
                                }
                                if frame.heap_dirty_mask.count_ones() >= 8 || p0 != p1 {
                                    frame.heap_dirty_mask |= full_heap_pages_mask(r.len as usize);
                                    promote_full = true;
                                }
                            } else {
                                promote_full = true;
                            }
                        });
                        if promote_full {
                            ctx.fixed_regions[3].write_len = r.len;
                        } else {
                            let page_base = MM_HEAP_START + (p0 as u64) * 4096;
                            let plen = 4096u64.min((r.vaddr + r.len).saturating_sub(page_base));
                            let pe = TlbEntry {
                                vaddr: page_base,
                                read_len: plen,
                                write_len: plen,
                                host_ptr: r.host_ptr.wrapping_add(page_base - MM_HEAP_START),
                            };
                            let mut off = 0u64;
                            while off < plen {
                                ctx.small_tlb[small_tlb_bucket(page_base + off)] = pe;
                                off += 128;
                            }
                        }
                    }
                }
                if (addr >> 32) >= 4 {
                    if !is_store || wlen > 0 {
                        ctx.tlb[tlb_bucket(addr)] = entry;
                    }
                    // If `r.writable == 2` (CoW input metadata outside per-account slices), materialize
                    // this 4 KiB page for writes without unlocking unrelated unmaterialized accounts.
                    if is_store && r.writable == 2 {
                        COW_STACK.with(|st| {
                            if let Some(frame) = st.borrow_mut().last_mut() {
                                frame.full_input_scrub = true;
                            }
                        });
                        let page_start = addr & !4095u64;
                        let page_base = page_start.max(r.vaddr);
                        let page_end = (page_start + 4096).min(r.vaddr + r.len);
                        let plen = page_end.saturating_sub(page_base);
                        if plen >= width && addr >= page_base && addr + width <= page_end {
                            ctx.small_tlb[small_tlb_bucket(addr)] = TlbEntry {
                                vaddr: page_base,
                                read_len: plen,
                                write_len: plen,
                                host_ptr: r.host_ptr.wrapping_add(page_base - r.vaddr),
                            };
                        }
                    }
                }
                ctx.slow_mem_val = r.host_ptr.wrapping_add(addr - r.vaddr);
                if let Some(t) = t_cow {
                    PROF_TRAMP_COW_NS.with(|c| c.set(c.get() + t.elapsed().as_nanos() as u64));
                }
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }

    if kind == CB_KIND_SLOW_MEM {
        if is_store && (addr >> 32) >= 4 {
            COW_STACK.with(|st| {
                let mut stack = st.borrow_mut();
                if let Some(frame) = stack.last_mut() {
                    for sl in &mut frame.slices {
                        if addr >= sl.vaddr_start
                            && addr - sl.vaddr_start <= sl.len
                            && sl.len - (addr - sl.vaddr_start) >= width
                        {
                            if !sl.materialized {
                                sl.materialized = true;
                                frame.materializations += 1;
                            }
                            let entry = TlbEntry {
                                vaddr: sl.vaddr_start,
                                read_len: sl.len,
                                write_len: sl.len,
                                host_ptr: sl.host_ptr,
                            };
                            let mut off = 0u64;
                            while off < entry.read_len {
                                ctx.small_tlb[small_tlb_bucket(entry.vaddr + off)] = entry;
                                off += 4096;
                            }
                            ctx.small_tlb[small_tlb_bucket(addr)] = entry;
                            break;
                        }
                    }
                }
            });
        }
        for r in &ctx.regions {
            if r.len == 0 {
                continue;
            }
            if addr >= r.vaddr && addr - r.vaddr <= r.len && r.len - (addr - r.vaddr) >= width {
                if is_store && r.writable == 0 {
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return 1;
                }
                let p = (r.host_ptr.wrapping_add(addr - r.vaddr)) as *mut u8;
                let w = width as usize;
                if is_store {
                    let b = ctx.slow_mem_val.to_le_bytes();
                    std::ptr::copy_nonoverlapping(b.as_ptr(), p, w);
                } else {
                    let mut b = [0u8; 8];
                    std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), w);
                    ctx.slow_mem_val = u64::from_le_bytes(b);
                }
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }

    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

// ============================================================================
// Multi-Program `SbpfCompiledProgram` Engine
// ============================================================================

#[cfg(all(target_arch = "aarch64", unix))]
type NativeCompiledProg = Aarch64CompiledProgram;
#[cfg(not(all(target_arch = "aarch64", unix)))]
type NativeCompiledProg = SbpfCompiledProgram;

struct CompiledProg {
    elf: LoadedElfShared,
    compiled: NativeCompiledProg,
}

struct ReplayEngine {
    accounts: PubkeyMap<RuntimeAccount>,
    programs: PubkeyMap<Arc<CompiledProg>>,
    syscalls: Arc<HashSet<u32>>,
    clock: ClockData,
    rent: RentData,
    blockhash: [u8; 32],
    cow_mode: bool,
    /// `(buf, dirty_bytes)` — only `buf[..dirty_bytes]` needs zeroing before reuse!
    reusable_stacks: Vec<(Vec<u8>, usize)>,
    /// `(buf_256k, dirty_4k_page_mask)` — demand-zeroed 4 KiB page-granular heap pool!
    reusable_heaps: Vec<(Vec<u8>, u64)>,
    /// Pre-zeroed reusable input buffers (invariant: all bytes `0x00` while pooled!).
    reusable_sers: Vec<Vec<u8>>,
    /// Pooled `Box<SbpfJitContext>` (`(ctx, tlb_pages_used, small_tlb_dirty)`) avoiding 9 KiB stack zeroing per invoke!
    reusable_ctxs: Vec<(Box<SbpfJitContext>, usize, bool)>,
}

impl ReplayEngine {
    fn new(
        elfs: &[(Address, Vec<u8>)],
        all_accounts: &[(Address, Account)],
        lazy: bool,
        cow_mode: bool,
    ) -> (Self, f64) {
        let syscalls = Arc::new(known_syscall_hashes());
        let rent = RentData::default();
        let mut engine = Self {
            accounts: HashMap::with_capacity_and_hasher(8192, PubkeyBuildHasher),
            programs: HashMap::with_capacity_and_hasher(elfs.len() + 4, PubkeyBuildHasher),
            syscalls: Arc::clone(&syscalls),
            clock: ClockData::default(),
            rent,
            blockhash: [0u8; 32],
            cow_mode,
            reusable_stacks: (0..6)
                .map(|_| (vec![0u8; MAX_CALL_DEPTH * STACK_FRAME_SIZE], 0usize))
                .collect(),
            reusable_heaps: (0..6).map(|_| (vec![0u8; 256 * 1024], 0u64)).collect(),
            reusable_sers: (0..6).map(|_| vec![0u8; 256 * 1024]).collect(),
            reusable_ctxs: (0..6)
                .map(|_| (Box::new(SbpfJitContext::default()), 0usize, false))
                .collect(),
        };

        let t0 = Instant::now();
        let mut all_elfs: Vec<([u8; 32], &[u8])> = elfs
            .iter()
            .map(|(pk, bytes)| (pk.to_bytes(), bytes.as_slice()))
            .collect();
        // Ensure bundled SPL Token & Token-2022 are available if not in sample table
        if !all_elfs.iter().any(|(pk, _)| *pk == SPL_TOKEN_PROGRAM_ID) {
            all_elfs.push((SPL_TOKEN_PROGRAM_ID, PINOCCHIO_TOKEN_ELF));
        }
        if !all_elfs.iter().any(|(pk, _)| *pk == SPL_TOKEN_2022_PROGRAM_ID) {
            all_elfs.push((SPL_TOKEN_2022_PROGRAM_ID, SPL_TOKEN_2022_PROGRAM_ELF));
        }

        let compile_one = |pid: [u8; 32], elf_bytes: &[u8]| -> Option<([u8; 32], Arc<CompiledProg>)> {
            let elf = parse_elf_shared_text(elf_bytes).ok()?;
            let cfg = SbpfCompileConfig {
                version: elf.version,
                text_vaddr: elf.text_vaddr,
                max_call_depth: MAX_CALL_DEPTH,
                stack_frame_size: STACK_FRAME_SIZE,
                ..SbpfCompileConfig::default()
            };
            #[cfg(all(target_arch = "aarch64", unix))]
            let compiled = Aarch64CompiledProgram::new(
                cfg,
                elf.text(),
                elf.entry_pc,
                lazy,
                &|h| syscalls.contains(&h),
            )
            .unwrap_or_else(|e| panic!("compile program {} lazy={lazy}: {e:?}", Address::new_from_array(pid)));
            #[cfg(not(all(target_arch = "aarch64", unix)))]
            let compiled = SbpfCompiledProgram::compile_borrowed_tagged_calls(
                cfg,
                elf.text(),
                elf.entry_pc,
                lazy,
                &|h| syscalls.contains(&h),
            )
            .unwrap_or_else(|e| panic!("compile program {} lazy={lazy}: {e:?}", Address::new_from_array(pid)));
            Some((pid, Arc::new(CompiledProg { elf, compiled })))
        };

        let compiled_progs: Vec<([u8; 32], Arc<CompiledProg>)> = if !lazy && all_elfs.len() > 1 {
            // Parallel Eager cold compile (zero-dep `std::thread::scope` + largest-first work-stealing)
            all_elfs.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()));
            let next_idx = std::sync::atomic::AtomicUsize::new(0);
            let n_workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(all_elfs.len());
            let results: Vec<std::sync::Mutex<Option<([u8; 32], Arc<CompiledProg>)>>> =
                (0..all_elfs.len()).map(|_| std::sync::Mutex::new(None)).collect();
            std::thread::scope(|s| {
                for _ in 0..n_workers {
                    s.spawn(|| loop {
                        let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= all_elfs.len() {
                            break;
                        }
                        let (pid, bytes) = all_elfs[i];
                        if let Some(res) = compile_one(pid, bytes) {
                            *results[i].lock().unwrap() = Some(res);
                        }
                    });
                }
            });
            results.into_iter().filter_map(|m| m.into_inner().unwrap()).collect()
        } else {
            all_elfs
                .into_iter()
                .filter_map(|(pid, bytes)| compile_one(pid, bytes))
                .collect()
        };

        for (pid, prog) in compiled_progs {
            engine.programs.insert(pid, prog);

            let mut prog_acc_data = [0u8; 36];
            prog_acc_data[0..4].copy_from_slice(&2u32.to_le_bytes());
            let pd_hash = Sha256::hash_slices(&[b"programdata", &pid]);
            prog_acc_data[4..36].copy_from_slice(&pd_hash);
            engine.accounts.insert(
                pid,
                RuntimeAccount {
                    lamports: rent.minimum_balance(36).max(1),
                    data: prog_acc_data.to_vec(),
                    owner: BPF_LOADER_UPGRADEABLE_ID,
                    executable: true,
                    rent_epoch: 0,
                },
            );
        }
        // Insert native/builtin program accounts as executable so Anchor/sBPF programs checking
        // `system_program.executable == true` match Agave `litesvm`!
        let native_loader =
            Address::from_str_const("NativeLoader1111111111111111111111111111111").to_bytes();
        for native_id in [
            lean_svm_jit::builtins::SYSTEM_PROGRAM_ID,
            COMPUTE_BUDGET_PROGRAM_ID,
            BPF_LOADER_UPGRADEABLE_ID,
            Address::from_str_const("BPFLoader2111111111111111111111111111111111").to_bytes(),
            Address::from_str_const("BPFLoader1111111111111111111111111111111111").to_bytes(),
        ] {
            engine.accounts.insert(
                native_id,
                RuntimeAccount {
                    lamports: 1,
                    data: Vec::new(),
                    owner: native_loader,
                    executable: true,
                    rent_epoch: 0,
                },
            );
        }
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        for (pk, acc) in all_accounts {
            let k = pk.to_bytes();
            if engine.programs.contains_key(&k) {
                continue;
            }
            if acc.lamports > 0 || !acc.data.is_empty() {
                engine.accounts.insert(
                    k,
                    RuntimeAccount {
                        lamports: acc.lamports,
                        data: acc.data.clone(),
                        owner: acc.owner.to_bytes(),
                        executable: acc.executable,
                        rent_epoch: acc.rent_epoch,
                    },
                );
            }
        }
        (engine, compile_ms)
    }

    fn reset_telemetry(&self) {
        for p in self.programs.values() {
            p.compiled.reset_runtime_telemetry();
        }
        TOTAL_COW_MATS.with(|c| *c.borrow_mut() = 0);
    }

    fn telemetry(&self) -> (u64, u64, u64, u64) {
        let mut deopts = 0u64;
        let mut adhocs = 0u64;
        let mut batches = 0u64;
        for p in self.programs.values() {
            let (d, a, b) = p.compiled.runtime_telemetry();
            deopts += d;
            adhocs += a;
            batches += b;
        }
        let cows = TOTAL_COW_MATS.with(|c| *c.borrow());
        (deopts, adhocs, batches, cows)
    }

    fn restore_tx_state(&mut self, tx: &TxRecord, all_accounts: &[(Address, Account)]) {
        self.clock.slot = tx.slot;
        self.clock.unix_timestamp = tx.block_time;
        // Write Clock & Rent sysvars
        let mut clk_bytes = [0u8; 40];
        clk_bytes[0..8].copy_from_slice(&self.clock.slot.to_le_bytes());
        clk_bytes[8..16].copy_from_slice(&self.clock.epoch_start_timestamp.to_le_bytes());
        clk_bytes[16..24].copy_from_slice(&self.clock.epoch.to_le_bytes());
        clk_bytes[24..32].copy_from_slice(&self.clock.leader_schedule_epoch.to_le_bytes());
        clk_bytes[32..40].copy_from_slice(&self.clock.unix_timestamp.to_le_bytes());
        self.accounts.insert(
            SYSVAR_CLOCK_ID,
            RuntimeAccount {
                lamports: 1,
                data: clk_bytes.to_vec(),
                owner: [
                    0x06, 0xa7, 0xd5, 0x17, 0x18, 0x7b, 0xd1, 0x66, 0x35, 0xda, 0xd4, 0x04, 0x55,
                    0xfd, 0xc2, 0xc0, 0xc1, 0x24, 0xc6, 0x8f, 0x21, 0x56, 0x75, 0xa5, 0xdb, 0xba,
                    0xcb, 0x5f, 0x08, 0x00, 0x00, 0x00,
                ],
                executable: false,
                rent_epoch: 0,
            },
        );
        let mut rent_bytes = [0u8; 17];
        rent_bytes[0..8].copy_from_slice(&self.rent.lamports_per_byte_year.to_le_bytes());
        rent_bytes[8..16].copy_from_slice(&self.rent.exemption_threshold.to_le_bytes());
        rent_bytes[16] = self.rent.burn_percent;
        self.accounts.insert(
            SYSVAR_RENT_ID,
            RuntimeAccount {
                lamports: 1,
                data: rent_bytes.to_vec(),
                owner: [
                    0x06, 0xa7, 0xd5, 0x17, 0x18, 0x7b, 0xd1, 0x66, 0x35, 0xda, 0xd4, 0x04, 0x55,
                    0xfd, 0xc2, 0xc0, 0xc1, 0x24, 0xc6, 0x8f, 0x21, 0x56, 0x75, 0xa5, 0xdb, 0xba,
                    0xcb, 0x5f, 0x08, 0x00, 0x00, 0x00,
                ],
                executable: false,
                rent_epoch: 0,
            },
        );
        // Serialize SysvarInstructions for this transaction!
        let sysvar_ix_data = serialize_instructions_sysvar(&tx.instructions);
        self.accounts.insert(
            SYSVAR_INSTRUCTIONS_ID,
            RuntimeAccount {
                lamports: 1,
                data: sysvar_ix_data,
                owner: [
                    0x06, 0xa7, 0xd5, 0x17, 0x18, 0x7b, 0xd1, 0x66, 0x35, 0xda, 0xd4, 0x04, 0x55,
                    0xfd, 0xc2, 0xc0, 0xc1, 0x24, 0xc6, 0x8f, 0x21, 0x56, 0x75, 0xa5, 0xdb, 0xba,
                    0xcb, 0x5f, 0x08, 0x00, 0x00, 0x00,
                ],
                executable: false,
                rent_epoch: 0,
            },
        );

        // Restore exact pre_balances identically to `restore_agave_tx`
        for (&idx, &pre_bal) in tx.account_indices.iter().zip(tx.pre_balances.iter()) {
            let (pk, acc) = &all_accounts[idx as usize];
            let k = pk.to_bytes();
            if self.programs.contains_key(&k) {
                continue;
            }
            if pre_bal == 0 {
                self.accounts.remove(&k);
            } else {
                self.accounts.insert(
                    k,
                    RuntimeAccount {
                        lamports: pre_bal,
                        data: acc.data.clone(),
                        owner: acc.owner.to_bytes(),
                        executable: acc.executable,
                        rent_epoch: acc.rent_epoch,
                    },
                );
            }
        }
    }

    fn execute_tx(&mut self, tx: &TxRecord) -> (Result<(), String>, u64) {
        let mut explicit_cu = false;
        let mut cu_limit = 0u64;
        let mut heap_size = DEFAULT_HEAP_SIZE;
        let mut seen_non_cb = false;
        let mut cb_ix_count = 0u64;
        for ix in &tx.instructions {
            let pid = ix.program_id.to_bytes();
            if pid == COMPUTE_BUDGET_PROGRAM_ID && !ix.data.is_empty() {
                cb_ix_count += 1;
                match ix.data[0] {
                    1 if ix.data.len() >= 5 => {
                        let req = u32::from_le_bytes(ix.data[1..5].try_into().unwrap()) as usize;
                        if req >= 32 * 1024 && req <= 256 * 1024 && req % 1024 == 0 {
                            heap_size = req;
                        }
                    }
                    2 if ix.data.len() >= 5 => {
                        let req = u32::from_le_bytes(ix.data[1..5].try_into().unwrap()) as u64;
                        cu_limit = req.min(MAX_COMPUTE_BUDGET);
                        explicit_cu = true;
                    }
                    _ => {}
                }
            } else {
                seen_non_cb = true;
            }
        }
        if !explicit_cu {
            let mut default_cu = 0u64;
            for ix in &tx.instructions {
                let pid = ix.program_id.to_bytes();
                if !self.programs.contains_key(&pid) && is_builtin_program(&pid) {
                    default_cu += 3_000;
                } else {
                    default_cu += DEFAULT_COMPUTE_BUDGET;
                }
            }
            cu_limit = default_cu.min(MAX_COMPUTE_BUDGET);
        }
        if !seen_non_cb && cb_ix_count > 0 {
            return (Ok(()), cb_ix_count * 150);
        }

        // Lazy undo-log: only records the original pre-tx account the FIRST time a writable
        // account is actually written back (ZERO upfront snapshot cloning on failed/read-only txs!).
        let mut undo_log: Vec<([u8; 32], Option<RuntimeAccount>)> = Vec::new();
        let mut undo_seen: Vec<[u8; 32]> = Vec::new();

        let mut cu_remaining = cu_limit as i64;
        let mut logs = Vec::new();
        let mut return_data = ([0u8; 32], Vec::new());
        let payer_bytes = tx.payer.to_bytes();

        // Precompute exact Agave `solana-message::is_maybe_writable` program-ID demotion set ONCE per tx!
        let mut has_upg_loader = false;
        let mut invoked_progs: Vec<[u8; 32]> = Vec::with_capacity(tx.instructions.len());
        for tix in &tx.instructions {
            let p = tix.program_id.to_bytes();
            if p == BPF_LOADER_UPGRADEABLE_ID {
                has_upg_loader = true;
            } else if !has_upg_loader {
                for am in &tix.accounts {
                    if am.pubkey.to_bytes() == BPF_LOADER_UPGRADEABLE_ID {
                        has_upg_loader = true;
                        break;
                    }
                }
            }
            if !invoked_progs.contains(&p) {
                invoked_progs.push(p);
            }
        }

        for (ix_idx, ix) in tx.instructions.iter().enumerate() {
            // Update SysvarInstructions current_index (last 2 bytes)
            if let Some(sys_acc) = self.accounts.get_mut(&SYSVAR_INSTRUCTIONS_ID) {
                let len = sys_acc.data.len();
                if len >= 2 {
                    sys_acc.data[len - 2..len].copy_from_slice(&(ix_idx as u16).to_le_bytes());
                }
            }
            let pid = ix.program_id.to_bytes();
            let is_bpf = self.programs.contains_key(&pid) || !is_builtin_program(&pid);

            // O(M) single-pass privilege deduplication + zero-clone move-out for read-only accounts!
            let m_len = ix.accounts.len();
            let mut keys_tmp: Vec<[u8; 32]> = Vec::with_capacity(m_len);
            let mut first_of: Vec<usize> = Vec::with_capacity(m_len);
            let mut signers: Vec<bool> = Vec::with_capacity(m_len);
            let mut writables: Vec<bool> = Vec::with_capacity(m_len);
            for (i, m) in ix.accounts.iter().enumerate() {
                let k = m.pubkey.to_bytes();
                let s = m.is_signer || k == payer_bytes;
                let w = m.is_writable || k == payer_bytes;
                if let Some(first) = keys_tmp.iter().position(|pk| *pk == k) {
                    if s {
                        signers[first] = true;
                    }
                    if w {
                        writables[first] = true;
                    }
                    first_of.push(first);
                } else {
                    first_of.push(i);
                }
                keys_tmp.push(k);
                signers.push(s);
                writables.push(w);
            }

            let mut moved_ro: Vec<(usize, [u8; 32])> = Vec::new();
            let mut invoke_accs: Vec<InvokeAccount> = Vec::with_capacity(m_len);
            for i in 0..m_len {
                let k = keys_tmp[i];
                let first = first_of[i];
                let any_signer = signers[first];
                let any_writable = writables[first];
                let acc = if first != i {
                    if is_bpf {
                        RuntimeAccount::default()
                    } else {
                        invoke_accs[first].account.clone()
                    }
                } else if !any_writable
                    && k != SYSVAR_CLOCK_ID
                    && k != SYSVAR_RENT_ID
                    && k != SYSVAR_INSTRUCTIONS_ID
                {
                    let can_move = self
                        .accounts
                        .get(&k)
                        .map(|a| !a.executable)
                        .unwrap_or(false);
                    if can_move {
                        moved_ro.push((i, k));
                        self.accounts.remove(&k).unwrap()
                    } else {
                        self.accounts.get(&k).cloned().unwrap_or_default()
                    }
                } else {
                    self.accounts.get(&k).cloned().unwrap_or_default()
                };
                let demoted = !has_upg_loader && invoked_progs.contains(&k);
                invoke_accs.push(InvokeAccount {
                    key: k,
                    is_signer: any_signer,
                    is_writable: any_writable && !demoted,
                    account: acc,
                });
            }

            let res = self.invoke_instruction(
                &pid,
                &ix.data,
                &mut invoke_accs,
                &mut cu_remaining,
                &mut logs,
                &mut return_data,
                1,
                heap_size,
            );

            // Always restore moved-out read-only accounts (zero clones!)
            for (idx, k) in moved_ro {
                let acc = std::mem::take(&mut invoke_accs[idx].account);
                self.accounts.insert(k, acc);
            }

            if let Err(e) = res {
                for (k, prev) in undo_log.into_iter().rev() {
                    if let Some(a) = prev {
                        self.accounts.insert(k, a);
                    } else {
                        self.accounts.remove(&k);
                    }
                }
                let cu_used = (cu_limit as i64 - cu_remaining.max(0)) as u64;
                return (Err(e), cu_used);
            }

            // Write back unique writable accounts cleanly, capturing displaced pre-tx state into undo_log!
            for (i, ia) in invoke_accs.into_iter().enumerate() {
                if first_of[i] != i || !ia.is_writable {
                    continue;
                }
                let k = ia.key;
                let prev = if ia.account.lamports == 0 && ia.account.data.is_empty() {
                    self.accounts.remove(&k)
                } else {
                    self.accounts.insert(k, ia.account)
                };
                if !undo_seen.contains(&k) {
                    undo_seen.push(k);
                    undo_log.push((k, prev));
                }
            }
        }

        let cu_used = (cu_limit as i64 - cu_remaining.max(0)) as u64;
        (Ok(()), cu_used)
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_instruction(
        &mut self,
        program_id: &[u8; 32],
        ix_data: &[u8],
        accounts: &mut [InvokeAccount],
        cu_remaining: &mut i64,
        logs: &mut Vec<String>,
        return_data: &mut ([u8; 32], Vec<u8>),
        stack_height: usize,
        heap_size: usize,
    ) -> Result<(), String> {
        return_data.1.clear();
        if !self.programs.contains_key(program_id) && is_builtin_program(program_id) {
            let pre_cost = if *program_id == lean_svm_jit::builtins::SYSTEM_PROGRAM_ID
                || *program_id == COMPUTE_BUDGET_PROGRAM_ID
            {
                150u64
            } else if *program_id == BPF_LOADER_UPGRADEABLE_ID {
                2_370u64
            } else if *program_id == ED25519_PROGRAM_ID {
                0u64
            } else {
                0u64
            };
            if pre_cost > 0 {
                *cu_remaining -= pre_cost as i64;
                if *cu_remaining < 0 {
                    return Err("builtin OOC".into());
                }
            }
            let cost = execute_builtin_with_full_context(
                program_id,
                accounts,
                ix_data,
                &self.blockhash,
                self.clock.slot,
                &self.rent,
                &[],
            )
            .map_err(|e| format!("builtin err {e}"))?;
            let rem_cost = cost.saturating_sub(pre_cost);
            if rem_cost > 0 {
                *cu_remaining -= rem_cost as i64;
                if *cu_remaining < 0 {
                    return Err("builtin OOC".into());
                }
            }
            return Ok(());
        }

        let prog = self
            .programs
            .get(program_id)
            .cloned()
            .ok_or_else(|| format!("program not found: {program_id:?}"))?;

        // Exact Agave 4.4.1 `DEFAULT_HEAP_COST = 8` CU per extra 32 KiB heap page above 32 KiB
        if heap_size > DEFAULT_HEAP_SIZE {
            let extra_pages = (heap_size - DEFAULT_HEAP_SIZE).div_ceil(DEFAULT_HEAP_SIZE);
            *cu_remaining -= (extra_pages as i64) * 8;
            if *cu_remaining < 0 {
                return Err("heap OOC".into());
            }
        }

        let prof = PROF_ENABLED.with(|p| p.get());
        if prof {
            PROF_INVOKES.with(|c| c.set(c.get() + 1));
        }
        let t_ser = if prof { Some(Instant::now()) } else { None };
        let ser_buf = self.reusable_sers.pop().unwrap_or_else(|| vec![0u8; 256 * 1024]);
        let mut ser = serialize_parameters_zeroed_buf(ser_buf, program_id, accounts, ix_data);
        if let Some(t) = t_ser {
            PROF_SER_NS.with(|c| c.set(c.get() + t.elapsed().as_nanos() as u64));
        }

        let t_buf = if prof { Some(Instant::now()) } else { None };
        let stack_bytes = MAX_CALL_DEPTH * STACK_FRAME_SIZE;
        let mut stack_buf = if let Some((mut v, dirty)) = self.reusable_stacks.pop() {
            if dirty > 0 {
                let n = dirty.min(v.len());
                v[..n].fill(0);
            }
            v
        } else {
            vec![0u8; stack_bytes]
        };
        let (mut heap_buf, mut heap_dirty) = self
            .reusable_heaps
            .pop()
            .unwrap_or_else(|| (vec![0u8; 256 * 1024], 0u64));
        if heap_buf.len() < heap_size {
            heap_buf.resize(heap_size, 0);
        }
        while heap_dirty != 0 {
            let p = heap_dirty.trailing_zeros() as usize;
            heap_dirty &= heap_dirty - 1;
            let s = p * 4096;
            let e = (s + 4096).min(heap_buf.len());
            if s < e {
                heap_buf[s..e].fill(0);
            }
        }
        if let Some(t) = t_buf {
            PROF_BUF_NS.with(|c| c.set(c.get() + t.elapsed().as_nanos() as u64));
        }

        let t_ctx = if prof { Some(Instant::now()) } else { None };
        let mut init_regs = [0u64; 11];
        init_regs[1] = MM_INPUT_START;
        init_regs[2] = ser.instruction_data_vaddr;
        init_regs[10] = if prog.elf.version.manual_stack_frame_bump() {
            MM_STACK_START + stack_bytes as u64
        } else {
            MM_STACK_START + STACK_FRAME_SIZE as u64
        };

        let (mut ctx, prev_tlb_pages, prev_small_dirty) = self
            .reusable_ctxs
            .pop()
            .unwrap_or_else(|| (Box::new(SbpfJitContext::default()), 0usize, false));
        ctx.regs = init_regs;
        ctx.cu_remaining = *cu_remaining;
        ctx.next_pc = 0;
        ctx.call_depth = 0;
        ctx.exit_code = 0;
        ctx.cb_kind = 0;
        ctx.syscall_or_op = 0;
        ctx.slow_mem_addr = 0;
        ctx.slow_mem_val = 0;
        ctx.slow_mem_calls = 0;
        ctx.fixed_regions = [TlbEntry::default(); 4];
        for p in 0..prev_tlb_pages.min(64) {
            ctx.tlb[p] = TlbEntry::default();
        }
        if prev_small_dirty {
            ctx.small_tlb.fill(TlbEntry::default());
        }
        ctx.regions = [
            JitRegion {
                vaddr: MM_STACK_START,
                len: stack_buf.len() as u64,
                host_ptr: stack_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_INPUT_START,
                len: ser.used_len as u64,
                host_ptr: ser.buffer.as_mut_ptr() as u64,
                writable: if self.cow_mode { 2 } else { 1 },
            },
            JitRegion {
                vaddr: MM_HEAP_START,
                len: heap_size as u64,
                host_ptr: heap_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: prog.elf.rodata_vaddr,
                len: prog.elf.rodata.len() as u64,
                host_ptr: if prog.elf.rodata.is_empty() {
                    0
                } else {
                    prog.elf.rodata.as_ptr() as u64
                },
                writable: 0,
            },
        ];

        let ro_slot = (prog.elf.rodata_vaddr >> 32) as usize;
        if ro_slot < 4 && !prog.elf.rodata.is_empty() {
            ctx.fixed_regions[ro_slot] = TlbEntry {
                vaddr: prog.elf.rodata_vaddr,
                read_len: prog.elf.rodata.len() as u64,
                write_len: 0,
                host_ptr: prog.elf.rodata.as_ptr() as u64,
            };
        }
        let initial_stack_len = if prog.elf.version.manual_stack_frame_bump() {
            stack_buf.len() as u64
        } else {
            (2 * STACK_FRAME_SIZE).min(stack_buf.len()) as u64
        };
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: initial_stack_len,
            write_len: initial_stack_len,
            host_ptr: stack_buf.as_mut_ptr() as u64,
        };
        // Demand-zeroed heap: start with `read_len = 0, write_len = 0` so invokes that never write
        // heap pay ZERO bytes of `memset(0)`, and light heap users zero only 4 KiB dirty pages!
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: MM_HEAP_START,
            read_len: 0,
            write_len: 0,
            host_ptr: heap_buf.as_mut_ptr() as u64,
        };
        ctx.stack_bias = (stack_buf.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);

        // Input buffer L1 TLB: in CoW mode, `write_len = 0` so ALL reads hit L1 immediately while
        // the FIRST store to every writable account triggers CoW materialization (matching Agave)!
        let input_entry = TlbEntry {
            vaddr: MM_INPUT_START,
            read_len: ser.used_len as u64,
            write_len: if self.cow_mode {
                0
            } else {
                ser.used_len as u64
            },
            host_ptr: ser.buffer.as_mut_ptr() as u64,
        };
        let mut tlb_pages_used = 0usize;
        let mut page_off = 0u64;
        while page_off <= ser.used_len as u64 {
            ctx.tlb[tlb_bucket(MM_INPUT_START + page_off)] = input_entry;
            tlb_pages_used += 1;
            page_off += 1 << 20;
        }

        // Always push a `CowFrame` (tracks CoW slices + demand-zeroed heap page mask + input scrub)
        {
            let mut slices = if self.cow_mode {
                Vec::with_capacity(ser.metas.len())
            } else {
                Vec::new()
            };
            if self.cow_mode {
                let buf_base = ser.buffer.as_ptr() as u64;
                for meta in &ser.metas {
                    if meta.duplicate_of.is_none() && meta.is_writable {
                        // Cover lamports..data_end (+10 KiB realloc slack) as one CoW account slice
                        let start = meta.lamports_off;
                        let end = (meta.data_off + meta.original_data_len + 10_240).min(ser.used_len);
                        if end > start {
                            slices.push(CowSlice {
                                vaddr_start: MM_INPUT_START + start as u64,
                                len: (end - start) as u64,
                                host_ptr: buf_base + start as u64,
                                lamports_off: meta.lamports_off,
                                materialized: false,
                            });
                        }
                    }
                }
            }
            COW_STACK.with(|st| {
                st.borrow_mut().push(CowFrame {
                    slices,
                    materializations: 0,
                    heap_dirty_mask: 0,
                    full_input_scrub: !self.cow_mode,
                });
            });
        }

        let syscalls_arc = Arc::clone(&self.syscalls);
        let clock = self.clock;
        let rent = self.rent;
        let mut cpi_err: Option<String> = None;

        let mut cpi_closure = |callee_pid: &[u8; 32],
                               callee_data: &[u8],
                               cpi_metas: &[([u8; 32], bool, bool)],
                               pda_signers: &[[u8; 32]],
                               caller_accs: &mut [InvokeAccount],
                               cu_rem: &mut i64,
                               cpi_logs: &mut Vec<String>,
                               cpi_ret: &mut ([u8; 32], Vec<u8>),
                               next_height: usize|
         -> Result<(), u64> {
            let callee_is_bpf =
                self.programs.contains_key(callee_pid) || !is_builtin_program(callee_pid);
            let mut callee_accs: Vec<InvokeAccount> = Vec::with_capacity(cpi_metas.len());
            // Track zero-clone moves from `caller_accs` (`(callee_idx, caller_pos)`) and from `self.accounts`!
            let mut moved_caller: Vec<(usize, usize)> = Vec::with_capacity(cpi_metas.len());
            let mut moved_store: Vec<(usize, [u8; 32])> = Vec::new();
            let mut back_map: Vec<Option<usize>> = Vec::with_capacity(cpi_metas.len());
            let mut err_code: Option<u64> = None;

            for (ci, &(pk, req_signer, req_writable)) in cpi_metas.iter().enumerate() {
                if let Some(pos) = caller_accs.iter().position(|a| a.key == pk) {
                    let caller_any_signer =
                        caller_accs.iter().any(|a| a.key == pk && a.is_signer);
                    let caller_any_writable =
                        caller_accs.iter().any(|a| a.key == pk && a.is_writable);
                    let eff_signer = caller_any_signer || pda_signers.contains(&pk);
                    if req_signer && !eff_signer {
                        err_code = Some(8);
                        break;
                    }
                    if req_writable && !caller_any_writable {
                        err_code = Some(5);
                        break;
                    }
                    let acc = if let Some(&(prev_ci, _)) = moved_caller.iter().find(|&&(_, p)| p == pos) {
                        if callee_is_bpf {
                            RuntimeAccount::default()
                        } else {
                            callee_accs[prev_ci].account.clone()
                        }
                    } else {
                        moved_caller.push((ci, pos));
                        std::mem::take(&mut caller_accs[pos].account)
                    };
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: req_signer,
                        is_writable: req_writable,
                        account: acc,
                    });
                    back_map.push(Some(pos));
                } else {
                    if req_signer || req_writable {
                        err_code = Some(8);
                        break;
                    }
                    let can_move = self
                        .accounts
                        .get(&pk)
                        .map(|a| !a.executable)
                        .unwrap_or(false);
                    let acc = if can_move {
                        moved_store.push((ci, pk));
                        self.accounts.remove(&pk).unwrap()
                    } else {
                        self.accounts.get(&pk).cloned().unwrap_or_default()
                    };
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: false,
                        is_writable: false,
                        account: acc,
                    });
                    back_map.push(None);
                }
            }
            if let Some(code) = err_code {
                for (ci, pos) in moved_caller {
                    caller_accs[pos].account = std::mem::take(&mut callee_accs[ci].account);
                }
                for (ci, pk) in moved_store {
                    self.accounts.insert(pk, std::mem::take(&mut callee_accs[ci].account));
                }
                return Err(code);
            }
            let mut seen_pks: Vec<[u8; 32]> = Vec::with_capacity(callee_accs.len());
            for acc in &callee_accs {
                if !seen_pks.contains(&acc.key) {
                    seen_pks.push(acc.key);
                    let cost = (acc.account.data.len() as i64) / 250;
                    *cu_rem -= cost;
                    if *cu_rem < 0 {
                        for (ci, pos) in moved_caller {
                            caller_accs[pos].account = std::mem::take(&mut callee_accs[ci].account);
                        }
                        for (ci, pk) in moved_store {
                            self.accounts.insert(pk, std::mem::take(&mut callee_accs[ci].account));
                        }
                        return Err(1);
                    }
                }
            }
            let res = self.invoke_instruction(
                callee_pid,
                callee_data,
                &mut callee_accs,
                cu_rem,
                cpi_logs,
                cpi_ret,
                next_height,
                heap_size,
            );
            // Always restore moved-out non-caller store accounts (zero clones!)
            for (ci, pk) in moved_store {
                self.accounts.insert(pk, std::mem::take(&mut callee_accs[ci].account));
            }
            // Restore moved-out caller accounts (zero clones! Writable mutations stay in place!)
            for (ci, pos) in moved_caller {
                caller_accs[pos].account = std::mem::take(&mut callee_accs[ci].account);
            }
            match res {
                Ok(()) => {
                    // Propagate any writable updates to duplicate entries in `caller_accs` (rare)
                    for (i, mapped) in back_map.iter().enumerate() {
                        if let Some(first_pos) = *mapped {
                            if callee_accs[i].is_writable {
                                let pk = callee_accs[i].key;
                                // If builtin mutated a duplicate slot `i`, copy it to `first_pos` first
                                if !callee_is_bpf && !callee_accs[i].account.data.is_empty() {
                                    caller_accs[first_pos].account = callee_accs[i].account.clone();
                                }
                                let has_dup = caller_accs
                                    .iter()
                                    .enumerate()
                                    .any(|(idx, ca)| idx != first_pos && ca.key == pk);
                                if has_dup {
                                    let updated = caller_accs[first_pos].account.clone();
                                    for (idx, ca) in caller_accs.iter_mut().enumerate() {
                                        if idx != first_pos && ca.key == pk {
                                            ca.account = updated.clone();
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                }
                Err(e) => {
                    cpi_err = Some(e);
                    Err(1)
                }
            }
        };

        let syscalls_ref = &*syscalls_arc;
        let mut syscall_state = SyscallState {
            program_id: *program_id,
            stack_height,
            clock,
            rent,
            slot_hashes: None,
            logs,
            return_data,
            caller_accounts: accounts,
            ser_input: &mut ser,
            cpi_cb: &mut cpi_closure,
            custom_error: None,
            heap_pos: 0,
            alloc_free_cost: 0,
        };
        ctx.user_data = &mut syscall_state as *mut SyscallState<'_> as *mut std::ffi::c_void;
        if let Some(t) = t_ctx {
            PROF_CTX_NS.with(|c| c.set(c.get() + t.elapsed().as_nanos() as u64));
        }

        let t_jit = if prof { Some(Instant::now()) } else { None };
        let exit_code = unsafe {
            #[cfg(all(target_arch = "aarch64", unix))]
            let r = prog.compiled.run_with_text(
                &mut ctx,
                prog.elf.entry_pc,
                prog.elf.text(),
                &|h| syscalls_ref.contains(&h),
                cow_mainnet_trampoline,
            );
            #[cfg(not(all(target_arch = "aarch64", unix)))]
            let r = prog.compiled.run_with_text(
                &mut ctx,
                prog.elf.entry_pc,
                prog.elf.text(),
                &|h| syscalls_ref.contains(&h),
                &|_| None,
                cow_mainnet_trampoline,
            );
            r.map_err(|t| format!("hw trap: {t:?}"))?
        };
        if let Some(t) = t_jit {
            let dt = t.elapsed().as_nanos() as u64;
            PROF_JIT_NS.with(|c| c.set(c.get() + dt));
            if stack_height == 1 {
                PROF_TOP_JIT_NS.with(|c| c.set(c.get() + dt));
            }
        }

        let popped_frame = COW_STACK.with(|st| st.borrow_mut().pop()).unwrap_or_default();
        if self.cow_mode {
            TOTAL_COW_MATS.with(|c| *c.borrow_mut() += popped_frame.materializations);
        }

        *cu_remaining = ctx.cu_remaining;

        let ret_r0 = ctx.regs[0];
        let result = if exit_code != SbpfExitCode::Ok {
            // Exact Agave SVM rule: unhandled VM trap (`ProgramFailedToComplete`) forfeits remaining CUs
            if cpi_err.is_none()
                && matches!(
                    exit_code,
                    SbpfExitCode::OutOfCompute
                        | SbpfExitCode::DivideByZero
                        | SbpfExitCode::AccessViolation
                        | SbpfExitCode::CallDepthExceeded
                        | SbpfExitCode::CallOutsideTextSegment
                        | SbpfExitCode::ExecutionOverrun
                )
            {
                *cu_remaining = 0;
            }
            Err(cpi_err.unwrap_or_else(|| format!("exit={exit_code:?}")))
        } else if ret_r0 != 0 {
            Err(format!("prog_err=0x{ret_r0:x}"))
        } else {
            let t_d = if prof { Some(Instant::now()) } else { None };
            let r = deserialize_parameters(program_id, &ser, accounts).map_err(|e| format!("deser: {e:?}"));
            if let Some(t) = t_d {
                PROF_DESER_NS.with(|c| c.set(c.get() + t.elapsed().as_nanos() as u64));
            }
            r
        };

        // Restore all-zeros invariant on `ser.buffer` by scrubbing ONLY written spans + materialized CoW slack!
        let t_scrub = if prof { Some(Instant::now()) } else { None };
        let mut mat_starts: Vec<usize> = Vec::new();
        for sl in &popped_frame.slices {
            if sl.materialized {
                mat_starts.push(sl.lamports_off);
            }
        }
        // Also ensure any account whose `data_len` grew via CPI realloc gets its own 10 KiB slack scrubbed!
        let mut heap_dirty_out = popped_frame.heap_dirty_mask;
        let full_scrub = popped_frame.full_input_scrub || exit_code != SbpfExitCode::Ok;
        if exit_code != SbpfExitCode::Ok {
            heap_dirty_out |= full_heap_pages_mask(heap_size);
        }
        if !full_scrub {
            for meta in &ser.metas {
                if meta.duplicate_of.is_none() {
                    let cur_len = u64::from_le_bytes(
                        ser.buffer[meta.data_len_off..meta.data_len_off + 8]
                            .try_into()
                            .unwrap(),
                    ) as usize;
                    if cur_len > meta.original_data_len && !mat_starts.contains(&meta.lamports_off) {
                        mat_starts.push(meta.lamports_off);
                    }
                }
            }
        }
        scrub_serialized_input_for_reuse(&mut ser, &mat_starts, full_scrub);
        if let Some(t) = t_scrub {
            PROF_SER_NS.with(|c| c.set(c.get() + t.elapsed().as_nanos() as u64));
        }

        let dirty_stack = ctx.fixed_regions[2].write_len as usize;
        let small_tlb_dirty = popped_frame.materializations > 0
            || popped_frame.heap_dirty_mask != 0
            || popped_frame.full_input_scrub
            || ctx.slow_mem_calls > 0;
        ctx.user_data = std::ptr::null_mut();
        self.reusable_ctxs.push((ctx, tlb_pages_used, small_tlb_dirty));
        self.reusable_sers.push(ser.buffer);
        self.reusable_stacks.push((stack_buf, dirty_stack));
        self.reusable_heaps.push((heap_buf, heap_dirty_out));
        result
    }
}

/// 64-shard concurrent account store for barrier-free Sealevel DAG parallel execution.
struct ShardedBank {
    shards: [std::sync::RwLock<PubkeyMap<RuntimeAccount>>; 64],
}

impl ShardedBank {
    fn from_map(map: &PubkeyMap<RuntimeAccount>) -> Self {
        let mut raw: [PubkeyMap<RuntimeAccount>; 64] =
            core::array::from_fn(|_| HashMap::with_capacity_and_hasher(160, PubkeyBuildHasher));
        for (k, v) in map {
            raw[(k[0] as usize) & 63].insert(*k, v.clone());
        }
        Self {
            shards: raw.map(std::sync::RwLock::new),
        }
    }

    #[inline]
    fn get_cloned(&self, k: &[u8; 32]) -> Option<RuntimeAccount> {
        self.shards[(k[0] as usize) & 63].read().unwrap().get(k).cloned()
    }

    #[inline]
    fn insert(&self, k: [u8; 32], v: RuntimeAccount) {
        self.shards[(k[0] as usize) & 63].write().unwrap().insert(k, v);
    }

    #[inline]
    fn remove(&self, k: &[u8; 32]) {
        self.shards[(k[0] as usize) & 63].write().unwrap().remove(k);
    }
}

/// Immutable per-block shared context for lock-free Sealevel parallel DAG workers.
struct SealevelShared<'a> {
    programs: &'a PubkeyMap<Arc<CompiledProg>>,
    syscalls: &'a Arc<HashSet<u32>>,
    clock: ClockData,
    rent: RentData,
    blockhash: [u8; 32],
    cow_mode: bool,
}

/// Per-thread warm worker pools for Sealevel parallel block replay (zero shared mutable state!).
struct SealevelWorker {
    reusable_stacks: Vec<(Vec<u8>, usize)>,
    reusable_heaps: Vec<(Vec<u8>, u64)>,
    reusable_sers: Vec<Vec<u8>>,
    reusable_ctxs: Vec<(Box<SbpfJitContext>, usize, bool)>,
    local_writes: PubkeyMap<Option<RuntimeAccount>>,
}
// SAFETY: `SealevelWorker` is only sent between threads while idle (between blocks), with all
// pooled `SbpfJitContext::user_data` pointers null and re-initialized before every invoke.
unsafe impl Send for SealevelWorker {}

impl SealevelWorker {
    fn new() -> Self {
        Self {
            reusable_stacks: (0..5)
                .map(|_| (vec![0u8; MAX_CALL_DEPTH * STACK_FRAME_SIZE], 0usize))
                .collect(),
            reusable_heaps: (0..5).map(|_| (vec![0u8; 256 * 1024], 0u64)).collect(),
            reusable_sers: (0..5).map(|_| vec![0u8; 256 * 1024]).collect(),
            reusable_ctxs: (0..5)
                .map(|_| (Box::new(SbpfJitContext::default()), 0usize, false))
                .collect(),
            local_writes: HashMap::with_capacity_and_hasher(64, PubkeyBuildHasher),
        }
    }

    #[inline]
    fn get_account_cloned(&self, bank: &ShardedBank, k: &[u8; 32]) -> RuntimeAccount {
        if let Some(ov) = self.local_writes.get(k) {
            ov.clone().unwrap_or_default()
        } else {
            bank.get_cloned(k).unwrap_or_default()
        }
    }

    /// Execute one transaction against a `ShardedBank` (with optional per-tx RPC pre-state overlay
    /// already populated in `self.local_writes`), returning `(outcome, cu_used, committed_deltas)`.
    fn execute_tx(
        &mut self,
        bank: &ShardedBank,
        shared: &SealevelShared<'_>,
        tx: &TxRecord,
        pre_populated_overlay: bool,
    ) -> (Result<(), String>, u64, Vec<([u8; 32], Option<RuntimeAccount>)>) {
        if !pre_populated_overlay {
            self.local_writes.clear();
        }

        let mut explicit_cu = false;
        let mut cu_limit = 0u64;
        let mut heap_size = DEFAULT_HEAP_SIZE;
        let mut seen_non_cb = false;
        let mut cb_ix_count = 0u64;
        for ix in &tx.instructions {
            let pid = ix.program_id.to_bytes();
            if pid == COMPUTE_BUDGET_PROGRAM_ID && !ix.data.is_empty() {
                cb_ix_count += 1;
                match ix.data[0] {
                    1 if ix.data.len() >= 5 => {
                        let req = u32::from_le_bytes(ix.data[1..5].try_into().unwrap()) as usize;
                        if req >= 32 * 1024 && req <= 256 * 1024 && req % 1024 == 0 {
                            heap_size = req;
                        }
                    }
                    2 if ix.data.len() >= 5 => {
                        let req = u32::from_le_bytes(ix.data[1..5].try_into().unwrap()) as u64;
                        cu_limit = req.min(MAX_COMPUTE_BUDGET);
                        explicit_cu = true;
                    }
                    _ => {}
                }
            } else {
                seen_non_cb = true;
            }
        }
        if !explicit_cu {
            let mut default_cu = 0u64;
            for ix in &tx.instructions {
                let pid = ix.program_id.to_bytes();
                if !shared.programs.contains_key(&pid) && is_builtin_program(&pid) {
                    default_cu += 3_000;
                } else {
                    default_cu += DEFAULT_COMPUTE_BUDGET;
                }
            }
            cu_limit = default_cu.min(MAX_COMPUTE_BUDGET);
        }
        if !seen_non_cb && cb_ix_count > 0 {
            return (Ok(()), cb_ix_count * 150, Vec::new());
        }

        // Per-tx SysvarInstructions stored in worker-local overlay (zero shared mutation!)
        let mut sysvar_ix_data = serialize_instructions_sysvar(&tx.instructions);
        let sysvar_owner: [u8; 32] = [
            0x06, 0xa7, 0xd5, 0x17, 0x18, 0x7b, 0xd1, 0x66, 0x35, 0xda, 0xd4, 0x04, 0x55, 0xfd,
            0xc2, 0xc0, 0xc1, 0x24, 0xc6, 0x8f, 0x21, 0x56, 0x75, 0xa5, 0xdb, 0xba, 0xcb, 0x5f,
            0x08, 0x00, 0x00, 0x00,
        ];

        let mut cu_remaining = cu_limit as i64;
        let mut logs = Vec::new();
        let mut return_data = ([0u8; 32], Vec::new());
        let payer_bytes = tx.payer.to_bytes();

        // Precompute exact Agave `solana-message::is_maybe_writable` program-ID demotion set ONCE per tx!
        let mut has_upg_loader = false;
        let mut invoked_progs: Vec<[u8; 32]> = Vec::with_capacity(tx.instructions.len());
        for tix in &tx.instructions {
            let p = tix.program_id.to_bytes();
            if p == BPF_LOADER_UPGRADEABLE_ID {
                has_upg_loader = true;
            } else if !has_upg_loader {
                for am in &tix.accounts {
                    if am.pubkey.to_bytes() == BPF_LOADER_UPGRADEABLE_ID {
                        has_upg_loader = true;
                        break;
                    }
                }
            }
            if !invoked_progs.contains(&p) {
                invoked_progs.push(p);
            }
        }
        let mut modified_keys: Vec<[u8; 32]> = Vec::new();

        for (ix_idx, ix) in tx.instructions.iter().enumerate() {
            let slen = sysvar_ix_data.len();
            if slen >= 2 {
                sysvar_ix_data[slen - 2..slen].copy_from_slice(&(ix_idx as u16).to_le_bytes());
            }
            self.local_writes.insert(
                SYSVAR_INSTRUCTIONS_ID,
                Some(RuntimeAccount {
                    lamports: 1,
                    data: sysvar_ix_data.clone(),
                    owner: sysvar_owner,
                    executable: false,
                    rent_epoch: 0,
                }),
            );

            let pid = ix.program_id.to_bytes();
            let is_bpf = shared.programs.contains_key(&pid) || !is_builtin_program(&pid);

            let m_len = ix.accounts.len();
            let mut keys_tmp: Vec<[u8; 32]> = Vec::with_capacity(m_len);
            let mut first_of: Vec<usize> = Vec::with_capacity(m_len);
            let mut signers: Vec<bool> = Vec::with_capacity(m_len);
            let mut writables: Vec<bool> = Vec::with_capacity(m_len);
            for (i, m) in ix.accounts.iter().enumerate() {
                let k = m.pubkey.to_bytes();
                let s = m.is_signer || k == payer_bytes;
                let w = m.is_writable || k == payer_bytes;
                if let Some(first) = keys_tmp.iter().position(|pk| *pk == k) {
                    if s {
                        signers[first] = true;
                    }
                    if w {
                        writables[first] = true;
                    }
                    first_of.push(first);
                } else {
                    first_of.push(i);
                }
                keys_tmp.push(k);
                signers.push(s);
                writables.push(w);
            }

            let mut invoke_accs: Vec<InvokeAccount> = Vec::with_capacity(m_len);
            for i in 0..m_len {
                let k = keys_tmp[i];
                let first = first_of[i];
                let any_signer = signers[first];
                let any_writable = writables[first];
                let acc = if first != i {
                    if is_bpf {
                        RuntimeAccount::default()
                    } else {
                        invoke_accs[first].account.clone()
                    }
                } else {
                    self.get_account_cloned(bank, &k)
                };
                let demoted = !has_upg_loader && invoked_progs.contains(&k);
                invoke_accs.push(InvokeAccount {
                    key: k,
                    is_signer: any_signer,
                    is_writable: any_writable && !demoted,
                    account: acc,
                });
            }

            let res = self.invoke_instruction(
                bank,
                shared,
                &pid,
                &ix.data,
                &mut invoke_accs,
                &mut cu_remaining,
                &mut logs,
                &mut return_data,
                1,
                heap_size,
            );

            if let Err(e) = res {
                let cu_used = (cu_limit as i64 - cu_remaining.max(0)) as u64;
                return (Err(e), cu_used, Vec::new());
            }

            for (i, ia) in invoke_accs.into_iter().enumerate() {
                if first_of[i] != i || !ia.is_writable {
                    continue;
                }
                let k = ia.key;
                if !modified_keys.contains(&k) {
                    modified_keys.push(k);
                }
                if ia.account.lamports == 0 && ia.account.data.is_empty() {
                    self.local_writes.insert(k, None);
                } else {
                    self.local_writes.insert(k, Some(ia.account));
                }
            }
        }

        let mut deltas: Vec<([u8; 32], Option<RuntimeAccount>)> =
            Vec::with_capacity(modified_keys.len());
        for k in modified_keys {
            if let Some(v) = self.local_writes.remove(&k) {
                deltas.push((k, v));
            }
        }
        let cu_used = (cu_limit as i64 - cu_remaining.max(0)) as u64;
        (Ok(()), cu_used, deltas)
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_instruction(
        &mut self,
        bank: &ShardedBank,
        shared: &SealevelShared<'_>,
        program_id: &[u8; 32],
        ix_data: &[u8],
        accounts: &mut [InvokeAccount],
        cu_remaining: &mut i64,
        logs: &mut Vec<String>,
        return_data: &mut ([u8; 32], Vec<u8>),
        stack_height: usize,
        heap_size: usize,
    ) -> Result<(), String> {
        return_data.1.clear();
        if !shared.programs.contains_key(program_id) && is_builtin_program(program_id) {
            let pre_cost = if *program_id == lean_svm_jit::builtins::SYSTEM_PROGRAM_ID
                || *program_id == COMPUTE_BUDGET_PROGRAM_ID
            {
                150u64
            } else if *program_id == BPF_LOADER_UPGRADEABLE_ID {
                2_370u64
            } else {
                0u64
            };
            if pre_cost > 0 {
                *cu_remaining -= pre_cost as i64;
                if *cu_remaining < 0 {
                    return Err("builtin OOC".into());
                }
            }
            let cost = execute_builtin_with_full_context(
                program_id,
                accounts,
                ix_data,
                &shared.blockhash,
                shared.clock.slot,
                &shared.rent,
                &[],
            )
            .map_err(|e| format!("builtin err {e}"))?;
            let rem_cost = cost.saturating_sub(pre_cost);
            if rem_cost > 0 {
                *cu_remaining -= rem_cost as i64;
                if *cu_remaining < 0 {
                    return Err("builtin OOC".into());
                }
            }
            return Ok(());
        }

        let prog = shared
            .programs
            .get(program_id)
            .ok_or_else(|| format!("program not found: {program_id:?}"))?;

        if heap_size > DEFAULT_HEAP_SIZE {
            let extra_pages = (heap_size - DEFAULT_HEAP_SIZE).div_ceil(DEFAULT_HEAP_SIZE);
            *cu_remaining -= (extra_pages as i64) * 8;
            if *cu_remaining < 0 {
                return Err("heap OOC".into());
            }
        }

        let ser_buf = self.reusable_sers.pop().unwrap_or_else(|| vec![0u8; 256 * 1024]);
        let mut ser = serialize_parameters_zeroed_buf(ser_buf, program_id, accounts, ix_data);

        let stack_bytes = MAX_CALL_DEPTH * STACK_FRAME_SIZE;
        let mut stack_buf = if let Some((mut v, dirty)) = self.reusable_stacks.pop() {
            if dirty > 0 {
                let n = dirty.min(v.len());
                v[..n].fill(0);
            }
            v
        } else {
            vec![0u8; stack_bytes]
        };
        let (mut heap_buf, mut heap_dirty) = self
            .reusable_heaps
            .pop()
            .unwrap_or_else(|| (vec![0u8; 256 * 1024], 0u64));
        if heap_buf.len() < heap_size {
            heap_buf.resize(heap_size, 0);
        }
        while heap_dirty != 0 {
            let p = heap_dirty.trailing_zeros() as usize;
            heap_dirty &= heap_dirty - 1;
            let s = p * 4096;
            let e = (s + 4096).min(heap_buf.len());
            if s < e {
                heap_buf[s..e].fill(0);
            }
        }

        let mut init_regs = [0u64; 11];
        init_regs[1] = MM_INPUT_START;
        init_regs[2] = ser.instruction_data_vaddr;
        init_regs[10] = if prog.elf.version.manual_stack_frame_bump() {
            MM_STACK_START + stack_bytes as u64
        } else {
            MM_STACK_START + STACK_FRAME_SIZE as u64
        };

        let (mut ctx, prev_tlb_pages, prev_small_dirty) = self
            .reusable_ctxs
            .pop()
            .unwrap_or_else(|| (Box::new(SbpfJitContext::default()), 0usize, false));
        ctx.regs = init_regs;
        ctx.cu_remaining = *cu_remaining;
        ctx.next_pc = 0;
        ctx.call_depth = 0;
        ctx.exit_code = 0;
        ctx.cb_kind = 0;
        ctx.syscall_or_op = 0;
        ctx.slow_mem_addr = 0;
        ctx.slow_mem_val = 0;
        ctx.slow_mem_calls = 0;
        ctx.fixed_regions = [TlbEntry::default(); 4];
        for p in 0..prev_tlb_pages.min(64) {
            ctx.tlb[p] = TlbEntry::default();
        }
        if prev_small_dirty {
            ctx.small_tlb.fill(TlbEntry::default());
        }
        ctx.regions = [
            JitRegion {
                vaddr: MM_STACK_START,
                len: stack_buf.len() as u64,
                host_ptr: stack_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_INPUT_START,
                len: ser.used_len as u64,
                host_ptr: ser.buffer.as_mut_ptr() as u64,
                writable: if shared.cow_mode { 2 } else { 1 },
            },
            JitRegion {
                vaddr: MM_HEAP_START,
                len: heap_size as u64,
                host_ptr: heap_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: prog.elf.rodata_vaddr,
                len: prog.elf.rodata.len() as u64,
                host_ptr: if prog.elf.rodata.is_empty() {
                    0
                } else {
                    prog.elf.rodata.as_ptr() as u64
                },
                writable: 0,
            },
        ];

        let ro_slot = (prog.elf.rodata_vaddr >> 32) as usize;
        if ro_slot < 4 && !prog.elf.rodata.is_empty() {
            ctx.fixed_regions[ro_slot] = TlbEntry {
                vaddr: prog.elf.rodata_vaddr,
                read_len: prog.elf.rodata.len() as u64,
                write_len: 0,
                host_ptr: prog.elf.rodata.as_ptr() as u64,
            };
        }
        let initial_stack_len = if prog.elf.version.manual_stack_frame_bump() {
            stack_buf.len() as u64
        } else {
            (2 * STACK_FRAME_SIZE).min(stack_buf.len()) as u64
        };
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: initial_stack_len,
            write_len: initial_stack_len,
            host_ptr: stack_buf.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: MM_HEAP_START,
            read_len: 0,
            write_len: 0,
            host_ptr: heap_buf.as_mut_ptr() as u64,
        };
        ctx.stack_bias = (stack_buf.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);

        let input_entry = TlbEntry {
            vaddr: MM_INPUT_START,
            read_len: ser.used_len as u64,
            write_len: if shared.cow_mode { 0 } else { ser.used_len as u64 },
            host_ptr: ser.buffer.as_mut_ptr() as u64,
        };
        let mut tlb_pages_used = 0usize;
        let mut page_off = 0u64;
        while page_off <= ser.used_len as u64 {
            ctx.tlb[tlb_bucket(MM_INPUT_START + page_off)] = input_entry;
            tlb_pages_used += 1;
            page_off += 1 << 20;
        }

        {
            let mut slices = if shared.cow_mode {
                Vec::with_capacity(ser.metas.len())
            } else {
                Vec::new()
            };
            if shared.cow_mode {
                let buf_base = ser.buffer.as_ptr() as u64;
                for meta in &ser.metas {
                    if meta.duplicate_of.is_none() && meta.is_writable {
                        let start = meta.lamports_off;
                        let end = (meta.data_off + meta.original_data_len + 10_240).min(ser.used_len);
                        if end > start {
                            slices.push(CowSlice {
                                vaddr_start: MM_INPUT_START + start as u64,
                                len: (end - start) as u64,
                                host_ptr: buf_base + start as u64,
                                lamports_off: meta.lamports_off,
                                materialized: false,
                            });
                        }
                    }
                }
            }
            COW_STACK.with(|st| {
                st.borrow_mut().push(CowFrame {
                    slices,
                    materializations: 0,
                    heap_dirty_mask: 0,
                    full_input_scrub: !shared.cow_mode,
                });
            });
        }

        let mut cpi_err: Option<String> = None;
        let mut cpi_closure = |callee_pid: &[u8; 32],
                               callee_data: &[u8],
                               cpi_metas: &[([u8; 32], bool, bool)],
                               pda_signers: &[[u8; 32]],
                               caller_accs: &mut [InvokeAccount],
                               cu_rem: &mut i64,
                               cpi_logs: &mut Vec<String>,
                               cpi_ret: &mut ([u8; 32], Vec<u8>),
                               next_height: usize|
         -> Result<(), u64> {
            let callee_is_bpf =
                shared.programs.contains_key(callee_pid) || !is_builtin_program(callee_pid);
            let mut callee_accs: Vec<InvokeAccount> = Vec::with_capacity(cpi_metas.len());
            let mut moved_caller: Vec<(usize, usize)> = Vec::with_capacity(cpi_metas.len());
            let mut back_map: Vec<Option<usize>> = Vec::with_capacity(cpi_metas.len());
            let mut err_code: Option<u64> = None;

            for (ci, &(pk, req_signer, req_writable)) in cpi_metas.iter().enumerate() {
                if let Some(pos) = caller_accs.iter().position(|a| a.key == pk) {
                    let caller_any_signer =
                        caller_accs.iter().any(|a| a.key == pk && a.is_signer);
                    let caller_any_writable =
                        caller_accs.iter().any(|a| a.key == pk && a.is_writable);
                    let eff_signer = caller_any_signer || pda_signers.contains(&pk);
                    if req_signer && !eff_signer {
                        err_code = Some(8);
                        break;
                    }
                    if req_writable && !caller_any_writable {
                        err_code = Some(5);
                        break;
                    }
                    let acc = if let Some(&(prev_ci, _)) = moved_caller.iter().find(|&&(_, p)| p == pos) {
                        if callee_is_bpf {
                            RuntimeAccount::default()
                        } else {
                            callee_accs[prev_ci].account.clone()
                        }
                    } else {
                        moved_caller.push((ci, pos));
                        std::mem::take(&mut caller_accs[pos].account)
                    };
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: req_signer,
                        is_writable: req_writable,
                        account: acc,
                    });
                    back_map.push(Some(pos));
                } else {
                    if req_signer || req_writable {
                        err_code = Some(8);
                        break;
                    }
                    let acc = self.get_account_cloned(bank, &pk);
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: false,
                        is_writable: false,
                        account: acc,
                    });
                    back_map.push(None);
                }
            }
            if let Some(code) = err_code {
                for (ci, pos) in moved_caller {
                    caller_accs[pos].account = std::mem::take(&mut callee_accs[ci].account);
                }
                return Err(code);
            }
            let mut seen_pks: Vec<[u8; 32]> = Vec::with_capacity(callee_accs.len());
            for acc in &callee_accs {
                if !seen_pks.contains(&acc.key) {
                    seen_pks.push(acc.key);
                    let cost = (acc.account.data.len() as i64) / 250;
                    *cu_rem -= cost;
                    if *cu_rem < 0 {
                        for (ci, pos) in moved_caller {
                            caller_accs[pos].account = std::mem::take(&mut callee_accs[ci].account);
                        }
                        return Err(1);
                    }
                }
            }
            let res = self.invoke_instruction(
                bank,
                shared,
                callee_pid,
                callee_data,
                &mut callee_accs,
                cu_rem,
                cpi_logs,
                cpi_ret,
                next_height,
                heap_size,
            );
            for (ci, pos) in moved_caller {
                caller_accs[pos].account = std::mem::take(&mut callee_accs[ci].account);
            }
            match res {
                Ok(()) => {
                    for (i, mapped) in back_map.iter().enumerate() {
                        if let Some(first_pos) = *mapped {
                            if callee_accs[i].is_writable {
                                let pk = callee_accs[i].key;
                                if !callee_is_bpf && !callee_accs[i].account.data.is_empty() {
                                    caller_accs[first_pos].account = callee_accs[i].account.clone();
                                }
                                let has_dup = caller_accs
                                    .iter()
                                    .enumerate()
                                    .any(|(idx, ca)| idx != first_pos && ca.key == pk);
                                if has_dup {
                                    let updated = caller_accs[first_pos].account.clone();
                                    for (idx, ca) in caller_accs.iter_mut().enumerate() {
                                        if idx != first_pos && ca.key == pk {
                                            ca.account = updated.clone();
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                }
                Err(e) => {
                    cpi_err = Some(e);
                    Err(1)
                }
            }
        };

        let syscalls_ref = &**shared.syscalls;
        let mut syscall_state = SyscallState {
            program_id: *program_id,
            stack_height,
            clock: shared.clock,
            rent: shared.rent,
            slot_hashes: None,
            logs,
            return_data,
            caller_accounts: accounts,
            ser_input: &mut ser,
            cpi_cb: &mut cpi_closure,
            custom_error: None,
            heap_pos: 0,
            alloc_free_cost: 0,
        };
        ctx.user_data = &mut syscall_state as *mut SyscallState<'_> as *mut std::ffi::c_void;

        let exit_code = unsafe {
            #[cfg(all(target_arch = "aarch64", unix))]
            let r = prog.compiled.run_with_text(
                &mut ctx,
                prog.elf.entry_pc,
                prog.elf.text(),
                &|h| syscalls_ref.contains(&h),
                cow_mainnet_trampoline,
            );
            #[cfg(not(all(target_arch = "aarch64", unix)))]
            let r = prog.compiled.run_with_text(
                &mut ctx,
                prog.elf.entry_pc,
                prog.elf.text(),
                &|h| syscalls_ref.contains(&h),
                &|_| None,
                cow_mainnet_trampoline,
            );
            r.map_err(|t| format!("hw trap: {t:?}"))?
        };

        let popped_frame = COW_STACK.with(|st| st.borrow_mut().pop()).unwrap_or_default();
        *cu_remaining = ctx.cu_remaining;

        let ret_r0 = ctx.regs[0];
        let result = if exit_code != SbpfExitCode::Ok {
            if cpi_err.is_none()
                && matches!(
                    exit_code,
                    SbpfExitCode::OutOfCompute
                        | SbpfExitCode::DivideByZero
                        | SbpfExitCode::AccessViolation
                        | SbpfExitCode::CallDepthExceeded
                        | SbpfExitCode::CallOutsideTextSegment
                        | SbpfExitCode::ExecutionOverrun
                )
            {
                *cu_remaining = 0;
            }
            Err(cpi_err.unwrap_or_else(|| format!("exit={exit_code:?}")))
        } else if ret_r0 != 0 {
            Err(format!("prog_err=0x{ret_r0:x}"))
        } else {
            deserialize_parameters(program_id, &ser, accounts).map_err(|e| format!("deser: {e:?}"))
        };

        let mut mat_starts: Vec<usize> = Vec::new();
        for sl in &popped_frame.slices {
            if sl.materialized {
                mat_starts.push(sl.lamports_off);
            }
        }
        let mut heap_dirty_out = popped_frame.heap_dirty_mask;
        let full_scrub = popped_frame.full_input_scrub || exit_code != SbpfExitCode::Ok;
        if exit_code != SbpfExitCode::Ok {
            heap_dirty_out |= full_heap_pages_mask(heap_size);
        }
        if !full_scrub {
            for meta in &ser.metas {
                if meta.duplicate_of.is_none() {
                    let cur_len = u64::from_le_bytes(
                        ser.buffer[meta.data_len_off..meta.data_len_off + 8]
                            .try_into()
                            .unwrap(),
                    ) as usize;
                    if cur_len > meta.original_data_len && !mat_starts.contains(&meta.lamports_off) {
                        mat_starts.push(meta.lamports_off);
                    }
                }
            }
        }
        scrub_serialized_input_for_reuse(&mut ser, &mat_starts, full_scrub);

        let dirty_stack = ctx.fixed_regions[2].write_len as usize;
        let small_tlb_dirty = popped_frame.materializations > 0
            || popped_frame.heap_dirty_mask != 0
            || popped_frame.full_input_scrub
            || ctx.slow_mem_calls > 0;
        ctx.user_data = std::ptr::null_mut();
        self.reusable_ctxs.push((ctx, tlb_pages_used, small_tlb_dirty));
        self.reusable_sers.push(ser.buffer);
        self.reusable_stacks.push((stack_buf, dirty_stack));
        self.reusable_heaps.push((heap_buf, heap_dirty_out));
        result
    }
}

/// Extract exact Solana Sealevel read/write account locks for a transaction.
fn extract_tx_locks(tx: &TxRecord, programs: &PubkeyMap<Arc<CompiledProg>>) -> TxLocks {
    let payer = tx.payer.to_bytes();
    let mut write_keys = vec![payer];
    let mut read_keys = Vec::new();
    let mut acc_count = 0u32;
    for ix in &tx.instructions {
        acc_count += ix.accounts.len() as u32;
        for m in &ix.accounts {
            let k = m.pubkey.to_bytes();
            if k == SYSVAR_CLOCK_ID || k == SYSVAR_RENT_ID || k == SYSVAR_INSTRUCTIONS_ID {
                continue;
            }
            if programs.contains_key(&k) {
                continue;
            }
            if m.is_writable {
                if !write_keys.contains(&k) {
                    write_keys.push(k);
                }
            } else if !write_keys.contains(&k) && !read_keys.contains(&k) {
                read_keys.push(k);
            }
        }
    }
    read_keys.retain(|k| !write_keys.contains(k));
    TxLocks {
        read_keys,
        write_keys,
        weight: (tx.instructions.len() as u32) * 8 + acc_count,
    }
}

/// Deterministic FNV-1a digest of a transaction's non-payer account post-states (for bit-exact
/// sequential vs parallel Sealevel equivalence checking!).
fn tx_post_state_digest(
    tx: &TxRecord,
    all_accounts: &[(Address, Account)],
    prog_set: &HashSet<Address>,
    accounts: &PubkeyMap<RuntimeAccount>,
) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &idx in &tx.account_indices {
        let (pk, _) = &all_accounts[idx as usize];
        if *pk == tx.payer || prog_set.contains(pk) {
            continue;
        }
        let k = pk.to_bytes();
        h ^= fnv1a64(&k);
        if let Some(acc) = accounts.get(&k) {
            h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ acc.lamports;
            h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ fnv1a64(&acc.owner);
            h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ (acc.data.len() as u64);
            h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ fnv1a64(&acc.data);
        }
    }
    h
}

fn serialize_instructions_sysvar(ixs: &[Instruction]) -> Vec<u8> {
    let n = ixs.len();
    let header_len = 2 + n * 2;
    let mut offsets = Vec::with_capacity(n);
    let mut body = Vec::new();
    for ix in ixs {
        offsets.push((header_len + body.len()) as u16);
        body.extend_from_slice(&(ix.accounts.len() as u16).to_le_bytes());
        for m in &ix.accounts {
            let mut flags = 0u8;
            if m.is_signer {
                flags |= 0x01;
            }
            if m.is_writable {
                flags |= 0x02;
            }
            body.push(flags);
            body.extend_from_slice(m.pubkey.as_ref());
        }
        body.extend_from_slice(ix.program_id.as_ref());
        body.extend_from_slice(&(ix.data.len() as u16).to_le_bytes());
        body.extend_from_slice(&ix.data);
    }
    let mut out = Vec::with_capacity(header_len + body.len() + 2);
    out.extend_from_slice(&(n as u16).to_le_bytes());
    for o in offsets {
        out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out.extend_from_slice(&0u16.to_le_bytes()); // current_index
    out
}

// ============================================================================
// Percentile & Table Reporting
// ============================================================================

struct Stats {
    n: usize,
    median: f64,
    mean: f64,
    p95: f64,
    p99: f64,
    p999: f64,
}

fn compute_stats(vals: &[f64]) -> Stats {
    if vals.is_empty() {
        return Stats {
            n: 0,
            median: 0.0,
            mean: 0.0,
            p95: 0.0,
            p99: 0.0,
            p999: 0.0,
        };
    }
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| -> f64 {
        let idx = ((p * (s.len() as f64 - 1.0)).round() as usize).min(s.len() - 1);
        s[idx]
    };
    let mean = s.iter().sum::<f64>() / (s.len() as f64);
    Stats {
        n: s.len(),
        median: pct(0.50),
        mean,
        p95: pct(0.95),
        p99: pct(0.99),
        p999: pct(0.999),
    }
}

fn cat_name(tag: u8) -> &'static str {
    match tag {
        0 => "system_short",
        1 => "spl_token",
        2 => "token_2022",
        3 => "pump_fun",
        4 => "pump_amm",
        5 => "jupiter_v6",
        6 => "dex_defi",
        _ => "other",
    }
}

fn setup_agave(
    elfs: &[(Address, Vec<u8>)],
    all_accounts: &[(Address, Account)],
) -> litesvm::LiteSVM {
    let mut svm = litesvm::LiteSVM::new()
        .with_sigverify(false)
        .with_blockhash_check(false)
        .with_transaction_history(0);
    for (pk, elf) in elfs {
        let _ = svm.add_program(*pk, elf);
    }
    for (pk, acc) in all_accounts {
        if acc.lamports > 0 || !acc.data.is_empty() {
            let _ = svm.set_account(*pk, acc.clone());
        }
    }
    svm
}

fn restore_agave_tx(
    svm: &mut litesvm::LiteSVM,
    tx: &TxRecord,
    all_accounts: &[(Address, Account)],
    prog_set: &HashSet<Address>,
) {
    let mut clk: Clock = svm.get_sysvar();
    clk.slot = tx.slot;
    clk.unix_timestamp = tx.block_time;
    svm.set_sysvar(&clk);
    for (&idx, &pre_bal) in tx.account_indices.iter().zip(tx.pre_balances.iter()) {
        let (pk, acc) = &all_accounts[idx as usize];
        if prog_set.contains(pk) {
            continue;
        }
        let mut a = acc.clone();
        a.lamports = pre_bal;
        let _ = svm.set_account(*pk, a);
    }
}

#[test]
#[ignore]
fn replay_1000_mainnet_blocks_parity_and_cow_benchmark() {
    let sample_dir_str =
        std::env::var("LEAN_SVM_SAMPLE_DIR").unwrap_or_else(|_| SAMPLE_DIR.to_string());
    let dir = Path::new(&sample_dir_str);
    if !dir.join("manifest.bin").exists() {
        eprintln!("Skipping replay_1000_blocks: {} not present", dir.display());
        return;
    }

    let (prog_entries, all_accounts, txs) = load_manifest(dir);
    let mut elfs: Vec<(Address, Vec<u8>)> = Vec::with_capacity(prog_entries.len());
    let mut prog_set: HashSet<Address> = HashSet::new();
    for pe in &prog_entries {
        let bytes = std::fs::read(dir.join(&pe.rel_path)).expect("read program elf");
        prog_set.insert(pe.pubkey);
        elfs.push((pe.pubkey, bytes));
    }
    println!(
        "\n=========================================================================================\n\
         1,000-BLOCK SOLANA MAINNET REPLAY & CoW BENCHMARK\n\
         ELFs: {} | Accounts: {} | Txs: {}\n\
         =========================================================================================",
        elfs.len(),
        all_accounts.len(),
        txs.len()
    );

    let built_txs: Vec<Transaction> = txs
        .iter()
        .map(|t| Transaction::new_unsigned(Message::new(&t.instructions, Some(&t.payer))))
        .collect();

    // 1. Setup engines
    let t0 = Instant::now();
    let mut agave = setup_agave(&elfs, &all_accounts);
    let agave_setup_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let (mut lean_lazy, lazy_setup_ms) = ReplayEngine::new(&elfs, &all_accounts, true, true);
    let (mut lean_eager, eager_setup_ms) = ReplayEngine::new(&elfs, &all_accounts, false, true);
    let ag_bh = agave.latest_blockhash().to_bytes();
    lean_lazy.blockhash = ag_bh;
    lean_eager.blockhash = ag_bh;
    println!(
        "Setup/Compile: Agave={agave_setup_ms:.1} ms | Lean Lazy={lazy_setup_ms:.1} ms | Lean Eager={eager_setup_ms:.1} ms"
    );

    // 2. Pass 1 (Warmup + Full 1,000-tx Differential Parity Verification vs Agave `litesvm`)
    let mut agave_ok = 0usize;
    let mut exact_outcome = 0usize;
    let mut exact_cu = 0usize;
    let mut exact_bytes = 0usize;
    let mut lazy_vs_eager_match = 0usize;
    let mut diff_samples = 0usize;

    for (ti, tx) in txs.iter().enumerate() {
        restore_agave_tx(&mut agave, tx, &all_accounts, &prog_set);
        let ag_res = agave.send_transaction(built_txs[ti].clone());
        let (ag_is_ok, ag_cu) = match &ag_res {
            Ok(m) => (true, m.compute_units_consumed),
            Err(f) => (false, f.meta.compute_units_consumed),
        };
        if ag_is_ok {
            agave_ok += 1;
        }

        lean_lazy.restore_tx_state(tx, &all_accounts);
        let (lz_res, lz_cu) = lean_lazy.execute_tx(tx);

        lean_eager.restore_tx_state(tx, &all_accounts);
        let (eg_res, eg_cu) = lean_eager.execute_tx(tx);

        let lz_ok = lz_res.is_ok();
        let eg_ok = eg_res.is_ok();
        if lz_ok == eg_ok && lz_cu == eg_cu {
            lazy_vs_eager_match += 1;
        } else {
            println!(
                "  [LAZY!=EAGER] tx#{ti} cat={} ag=({ag_is_ok},{ag_cu}) lz=({lz_ok},{lz_cu},{lz_res:?}) eg=({eg_ok},{eg_cu},{eg_res:?})",
                cat_name(tx.category_tag)
            );
        }

        if ag_is_ok == lz_ok && ag_is_ok == eg_ok {
            exact_outcome += 1;
        } else if diff_samples < 10 {
            println!(
                "  [OUTCOME DIFF] tx#{ti} cat={} ag=({ag_is_ok},{ag_cu}) lz=({lz_ok},{lz_cu},{lz_res:?})",
                cat_name(tx.category_tag)
            );
            diff_samples += 1;
        }

        if ag_cu == lz_cu && ag_cu == eg_cu {
            exact_cu += 1;
        } else if ag_is_ok == lz_ok && diff_samples < 10 {
            println!(
                "  [CU DIFF] tx#{ti} cat={} ok={ag_is_ok} ag_cu={ag_cu} lz_cu={lz_cu} eg_cu={eg_cu}",
                cat_name(tx.category_tag)
            );
            if std::env::var_os("LEAN_SVM_DEBUG_CU_DIFF").is_some() {
                let ag_logs = match &ag_res {
                    Ok(m) => &m.logs,
                    Err(f) => &f.meta.logs,
                };
                for (ii, ix) in tx.instructions.iter().enumerate() {
                    println!("    ix#{ii}: pid={} accs={} data_len={}", ix.program_id, ix.accounts.len(), ix.data.len());
                }
                for l in ag_logs {
                    println!("    AG_LOG: {l}");
                }
            }
            diff_samples += 1;
        }

        // Byte-exact post-state parity on writable non-payer accounts
        let mut bytes_ok = true;
        if ag_is_ok && lz_ok && eg_ok {
            for &idx in &tx.account_indices {
                let (pk, _) = &all_accounts[idx as usize];
                if *pk == tx.payer || prog_set.contains(pk) {
                    continue;
                }
                let ag_acc = agave.get_account(pk);
                let lz_acc = lean_lazy.accounts.get(&pk.to_bytes());
                let eg_acc = lean_eager.accounts.get(&pk.to_bytes());
                let ag_data = ag_acc.as_ref().map(|a| a.data.as_slice()).unwrap_or(&[]);
                let lz_data = lz_acc.map(|a| a.data.as_slice()).unwrap_or(&[]);
                let eg_data = eg_acc.map(|a| a.data.as_slice()).unwrap_or(&[]);
                if ag_data != lz_data || ag_data != eg_data {
                    bytes_ok = false;
                    if diff_samples < 10 {
                        println!(
                            "  [DATA DIFF] tx#{ti} cat={} acct={pk} ag_len={} lz_len={} eg_len={}",
                            cat_name(tx.category_tag),
                            ag_data.len(),
                            lz_data.len(),
                            eg_data.len()
                        );
                        diff_samples += 1;
                    }
                    break;
                }
            }
        }
        if bytes_ok {
            exact_bytes += 1;
        }
    }

    let (w_lz_deopts, w_lz_adhocs, w_lz_batches, w_lz_cows) = lean_lazy.telemetry();
    let (w_eg_deopts, w_eg_adhocs, _, w_eg_cows) = lean_eager.telemetry();
    println!(
        "\n--- PASS 1 (COLD + PARITY) ACROSS {} REAL MAINNET TXS ---",
        txs.len()
    );
    println!(
        "  Agave succeeded: {agave_ok}/{} | Outcome match: {exact_outcome}/{} | Exact CU match: {exact_cu}/{} | Byte-exact post-state: {exact_bytes}/{} | Lazy==Eager: {lazy_vs_eager_match}/{}",
        txs.len(),
        txs.len(),
        txs.len(),
        txs.len(),
        txs.len()
    );
    println!(
        "  Cold-pass Telemetry (CoW): Lazy(deopts={w_lz_deopts}, adhoc={w_lz_adhocs}, batches={w_lz_batches}, cow_mats={w_lz_cows}) | Eager(deopts={w_eg_deopts}, adhoc={w_eg_adhocs}, cow_mats={w_eg_cows})"
    );

    // 3. Pass 2 (Warm Steady-State Timed Replay of ALL 1,000 txs!)
    lean_lazy.reset_telemetry();
    lean_eager.reset_telemetry();

    let mut ag_us = Vec::with_capacity(txs.len());
    let mut lz_us = Vec::with_capacity(txs.len());
    let mut eg_us = Vec::with_capacity(txs.len());
    let mut seq_expected: Vec<(bool, u64, u64)> = Vec::with_capacity(txs.len());

    for (ti, tx) in txs.iter().enumerate() {
        restore_agave_tx(&mut agave, tx, &all_accounts, &prog_set);
        let t = Instant::now();
        let _ = agave.send_transaction(built_txs[ti].clone());
        ag_us.push(t.elapsed().as_secs_f64() * 1e6);

        lean_lazy.restore_tx_state(tx, &all_accounts);
        let t = Instant::now();
        let _ = lean_lazy.execute_tx(tx);
        lz_us.push(t.elapsed().as_secs_f64() * 1e6);

        lean_eager.restore_tx_state(tx, &all_accounts);
        let do_prof = std::env::var_os("LEAN_SVM_PROFILE").is_some();
        if do_prof {
            PROF_ENABLED.with(|p| p.set(true));
        }
        let t = Instant::now();
        let (eg_res, eg_cu) = lean_eager.execute_tx(tx);
        eg_us.push(t.elapsed().as_secs_f64() * 1e6);
        if do_prof {
            PROF_ENABLED.with(|p| p.set(false));
        }
        let digest = tx_post_state_digest(tx, &all_accounts, &prog_set, &lean_eager.accounts);
        seq_expected.push((eg_res.is_ok(), eg_cu, digest));
    }
    if std::env::var_os("LEAN_SVM_PROFILE").is_some() {
        let inv = PROF_INVOKES.with(|c| c.get());
        let ser_ms = PROF_SER_NS.with(|c| c.get()) as f64 / 1e6;
        let buf_ms = PROF_BUF_NS.with(|c| c.get()) as f64 / 1e6;
        let ctx_ms = PROF_CTX_NS.with(|c| c.get()) as f64 / 1e6;
        let jit_all_ms = PROF_JIT_NS.with(|c| c.get()) as f64 / 1e6;
        let all_cpi_ms = PROF_ALL_CPI_NS.with(|c| c.get()) as f64 / 1e6;
        let top_jit_ms = PROF_TOP_JIT_NS.with(|c| c.get()) as f64 / 1e6;
        let des_ms = PROF_DESER_NS.with(|c| c.get()) as f64 / 1e6;
        let cow_ms = PROF_TRAMP_COW_NS.with(|c| c.get()) as f64 / 1e6;
        let sys_ms = PROF_TRAMP_SYS_NS.with(|c| c.get()) as f64 / 1e6;
        let pda_ms = PROF_SYS_PDA_NS.with(|c| c.get()) as f64 / 1e6;
        let log_ms = PROF_SYS_LOG_NS.with(|c| c.get()) as f64 / 1e6;
        let mem_ms = PROF_SYS_MEM_NS.with(|c| c.get()) as f64 / 1e6;
        let hash_ms = PROF_SYS_HASH_NS.with(|c| c.get()) as f64 / 1e6;
        let oth_ms = PROF_SYS_OTHER_NS.with(|c| c.get()) as f64 / 1e6;
        let pure_arm64_ms = jit_all_ms - all_cpi_ms - sys_ms - cow_ms;
        let eg_tot: f64 = eg_us.iter().sum::<f64>() / 1e3;
        let outer_ms = eg_tot - top_jit_ms - ser_ms - buf_ms - ctx_ms - des_ms;
        println!(
            "\n[PROFILE EAGER WARM] total={eg_tot:.2} ms | bpf_invokes={inv} | pure_arm64={pure_arm64_ms:.2} ms | ser+scrub={ser_ms:.2} ms | buf_zero={buf_ms:.2} ms | ctx={ctx_ms:.2} ms | deser={des_ms:.2} ms | cow={cow_ms:.2} ms | outer+cpi_glue={outer_ms:.2} ms"
        );
        println!(
            "  [SYSCALLS={sys_ms:.2} ms] pda={pda_ms:.2} ms | log={log_ms:.2} ms | mem={mem_ms:.2} ms | hash={hash_ms:.2} ms | other={oth_ms:.2} ms"
        );
    }

    let (lz_deopts, lz_adhocs, lz_batches, lz_cows) = lean_lazy.telemetry();
    let (eg_deopts, eg_adhocs, _, eg_cows) = lean_eager.telemetry();

    println!("\n--- PASS 2 (WARM STEADY-STATE, CoW ENABLED) ACROSS {} REAL MAINNET TXS ---", txs.len());
    println!(
        "  Warm Telemetry: Lazy(deopts={lz_deopts}, adhoc={lz_adhocs}, batches={lz_batches}, cow_mats={lz_cows}) | Eager(deopts={eg_deopts}, adhoc={eg_adhocs}, cow_mats={eg_cows})"
    );
    println!(
        "\n{:<22} | {:>4} | {:>27} | {:>27} | {:>27} | {:>8}",
        "Category",
        "N",
        "Agave p50/mean/p95/p99/p999",
        "LazyCoW p50/mean/p95/p99/999",
        "EagerCoW p50/mean/p95/p99/999",
        "Lz/Ag p50"
    );
    println!("{}", "-".repeat(126));

    let groups: Vec<(&str, Vec<usize>)> = vec![
        ("Overall (ALL 1,000)", (0..txs.len()).collect()),
        (
            "Jupiter v6",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 5).collect(),
        ),
        (
            "Pump.fun",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 3).collect(),
        ),
        (
            "pAMM",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 4).collect(),
        ),
        (
            "DEX / DeFi",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 6).collect(),
        ),
        (
            "Short/SPL/T22/Sys",
            (0..txs.len())
                .filter(|&i| matches!(txs[i].category_tag, 0 | 1 | 2))
                .collect(),
        ),
        (
            "  - System (cat=0)",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 0).collect(),
        ),
        (
            "  - SPL Token (cat=1)",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 1).collect(),
        ),
        (
            "  - Token-2022 (cat=2)",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 2).collect(),
        ),
        (
            "Other",
            (0..txs.len()).filter(|&i| txs[i].category_tag == 7).collect(),
        ),
    ];

    for (name, idxs) in groups {
        let ag_v: Vec<f64> = idxs.iter().map(|&i| ag_us[i]).collect();
        let lz_v: Vec<f64> = idxs.iter().map(|&i| lz_us[i]).collect();
        let eg_v: Vec<f64> = idxs.iter().map(|&i| eg_us[i]).collect();
        let sa = compute_stats(&ag_v);
        let sl = compute_stats(&lz_v);
        let se = compute_stats(&eg_v);
        let delta_pct = if sa.median > 0.0 {
            (sl.median - sa.median) / sa.median * 100.0
        } else {
            0.0
        };
        println!(
            "{:<22} | {:>4} | {:>5.1}/{:>5.1}/{:>5.1}/{:>5.1}/{:>6.1} | {:>5.1}/{:>5.1}/{:>5.1}/{:>5.1}/{:>6.1} | {:>5.1}/{:>5.1}/{:>5.1}/{:>5.1}/{:>6.1} | {:>+7.1}%",
            name,
            sa.n,
            sa.median, sa.mean, sa.p95, sa.p99, sa.p999,
            sl.median, sl.mean, sl.p95, sl.p99, sl.p999,
            se.median, se.mean, se.p95, se.p99, se.p999,
            delta_pct,
        );
    }

    // Per-block warm wall-clock summary (total ms + speedup vs Agave)
    let mut slot_order: Vec<u64> = Vec::new();
    for tx in &txs {
        if !slot_order.contains(&tx.slot) {
            slot_order.push(tx.slot);
        }
    }
    let ag_tot_ms: f64 = ag_us.iter().sum::<f64>() / 1000.0;
    let lz_tot_ms: f64 = lz_us.iter().sum::<f64>() / 1000.0;
    let eg_tot_ms: f64 = eg_us.iter().sum::<f64>() / 1000.0;
    println!(
        "\n--- WARM REPLAY TOTALS ({} slots, {} txs) ---",
        slot_order.len(),
        txs.len()
    );
    if slot_order.len() <= 16 {
        println!(
            "  {:<12} | {:>5} | {:>6} | {:>10} | {:>10} ({:>5}) | {:>10} ({:>5})",
            "Slot", "Txs", "Ixs", "Agave ms", "Lazy ms", "vs Ag", "Eager ms", "vs Ag"
        );
        for &slot in &slot_order {
            let mut n_tx = 0usize;
            let mut n_ix = 0usize;
            let mut a = 0.0f64;
            let mut l = 0.0f64;
            let mut e = 0.0f64;
            for (i, tx) in txs.iter().enumerate() {
                if tx.slot == slot {
                    n_tx += 1;
                    n_ix += tx.instructions.len();
                    a += ag_us[i];
                    l += lz_us[i];
                    e += eg_us[i];
                }
            }
            let (am, lm, em) = (a / 1000.0, l / 1000.0, e / 1000.0);
            println!(
                "  {:<12} | {:>5} | {:>6} | {:>10.2} | {:>10.2} ({:>4.2}x) | {:>10.2} ({:>4.2}x)",
                slot,
                n_tx,
                n_ix,
                am,
                lm,
                am / lm.max(1e-6),
                em,
                am / em.max(1e-6),
            );
        }
    }
    println!(
        "  {:<12} | {:>5} | {:>6} | {:>10.2} | {:>10.2} ({:>4.2}x) | {:>10.2} ({:>4.2}x)",
        "TOTAL",
        txs.len(),
        txs.iter().map(|t| t.instructions.len()).sum::<usize>(),
        ag_tot_ms,
        lz_tot_ms,
        ag_tot_ms / lz_tot_ms.max(1e-6),
        eg_tot_ms,
        ag_tot_ms / eg_tot_ms.max(1e-6),
    );

    // 3b. Pass 3 — Zero-Dep Barrier-Free Sealevel Conflict-DAG Parallel Block Scheduler!
    // Uses `build_sealevel_dag` + `execute_dag_parallel` (critical-path-first priority ready queue
    // with local hot-chain continuation!) over a 64-shard `ShardedBank` + pre-warmed worker pools,
    // and asserts 100% bit-exact equivalence (outcome + CU + post-state digest) with sequential!
    let n_sealevel_workers = std::env::var("LEAN_SVM_SEALEVEL_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get().min(16))
                .unwrap_or(8)
        })
        .max(1);

    // Pre-warm worker pools once (matching Pass 2 warm steady-state pools!)
    let warm_workers: std::sync::Mutex<Vec<SealevelWorker>> = std::sync::Mutex::new(
        (0..n_sealevel_workers)
            .map(|_| SealevelWorker::new())
            .collect(),
    );
    let sharded_bank = ShardedBank::from_map(&lean_eager.accounts);
    let sysvar_owner_bytes: [u8; 32] = [
        0x06, 0xa7, 0xd5, 0x17, 0x18, 0x7b, 0xd1, 0x66, 0x35, 0xda, 0xd4, 0x04, 0x55, 0xfd, 0xc2,
        0xc0, 0xc1, 0x24, 0xc6, 0x8f, 0x21, 0x56, 0x75, 0xa5, 0xdb, 0xba, 0xcb, 0x5f, 0x08, 0x00,
        0x00, 0x00,
    ];

    let mut par_exact_match = 0usize;
    let mut par_diff_logged = 0usize;
    let mut par_tot_sched_ms = 0.0f64;
    let mut par_tot_exec_ms = 0.0f64;
    let mut par_tot_cpath_ms = 0.0f64;
    let mut par_slot_rows: Vec<(u64, usize, usize, usize, f64, f64, f64, f64)> = Vec::new();

    for &slot in &slot_order {
        let slot_tx_idxs: Vec<usize> = (0..txs.len()).filter(|&i| txs[i].slot == slot).collect();
        if slot_tx_idxs.is_empty() {
            continue;
        }
        let block_time = txs[slot_tx_idxs[0]].block_time;

        // Time exact Sealevel Conflict-DAG construction!
        let t_sched = Instant::now();
        let slot_locks: Vec<TxLocks> = slot_tx_idxs
            .iter()
            .map(|&ti| extract_tx_locks(&txs[ti], &lean_eager.programs))
            .collect();
        let dag = build_sealevel_dag(&slot_locks);
        let sched_ms = t_sched.elapsed().as_secs_f64() * 1000.0;
        par_tot_sched_ms += sched_ms;

        // Compute theoretical physical critical-path lower bound (using sequential Pass-2 Eager µs)
        let mut cpath_us = vec![0.0f64; slot_tx_idxs.len()];
        let mut slot_cpath_us = 0.0f64;
        for u in (0..slot_tx_idxs.len()).rev() {
            let mut max_child = 0.0f64;
            for &v in &dag.dependents[u] {
                if cpath_us[v] > max_child {
                    max_child = cpath_us[v];
                }
            }
            cpath_us[u] = eg_us[slot_tx_idxs[u]] + max_child;
            if cpath_us[u] > slot_cpath_us {
                slot_cpath_us = cpath_us[u];
            }
        }
        let slot_cpath_ms = slot_cpath_us / 1000.0;
        par_tot_cpath_ms += slot_cpath_ms;

        // Install slot Clock & Rent sysvars once for the block
        let mut clock = lean_eager.clock;
        clock.slot = slot;
        clock.unix_timestamp = block_time;
        let rent = lean_eager.rent;
        let mut clk_bytes = [0u8; 40];
        clk_bytes[0..8].copy_from_slice(&clock.slot.to_le_bytes());
        clk_bytes[8..16].copy_from_slice(&clock.epoch_start_timestamp.to_le_bytes());
        clk_bytes[16..24].copy_from_slice(&clock.epoch.to_le_bytes());
        clk_bytes[24..32].copy_from_slice(&clock.leader_schedule_epoch.to_le_bytes());
        clk_bytes[32..40].copy_from_slice(&clock.unix_timestamp.to_le_bytes());
        sharded_bank.insert(
            SYSVAR_CLOCK_ID,
            RuntimeAccount {
                lamports: 1,
                data: clk_bytes.to_vec(),
                owner: sysvar_owner_bytes,
                executable: false,
                rent_epoch: 0,
            },
        );
        let mut rent_bytes = [0u8; 17];
        rent_bytes[0..8].copy_from_slice(&rent.lamports_per_byte_year.to_le_bytes());
        rent_bytes[8..16].copy_from_slice(&rent.exemption_threshold.to_le_bytes());
        rent_bytes[16] = rent.burn_percent;
        sharded_bank.insert(
            SYSVAR_RENT_ID,
            RuntimeAccount {
                lamports: 1,
                data: rent_bytes.to_vec(),
                owner: sysvar_owner_bytes,
                executable: false,
                rent_epoch: 0,
            },
        );

        let shared = SealevelShared {
            programs: &lean_eager.programs,
            syscalls: &lean_eager.syscalls,
            clock,
            rent,
            blockhash: lean_eager.blockhash,
            cow_mode: lean_eager.cow_mode,
        };

        // Guard to automatically return each pre-warmed worker back to `warm_workers` when scope exits
        struct PooledWorker<'a> {
            w: Option<SealevelWorker>,
            pool: &'a std::sync::Mutex<Vec<SealevelWorker>>,
        }
        impl Drop for PooledWorker<'_> {
            fn drop(&mut self) {
                if let Some(w) = self.w.take() {
                    self.pool.lock().unwrap().push(w);
                }
            }
        }

        let t_exec = Instant::now();
        let dag_outputs = execute_dag_parallel(
            &dag,
            n_sealevel_workers,
            &|| PooledWorker {
                w: Some(
                    warm_workers
                        .lock()
                        .unwrap()
                        .pop()
                        .unwrap_or_else(SealevelWorker::new),
                ),
                pool: &warm_workers,
            },
            &|pw, local_i| {
                let worker = pw.w.as_mut().unwrap();
                let ti = slot_tx_idxs[local_i];
                let tx = &txs[ti];

                // Populate exact RPC pre_balances overlay for parity with Pass 2
                worker.local_writes.clear();
                for (&idx, &pre_bal) in tx.account_indices.iter().zip(tx.pre_balances.iter()) {
                    let (pk, acc) = &all_accounts[idx as usize];
                    let k = pk.to_bytes();
                    if shared.programs.contains_key(&k) {
                        continue;
                    }
                    if pre_bal == 0 {
                        worker.local_writes.insert(k, None);
                    } else {
                        worker.local_writes.insert(
                            k,
                            Some(RuntimeAccount {
                                lamports: pre_bal,
                                data: acc.data.clone(),
                                owner: acc.owner.to_bytes(),
                                executable: acc.executable,
                                rent_epoch: acc.rent_epoch,
                            }),
                        );
                    }
                }

                let (res, cu, deltas) = worker.execute_tx(&sharded_bank, &shared, tx, true);
                // Commit all writable post-state deltas to `ShardedBank` BEFORE releasing dependents!
                for (k, val) in &deltas {
                    if let Some(a) = val {
                        sharded_bank.insert(*k, a.clone());
                    } else {
                        sharded_bank.remove(k);
                    }
                }
                (ti, res.is_ok(), cu, deltas)
            },
        );
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        par_tot_exec_ms += exec_ms;

        // Verify 100% bit-exact equivalence (outcome + CU + post-state bytes/lamports) outside timed window!
        for (ti, ok, cu, deltas) in dag_outputs {
            let tx = &txs[ti];
            let mut delta_map: PubkeyMap<Option<RuntimeAccount>> =
                HashMap::with_capacity_and_hasher(deltas.len() + 4, PubkeyBuildHasher);
            for (k, v) in deltas {
                delta_map.insert(k, v);
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for (&idx, &pre_bal) in tx.account_indices.iter().zip(tx.pre_balances.iter()) {
                let (pk, acc) = &all_accounts[idx as usize];
                if *pk == tx.payer || prog_set.contains(pk) {
                    continue;
                }
                let k = pk.to_bytes();
                h ^= fnv1a64(&k);
                if let Some(ov) = delta_map.get(&k) {
                    if let Some(a) = ov {
                        h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ a.lamports;
                        h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ fnv1a64(&a.owner);
                        h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ (a.data.len() as u64);
                        h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ fnv1a64(&a.data);
                    }
                } else if pre_bal > 0 {
                    h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ pre_bal;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ fnv1a64(&acc.owner.to_bytes());
                    h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ (acc.data.len() as u64);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3) ^ fnv1a64(&acc.data);
                }
            }
            let (exp_ok, exp_cu, exp_digest) = seq_expected[ti];
            if ok == exp_ok && cu == exp_cu && h == exp_digest {
                par_exact_match += 1;
            } else if par_diff_logged < 10 {
                println!(
                    "  [SEALEVEL DIFF] tx#{ti} seq=({exp_ok},{exp_cu},0x{exp_digest:016x}) par=({ok},{cu},0x{h:016x})"
                );
                par_diff_logged += 1;
            }
        }

        let slot_ag_ms: f64 = slot_tx_idxs.iter().map(|&i| ag_us[i]).sum::<f64>() / 1000.0;
        let slot_eg_ms: f64 = slot_tx_idxs.iter().map(|&i| eg_us[i]).sum::<f64>() / 1000.0;
        par_slot_rows.push((
            slot,
            slot_tx_idxs.len(),
            dag.critical_path_len,
            dag.initial_ready.len(),
            slot_ag_ms,
            slot_eg_ms,
            slot_cpath_ms,
            sched_ms + exec_ms,
        ));
    }

    let par_tot_ms = par_tot_sched_ms + par_tot_exec_ms;
    println!(
        "\n--- PASS 3 (SEALEVEL CONFLICT-DAG PARALLEL SCHEDULER, {} THREADS) ---",
        n_sealevel_workers
    );
    println!(
        "  Bit-exact sequential equivalence: {par_exact_match}/{} ({:.2}%) | sched={par_tot_sched_ms:.2} ms | exec+commit={par_tot_exec_ms:.2} ms | TOTAL={par_tot_ms:.2} ms (critical-path LB={par_tot_cpath_ms:.2} ms)",
        txs.len(),
        100.0 * par_exact_match as f64 / txs.len().max(1) as f64,
    );
    println!(
        "  {:<12} | {:>5} | {:>5} | {:>5} | {:>9} | {:>9} | {:>8} | {:>10} ({:>6} vs Ag, {:>5} vs 1T)",
        "Slot", "Txs", "CPath", "InitR", "Agave 1T", "Eager 1T", "CPath LB", "Sealevel", "Speedup", "Scale"
    );
    for &(slot, n_tx, cpath, init_r, am, em, clb, pm) in &par_slot_rows {
        println!(
            "  {:<12} | {:>5} | {:>5} | {:>5} | {:>9.2} | {:>9.2} | {:>8.2} | {:>10.2} ({:>5.2}x vs Ag, {:>4.2}x vs 1T)",
            slot,
            n_tx,
            cpath,
            init_r,
            am,
            em,
            clb,
            pm,
            am / pm.max(1e-6),
            em / pm.max(1e-6),
        );
    }
    println!(
        "  {:<12} | {:>5} | {:>5} | {:>5} | {:>9.2} | {:>9.2} | {:>8.2} | {:>10.2} ({:>5.2}x vs Ag, {:>4.2}x vs 1T)",
        "TOTAL",
        txs.len(),
        par_slot_rows.iter().map(|r| r.2).sum::<usize>(),
        par_slot_rows.iter().map(|r| r.3).max().unwrap_or(0),
        ag_tot_ms,
        eg_tot_ms,
        par_tot_cpath_ms,
        par_tot_ms,
        ag_tot_ms / par_tot_ms.max(1e-6),
        eg_tot_ms / par_tot_ms.max(1e-6),
    );
    assert_eq!(
        par_exact_match,
        txs.len(),
        "Sealevel parallel replay MUST match sequential bit-for-bit on 100% of transactions!"
    );

    // 4. Emit 4-Dimension Code-Size & Cold-Compile Footprint across all 120 real mainnet ELFs!
    let mut lz_tot = 0usize;
    let mut lz_pre = 0usize;
    let mut lz_hot = 0usize;
    let mut lz_cold = 0usize;
    let mut lz_pad = 0usize;
    let mut lz_adhoc = 0usize;
    let mut lz_blks = 0usize;
    let mut lz_cinsns = 0usize;
    let mut lz_sw = 0usize;
    let mut lz_batches_tot = 0usize;
    let mut lz_wraps = 0usize;
    let mut lz_active_elfs = 0usize;
    let mut lz_cc = [0usize; 4];
    let mut eg_tot = 0usize;
    let mut eg_hot = 0usize;
    let mut eg_cold = 0usize;
    let mut eg_slots = 0usize;
    let mut eg_blks = 0usize;
    let mut eg_cc = [0usize; 4];
    let mut per_elf_lz: Vec<(Address, lean_svm_jit::sbpf_jit::CodeSizeStats, lean_svm_jit::sbpf_jit::CodeSizeStats)> = Vec::new();
    for (pid, lprog) in &lean_lazy.programs {
        let ls = lprog.compiled.code_size_stats();
        let es = lean_eager
            .programs
            .get(pid)
            .map(|p| p.compiled.code_size_stats())
            .unwrap_or_default();
        lz_tot += ls.total_bytes;
        lz_pre += ls.preamble_bytes;
        lz_hot += ls.hot_bytes;
        lz_cold += ls.cold_bytes;
        lz_pad += ls.pad_bytes;
        lz_adhoc += ls.adhoc_bytes;
        lz_blks += ls.compiled_blocks;
        lz_cinsns += ls.compiled_sbpf_insns;
        lz_sw += ls.sw_entries;
        lz_batches_tot += ls.batches;
        lz_wraps += ls.arena_wraps;
        lz_cc[0] += ls.cold_ooc_bytes;
        lz_cc[1] += ls.cold_dispatch_bytes;
        lz_cc[2] += ls.cold_rce_deopt_bytes;
        lz_cc[3] += ls.cold_rce_dup_bytes;
        if ls.total_bytes > 0 {
            lz_active_elfs += 1;
        }
        eg_tot += es.total_bytes;
        eg_hot += es.hot_bytes;
        eg_cold += es.cold_bytes;
        eg_slots += es.total_sbpf_slots;
        eg_blks += es.compiled_blocks;
        eg_cc[0] += es.cold_ooc_bytes;
        eg_cc[1] += es.cold_dispatch_bytes;
        eg_cc[2] += es.cold_rce_deopt_bytes;
        eg_cc[3] += es.cold_rce_dup_bytes;
        per_elf_lz.push((Address::new_from_array(*pid), ls, es));
    }
    let lz_c_other = lz_cold.saturating_sub(lz_cc.iter().sum());
    let eg_c_other = eg_cold.saturating_sub(eg_cc.iter().sum());
    println!("\n--- CODE SIZE & COLD COMPILE FOOTPRINT ({} ELFs, {} active in Lazy) ---", lean_lazy.programs.len(), lz_active_elfs);
    println!(
        "  LAZY  : total={:.2} MB ({} B) | pre={:.2} MB ({:.1}%) | hot={:.2} MB ({:.1}%) | cold={:.2} MB ({:.1}%) | pad={:.1} KiB | adhoc={:.1} KiB",
        lz_tot as f64 / (1024.0 * 1024.0),
        lz_tot,
        lz_pre as f64 / (1024.0 * 1024.0),
        100.0 * lz_pre as f64 / lz_tot.max(1) as f64,
        lz_hot as f64 / (1024.0 * 1024.0),
        100.0 * lz_hot as f64 / lz_tot.max(1) as f64,
        lz_cold as f64 / (1024.0 * 1024.0),
        100.0 * lz_cold as f64 / lz_tot.max(1) as f64,
        lz_pad as f64 / 1024.0,
        lz_adhoc as f64 / 1024.0,
    );
    println!(
        "          cold split: ooc={:.2} MB | disp={:.2} MB | rce_deopt={:.2} MB | rce_dup={:.2} MB | other={:.2} MB",
        lz_cc[0] as f64 / (1024.0 * 1024.0),
        lz_cc[1] as f64 / (1024.0 * 1024.0),
        lz_cc[2] as f64 / (1024.0 * 1024.0),
        lz_cc[3] as f64 / (1024.0 * 1024.0),
        lz_c_other as f64 / (1024.0 * 1024.0),
    );
    println!(
        "          blocks={} | compiled_sbpf_insns={} ({:.2} B/compiled_insn, {:.2} hot B/insn, {:.2} cold B/insn) | sw_entries={} | batches={} | wraps={}",
        lz_blks,
        lz_cinsns,
        (lz_hot + lz_cold) as f64 / lz_cinsns.max(1) as f64,
        lz_hot as f64 / lz_cinsns.max(1) as f64,
        lz_cold as f64 / lz_cinsns.max(1) as f64,
        lz_sw,
        lz_batches_tot,
        lz_wraps,
    );
    println!(
        "  EAGER : total={:.2} MB ({} B) | hot={:.2} MB ({:.1}%) | cold={:.2} MB ({:.1}%) | slots={} ({:.2} B/slot, {:.2} hot B/slot, {:.2} cold B/slot) | blocks={}",
        eg_tot as f64 / (1024.0 * 1024.0),
        eg_tot,
        eg_hot as f64 / (1024.0 * 1024.0),
        100.0 * eg_hot as f64 / eg_tot.max(1) as f64,
        eg_cold as f64 / (1024.0 * 1024.0),
        100.0 * eg_cold as f64 / eg_tot.max(1) as f64,
        eg_slots,
        eg_tot as f64 / eg_slots.max(1) as f64,
        eg_hot as f64 / eg_slots.max(1) as f64,
        eg_cold as f64 / eg_slots.max(1) as f64,
        eg_blks,
    );
    println!(
        "          cold split: ooc={:.2} MB | disp={:.2} MB | rce_deopt={:.2} MB | rce_dup={:.2} MB | other={:.2} MB",
        eg_cc[0] as f64 / (1024.0 * 1024.0),
        eg_cc[1] as f64 / (1024.0 * 1024.0),
        eg_cc[2] as f64 / (1024.0 * 1024.0),
        eg_cc[3] as f64 / (1024.0 * 1024.0),
        eg_c_other as f64 / (1024.0 * 1024.0),
    );
    per_elf_lz.sort_by(|a, b| b.1.total_bytes.cmp(&a.1.total_bytes));
    println!("  TOP 10 ELFs BY LAZY CODE SIZE:");
    for (pk, ls, es) in per_elf_lz.iter().take(10) {
        let s = pk.to_string();
        println!(
            "    {:<16} | Lazy {:>7.1} KiB (hot {:>6.1}, cold {:>6.1}, pre {:>4.1} KiB | {:>5} insns -> {:>5.1} B/insn | {:>3} batches, {:>3} sw, {}w) | Eager {:>6.2} MB ({:>4.1} B/slot, hot {:>4.1}, cold {:>4.1})",
            &s[..16.min(s.len())],
            ls.total_bytes as f64 / 1024.0,
            ls.hot_bytes as f64 / 1024.0,
            ls.cold_bytes as f64 / 1024.0,
            ls.preamble_bytes as f64 / 1024.0,
            ls.compiled_sbpf_insns,
            (ls.hot_bytes + ls.cold_bytes) as f64 / ls.compiled_sbpf_insns.max(1) as f64,
            ls.batches,
            ls.sw_entries,
            ls.arena_wraps,
            es.total_bytes as f64 / (1024.0 * 1024.0),
            es.total_bytes as f64 / es.total_sbpf_slots.max(1) as f64,
            es.hot_bytes as f64 / es.total_sbpf_slots.max(1) as f64,
            es.cold_bytes as f64 / es.total_sbpf_slots.max(1) as f64,
        );
    }

    assert_eq!(
        lazy_vs_eager_match,
        txs.len(),
        "Lazy and Eager MUST match on 100% of 1,000 mainnet transactions!"
    );
}
