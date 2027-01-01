//! Permanent Real-Mainnet `SbpfCompiledProgram` (`sbpf_jit.rs`) Benchmark, Profiler & Parity Test:
//!   - Real Pump.fun tx (slot 475560245, 61,190 SVM CUs, 3 ELFs, 9 live accounts, nested self-CPI)
//!   - Real Jupiter v6 tx (slot 475560299, 97,094 SVM CUs, 6 ELFs, 20 live accounts, 3-level CPIs)
//!
//! Executes BOTH full mainnet transactions end-to-end through `SbpfCompiledProgram` (Eager)
//! using the exact verified x86-64 executor (`run_with_text_profiled`) AND compares against real
//! Agave `litesvm`, asserting:
//!   - **0 CU delta** vs Agave `litesvm`
//!   - **Bit-exact post-state** (0 byte diffs across all 9 Pump.fun + 20 Jupiter v6 live accounts)
//! and printing the exact dynamic x86-64 instruction breakdown (helpers, call counts, TLB misses,
//! body categories, top-15 hottest dynamic blocks, emitted code bytes, and Eager compile time).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use lean_svm_jit::builtins::{
    execute_builtin, is_builtin_program, BPF_LOADER_UPGRADEABLE_ID, COMPUTE_BUDGET_PROGRAM_ID,
    SYSTEM_PROGRAM_ID, SYSVAR_CLOCK_ID, SYSVAR_RENT_ID,
};
use lean_svm_jit::crypto::Sha256;
use lean_svm_jit::jit::{ExitCode, JitRegion};
use lean_svm_jit::memory::{
    deserialize_parameters, serialize_parameters_into, InvokeAccount, RuntimeAccount,
    MAX_CALL_DEPTH, MM_HEAP_START, MM_INPUT_START, MM_STACK_START, STACK_FRAME_SIZE,
};
use lean_svm_jit::runtime::{DEFAULT_COMPUTE_BUDGET, DEFAULT_HEAP_SIZE, MAX_COMPUTE_BUDGET};
use lean_svm_jit::sbpf::{parse_elf, LoadedElf};
use lean_svm_jit::sbpf_jit::{
    small_tlb_bucket, tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry, CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, CB_KIND_SYSCALL,
};
use lean_svm_jit::syscalls::{syscall_trampoline, ClockData, RentData, SyscallState, SYSCALL_HASHES};
use lean_svm_jit::x64::{Insn as X64Insn, Reg};

use solana_account::Account;
use solana_address::Address;
use solana_clock::Clock;
use solana_instruction::{AccountMeta, Instruction};
use solana_message::Message;
use solana_transaction::Transaction;

// ============================================================================
// Fixture Loader (reads tests/fixtures/*.bin.gz or /tmp/mainnet_tx_fixtures/*.bin)
// ============================================================================

struct MainnetFixture {
    slot: u64,
    block_time: i64,
    mainnet_cu: u64,
    payer: Address,
    programs: Vec<(Address, Vec<u8>)>,
    accounts: Vec<(Address, Account)>,
    instructions: Vec<Instruction>,
    all_non_prog_keys: Vec<Address>,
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

fn load_fixture_bytes(name: &str) -> Vec<u8> {
    let gz_path = format!("tests/fixtures/{name}.bin.gz");
    if Path::new(&gz_path).exists() {
        let out = Command::new("gzip")
            .args(["-dc", &gz_path])
            .output()
            .expect("gzip -dc bundled fixture");
        assert!(out.status.success(), "gzip -dc failed for {gz_path}");
        return out.stdout;
    }
    let tmp_path = format!("/tmp/mainnet_tx_fixtures/{name}.bin");
    std::fs::read(&tmp_path).unwrap_or_else(|e| panic!("failed to read {gz_path} or {tmp_path}: {e}"))
}

fn load_fixture(name: &str) -> MainnetFixture {
    let buf = load_fixture_bytes(name);
    let mut off = 0usize;
    let slot = read_u64(&buf, &mut off);
    let block_time = read_i64(&buf, &mut off);
    let mainnet_cu = read_u64(&buf, &mut off);
    let payer = read_addr(&buf, &mut off);

    let n_progs = read_u32(&buf, &mut off) as usize;
    let mut programs = Vec::with_capacity(n_progs);
    let mut prog_set = HashSet::new();
    prog_set.insert(Address::new_from_array([0u8; 32]));
    for _ in 0..n_progs {
        let pk = read_addr(&buf, &mut off);
        let elf = read_bytes(&buf, &mut off);
        prog_set.insert(pk);
        programs.push((pk, elf));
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

    let n_ixs = read_u32(&buf, &mut off) as usize;
    let mut instructions = Vec::with_capacity(n_ixs);
    let mut seen_keys = HashSet::new();
    let mut all_non_prog_keys = Vec::new();
    for (pk, _) in &accounts {
        if seen_keys.insert(*pk) {
            all_non_prog_keys.push(*pk);
        }
    }
    for _ in 0..n_ixs {
        let program_id = read_addr(&buf, &mut off);
        let n_metas = read_u32(&buf, &mut off) as usize;
        let mut metas = Vec::with_capacity(n_metas);
        for _ in 0..n_metas {
            let pubkey = read_addr(&buf, &mut off);
            let is_signer = read_u8(&buf, &mut off) != 0;
            let is_writable = read_u8(&buf, &mut off) != 0;
            if !prog_set.contains(&pubkey) && seen_keys.insert(pubkey) {
                all_non_prog_keys.push(pubkey);
            }
            metas.push(AccountMeta {
                pubkey,
                is_signer,
                is_writable,
            });
        }
        let data = read_bytes(&buf, &mut off);
        instructions.push(Instruction {
            program_id,
            accounts: metas,
            data,
        });
    }

    MainnetFixture {
        slot,
        block_time,
        mainnet_cu,
        payer,
        programs,
        accounts,
        instructions,
        all_non_prog_keys,
    }
}

// ============================================================================
// Profiling Accumulator
// ============================================================================

#[derive(Default)]
struct DynamicProfile {
    total_insns: u64,
    helper_insns: HashMap<&'static str, u64>,
    helper_calls: HashMap<&'static str, u64>,
    body_insns: u64,
    body_jcc_jmp: u64,
    body_mov: u64,
    body_mem: u64,
    body_alu: u64,
    body_cu_sub: u64,
    body_cmp_test: u64,
    body_rbp_r10_reload: u64,
    body_call: u64,
    body_other: u64,
    taken_jcc: u64,
    not_taken_jcc: u64,
    uncond_jmp: u64,
    total_calls: u64,
    total_rets: u64,
    total_imul: u64,
    mem_fixed_hits: u64,
    mem_l1_hits: u64,
    mem_l2_hits: u64,
    rce_fixed_hits: u64,
    rce_l1_hits: u64,
    rce_l2_hits: u64,
    unique_cl64: HashSet<(usize, u32)>,
    unique_pg4k: HashSet<(usize, u32)>,
    /// `(prog_idx, start_pc, sbpf_insn_count)` -> dynamic x86-64 insns
    block_insns: HashMap<(usize, u32, u32), u64>,
    /// `(prog_idx, start_pc)` -> block entries (hits)
    block_entries: HashMap<(usize, u32), u64>,
    /// `(prog_idx, start_pc, sbpf_insn_count)` -> dynamic LBL_MEM_* calls originating from this block
    block_mem_calls: HashMap<(usize, u32, u32), u64>,
    /// `(is_write, span_m1)` -> dynamic RCE calls with immediate `MovImm32(Rdx, span_m1)`
    rce_span_hist: HashMap<(bool, u32), u64>,
    rbp48_first_in_blk: u64,
    rbp48_after_rce: u64,
    rbp48_after_other: u64,
}

struct CompiledMainnetProg {
    prog_idx: usize,
    elf: LoadedElf,
    /// Prepared `.text` with V0 internal calls mapped via `internal_targets`
    text: Vec<u8>,
    internal_targets: HashMap<u32, usize>,
    compiled: SbpfCompiledProgram,
    compile_ms: f64,
    code_bytes: usize,
    hot_code_bytes: usize,
    helper_ranges: Vec<(&'static str, u32, u32)>,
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

/// Convert `parse_elf`'s normalized V0 `0x85` (`src=1, imm=rel`) into standard `solana-sbpf`
/// V0 hashed internal-call format (`lookup_internal`) so `SbpfCompiledProgram` resolves both
/// internal calls and external syscalls identically to `solana-sbpf`.
fn prepare_sbpf_text(elf: &LoadedElf, syscalls: &HashSet<u32>) -> (Vec<u8>, HashMap<u32, usize>) {
    let mut text = elf.text.clone();
    let mut internal_targets = HashMap::new();
    if elf.version.static_syscalls() {
        return (text, internal_targets);
    }
    let n = text.len() / 8;
    let mut pc = 0usize;
    while pc < n {
        let off = pc * 8;
        let opc = text[off];
        if opc == 0x18 && !elf.version.disable_lddw() {
            pc += 2;
            continue;
        }
        if opc == 0x85 {
            let src = text[off + 1] >> 4;
            let imm_s = i32::from_le_bytes(text[off + 4..off + 8].try_into().unwrap());
            if src == 1 {
                let target_pc = ((pc as isize) + 1 + (imm_s as isize)) as usize;
                // Deterministic synthetic function hash guaranteed not to collide with syscalls.
                let mut h = 0x9E37_79B9u32 ^ ((target_pc as u32).wrapping_mul(0x85EB_CA6B));
                while syscalls.contains(&h) || internal_targets.get(&h).is_some_and(|&t| t != target_pc) {
                    h = h.wrapping_add(1);
                }
                internal_targets.insert(h, target_pc);
                text[off + 4..off + 8].copy_from_slice(&h.to_le_bytes());
            }
        }
        pc += 1;
    }
    (text, internal_targets)
}

fn build_helper_ranges(compiled: &SbpfCompiledProgram) -> Vec<(&'static str, u32, u32)> {
    let mut offs = compiled.debug_helper_offsets();
    offs.sort_by_key(|&(_, off)| off);
    let first_block_off = compiled
        .debug_block_entries()
        .first()
        .map(|&(off, _, _)| off)
        .unwrap_or(compiled.machine_code_length() as u32);
    let mut ranges = Vec::with_capacity(offs.len());
    for i in 0..offs.len() {
        let (name, start) = offs[i];
        let end = if i + 1 < offs.len() {
            offs[i + 1].1
        } else {
            first_block_off
        };
        if end > start {
            ranges.push((name, start, end));
        }
    }
    ranges
}

// ============================================================================
// SbpfCompiledProgram Full-Transaction Runner (with CPI + Syscalls + DirectMap TLB)
// ============================================================================

struct SbpfMainnetEngine {
    accounts: HashMap<[u8; 32], RuntimeAccount>,
    programs: HashMap<[u8; 32], std::sync::Arc<CompiledMainnetProg>>,
    prog_order: Vec<[u8; 32]>,
    syscalls: std::sync::Arc<HashSet<u32>>,
    clock: ClockData,
    rent: RentData,
    profile: DynamicProfile,
}

unsafe extern "C" fn sbpf_mainnet_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let kind = ctx.cb_kind as i32;

    if kind == CB_KIND_SYSCALL {
        let rc = syscall_trampoline(ctx_ptr);
        if rc != 0 {
            // Translate `jit::ExitCode` written by `syscall_trampoline` to `SbpfExitCode`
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
        return rc;
    }

    let addr = ctx.slow_mem_addr;
    let is_store = ((ctx.syscall_or_op >> 8) & 1) != 0;
    let width = (ctx.syscall_or_op & 0xFF) as u64;

    if kind == CB_KIND_RESOLVE_ADDR {
        ctx.slow_mem_calls = ctx.slow_mem_calls.wrapping_add(1);
        for r in &ctx.regions {
            if r.len == 0 {
                continue;
            }
            if addr >= r.vaddr && addr - r.vaddr <= r.len && r.len - (addr - r.vaddr) >= width {
                if is_store && r.writable == 0 {
                    ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
                    return 1;
                }
                let entry = TlbEntry {
                    vaddr: r.vaddr,
                    read_len: r.len,
                    write_len: if r.writable != 0 { r.len } else { 0 },
                    host_ptr: r.host_ptr,
                };
                if (addr >> 32) >= 4 {
                    ctx.tlb[tlb_bucket(addr)] = entry;
                    ctx.small_tlb[small_tlb_bucket(addr)] = entry;
                }
                ctx.slow_mem_val = r.host_ptr.wrapping_add(addr - r.vaddr);
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }

    if kind == CB_KIND_SLOW_MEM {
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

impl SbpfMainnetEngine {
    fn new(fix: &MainnetFixture) -> Self {
        Self::new_with_mode(fix, false)
    }

    fn new_with_mode(fix: &MainnetFixture, lazy: bool) -> Self {
        let mut clock = ClockData::default();
        clock.slot = fix.slot;
        clock.unix_timestamp = fix.block_time;
        let lamports_per_byte_year = litesvm::LiteSVM::new().minimum_balance_for_rent_exemption(0) / 128; // litesvm's
        let rent = RentData { lamports_per_byte_year, ..Default::default() };
        let syscalls = std::sync::Arc::new(known_syscall_hashes());

        let mut engine = Self {
            accounts: HashMap::new(),
            programs: HashMap::new(),
            prog_order: Vec::new(),
            syscalls,
            clock,
            rent,
            profile: DynamicProfile::default(),
        };

        engine.accounts.insert(
            SYSTEM_PROGRAM_ID,
            RuntimeAccount {
                lamports: 1,
                data: b"system_program".to_vec(),
                owner: [0xFFu8; 32],
                executable: true,
                rent_epoch: 0,
            },
        );
        engine.accounts.insert(
            SYSVAR_CLOCK_ID,
            RuntimeAccount {
                lamports: 1,
                data: clock.to_bytes().to_vec(),
                owner: [0u8; 32],
                executable: false,
                rent_epoch: 0,
            },
        );
        engine.accounts.insert(
            SYSVAR_RENT_ID,
            RuntimeAccount {
                lamports: 1,
                data: rent.to_bytes().to_vec(),
                owner: [0u8; 32],
                executable: false,
                rent_epoch: 0,
            },
        );

        for (prog_idx, (pk, elf_bytes)) in fix.programs.iter().enumerate() {
            let pid = pk.to_bytes();
            let elf = parse_elf(elf_bytes).expect("parse mainnet elf");
            let (text, internal_targets) = prepare_sbpf_text(&elf, &engine.syscalls);
            let cfg = SbpfCompileConfig {
                version: elf.version,
                text_vaddr: elf.text_vaddr,
                max_call_depth: MAX_CALL_DEPTH,
                stack_frame_size: STACK_FRAME_SIZE,
                validate_on_compile: false,
            };
            let t0 = Instant::now();
            let compiled = SbpfCompiledProgram::compile_with_mode(
                cfg,
                &text,
                elf.entry_pc,
                lazy,
                &|h| engine.syscalls.contains(&h),
                &|h| internal_targets.get(&h).copied(),
            )
            .expect("SbpfCompiledProgram::compile_with_mode");
            let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let code_bytes = compiled.machine_code_length();
            let hot_code_bytes = compiled.hot_code_length();
            let helper_ranges = build_helper_ranges(&compiled);

            engine.programs.insert(
                pid,
                std::sync::Arc::new(CompiledMainnetProg {
                    prog_idx,
                    elf,
                    text,
                    internal_targets,
                    compiled,
                    compile_ms,
                    code_bytes,
                    hot_code_bytes,
                    helper_ranges,
                }),
            );
            engine.prog_order.push(pid);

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

        for (pk, acc) in &fix.accounts {
            engine.accounts.insert(
                pk.to_bytes(),
                RuntimeAccount {
                    lamports: acc.lamports,
                    data: acc.data.clone(),
                    owner: acc.owner.to_bytes(),
                    executable: acc.executable,
                    rent_epoch: acc.rent_epoch,
                },
            );
        }

        engine
    }

    fn execute_tx(&mut self, fix: &MainnetFixture) -> u64 {
        let mut cu_limit = DEFAULT_COMPUTE_BUDGET;
        let mut heap_size = DEFAULT_HEAP_SIZE;
        for ix in &fix.instructions {
            let pid = ix.program_id.to_bytes();
            if pid == COMPUTE_BUDGET_PROGRAM_ID && !ix.data.is_empty() {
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
                    }
                    _ => {}
                }
            }
        }

        let mut cu_remaining = cu_limit as i64;
        let mut logs = Vec::new();
        let mut return_data = ([0u8; 32], Vec::new());

        for ix in &fix.instructions {
            let pid = ix.program_id.to_bytes();
            let mut invoke_accs: Vec<InvokeAccount> = ix
                .accounts
                .iter()
                .map(|m| {
                    let k = m.pubkey.to_bytes();
                    let acc = self.accounts.get(&k).cloned().unwrap_or_default();
                    InvokeAccount {
                        key: k,
                        is_signer: m.is_signer,
                        is_writable: m.is_writable,
                        account: acc,
                    }
                })
                .collect();

            self.invoke_instruction(
                &pid,
                &ix.data,
                &mut invoke_accs,
                &mut cu_remaining,
                &mut logs,
                &mut return_data,
                1,
                heap_size,
            )
            .expect("SbpfCompiledProgram instruction succeeded");

            for ia in invoke_accs {
                if ia.is_writable {
                    if ia.account.lamports == 0 && ia.account.data.is_empty() {
                        self.accounts.remove(&ia.key);
                    } else {
                        self.accounts.insert(ia.key, ia.account);
                    }
                }
            }
        }

        (cu_limit as i64 - cu_remaining.max(0)) as u64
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
            let cost = execute_builtin(program_id, accounts, ix_data)
                .map_err(|e| format!("builtin err {e}"))?;
            *cu_remaining -= cost as i64;
            if *cu_remaining < 0 {
                return Err("builtin OOC".into());
            }
            return Ok(());
        }

        let prog = self
            .programs
            .get(program_id)
            .cloned()
            .ok_or_else(|| format!("program not found: {program_id:?}"))?;

        let mut ser = serialize_parameters_into(Vec::new(), program_id, accounts, ix_data);
        let stack_bytes = MAX_CALL_DEPTH * STACK_FRAME_SIZE;
        let mut stack_buf = vec![0u8; stack_bytes];
        let mut heap_buf = vec![0u8; heap_size];

        let mut init_regs = [0u64; 11];
        init_regs[1] = MM_INPUT_START;
        init_regs[2] = ser.instruction_data_vaddr;
        init_regs[10] = if prog.elf.version.manual_stack_frame_bump() {
            MM_STACK_START + stack_bytes as u64
        } else {
            MM_STACK_START + STACK_FRAME_SIZE as u64
        };

        let mut ctx = SbpfJitContext::new_for_invoke(*cu_remaining, 0, &init_regs);
        ctx.regions = [
            JitRegion {
                vaddr: MM_STACK_START,
                len: stack_buf.len() as u64,
                host_ptr: stack_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_INPUT_START,
                len: ser.buffer.len() as u64,
                host_ptr: ser.buffer.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_HEAP_START,
                len: heap_buf.len() as u64,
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

        // Populate Direct Mapping fixed_regions[0..4] (indexed by vm_addr >> 32)
        let ro_slot = (prog.elf.rodata_vaddr >> 32) as usize;
        if ro_slot < 4 && !prog.elf.rodata.is_empty() {
            ctx.fixed_regions[ro_slot] = TlbEntry {
                vaddr: prog.elf.rodata_vaddr,
                read_len: prog.elf.rodata.len() as u64,
                write_len: 0,
                host_ptr: prog.elf.rodata.as_ptr() as u64,
            };
        }
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: stack_buf.len() as u64,
            write_len: stack_buf.len() as u64,
            host_ptr: stack_buf.as_mut_ptr() as u64,
        };
        ctx.fixed_regions[3] = TlbEntry {
            vaddr: MM_HEAP_START,
            read_len: heap_buf.len() as u64,
            write_len: heap_buf.len() as u64,
            host_ptr: heap_buf.as_mut_ptr() as u64,
        };
        ctx.stack_bias = (stack_buf.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);

        // Pre-populate L1 TLB buckets for every 1 MiB page of the serialized input buffer
        let input_entry = TlbEntry {
            vaddr: MM_INPUT_START,
            read_len: ser.buffer.len() as u64,
            write_len: ser.buffer.len() as u64,
            host_ptr: ser.buffer.as_mut_ptr() as u64,
        };
        let mut page_off = 0u64;
        while page_off <= ser.buffer.len() as u64 {
            let va = MM_INPUT_START + page_off;
            ctx.tlb[tlb_bucket(va)] = input_entry;
            page_off += 1 << 20;
        }

        // Local profiler buffer (merged into self.profile after CPI/run completes so borrow checker is happy!)
        let mut local_prof = DynamicProfile::default();
        let helper_ranges = &prog.helper_ranges;
        let block_entries = prog.compiled.debug_block_entries();
        let prog_idx = prog.prog_idx;

        let syscalls_arc = std::sync::Arc::clone(&self.syscalls);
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
            let mut callee_accs = Vec::with_capacity(cpi_metas.len());
            let mut back_map: Vec<Option<usize>> = Vec::with_capacity(cpi_metas.len());
            for &(pk, req_signer, req_writable) in cpi_metas {
                if let Some(pos) = caller_accs.iter().position(|a| a.key == pk) {
                    let caller_any_signer = caller_accs.iter().any(|a| a.key == pk && a.is_signer);
                    let caller_any_writable = caller_accs.iter().any(|a| a.key == pk && a.is_writable);
                    let eff_signer = caller_any_signer || pda_signers.contains(&pk);
                    if req_signer && !eff_signer {
                        return Err(8);
                    }
                    if req_writable && !caller_any_writable {
                        return Err(5);
                    }
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: req_signer,
                        is_writable: req_writable,
                        account: caller_accs[pos].account.clone(),
                    });
                    back_map.push(Some(pos));
                } else {
                    let acc = self.accounts.get(&pk).cloned().unwrap_or_default();
                    if req_signer || req_writable {
                        return Err(8);
                    }
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: false,
                        is_writable: false,
                        account: acc,
                    });
                    back_map.push(None);
                }
            }
            let mut seen_pks: Vec<[u8; 32]> = Vec::with_capacity(callee_accs.len());
            for acc in &callee_accs {
                if !seen_pks.contains(&acc.key) {
                    seen_pks.push(acc.key);
                    let cost = (acc.account.data.len() as i64) / 250;
                    *cu_rem -= cost;
                    if *cu_rem < 0 {
                        return Err(1);
                    }
                }
            }
            match self.invoke_instruction(
                callee_pid,
                callee_data,
                &mut callee_accs,
                cu_rem,
                cpi_logs,
                cpi_ret,
                next_height,
                heap_size,
            ) {
                Ok(()) => {
                    for (i, mapped) in back_map.iter().enumerate() {
                        if mapped.is_some() && callee_accs[i].is_writable {
                            let pk = callee_accs[i].key;
                            for ca in caller_accs.iter_mut() {
                                if ca.key == pk {
                                    ca.account = callee_accs[i].account.clone();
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

        let first_block_off = block_entries
            .first()
            .map(|&(off, _, _)| off)
            .unwrap_or_else(|| {
                helper_ranges.last().map(|&(_, _, end)| end).unwrap_or(0)
            });

        let code_slice = prog.compiled.machine_code_bytes();
        let mut prev_jcc_fallthrough: Option<u32> = None;
        let mut last_body_block: Option<(usize, u32, u32)> = None;
        let mut last_rdx_imm: Option<u32> = None;
        let mut blk_seen_rbp48: bool = false;
        let mut blk_had_rce_since_rbp48: bool = false;

        let (exit_code, _steps) = unsafe {
            prog.compiled
                .run_with_text_profiled(
                    &mut ctx,
                    prog.elf.entry_pc,
                    &prog.text,
                    &|h| syscalls_ref.contains(&h),
                    &|h| prog.internal_targets.get(&h).copied(),
                    sbpf_mainnet_trampoline,
                    |rip_off, insn| {
                        let off = rip_off as u32;
                        if let Some(ft) = prev_jcc_fallthrough.take() {
                            if off == ft {
                                local_prof.not_taken_jcc += 1;
                            } else {
                                local_prof.taken_jcc += 1;
                            }
                        }
                        local_prof.total_insns += 1;
                        local_prof.unique_cl64.insert((prog_idx, off >> 6));
                        local_prof.unique_pg4k.insert((prog_idx, off >> 12));
                        match insn {
                            X64Insn::JccRel32(_, _) => {
                                let ilen = code_slice
                                    .get(rip_off..)
                                    .and_then(|s| lean_svm_jit::x64::decode_insn(s))
                                    .map_or(6, |(_, n)| n) as u32;
                                prev_jcc_fallthrough = Some(off + ilen);
                            }
                            X64Insn::JmpRel32(_) | X64Insn::JmpReg(_) => {
                                local_prof.uncond_jmp += 1;
                            }
                            X64Insn::CallRel32(_) | X64Insn::CallReg(_) | X64Insn::CallMem64(_, _) => {
                                local_prof.total_calls += 1;
                            }
                            X64Insn::Ret => {
                                local_prof.total_rets += 1;
                            }
                            X64Insn::ImulRR64(_, _)
                            | X64Insn::ImulRR32(_, _)
                            | X64Insn::ImulImm64(_, _, _)
                            | X64Insn::ImulImm32(_, _, _)
                            | X64Insn::Imul64(_) => {
                                local_prof.total_imul += 1;
                            }
                            _ => {}
                        }
                        if off < first_block_off {
                            let idx = helper_ranges
                                .partition_point(|&(_, start, _)| start <= off)
                                .saturating_sub(1);
                            if let Some(&(name, start, end)) = helper_ranges.get(idx) {
                                if off >= start && off < end {
                                    *local_prof.helper_insns.entry(name).or_insert(0) += 1;
                                    if off == start {
                                        *local_prof.helper_calls.entry(name).or_insert(0) += 1;
                                        if name.starts_with("MEM_") || name.starts_with("RCE_") {
                                            if let Some(blk) = last_body_block {
                                                *local_prof.block_mem_calls.entry(blk).or_insert(0) += 1;
                                            }
                                        }
                                        if name == "RCE_RESOLVE_R" || name == "RCE_RESOLVE_W" {
                                            let is_w = name == "RCE_RESOLVE_W";
                                            let sp_m1 = last_rdx_imm.unwrap_or(u32::MAX);
                                            *local_prof.rce_span_hist.entry((is_w, sp_m1)).or_insert(0) += 1;
                                            if blk_seen_rbp48 {
                                                blk_had_rce_since_rbp48 = true;
                                            }
                                        }
                                    }
                                    // Classify tier hits by AddRegMem{,Sib}64 offset (fixed, L1, L2)
                                    let hit_disp = match insn {
                                        X64Insn::AddRegMem64(Reg::Rax, Reg::Rcx | Reg::Rdx, disp)
                                        | X64Insn::AddRegMemSib64(Reg::Rax, Reg::R15, Reg::Rcx | Reg::Rdx, disp)
                                        | X64Insn::AddRegMemSib864(Reg::Rax, Reg::R15, Reg::Rcx | Reg::Rdx, disp) => {
                                            Some(disp)
                                        }
                                        _ => None,
                                    };
                                    if let Some(disp) = hit_disp {
                                        let is_rce = name.starts_with("RCE_");
                                        if disp == lean_svm_jit::sbpf_jit::CTX_FIXED_REGIONS_OFF + 24
                                            || disp == lean_svm_jit::sbpf_jit::CTX_FIXED_FAST_HPTR_OFF
                                            || disp == lean_svm_jit::sbpf_jit::CTX_FIXED_FAST_HPTR4_OFF
                                            || disp == lean_svm_jit::sbpf_jit::CTX_FIXED_FAST_HPTR8_OFF
                                            || disp == lean_svm_jit::sbpf_jit::CTX_FIXED_FAST_HPTR16_OFF
                                            || disp == lean_svm_jit::sbpf_jit::CTX_FIXED_FAST_HPTR24_OFF
                                            || disp == lean_svm_jit::sbpf_jit::CTX_FIXED_FAST_HPTR32_OFF
                                            || disp == lean_svm_jit::sbpf_jit::CTX_FIXED_FAST_HPTR40_OFF
                                            || disp == lean_svm_jit::sbpf_jit::CTX_FIXED_FAST_BIAS1_OFF
                                        {
                                            if is_rce { local_prof.rce_fixed_hits += 1; } else { local_prof.mem_fixed_hits += 1; }
                                        } else if disp == lean_svm_jit::sbpf_jit::CTX_TLB_OFF + 24 {
                                            if is_rce { local_prof.rce_l1_hits += 1; } else { local_prof.mem_l1_hits += 1; }
                                        } else if disp == lean_svm_jit::sbpf_jit::CTX_SMALL_TLB_OFF + 24 {
                                            if is_rce { local_prof.rce_l2_hits += 1; } else { local_prof.mem_l2_hits += 1; }
                                        }
                                    }
                                    return;
                                }
                            }
                            *local_prof.helper_insns.entry("PROLOGUE_MISC").or_insert(0) += 1;
                        } else {
                            local_prof.body_insns += 1;
                            let bidx = block_entries
                                .partition_point(|&(bo, _, _)| bo <= off)
                                .saturating_sub(1);
                            if let Some(&(bo, sp, ic)) = block_entries.get(bidx) {
                                last_body_block = Some((prog_idx, sp, ic));
                                *local_prof.block_insns.entry((prog_idx, sp, ic)).or_insert(0) += 1;
                                if off == bo {
                                    *local_prof.block_entries.entry((prog_idx, sp)).or_insert(0) += 1;
                                    blk_seen_rbp48 = false;
                                    blk_had_rce_since_rbp48 = false;
                                }
                            }
                            if let X64Insn::MovImm32(Reg::Rdx, imm) = insn {
                                last_rdx_imm = Some(imm);
                            } else if !matches!(insn, X64Insn::CallRel32(_)) {
                                last_rdx_imm = None;
                            }
                            match insn {
                                X64Insn::SubMemImm64(Reg::R15, 0, _) => local_prof.body_cu_sub += 1,
                                X64Insn::Load64(_, Reg::Rbp, -48) => {
                                    local_prof.body_rbp_r10_reload += 1;
                                    local_prof.body_mem += 1;
                                    if !blk_seen_rbp48 {
                                        local_prof.rbp48_first_in_blk += 1;
                                        blk_seen_rbp48 = true;
                                        blk_had_rce_since_rbp48 = false;
                                    } else if blk_had_rce_since_rbp48 {
                                        local_prof.rbp48_after_rce += 1;
                                        blk_had_rce_since_rbp48 = false;
                                    } else {
                                        local_prof.rbp48_after_other += 1;
                                    }
                                }
                                X64Insn::JccRel32(_, _)
                                | X64Insn::JmpRel32(_)
                                | X64Insn::JmpReg(_) => local_prof.body_jcc_jmp += 1,
                                X64Insn::CallRel32(_) | X64Insn::CallReg(_) | X64Insn::CallMem64(_, _) => {
                                    local_prof.body_call += 1
                                }
                                X64Insn::MovRR64(_, _)
                                | X64Insn::MovRR32(_, _)
                                | X64Insn::MovImm64(_, _)
                                | X64Insn::MovImm32(_, _)
                                | X64Insn::Movsx64_32(_, _)
                                | X64Insn::LeaDisp64(_, _, _)
                                | X64Insn::LeaSib64(_, _, _, _, _)
                                | X64Insn::LeaRip(_, _) => local_prof.body_mov += 1,
                                X64Insn::Load64(_, _, _)
                                | X64Insn::Load32(_, _, _)
                                | X64Insn::Load32s(_, _, _)
                                | X64Insn::Load16z(_, _, _)
                                | X64Insn::Load8z(_, _, _)
                                | X64Insn::LoadSib64(_, _, _, _)
                                | X64Insn::LoadSib32(_, _, _, _)
                                | X64Insn::LoadSib16z(_, _, _, _)
                                | X64Insn::LoadSib8z(_, _, _, _)
                                | X64Insn::Store64(_, _, _)
                                | X64Insn::Store32(_, _, _)
                                | X64Insn::Store16(_, _, _)
                                | X64Insn::Store8(_, _, _)
                                | X64Insn::StoreSib64(_, _, _, _)
                                | X64Insn::StoreSib32(_, _, _, _)
                                | X64Insn::StoreSib16(_, _, _, _)
                                | X64Insn::StoreSib8(_, _, _, _)
                                | X64Insn::StoreMemImm64(_, _, _)
                                | X64Insn::StoreMemImm32(_, _, _)
                                | X64Insn::StoreMemImm16(_, _, _)
                                | X64Insn::StoreMemImm8(_, _, _) => local_prof.body_mem += 1,
                                X64Insn::CmpRR64(_, _)
                                | X64Insn::CmpRR32(_, _)
                                | X64Insn::CmpImm64(_, _)
                                | X64Insn::CmpImm32(_, _)
                                | X64Insn::CmpMemRR64(_, _, _)
                                | X64Insn::CmpMemImm64(_, _, _)
                                | X64Insn::TestRR64(_, _)
                                | X64Insn::TestRR32(_, _)
                                | X64Insn::TestImm64(_, _)
                                | X64Insn::TestImm32(_, _) => local_prof.body_cmp_test += 1,
                                X64Insn::AddRR64(_, _)
                                | X64Insn::AddRR32(_, _)
                                | X64Insn::AddImm64(_, _)
                                | X64Insn::AddImm32(_, _)
                                | X64Insn::SubRR64(_, _)
                                | X64Insn::SubRR32(_, _)
                                | X64Insn::SubImm64(_, _)
                                | X64Insn::SubImm32(_, _)
                                | X64Insn::AndRR64(_, _)
                                | X64Insn::AndRR32(_, _)
                                | X64Insn::AndImm64(_, _)
                                | X64Insn::AndImm32(_, _)
                                | X64Insn::OrRR64(_, _)
                                | X64Insn::OrRR32(_, _)
                                | X64Insn::OrImm64(_, _)
                                | X64Insn::OrImm32(_, _)
                                | X64Insn::XorRR64(_, _)
                                | X64Insn::XorRR32(_, _)
                                | X64Insn::XorImm64(_, _)
                                | X64Insn::XorImm32(_, _)
                                | X64Insn::ShlImm64(_, _)
                                | X64Insn::ShrImm64(_, _)
                                | X64Insn::SarImm64(_, _)
                                | X64Insn::ShlImm32(_, _)
                                | X64Insn::ShrImm32(_, _)
                                | X64Insn::SarImm32(_, _)
                                | X64Insn::ShlCl64(_)
                                | X64Insn::ShrCl64(_)
                                | X64Insn::SarCl64(_)
                                | X64Insn::ShlCl32(_)
                                | X64Insn::ShrCl32(_)
                                | X64Insn::SarCl32(_)
                                | X64Insn::ImulRR64(_, _)
                                | X64Insn::ImulRR32(_, _)
                                | X64Insn::ImulImm64(_, _, _)
                                | X64Insn::ImulImm32(_, _, _)
                                | X64Insn::Div64(_)
                                | X64Insn::Idiv64(_)
                                | X64Insn::Div32(_)
                                | X64Insn::Idiv32(_)
                                | X64Insn::Neg64(_)
                                | X64Insn::Neg32(_)
                                | X64Insn::Rol64Imm(_, _)
                                | X64Insn::Ror64Imm(_, _)
                                | X64Insn::Rol32Imm(_, _)
                                | X64Insn::Ror32Imm(_, _)
                                | X64Insn::Rol16Imm(_, _)
                                | X64Insn::Bswap32(_)
                                | X64Insn::Bswap64(_) => local_prof.body_alu += 1,
                                _ => local_prof.body_other += 1,
                            }
                        }
                    },
                )
                .map_err(|t| format!("hardware trap {t:?}"))?
        };

        *cu_remaining = ctx.cu_remaining;
        drop(syscall_state);

        // Merge local_prof into self.profile
        self.profile.total_insns += local_prof.total_insns;
        for (k, v) in local_prof.helper_insns {
            *self.profile.helper_insns.entry(k).or_insert(0) += v;
        }
        for (k, v) in local_prof.helper_calls {
            *self.profile.helper_calls.entry(k).or_insert(0) += v;
        }
        self.profile.body_insns += local_prof.body_insns;
        self.profile.body_jcc_jmp += local_prof.body_jcc_jmp;
        self.profile.body_mov += local_prof.body_mov;
        self.profile.body_mem += local_prof.body_mem;
        self.profile.body_alu += local_prof.body_alu;
        self.profile.body_cu_sub += local_prof.body_cu_sub;
        self.profile.body_cmp_test += local_prof.body_cmp_test;
        self.profile.body_rbp_r10_reload += local_prof.body_rbp_r10_reload;
        self.profile.body_call += local_prof.body_call;
        self.profile.body_other += local_prof.body_other;
        self.profile.taken_jcc += local_prof.taken_jcc;
        self.profile.not_taken_jcc += local_prof.not_taken_jcc;
        self.profile.uncond_jmp += local_prof.uncond_jmp;
        self.profile.total_calls += local_prof.total_calls;
        self.profile.total_rets += local_prof.total_rets;
        self.profile.total_imul += local_prof.total_imul;
        self.profile.mem_fixed_hits += local_prof.mem_fixed_hits;
        self.profile.mem_l1_hits += local_prof.mem_l1_hits;
        self.profile.mem_l2_hits += local_prof.mem_l2_hits;
        self.profile.rce_fixed_hits += local_prof.rce_fixed_hits;
        self.profile.rce_l1_hits += local_prof.rce_l1_hits;
        self.profile.rce_l2_hits += local_prof.rce_l2_hits;
        self.profile.unique_cl64.extend(local_prof.unique_cl64);
        self.profile.unique_pg4k.extend(local_prof.unique_pg4k);
        for (k, v) in local_prof.block_insns {
            *self.profile.block_insns.entry(k).or_insert(0) += v;
        }
        for (k, v) in local_prof.block_entries {
            *self.profile.block_entries.entry(k).or_insert(0) += v;
        }
        for (k, v) in local_prof.block_mem_calls {
            *self.profile.block_mem_calls.entry(k).or_insert(0) += v;
        }
        for (k, v) in local_prof.rce_span_hist {
            *self.profile.rce_span_hist.entry(k).or_insert(0) += v;
        }
        self.profile.rbp48_first_in_blk += local_prof.rbp48_first_in_blk;
        self.profile.rbp48_after_rce += local_prof.rbp48_after_rce;
        self.profile.rbp48_after_other += local_prof.rbp48_after_other;

        if let Some(e) = cpi_err {
            return Err(format!("CPI error: {e}"));
        }
        if exit_code != SbpfExitCode::Ok {
            return Err(format!(
                "SbpfExitCode::{exit_code:?} at pc={} cu={}",
                ctx.next_pc, ctx.cu_remaining
            ));
        }
        if ctx.regs[0] != 0 {
            return Err(format!("program returned error r0={}", ctx.regs[0]));
        }
        deserialize_parameters(program_id, &ser, accounts)
            .map_err(|e| format!("deserialize_parameters: {e}"))
    }
}

fn run_agave_oracle(fix: &MainnetFixture) -> (litesvm::LiteSVM, u64) {
    let mut svm = litesvm::LiteSVM::new()
        .with_sigverify(false)
        .with_blockhash_check(false)
        .with_transaction_history(0);
    let mut clk: Clock = svm.get_sysvar();
    clk.slot = fix.slot;
    clk.unix_timestamp = fix.block_time;
    svm.set_sysvar(&clk);
    for (pk, elf) in &fix.programs {
        svm.add_program(*pk, elf).expect("agave add_program");
    }
    for (pk, acc) in &fix.accounts {
        svm.set_account(*pk, acc.clone()).expect("agave set_account");
    }
    let msg = Message::new(&fix.instructions, Some(&fix.payer));
    let tx = Transaction::new_unsigned(msg);
    let res = svm.send_transaction(tx).expect("agave tx ok");
    (svm, res.compute_units_consumed)
}

fn verify_and_report(label: &str, name: &str) {
    let fix = load_fixture(name);
    let (agave, agave_cu) = run_agave_oracle(&fix);
    let mut engine = SbpfMainnetEngine::new(&fix);
    let sbpf_cu = engine.execute_tx(&fix);

    assert_eq!(
        sbpf_cu, agave_cu,
        "[{label}] SbpfCompiledProgram (Eager) CU ({sbpf_cu}) != Agave CU ({agave_cu})!"
    );

    // Also execute the EXACT same real mainnet transaction via `LazySbpfArena` (`lazy: true`)
    // and assert 0 CU delta + bit-exact accounts vs Agave `litesvm`!
    let mut lazy_engine = SbpfMainnetEngine::new_with_mode(&fix, true);
    let lazy_init_accounts = lazy_engine.accounts.clone();
    let lazy_cu = lazy_engine.execute_tx(&fix);
    assert_eq!(
        lazy_cu, agave_cu,
        "[{label}] SbpfCompiledProgram (LazySbpfArena) CU ({lazy_cu}) != Agave CU ({agave_cu})!"
    );
    let lazy_batches: usize = lazy_engine
        .prog_order
        .iter()
        .map(|k| lazy_engine.programs[k].compiled.lazy_batch_count())
        .sum();
    assert!(lazy_batches > 0, "[{label}] LazySbpfArena must compile >= 1 lazy batch!");

    let mut checked = 0usize;
    for pk in &fix.all_non_prog_keys {
        let ag = agave.get_account(pk);
        let ln = engine.accounts.get(&pk.to_bytes());
        let lz = lazy_engine.accounts.get(&pk.to_bytes());
        match (ag, ln) {
            (None, None) => {}
            (Some(a), Some(l)) if a.lamports == 0 && l.lamports == 0 => {}
            (Some(a), None) if a.lamports == 0 => {}
            (None, Some(l)) if l.lamports == 0 => {}
            (Some(a), Some(l)) if a.executable && l.executable => {}
            (Some(a), Some(l)) => {
                let z = lz.unwrap_or_else(|| panic!("[{label}] Lazy missing live account {pk}"));
                if *pk != fix.payer {
                    assert_eq!(l.lamports, a.lamports, "[{label}] lamports mismatch on {pk}");
                    assert_eq!(z.lamports, a.lamports, "[{label}] Lazy lamports mismatch on {pk}");
                }
                assert_eq!(
                    l.owner,
                    a.owner.to_bytes(),
                    "[{label}] owner mismatch on {pk}"
                );
                assert_eq!(
                    z.owner,
                    a.owner.to_bytes(),
                    "[{label}] Lazy owner mismatch on {pk}"
                );
                assert_eq!(
                    l.data,
                    a.data,
                    "[{label}] data mismatch on {pk} (sbpf={} agave={})",
                    l.data.len(),
                    a.data.len()
                );
                assert_eq!(
                    z.data,
                    a.data,
                    "[{label}] Lazy data mismatch on {pk} (lazy={} agave={})",
                    z.data.len(),
                    a.data.len()
                );
                checked += 1;
            }
            (a, l) => panic!(
                "[{label}] account existence mismatch on {pk}: agave={:?} sbpf={:?}",
                a.map(|x| (x.lamports, x.data.len())),
                l.map(|x| (x.lamports, x.data.len()))
            ),
        }
    }
    let lazy_code_bytes: usize = lazy_engine
        .prog_order
        .iter()
        .map(|k| lazy_engine.programs[k].compiled.machine_code_length())
        .sum();
    // Run a 2nd WARM pass on `lazy_engine` (with helper ranges populated after preamble init)
    // to measure exact warm Lazy dynamic x86-64 breakdown vs Eager!
    lazy_engine.accounts = lazy_init_accounts;
    for prog in lazy_engine.programs.values_mut() {
        let Some(prog) = std::sync::Arc::get_mut(prog) else { continue };
        let mut hoffs = prog.compiled.debug_helper_offsets();
        hoffs.sort_by_key(|&(_, o)| o);
        let mut ranges = Vec::with_capacity(hoffs.len());
        let first_blk = prog
            .compiled
            .debug_block_entries()
            .first()
            .map(|&(off, _, _)| off)
            .unwrap_or_else(|| {
                hoffs.last().map(|&(_, o)| o + 160).unwrap_or(0)
            });
        for i in 0..hoffs.len() {
            let (nm, s) = hoffs[i];
            let en = hoffs.get(i + 1).map(|&(_, o)| o).unwrap_or(first_blk);
            ranges.push((nm, s, en));
        }
        prog.helper_ranges = ranges;
    }
    lazy_engine.profile = DynamicProfile::default();
    let warm_lazy_cu = lazy_engine.execute_tx(&fix);
    assert_eq!(warm_lazy_cu, agave_cu, "[{label}] Warm Lazy CU mismatch!");
    let lz_p = &lazy_engine.profile;
    let lz_mem: u64 = ["MEM_R_1", "MEM_R_2", "MEM_R_4", "MEM_R_8", "MEM_W_1", "MEM_W_2", "MEM_W_4", "MEM_W_8"]
        .iter().map(|n| *lz_p.helper_insns.get(n).unwrap_or(&0)).sum();
    let lz_mem_c: u64 = ["MEM_R_1", "MEM_R_2", "MEM_R_4", "MEM_R_8", "MEM_W_1", "MEM_W_2", "MEM_W_4", "MEM_W_8"]
        .iter().map(|n| *lz_p.helper_calls.get(n).unwrap_or(&0)).sum();
    let lz_rce: u64 = lz_p.helper_insns.iter()
        .filter(|(k, _)| k.starts_with("RCE_") || **k == "LOOP_RESOLVE")
        .map(|(_, &v)| v).sum();
    let lz_rce_c: u64 = lz_p.helper_calls.iter()
        .filter(|(k, _)| (k.starts_with("RCE_") && **k != "RCE_MISS_RET") || **k == "LOOP_RESOLVE")
        .map(|(_, &v)| v).sum();
    let lz_push: u64 = lz_p.helper_insns.iter()
        .filter(|(k, _)| k.starts_with("PUSH_") || **k == "EXIT_FRAME" || **k == "EXIT_INTERNAL")
        .map(|(_, &v)| v).sum();
    let lz_push_c: u64 = lz_p.helper_calls.iter()
        .filter(|(k, _)| k.starts_with("PUSH_"))
        .map(|(_, &v)| v).sum();
    let lz_exit_c: u64 = *lz_p.helper_calls.get("EXIT_FRAME").unwrap_or(&0)
        + *lz_p.helper_calls.get("EXIT_INTERNAL").unwrap_or(&0);
    let lz_disp: u64 = *lz_p.helper_insns.get("DISPATCH_PC").unwrap_or(&0)
        + *lz_p.helper_insns.get("CALL_REG").unwrap_or(&0);
    let lz_disp_c: u64 = *lz_p.helper_calls.get("DISPATCH_PC").unwrap_or(&0);
    let lz_sys: u64 = *lz_p.helper_insns.get("SYSCALL").unwrap_or(&0);
    println!(
        "  [LAZY ARENA WARM] {label}: {lazy_cu} CU (delta 0 vs Agave), {checked} accounts bit-exact, {lazy_batches} lazy batches, {} B code | dyn_x64={} ({:.3}/CU) jcc(t={},nt={}) jmp={} calls={} rets={} lines={} pages={}",
        lazy_code_bytes,
        lz_p.total_insns,
        lz_p.total_insns as f64 / lazy_cu.max(1) as f64,
        lz_p.taken_jcc,
        lz_p.not_taken_jcc,
        lz_p.uncond_jmp,
        lz_p.total_calls,
        lz_p.total_rets,
        lz_p.unique_cl64.len(),
        lz_p.unique_pg4k.len(),
    );
    println!(
        "    LAZY BREAKDOWN: MEM={lz_mem} ({lz_mem_c}c) | RCE={lz_rce} ({lz_rce_c}c) | PUSH+EXIT={lz_push} (p={lz_push_c},e={lz_exit_c}) | DISP={lz_disp} ({lz_disp_c}c) | SYS={lz_sys} | BODY={} [jcc/jmp={}, mov={}, mem={}, alu={}, cu_sub={}, cmp={}, call={}]",
        lz_p.body_insns, lz_p.body_jcc_jmp, lz_p.body_mov, lz_p.body_mem, lz_p.body_alu, lz_p.body_cu_sub, lz_p.body_cmp_test, lz_p.body_call
    );

    let p = &engine.profile;
    let total = p.total_insns.max(1) as f64;
    let total_compile_ms: f64 = engine
        .prog_order
        .iter()
        .map(|k| engine.programs[k].compile_ms)
        .sum();
    let total_code_bytes: usize = engine
        .prog_order
        .iter()
        .map(|k| engine.programs[k].code_bytes)
        .sum();
    let total_hot_bytes: usize = engine
        .prog_order
        .iter()
        .map(|k| engine.programs[k].hot_code_bytes)
        .sum();

    let mem_names = [
        "MEM_R_1", "MEM_R_2", "MEM_R_4", "MEM_R_8", "MEM_W_1", "MEM_W_2", "MEM_W_4", "MEM_W_8",
    ];
    let mem_insns: u64 = mem_names
        .iter()
        .map(|n| *p.helper_insns.get(n).unwrap_or(&0))
        .sum();
    let mem_calls: u64 = mem_names
        .iter()
        .map(|n| *p.helper_calls.get(n).unwrap_or(&0))
        .sum();
    let mem_miss_insns = *p.helper_insns.get("MEM_MISS").unwrap_or(&0);
    let mem_miss_calls = *p.helper_calls.get("MEM_MISS").unwrap_or(&0);
    let rce_names = [
        "LOOP_RESOLVE",
        "RCE_RESOLVE_R",
        "RCE_RESOLVE_W",
        "RCE_RESOLVE_CONST_R",
        "RCE_RESOLVE_CONST_W",
        "RCE_R_7",
        "RCE_R_11",
        "RCE_R_15",
        "RCE_R_23",
        "RCE_R_31",
        "RCE_R_39",
        "RCE_R_47",
        "RCE_R_55",
        "RCE_R_63",
        "RCE_R_71",
        "RCE_R_87",
        "RCE_W_7",
        "RCE_W_11",
        "RCE_W_15",
        "RCE_W_23",
        "RCE_W_31",
        "RCE_W_39",
        "RCE_W_47",
        "RCE_W_55",
        "RCE_W_63",
        "RCE_W_71",
        "RCE_W_87",
    ];
    let loop_res_insns: u64 = rce_names
        .iter()
        .map(|n| *p.helper_insns.get(n).unwrap_or(&0))
        .sum::<u64>()
        + *p.helper_insns.get("RCE_MISS_RET").unwrap_or(&0);
    let loop_res_calls: u64 = rce_names
        .iter()
        .map(|n| *p.helper_calls.get(n).unwrap_or(&0))
        .sum();
    let push_insns = *p.helper_insns.get("PUSH_FRAME").unwrap_or(&0);
    let push_calls = *p.helper_calls.get("PUSH_FRAME").unwrap_or(&0);
    let push_leaf_insns = *p.helper_insns.get("PUSH_LEAF").unwrap_or(&0)
        + *p.helper_insns.get("PUSH_R6ONLY").unwrap_or(&0)
        + *p.helper_insns.get("PUSH_NOR69").unwrap_or(&0)
        + *p.helper_insns.get("PUSH_R6STACK").unwrap_or(&0)
        + *p.helper_insns.get("PUSH_R6R7").unwrap_or(&0)
        + *p.helper_insns.get("PUSH_R6R7R8").unwrap_or(&0);
    let push_leaf_calls = *p.helper_calls.get("PUSH_LEAF").unwrap_or(&0)
        + *p.helper_calls.get("PUSH_R6ONLY").unwrap_or(&0)
        + *p.helper_calls.get("PUSH_NOR69").unwrap_or(&0)
        + *p.helper_calls.get("PUSH_R6STACK").unwrap_or(&0)
        + *p.helper_calls.get("PUSH_R6R7").unwrap_or(&0)
        + *p.helper_calls.get("PUSH_R6R7R8").unwrap_or(&0);
    let exit_insns = *p.helper_insns.get("EXIT_FRAME").unwrap_or(&0)
        + *p.helper_insns.get("EXIT_INTERNAL").unwrap_or(&0);
    let exit_calls = *p.helper_calls.get("EXIT_FRAME").unwrap_or(&0)
        + *p.helper_calls.get("EXIT_INTERNAL").unwrap_or(&0);
    let sys_insns = *p.helper_insns.get("SYSCALL").unwrap_or(&0);
    let sys_calls = *p.helper_calls.get("SYSCALL").unwrap_or(&0);
    let call_reg_insns = *p.helper_insns.get("CALL_REG").unwrap_or(&0);
    let call_reg_calls = *p.helper_calls.get("CALL_REG").unwrap_or(&0);
    let disp_insns = *p.helper_insns.get("DISPATCH_PC").unwrap_or(&0);
    let disp_calls = *p.helper_calls.get("DISPATCH_PC").unwrap_or(&0);

    let mem_total = mem_insns + mem_miss_insns + loop_res_insns;
    let frame_total = push_insns + push_leaf_insns + exit_insns;

    println!("\n===========================================================================");
    println!("SBPF-JIT REAL MAINNET PROFILE: {label}");
    println!(
        "  CU: Agave={agave_cu} == SbpfJit={sbpf_cu} (0 delta, mainnet={}) | {checked} live accounts BIT-EXACT!",
        fix.mainnet_cu
    );
    println!(
        "  DYNAMIC x86-64: {} insns ({:.3} insns/CU) | Eager compile: {:.2} ms | Hot: {} B ({:.1} KiB) | Total: {} B ({:.1} KiB)",
        p.total_insns,
        p.total_insns as f64 / agave_cu.max(1) as f64,
        total_compile_ms,
        total_hot_bytes,
        total_hot_bytes as f64 / 1024.0,
        total_code_bytes,
        total_code_bytes as f64 / 1024.0
    );
    println!(
        "  uARCH METRICS  : taken_jcc={} | not_taken_jcc={} | uncond_jmp={} | calls={} | rets={} | imul={}",
        p.taken_jcc, p.not_taken_jcc, p.uncond_jmp, p.total_calls, p.total_rets, p.total_imul
    );
    println!(
        "  I-CACHE/TLB    : unique_64B_lines={} ({:.1} KiB) | unique_4KiB_pages={} | MEM_tiers(fix={},L1={},L2={}) | RCE_tiers(fix={},L1={},L2={})",
        p.unique_cl64.len(),
        (p.unique_cl64.len() * 64) as f64 / 1024.0,
        p.unique_pg4k.len(),
        p.mem_fixed_hits, p.mem_l1_hits, p.mem_l2_hits,
        p.rce_fixed_hits, p.rce_l1_hits, p.rce_l2_hits
    );
    println!("  --- BREAKDOWN ---");
    println!(
        "    LBL_MEM_*      : {:7} insns ({:5.2}%) | {:5} calls ({:5.2} insns/call) | TLB misses: {} ({} insns)",
        mem_insns,
        100.0 * mem_insns as f64 / total,
        mem_calls,
        mem_insns as f64 / mem_calls.max(1) as f64,
        mem_miss_calls,
        mem_miss_insns
    );
    println!(
        "    LOOP_RESOLVE   : {:7} insns ({:5.2}%) | {:5} calls ({:5.2} insns/call)",
        loop_res_insns,
        100.0 * loop_res_insns as f64 / total,
        loop_res_calls,
        loop_res_insns as f64 / loop_res_calls.max(1) as f64
    );
    println!(
        "    [MEM TOTAL]    : {:7} insns ({:5.2}%)",
        mem_total,
        100.0 * mem_total as f64 / total
    );
    println!(
        "    PUSH+EXIT_FRAME: {:7} insns ({:5.2}%) | push={} ({:.1}/c), leaf_push={} ({:.1}/c), exit={} ({:.1}/c)",
        frame_total,
        100.0 * frame_total as f64 / total,
        push_calls,
        push_insns as f64 / push_calls.max(1) as f64,
        push_leaf_calls,
        push_leaf_insns as f64 / push_leaf_calls.max(1) as f64,
        exit_calls,
        exit_insns as f64 / exit_calls.max(1) as f64
    );
    println!(
        "    SYSCALL        : {:7} insns ({:5.2}%) | {:5} calls",
        sys_insns,
        100.0 * sys_insns as f64 / total,
        sys_calls
    );
    println!(
        "    CALL_REG/DISP  : {:7} insns ({:5.2}%) | callx={}, disp={}",
        call_reg_insns + disp_insns,
        100.0 * (call_reg_insns + disp_insns) as f64 / total,
        call_reg_calls,
        disp_calls
    );
    println!(
        "    PROGRAM BODY   : {:7} insns ({:5.2}%) [jcc/jmp={}, mov={}, mem={}, alu={}, cu_sub={}, cmp/test={}, call={}, rbp-48={}, other={}]",
        p.body_insns,
        100.0 * p.body_insns as f64 / total,
        p.body_jcc_jmp,
        p.body_mov,
        p.body_mem,
        p.body_alu,
        p.body_cu_sub,
        p.body_cmp_test,
        p.body_call,
        p.body_rbp_r10_reload,
        p.body_other
    );
    // Print per-mem-width breakdown too!
    print!("    MEM widths     :");
    for n in mem_names {
        let c = *p.helper_calls.get(n).unwrap_or(&0);
        if c > 0 {
            let ins = *p.helper_insns.get(n).unwrap_or(&0);
            print!(" {n}={c}({:.1})", ins as f64 / c as f64);
        }
    }
    println!();

    // Print Top-15 hottest dynamic blocks
    let mut blocks: Vec<((usize, u32, u32), u64)> = p.block_insns.iter().map(|(&k, &v)| (k, v)).collect();
    blocks.sort_by(|a, b| b.1.cmp(&a.1));
    let dump_hot = std::env::var_os("DUMP_HOT_BLOCKS").is_some();
    println!("  --- TOP 15 HOTTEST DYNAMIC BLOCKS ---");
    for (rank, ((pidx, sp, ic), dins)) in blocks.iter().take(15).enumerate() {
        let hits = *p.block_entries.get(&(*pidx, *sp)).unwrap_or(&0);
        println!(
            "    #{:2}: prog[{pidx}] pc={:6} (+{:2} sbpf) | {:6} x64 insns ({:5.2}%) | {:5} hits ({:5.1} x64/hit)",
            rank + 1,
            sp,
            ic,
            dins,
            100.0 * (*dins as f64) / total,
            hits,
            (*dins as f64) / hits.max(1) as f64
        );
        if dump_hot && rank < 10 {
            let pk = engine.prog_order[*pidx];
            let prog = &engine.programs[&pk];
            let mut cur = *sp as usize;
            for _ in 0..(*ic).min(30) {
                if cur * 8 + 8 > prog.text.len() {
                    break;
                }
                let raw = u64::from_le_bytes(prog.text[cur * 8..cur * 8 + 8].try_into().unwrap());
                let opc = raw as u8;
                let dst = ((raw >> 8) as u8) & 0x0F;
                let src = ((raw >> 8) as u8) >> 4;
                let off = ((raw >> 16) as u16) as i16;
                let imm = ((raw >> 32) as u32) as i32;
                println!("        pc={cur:6}: opc=0x{opc:02x} dst=r{dst} src=r{src} off={off} imm={imm}");
                cur += if opc == 0x18 { 2 } else { 1 };
            }
        }
    }
    if let Ok(spec) = std::env::var("DUMP_X64_PCS") {
        for tok in spec.split(',') {
            let mut it = tok.split(':');
            if let (Some(ps), Some(pcs)) = (it.next(), it.next()) {
                if let (Ok(pidx), Ok(pc)) = (ps.parse::<usize>(), pcs.parse::<usize>()) {
                    if let Some(pk) = engine.prog_order.get(pidx) {
                        let prog = &engine.programs[pk];
                        let code = prog.compiled.machine_code_bytes();
                        let meta = prog.compiled.debug_block_entries();
                        if let Some((idx, &(off0_u32, _, insn_cnt))) = meta.iter().enumerate().find(|(_, &(_, sp, _))| sp as usize == pc) {
                            let off0 = off0_u32 as usize;
                            let off1 = meta.get(idx + 1).map_or(prog.compiled.hot_code_length(), |&(n, _, _)| n as usize).min(code.len());
                            println!("  === DUMP {label} prog[{pidx}] pc={pc} (+{insn_cnt} sbpf) hot=[0x{off0:x}..0x{off1:x}) ===");
                            let mut cur = pc;
                            for _ in 0..insn_cnt {
                                if cur * 8 + 8 > prog.text.len() { break; }
                                let raw = u64::from_le_bytes(prog.text[cur * 8..cur * 8 + 8].try_into().unwrap());
                                let opc = raw as u8;
                                let dst = ((raw >> 8) as u8) & 0x0F;
                                let src = ((raw >> 8) as u8) >> 4;
                                let off = ((raw >> 16) as u16) as i16;
                                let imm = ((raw >> 32) as u32) as i32;
                                println!("    sbpf {cur:6}: opc=0x{opc:02x} dst=r{dst} src=r{src} off={off} imm={imm}");
                                cur += if opc == 0x18 { 2 } else { 1 };
                            }
                            let mut pos = off0;
                            let mut ni = 0usize;
                            while pos < off1 && ni < 120 {
                                match lean_svm_jit::x64::decode_insn(&code[pos..]) {
                                    Some((ins, len)) => {
                                        println!("    x64  0x{pos:06x} (+{len:2}): {ins:?}");
                                        pos += len;
                                        ni += 1;
                                    }
                                    None => {
                                        println!("    x64  0x{pos:06x}: <ERR>");
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if std::env::var_os("DIFF_LAZY_EAGER").is_some() {
        println!("  --- DIFF LAZY vs EAGER ({label}) ---");
        // Helper diff
        let mut hkeys: std::collections::BTreeSet<&'static str> = std::collections::BTreeSet::new();
        for &k in lz_p.helper_insns.keys() { hkeys.insert(k); }
        for &k in p.helper_insns.keys() { hkeys.insert(k); }
        for k in hkeys {
            let li = *lz_p.helper_insns.get(k).unwrap_or(&0) as i64;
            let ei = *p.helper_insns.get(k).unwrap_or(&0) as i64;
            let lc = *lz_p.helper_calls.get(k).unwrap_or(&0) as i64;
            let ec = *p.helper_calls.get(k).unwrap_or(&0) as i64;
            if li != ei || lc != ec {
                println!("    HELPER {k:22}: Lazy={li:6} ({lc:4}c) vs Eager={ei:6} ({ec:4}c) | diff={:+6} insns ({:+4}c)", li - ei, lc - ec);
            }
        }
        // Per-(prog_idx, start_pc) block diff (note: lazy_engine.prog_order may differ from engine.prog_order, map by pubkey!)
        let mut lz_by_pk_pc: HashMap<([u8; 32], u32), (u64, u64, u32)> = HashMap::new();
        for (&(pidx, sp, ic), &ins) in &lz_p.block_insns {
            let pk = lazy_engine.prog_order[pidx];
            let hits = *lz_p.block_entries.get(&(pidx, sp)).unwrap_or(&0);
            let e = lz_by_pk_pc.entry((pk, sp)).or_insert((0, 0, ic));
            e.0 += ins;
            e.1 += hits;
        }
        let mut eg_by_pk_pc: HashMap<([u8; 32], u32), (u64, u64, u32)> = HashMap::new();
        for (&(pidx, sp, ic), &ins) in &p.block_insns {
            let pk = engine.prog_order[pidx];
            let hits = *p.block_entries.get(&(pidx, sp)).unwrap_or(&0);
            let e = eg_by_pk_pc.entry((pk, sp)).or_insert((0, 0, ic));
            e.0 += ins;
            e.1 += hits;
        }
        // Also sum by program!
        let mut prog_diffs: HashMap<[u8; 32], (u64, u64)> = HashMap::new();
        for (&(pk, _), &(ins, _, _)) in &lz_by_pk_pc {
            prog_diffs.entry(pk).or_default().0 += ins;
        }
        for (&(pk, _), &(ins, _, _)) in &eg_by_pk_pc {
            prog_diffs.entry(pk).or_default().1 += ins;
        }
        for (pidx, pk) in engine.prog_order.iter().enumerate() {
            let (li, ei) = prog_diffs.get(pk).copied().unwrap_or((0, 0));
            println!("    PROG[{pidx}] body: Lazy={li:6} vs Eager={ei:6} | diff={:+6}", li as i64 - ei as i64);
        }
        // Top-20 positive & negative block diffs (Lazy - Eager)
        let mut all_keys: std::collections::HashSet<([u8; 32], u32)> = HashSet::new();
        for &k in lz_by_pk_pc.keys() { all_keys.insert(k); }
        for &k in eg_by_pk_pc.keys() { all_keys.insert(k); }
        let mut diffs: Vec<(i64, usize, u32, u64, u64, u32, u64, u64, u32)> = Vec::new();
        for (pk, sp) in all_keys {
            let pidx = engine.prog_order.iter().position(|x| x == &pk).unwrap_or(99);
            let (li, lh, lic) = lz_by_pk_pc.get(&(pk, sp)).copied().unwrap_or((0, 0, 0));
            let (ei, eh, eic) = eg_by_pk_pc.get(&(pk, sp)).copied().unwrap_or((0, 0, 0));
            let d = li as i64 - ei as i64;
            if d != 0 {
                diffs.push((d, pidx, sp, li, lh, lic, ei, eh, eic));
            }
        }
        diffs.sort_by(|a, b| b.0.cmp(&a.0));
        println!("    TOP 15 LAZY SLOWER BLOCKS (Lazy - Eager > 0):");
        for (d, pidx, sp, li, lh, lic, ei, eh, eic) in diffs.iter().take(15) {
            println!("      prog[{pidx}] pc={sp:6}: Lazy={li:5} ({lh:3}h, +{lic:2}) vs Eager={ei:5} ({eh:3}h, +{eic:2}) | diff={d:+5}");
        }
        println!("    TOP 10 LAZY FASTER BLOCKS (Lazy - Eager < 0):");
        for (d, pidx, sp, li, lh, lic, ei, eh, eic) in diffs.iter().rev().take(10) {
            println!("      prog[{pidx}] pc={sp:6}: Lazy={li:5} ({lh:3}h, +{lic:2}) vs Eager={ei:5} ({eh:3}h, +{eic:2}) | diff={d:+5}");
        }
    }
    if std::env::var_os("DUMP_R20_STATS").is_some() {
        println!("  --- R20 HELPER & RCE SPAN STATS ---");
        println!(
            "    rbp-48 breakdown: first_in_blk={}, after_rce={}, after_other={}",
            p.rbp48_first_in_blk, p.rbp48_after_rce, p.rbp48_after_other
        );
        let mut helpers: Vec<(&'static str, u64, u64)> = p
            .helper_calls
            .iter()
            .map(|(&k, &c)| (k, c, *p.helper_insns.get(k).unwrap_or(&0)))
            .collect();
        helpers.sort_by(|a, b| b.2.cmp(&a.2));
        for (name, calls, insns) in helpers {
            println!("    HELPER {name:22}: {:5} calls | {:6} insns ({:.1}/c)", calls, insns, insns as f64 / calls.max(1) as f64);
        }
        let mut spans: Vec<((bool, u32), u64)> = p.rce_span_hist.iter().map(|(&k, &v)| (k, v)).collect();
        spans.sort_by(|a, b| b.1.cmp(&a.1));
        println!("    TOP 25 RCE (dir, span_m1):");
        for ((is_w, sp_m1), cnt) in spans.iter().take(25) {
            let d = if *is_w { "W" } else { "R" };
            if *sp_m1 == u32::MAX {
                println!("      RCE_{d} dyn_span : {cnt:4} calls");
            } else {
                println!("      RCE_{d} span_m1={sp_m1:4} (span={:4}): {cnt:4} calls", sp_m1 + 1);
            }
        }
    }
    if std::env::var_os("DUMP_MEM_SITES").is_some() {
        let mut mblocks: Vec<((usize, u32, u32), u64)> =
            p.block_mem_calls.iter().map(|(&k, &v)| (k, v)).collect();
        mblocks.sort_by(|a, b| b.1.cmp(&a.1));
        println!("  --- TOP 15 BLOCKS BY MEM/RCE HELPER CALLS ---");
        for (rank, ((pidx, sp, ic), mcalls)) in mblocks.iter().take(15).enumerate() {
            let hits = *p.block_entries.get(&(*pidx, *sp)).unwrap_or(&0);
            println!(
                "    M#{:2}: prog[{pidx}] pc={:6} (+{:2} sbpf) | {:4} mem/rce calls | {:4} hits ({:.1} calls/hit)",
                rank + 1, sp, ic, mcalls, hits, (*mcalls as f64) / hits.max(1) as f64
            );
            let pk = engine.prog_order[*pidx];
            let prog = &engine.programs[&pk];
            let mut cur = *sp as usize;
            for _ in 0..(*ic).min(24) {
                if cur * 8 + 8 > prog.text.len() { break; }
                let raw = u64::from_le_bytes(prog.text[cur * 8..cur * 8 + 8].try_into().unwrap());
                let opc = raw as u8;
                let dst = ((raw >> 8) as u8) & 0x0F;
                let src = ((raw >> 8) as u8) >> 4;
                let off = ((raw >> 16) as u16) as i16;
                let imm = ((raw >> 32) as u32) as i32;
                println!("        pc={cur:6}: opc=0x{opc:02x} dst=r{dst} src=r{src} off={off} imm={imm}");
                cur += if opc == 0x18 { 2 } else { 1 };
            }
        }
    }
    if std::env::var_os("DUMP_TRACE_STATS").is_some() {
        let abort_h = lean_svm_jit::syscalls::SYSCALL_HASHES.abort;
        let panic_h = lean_svm_jit::syscalls::SYSCALL_HASHES.sol_panic;
        let log_h = lean_svm_jit::syscalls::SYSCALL_HASHES.sol_log;
        let mut total_blks = 0usize;
        let mut cold_panic_blks = 0usize;
        let mut cold_log_blks = 0usize;
        let mut dyn_total_hits = 0u64;
        let mut dyn_cold_panic_hits = 0u64;
        let mut dyn_ft_single_pred_hits = 0u64;
        let mut dyn_ft_after_cold_jcc_hits = 0u64;
        let mut dyn_jcc_over_cold_hits = 0u64;
        let mut dyn_int_calls = 0u64;
        let mut dyn_leaf_calls_24 = 0u64;
        let mut dyn_leaf_calls_48 = 0u64;
        let mut dyn_leaf_nor69_calls = 0u64;
        let mut dyn_leaf_nostack_calls = 0u64;
        let mut top_callees: std::collections::HashMap<(usize, usize), (u64, usize, bool, bool, bool)> = std::collections::HashMap::new();

        for (pidx, pk) in engine.prog_order.iter().enumerate() {
            let prog = &engine.programs[pk];
            let text = &prog.text;
            let n = text.len() / 8;
            let be = prog.compiled.debug_block_entries();
            let mut blk_starts: Vec<usize> = be.iter().map(|&(_, sp, _)| sp as usize).collect();
            blk_starts.sort_unstable();
            blk_starts.dedup();
            total_blks += blk_starts.len();

            // Build branch target set & per-block terminator info
            let mut is_tgt = vec![false; n];
            let mut is_call_tgt = vec![false; n];
            let mut is_panic_blk = vec![false; n];
            let mut is_log_blk = vec![false; n];
            let mut blk_end_map = vec![0usize; n];
            for w in 0..blk_starts.len() {
                let s = blk_starts[w];
                let e = blk_starts.get(w + 1).copied().unwrap_or(n);
                blk_end_map[s] = e;
                if e == s { continue; }
                let mut cur = s;
                while cur < e {
                    let opc = text[cur * 8];
                    let imm = i32::from_le_bytes(text[cur * 8 + 4..cur * 8 + 8].try_into().unwrap());
                    let imm_u = imm as u32;
                    let off = i16::from_le_bytes(text[cur * 8 + 2..cur * 8 + 4].try_into().unwrap());
                    let src = text[cur * 8 + 1] >> 4;
                    if opc == 0x85 {
                        if imm_u == abort_h || imm_u == panic_h {
                            is_panic_blk[s] = true;
                        } else if imm_u == log_h {
                            is_log_blk[s] = true;
                        } else if prog.elf.version.static_syscalls() && src == 1 {
                            let t = (cur as i64 + 1 + imm as i64) as usize;
                            if t < n { is_tgt[t] = true; is_call_tgt[t] = true; }
                        } else if let Some(&t) = prog.internal_targets.get(&imm_u) {
                            if t < n { is_tgt[t] = true; is_call_tgt[t] = true; }
                        }
                    } else if (opc & 0x07) == 0x05 && opc != 0x8d && opc != 0x95 && opc != 0x9d {
                        let t = (cur as isize + 1 + off as isize) as usize;
                        if t < n { is_tgt[t] = true; }
                    } else if (opc & 0x07) == 0x06 && prog.elf.version.enable_jmp32() {
                        let t = (cur as isize + 1 + off as isize) as usize;
                        if t < n { is_tgt[t] = true; }
                    }
                    cur += if opc == 0x18 && !prog.elf.version.disable_lddw() { 2 } else { 1 };
                }
            }
            // Fixed-point backward propagation of panic blocks (unconditional Ja/fallthrough into panic,
            // or CALL to a known panic function? Keep it intra-procedural Ja/fallthrough first!)
            let mut changed = true;
            while changed {
                changed = false;
                for &s in &blk_starts {
                    if is_panic_blk[s] { continue; }
                    let e = blk_end_map[s];
                    if e == s { continue; }
                    let last = e - 1;
                    let opc = text[last * 8];
                    if opc == 0x05 {
                        let off = i16::from_le_bytes(text[last * 8 + 2..last * 8 + 4].try_into().unwrap());
                        let t = (last as isize + 1 + off as isize) as usize;
                        if t < n && is_panic_blk[t] {
                            is_panic_blk[s] = true;
                            changed = true;
                        }
                    } else if opc == 0x85 {
                        // Also check if an internal function ALWAYS panics!
                        let imm_u = u32::from_le_bytes(text[last * 8 + 4..last * 8 + 8].try_into().unwrap());
                        let src = text[last * 8 + 1] >> 4;
                        let tgt = if prog.elf.version.static_syscalls() && src == 1 {
                            Some((last as i64 + 1 + (imm_u as i32) as i64) as usize)
                        } else {
                            prog.internal_targets.get(&imm_u).copied()
                        };
                        if let Some(t) = tgt {
                            if t < n && is_panic_blk[t] {
                                is_panic_blk[s] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
            for &s in &blk_starts {
                if is_panic_blk[s] { cold_panic_blks += 1; }
                if is_log_blk[s] { cold_log_blks += 1; }
            }

            // Analyze dynamic block hits
            for &s in &blk_starts {
                let hits = *p.block_entries.get(&(pidx, s as u32)).unwrap_or(&0);
                if hits == 0 { continue; }
                dyn_total_hits += hits;
                if is_panic_blk[s] { dyn_cold_panic_hits += hits; }
                let e = blk_end_map[s];
                if e > s {
                    let last = e - 1;
                    let opc = text[last * 8];
                    let cls = opc & 0x07;
                    let is_jcc = (cls == 0x05 && opc != 0x05 && opc != 0x85 && opc != 0x8d && opc != 0x95 && opc != 0x9d)
                        || (cls == 0x06 && prog.elf.version.enable_jmp32());
                    if is_jcc {
                        let off = i16::from_le_bytes(text[last * 8 + 2..last * 8 + 4].try_into().unwrap());
                        let t = (last as isize + 1 + off as isize) as usize;
                        if e < n && !is_tgt[e] {
                            let ft_hits = *p.block_entries.get(&(pidx, e as u32)).unwrap_or(&0);
                            dyn_ft_single_pred_hits += ft_hits;
                            if t < n && is_panic_blk[t] {
                                dyn_ft_after_cold_jcc_hits += ft_hits;
                            }
                        }
                        if e < n && is_panic_blk[e] && t < n && !is_panic_blk[t] {
                            dyn_jcc_over_cold_hits += hits;
                        }
                    }
                    if opc == 0x85 {
                        let imm_u = u32::from_le_bytes(text[last * 8 + 4..last * 8 + 8].try_into().unwrap());
                        let src = text[last * 8 + 1] >> 4;
                        let tgt = if prog.elf.version.static_syscalls() && src == 1 {
                            Some((last as i64 + 1 + (imm_u as i32) as i64) as usize)
                        } else {
                            prog.internal_targets.get(&imm_u).copied()
                        };
                        if let Some(t) = tgt {
                            if t < n {
                                dyn_int_calls += hits;
                                // Check if callee `t` is a small leaf function
                                let mut c = t;
                                let mut slots = 0usize;
                                let mut is_leaf = true;
                                let mut uses_r69 = false;
                                let mut uses_r10 = false;
                                let mut found_exit = false;
                                while c < n && slots < 64 {
                                    let copc = text[c * 8];
                                    let dst = text[c * 8 + 1] & 0x0F;
                                    let csrc = text[c * 8 + 1] >> 4;
                                    if (6..=9).contains(&dst) || (6..=9).contains(&csrc) { uses_r69 = true; }
                                    if dst == 10 || csrc == 10 { uses_r10 = true; }
                                    if copc == 0x85 || copc == 0x8d { is_leaf = false; break; }
                                    if copc == 0x95 { found_exit = true; slots += 1; break; }
                                    let ccls = copc & 0x07;
                                    if (ccls == 0x05 || ccls == 0x06) && copc != 0x95 {
                                        let coff = i16::from_le_bytes(text[c * 8 + 2..c * 8 + 4].try_into().unwrap());
                                        let ct = c as isize + 1 + coff as isize;
                                        if ct < (t as isize) || ct >= (t as isize + 64) { is_leaf = false; break; }
                                    }
                                    c += if copc == 0x18 && !prog.elf.version.disable_lddw() { 2 } else { 1 };
                                    slots += 1;
                                }
                                if !found_exit { is_leaf = false; }
                                if is_leaf && slots <= 24 { dyn_leaf_calls_24 += hits; }
                                if is_leaf && slots <= 48 { dyn_leaf_calls_48 += hits; }
                                if is_leaf && !uses_r69 { dyn_leaf_nor69_calls += hits; }
                                if is_leaf && !uses_r10 { dyn_leaf_nostack_calls += hits; }
                                let ent = top_callees.entry((pidx, t)).or_insert((0, slots, is_leaf, uses_r69, uses_r10));
                                ent.0 += hits;
                            }
                        }
                    }
                }
            }
        }
        println!("  --- TRACE-JIT OPPORTUNITY PROFILE ---");
        println!(
            "    COLD BLOCKS    : total_blks={total_blks}, panic_blks={cold_panic_blks} ({:.1}%), log_blks={cold_log_blks} ({:.1}%) | dyn_panic_hits={dyn_cold_panic_hits}/{dyn_total_hits}",
            100.0 * cold_panic_blks as f64 / total_blks.max(1) as f64,
            100.0 * cold_log_blks as f64 / total_blks.max(1) as f64,
        );
        println!(
            "    SUPERBLOCKS    : dyn_ft_single_pred={dyn_ft_single_pred_hits}/{dyn_total_hits} ({:.1}%), after_cold_panic_jcc={dyn_ft_after_cold_jcc_hits} ({:.1}%), jcc_jumping_over_cold_panic={dyn_jcc_over_cold_hits}",
            100.0 * dyn_ft_single_pred_hits as f64 / dyn_total_hits.max(1) as f64,
            100.0 * dyn_ft_after_cold_jcc_hits as f64 / dyn_total_hits.max(1) as f64,
        );
        println!(
            "    LEAF CALLEES   : dyn_int_calls={dyn_int_calls}, leaf<=24={dyn_leaf_calls_24} ({:.1}%), leaf<=48={dyn_leaf_calls_48} ({:.1}%), leaf_no_r69={dyn_leaf_nor69_calls}, leaf_no_stack={dyn_leaf_nostack_calls}",
            100.0 * dyn_leaf_calls_24 as f64 / dyn_int_calls.max(1) as f64,
            100.0 * dyn_leaf_calls_48 as f64 / dyn_int_calls.max(1) as f64,
        );
        let mut cv: Vec<_> = top_callees.into_iter().collect();
        cv.sort_by(|a, b| b.1.0.cmp(&a.1.0));
        for ((pidx, pc), (hits, slots, is_leaf, r69, r10)) in cv.into_iter().take(10) {
            println!("      callee prog[{pidx}] pc={pc:6}: {hits:4} calls | slots={slots:2} | leaf={is_leaf} | uses_r69={r69} | uses_r10={r10}");
            let pk = engine.prog_order[pidx];
            let prog = &engine.programs[&pk];
            let mut c = pc;
            for _ in 0..slots.max(4).min(12) {
                if c * 8 + 8 > prog.text.len() { break; }
                let raw = u64::from_le_bytes(prog.text[c * 8..c * 8 + 8].try_into().unwrap());
                let opc = raw as u8;
                let dst = ((raw >> 8) as u8) & 0x0F;
                let src = ((raw >> 8) as u8) >> 4;
                let off = ((raw >> 16) as u16) as i16;
                let imm = ((raw >> 32) as u32) as i32;
                println!("          pc={c:6}: opc=0x{opc:02x} dst=r{dst} src=r{src} off={off} imm={imm}");
                if opc == 0x95 { break; }
                c += if opc == 0x18 { 2 } else { 1 };
            }
        }
    }
    println!("===========================================================================");
}

#[test]
fn bench_sbpf_mainnet_pump_and_jup_v6() {
    verify_and_report("Pump.fun (61,190 CU, 3 ELFs, 9 accounts)", "pump");
    verify_and_report("Jupiter v6 (97,094 CU, 6 ELFs, 20 accounts)", "jup6");
}
