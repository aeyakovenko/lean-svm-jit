//! Clean-Room PDD Security & Conformance Regression Suite
//!
//! Adversarial tests covering every single vulnerability and conformance class fixed cleanly
//! from first principles:
//! 1. RCE alias-range divergence sandbox escape (`0x07` `add64`, `0x17` `sub64`, `0xbf+0x07` LEA fusion)
//! 2. RCE read-only CoW stale `Rax` pointer on bypassed store
//! 3. `emit_sdiv32` / `smod32` hardcoded `rel8` off-by-one host crash (`SIGILL` on `r1`/`r2`/`r6`)
//! 4. `consume_cu` signed `i64` cast CU minting (`sol_log_data`, `sol_panic_`, `sol_set_return_data`)
//!    + Agave `Program data:` / `sol_log_pubkey` Base58 / `Program return:` log parity
//! 5. `builtins.rs` & `runtime.rs`: ATA read-only funder lamport minting, SIMD-0437 `1_488_440` rent,
//!    `CreateIdempotent` owner/mint verification, System non-system owner / 10 MiB OOM / WithSeed / 150 CU,
//!    CPI `PrivilegeEscalation`, and post-builtin lamport conservation & RO immutability
//! 6. `try_emit_jlt_sub_fusion` sBPF v2/v3 moved memory opcode precise-exception preservation
//! 7. `elf_so.rs` `DT_STRTAB` bounds, `nchain` DoS cap, and `SharedLibVm` strict W^X `-EACCES` + OOM cap
//! 8. `syscalls.rs` `sol_memcpy_` `CopyOverlapping`, `sol_try_find_pda` 16 seeds, CPI shrink tail zeroing

use lean_svm_jit::builtins::{
    execute_builtin_with_context, ATA_PROGRAM_ID, SPL_TOKEN_PROGRAM_ID, SYSTEM_PROGRAM_ID,
};
use lean_svm_jit::crypto::{find_program_address, murmur3_32, Sha256};
use lean_svm_jit::elf_so::{parse_and_audit_shared_lib, ParsedSharedLib, SharedLibVm};
use lean_svm_jit::jit::{ExitCode, JitContext, JitMode, JitRegion};
use lean_svm_jit::memory::{
    serialize_parameters_into, InvokeAccount, RuntimeAccount, MM_HEAP_START, MM_INPUT_START,
    MM_STACK_START,
};
use lean_svm_jit::runtime::{BuiltinError, ExecError, SvmEngine};
use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM,
};
use lean_svm_jit::syscalls::{
    syscall_trampoline, ClockData, RentData, SyscallState, SYSCALL_HASHES,
};
use lean_svm_jit::x64::{encode_insn, Insn as X64Insn, Reg as X64Reg};

const TEXT_VADDR: u64 = 0x1_0000_0000;
const A1: u64 = 0x4_0000_0000;

#[inline]
fn enc(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    u64::from_le_bytes(b)
}

fn pack(insns: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for &w in insns {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn cfg_for(version: Version, validate_on_compile: bool) -> SbpfCompileConfig {
    SbpfCompileConfig {
        version,
        text_vaddr: TEXT_VADDR,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile,
    }
}

fn make_sbpf_ctx(
    cfg: SbpfCompileConfig,
    cu: i64,
    mut regs: [u64; 11],
    stack: &mut [u8],
    a1: &mut [u8],
    a1_writable: bool,
) -> SbpfJitContext {
    let stack_r10 = if cfg.version.manual_stack_frame_bump() {
        MM_STACK_START + stack.len() as u64
    } else {
        MM_STACK_START + cfg.stack_frame_size as u64
    };
    regs[10] = stack_r10;
    let mut ctx = SbpfJitContext::new_for_invoke(cu, 0, &regs);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    if !a1.is_empty() {
        ctx.tlb[tlb_bucket(A1)] = TlbEntry {
            vaddr: A1,
            read_len: a1.len() as u64,
            write_len: if a1_writable { a1.len() as u64 } else { 0 },
            host_ptr: a1.as_mut_ptr() as u64,
        };
    }
    ctx
}

unsafe extern "C" fn strict_fail_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

// ============================================================================
// 1. RCE Alias-Range Divergence Sandbox Escape (CRITICAL)
// ============================================================================

#[test]
fn test_rce_alias_range_divergence_no_sandbox_escape() {
    let cfg = cfg_for(Version::V0, false);

    // Three distinct trigger programs:
    // A: `mov r4, r1; add64 r4, 0x10000; ldxdw r0, [r4+0]` (fused by `try_emit_lea_fusion`!)
    // B: `mov r4, r1; or64 r5, 0; add64 r4, 0x10000; ldxdw r0, [r4+0]` (unfused `emit_sbpf_insn 0x07`!)
    // C: `mov r4, r1; or64 r5, 0; sub64 r4, 0x10000; stxdw [r4+0], r5` (unfused `emit_sbpf_insn 0x17` store!)
    let prog_a_lea_load = pack(&[
        enc(0x79, 2, 1, 0, 0),       // ldxdw r2, [r1+0]  (starts RCE window on r1)
        enc(0xbf, 4, 1, 0, 0),       // mov r4, r1        (alias0[4] = 0)
        enc(0x07, 4, 0, 0, 0x10000), // add64 r4, 0x10000 (> 32767 -> MUST become UNKNOWN!)
        enc(0x79, 0, 4, 0, 0),       // ldxdw r0, [r4+0]  (OOB host canary -> MUST AccessViolation!)
        enc(0x79, 3, 1, 8, 0),       // ldxdw r3, [r1+8]  (2nd access on r1 so cnt0 >= 2)
        enc(0x95, 0, 0, 0, 0),       // exit
    ]);
    let prog_b_add_load = pack(&[
        enc(0x79, 2, 1, 0, 0),       // ldxdw r2, [r1+0]
        enc(0xbf, 4, 1, 0, 0),       // mov r4, r1
        enc(0x47, 5, 0, 0, 1),       // or64 r5, 1 (breaks LEA fusion so 0x07 hits emit_sbpf_insn)
        enc(0x07, 4, 0, 0, 0x10000), // add64 r4, 0x10000
        enc(0x79, 0, 4, 0, 0),       // ldxdw r0, [r4+0]  (MUST AccessViolation!)
        enc(0x79, 3, 1, 8, 0),       // ldxdw r3, [r1+8]
        enc(0x95, 0, 0, 0, 0),       // exit
    ]);
    let prog_c_sub_store = pack(&[
        enc(0x79, 2, 1, 0, 0),       // ldxdw r2, [r1+0]
        enc(0xbf, 4, 1, 0, 0),       // mov r4, r1
        enc(0x47, 5, 0, 0, 0x77),    // or64 r5, 0x77 (breaks LEA fusion)
        enc(0x17, 4, 0, 0, 0x10000), // sub64 r4, 0x10000 (< -32768 -> MUST become UNKNOWN!)
        enc(0x7b, 4, 5, 0, 0),       // stxdw [r4+0], r5  (OOB host write -> MUST AccessViolation!)
        enc(0x79, 3, 1, 8, 0),       // ldxdw r3, [r1+8]
        enc(0x95, 0, 0, 0, 0),       // exit
    ]);

    // Host backing buffer: guest A1 is ONLY the middle 64 bytes (`backing[0x10000..0x10040]`).
    // Put distinct canaries at `-0x10000` (`backing[0]`) and `+0x10000` (`backing[0x20000]`).
    let mut backing = vec![0u8; 0x20040];
    backing[0..8].copy_from_slice(&0xCAFE_BABE_1111_2222u64.to_le_bytes());
    backing[0x20000..0x20008].copy_from_slice(&0xDEAD_BEEF_3333_4444u64.to_le_bytes());

    for (name, text) in [
        ("lea_add_load", &prog_a_lea_load),
        ("insn_add_load", &prog_b_add_load),
        ("insn_sub_store", &prog_c_sub_store),
    ] {
        for lazy in [false, true] {
            let compiled = SbpfCompiledProgram::compile_with_mode(
                cfg,
                text,
                0,
                lazy,
                &|_| false,
                &|_| None,
            )
            .unwrap();
            let mut stack = vec![0u8; cfg.stack_frame_size * cfg.max_call_depth];
            let mut regs = [0u64; 11];
            regs[1] = A1;
            let mut ctx = make_sbpf_ctx(
                cfg,
                10_000,
                regs,
                &mut stack,
                &mut backing[0x10000..0x10040],
                true,
            );
            let rc = unsafe {
                compiled
                    .run_with_text(
                        &mut ctx,
                        0,
                        text,
                        &|_| false,
                        &|_| None,
                        strict_fail_trampoline,
                    )
                    .unwrap()
            };
            assert_eq!(
                rc,
                SbpfExitCode::AccessViolation,
                "RCE alias-range escape in {name} (lazy={lazy})! r0={:#x}",
                ctx.regs[0]
            );
            // Verify negative-offset host canary was NOT overwritten!
            assert_eq!(
                u64::from_le_bytes(backing[0..8].try_into().unwrap()),
                0xCAFE_BABE_1111_2222u64,
                "Host memory corrupted by OOB RCE store in {name} (lazy={lazy})!"
            );
        }
    }
}

// ============================================================================
// 2. RCE Read-Only CoW Stale `Rax` Pointer on Bypassed Store (HIGH)
// ============================================================================

struct CowAccountState {
    ro_buf: Vec<u8>,
    rw_buf: Option<Vec<u8>>,
}

unsafe extern "C" fn cow_relocate_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        let st = &mut *(ctx.user_data as *mut CowAccountState);
        let addr = ctx.slow_mem_addr;
        let is_store = ((ctx.syscall_or_op >> 8) & 1) != 0;
        let width = (ctx.syscall_or_op & 0xFF) as usize;
        if addr >= A1 && (addr - A1) + (width as u64) <= st.ro_buf.len() as u64 {
            let off = (addr - A1) as usize;
            if is_store {
                // Materialize CoW buffer at a BRAND NEW host address and update TLB!
                if st.rw_buf.is_none() {
                    let mut copy = st.ro_buf.clone();
                    let ptr = copy.as_mut_ptr() as u64;
                    let len = copy.len() as u64;
                    ctx.tlb[tlb_bucket(A1)] = TlbEntry {
                        vaddr: A1,
                        read_len: len,
                        write_len: len,
                        host_ptr: ptr,
                    };
                    st.rw_buf = Some(copy);
                }
                let buf = st.rw_buf.as_mut().unwrap();
                let bytes = ctx.slow_mem_val.to_le_bytes();
                buf[off..off + width].copy_from_slice(&bytes[..width]);
                return 0;
            } else {
                let buf = st.rw_buf.as_deref().unwrap_or(&st.ro_buf);
                let mut v = [0u8; 8];
                v[..width].copy_from_slice(&buf[off..off + width]);
                ctx.slow_mem_val = u64::from_le_bytes(v);
                return 0;
            }
        }
        ctx.exit_code = SbpfExitCode::AccessViolation as u32;
        return 1;
    }
    ctx.exit_code = SbpfExitCode::SyscallError as u32;
    1
}

#[test]
fn test_rce_cow_stale_rax_bypassed_store() {
    let cfg = cfg_for(Version::V0, false);
    // Program:
    //   pc 0: ldxdw r2, [r1+0]    <- reads A1 (self-pointer!) from read-only CoW region
    //   pc 1: mov r5, 0x12345678
    //   pc 2: stxdw [r2+8], r5    <- bypassed store to A1+8! Triggers CoW relocation of A1!
    //   pc 3: ldxdw r0, [r1+8]    <- MUST read 0x12345678 from new CoW buffer, NOT stale 0 from old RO buffer!
    //   pc 4: exit
    let text = pack(&[
        enc(0x79, 2, 1, 0, 0),
        enc(0xb7, 5, 0, 0, 0x1234_5678),
        enc(0x7b, 2, 5, 8, 0),
        enc(0x79, 0, 1, 8, 0),
        enc(0x95, 0, 0, 0, 0),
    ]);

    for lazy in [false, true] {
        let compiled = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        let mut cow = CowAccountState {
            ro_buf: vec![0u8; 64],
            rw_buf: None,
        };
        cow.ro_buf[0..8].copy_from_slice(&A1.to_le_bytes());

        let mut stack = vec![0u8; cfg.stack_frame_size * cfg.max_call_depth];
        let mut regs = [0u64; 11];
        regs[1] = A1;
        // Start with read-only CoW mapping (`write_len = 0`)
        let mut ctx = make_sbpf_ctx(cfg, 10_000, regs, &mut stack, &mut cow.ro_buf, false);
        ctx.user_data = &mut cow as *mut CowAccountState as *mut std::ffi::c_void;

        let rc = unsafe {
            compiled
                .run_with_text(
                    &mut ctx,
                    0,
                    &text,
                    &|_| false,
                    &|_| None,
                    cow_relocate_trampoline,
                )
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::Ok, "CoW bypassed-store test failed (lazy={lazy})");
        assert_eq!(
            ctx.regs[0], 0x1234_5678,
            "CoW stale Rax read old RO value instead of relocated CoW value (lazy={lazy})!"
        );
    }
}

// ============================================================================
// 3. `emit_sdiv32` / `smod32` Off-by-One `rel8` (CRITICAL — SIGILL on r1/r2/r6)
// ============================================================================

#[test]
fn test_sdiv32_smod32_all_regs_no_sigill() {
    // Test ALL guest registers `r0..r9` — especially `r1` (`Rdi`), `r2` (`Rsi`, previously instant SIGILL!),
    // and `r6` (`Rbx`) — across compact & canonical encoding, Eager & Lazy!
    for validate in [false, true] {
        let cfg = cfg_for(Version::V2, validate);
        for dst in 0u8..10u8 {
            let src = if dst == 3 { 4u8 } else { 3u8 };
            for &(opc, is_mod) in &[(0xceu8, false), (0xeeu8, true)] {
                // sBPF v2 PQR: 0xce = sdiv32 reg, 0xee = smod32 reg
                let text = pack(&[
                    enc(opc, dst, src, 0, 0),
                    enc(0xbf, 0, dst, 0, 0), // mov r0, dst
                    enc(0x95, 0, 0, 0, 0),   // exit
                ]);
                for lazy in [false, true] {
                    let compiled = SbpfCompiledProgram::compile_with_mode(
                        cfg,
                        &text,
                        0,
                        lazy,
                        &|_| false,
                        &|_| None,
                    )
                    .unwrap();

                    // Case 1: Normal signed division `-100 / 7 = -14`, `-100 % 7 = -2` (divisor != -1 -> takes `jne`!)
                    let mut stack = vec![0u8; cfg.stack_frame_size * cfg.max_call_depth];
                    let mut regs = [0u64; 11];
                    regs[dst as usize] = (-100i32 as u32) as u64;
                    regs[src as usize] = 7u64;
                    let mut ctx = make_sbpf_ctx(cfg, 10_000, regs, &mut stack, &mut [], false);
                    let rc = unsafe {
                        compiled
                            .run_with_text(
                                &mut ctx,
                                0,
                                &text,
                                &|_| false,
                                &|_| None,
                                strict_fail_trampoline,
                            )
                            .unwrap()
                    };
                    let expected = if is_mod {
                        ((-100i32 % 7) as u32) as u64
                    } else {
                        ((-100i32 / 7) as u32) as u64
                    };
                    assert_eq!(rc, SbpfExitCode::Ok, "dst=r{dst} is_mod={is_mod} lazy={lazy} validate={validate}");
                    assert_eq!(
                        ctx.regs[0], expected,
                        "sdiv32/smod32 wrong result on r{dst} (is_mod={is_mod} lazy={lazy} validate={validate})"
                    );

                    // Case 2: Divisor == -1, dividend != i32::MIN (`-100 / -1 = 100`, `-100 % -1 = 0`)
                    let mut regs2 = [0u64; 11];
                    regs2[dst as usize] = (-100i32 as u32) as u64;
                    regs2[src as usize] = (-1i32 as u32) as u64;
                    let mut ctx2 = make_sbpf_ctx(cfg, 10_000, regs2, &mut stack, &mut [], false);
                    let rc2 = unsafe {
                        compiled
                            .run_with_text(
                                &mut ctx2,
                                0,
                                &text,
                                &|_| false,
                                &|_| None,
                                strict_fail_trampoline,
                            )
                            .unwrap()
                    };
                    assert_eq!(rc2, SbpfExitCode::Ok);
                    assert_eq!(ctx2.regs[0], if is_mod { 0 } else { 100 });

                    // Case 3: Overflow `i32::MIN / -1` -> MUST trap `DivByZeroOrOverflow`!
                    let mut regs3 = [0u64; 11];
                    regs3[dst as usize] = (i32::MIN as u32) as u64;
                    regs3[src as usize] = (-1i32 as u32) as u64;
                    let mut ctx3 = make_sbpf_ctx(cfg, 10_000, regs3, &mut stack, &mut [], false);
                    let rc3 = unsafe {
                        compiled
                            .run_with_text(
                                &mut ctx3,
                                0,
                                &text,
                                &|_| false,
                                &|_| None,
                                strict_fail_trampoline,
                            )
                            .unwrap()
                    };
                    assert_eq!(rc3, SbpfExitCode::DivideOverflow);

                    // Case 4: Div by zero -> MUST trap `DivideByZero`!
                    let mut regs4 = [0u64; 11];
                    regs4[dst as usize] = 42;
                    regs4[src as usize] = 0;
                    let mut ctx4 = make_sbpf_ctx(cfg, 10_000, regs4, &mut stack, &mut [], false);
                    let rc4 = unsafe {
                        compiled
                            .run_with_text(
                                &mut ctx4,
                                0,
                                &text,
                                &|_| false,
                                &|_| None,
                                strict_fail_trampoline,
                            )
                            .unwrap()
                    };
                    assert_eq!(rc4, SbpfExitCode::DivideByZero);
                }
            }
        }
    }
}

// ============================================================================
// 4. `consume_cu` Signed Cast CU Minting & Agave Log Parity (CRITICAL)
// ============================================================================

fn run_direct_syscall(
    hash: u32,
    cu_budget: i64,
    r1: u64,
    r2: u64,
    r3: u64,
    r4: u64,
    r5: u64,
    heap: &mut [u8],
) -> (u32, ExitCode, i64, Vec<String>, ([u8; 32], Vec<u8>)) {
    let mut stack = vec![0u8; 4096];
    let mut caller_accs: Vec<InvokeAccount> = Vec::new();
    let pid = [7u8; 32];
    let mut ser = serialize_parameters_into(Vec::new(), &pid, &caller_accs, &[]);
    let ser_len = ser.buffer.len() as u64;
    let ser_ptr = ser.buffer.as_mut_ptr() as u64;
    let mut logs = Vec::new();
    let mut ret_data = ([0u8; 32], Vec::new());
    let mut cpi_cb = |_: &[u8; 32],
                      _: &[u8],
                      _: &[([u8; 32], bool, bool)],
                      _: &[[u8; 32]],
                      _: &mut [InvokeAccount],
                      _: &mut i64,
                      _: &mut Vec<String>,
                      _: &mut ([u8; 32], Vec<u8>),
                      _: usize|
     -> Result<(), u64> { Ok(()) };

    let mut state = SyscallState {
        program_id: pid,
        stack_height: 1,
        clock: ClockData::default(),
        rent: RentData::default(),
        slot_hashes: None,
        logs: &mut logs,
        return_data: &mut ret_data,
        caller_accounts: &mut caller_accs,
        ser_input: &mut ser,
        cpi_cb: &mut cpi_cb,
        custom_error: None,
        heap_pos: 0,
        alloc_free_cost: 0,
    };

    let mut ctx = JitContext::default();
    ctx.cu_remaining = cu_budget;
    ctx.syscall_hash = hash as u64;
    ctx.regs[1] = r1;
    ctx.regs[2] = r2;
    ctx.regs[3] = r3;
    ctx.regs[4] = r4;
    ctx.regs[5] = r5;
    ctx.regions = [
        JitRegion {
            vaddr: MM_STACK_START,
            len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
            writable: 1,
        },
        JitRegion {
            vaddr: MM_INPUT_START,
            len: ser_len,
            host_ptr: ser_ptr,
            writable: 1,
        },
        JitRegion {
            vaddr: MM_HEAP_START,
            len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
            writable: 1,
        },
        JitRegion::default(),
    ];
    ctx.user_data = &mut state as *mut SyscallState<'_> as *mut std::ffi::c_void;

    let halted = unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) };
    let ec = match ctx.exit_code {
        0 => ExitCode::Ok,
        1 => ExitCode::OutOfCompute,
        2 => ExitCode::DivByZeroOrOverflow,
        3 => ExitCode::AccessViolation,
        4 => ExitCode::CallDepthExceeded,
        5 => ExitCode::InvalidCallTarget,
        6 => ExitCode::ExecutionOverrun,
        _ => ExitCode::SyscallAbort,
    };
    let cu_after = ctx.cu_remaining;
    drop(state);
    (halted, ec, cu_after, logs, ret_data)
}

#[test]
fn test_consume_cu_no_minting_and_agave_log_parity() {
    let mut heap = vec![0u8; 4096];

    // 4a. `sol_log_data` bit-63 negative-length CU minting attempt:
    //     field[0] = { ptr: MM_HEAP_START, len: u64::MAX - 1_000_000 }
    heap[0..8].copy_from_slice(&MM_HEAP_START.to_le_bytes());
    heap[8..16].copy_from_slice(&(u64::MAX - 1_000_000).to_le_bytes());
    let (halted, ec, cu_after, _, _) =
        run_direct_syscall(SYSCALL_HASHES.sol_log_data, 10_000, MM_HEAP_START, 1, 0, 0, 0, &mut heap);
    assert_eq!(halted, 1);
    assert_eq!(ec, ExitCode::OutOfCompute, "bit-63 sol_log_data MUST trap OutOfCompute!");
    assert!(cu_after <= 10_000, "CU MUST NEVER INCREASE (got {cu_after})!");

    // 4b. `sol_log_data` valid fields -> `Program data: <base64> <base64>`
    heap[64..69].copy_from_slice(b"hello");
    heap[80..85].copy_from_slice(b"world");
    heap[0..8].copy_from_slice(&(MM_HEAP_START + 64).to_le_bytes());
    heap[8..16].copy_from_slice(&5u64.to_le_bytes());
    heap[16..24].copy_from_slice(&(MM_HEAP_START + 80).to_le_bytes());
    heap[24..32].copy_from_slice(&5u64.to_le_bytes());
    let (halted, ec, cu_after, logs, _) =
        run_direct_syscall(SYSCALL_HASHES.sol_log_data, 10_000, MM_HEAP_START, 2, 0, 0, 0, &mut heap);
    assert_eq!(halted, 0);
    assert_eq!(ec, ExitCode::Ok);
    assert_eq!(cu_after, 10_000 - (100 + 200 + 10));
    assert_eq!(logs, vec!["Program data: aGVsbG8= d29ybGQ=".to_string()]);

    // 4c. `sol_log_data` with unmapped field pointer -> MUST fault `AccessViolation`!
    heap[0..8].copy_from_slice(&0x9_0000_0000u64.to_le_bytes());
    heap[8..16].copy_from_slice(&8u64.to_le_bytes());
    let (halted, ec, _, _, _) =
        run_direct_syscall(SYSCALL_HASHES.sol_log_data, 10_000, MM_HEAP_START, 1, 0, 0, 0, &mut heap);
    assert_eq!(halted, 1);
    assert_eq!(ec, ExitCode::AccessViolation);

    // 4d. `sol_panic_` with `len = u64::MAX` -> MUST `OutOfCompute` (not mint CUs!)
    let (halted, ec, cu_after, _, _) = run_direct_syscall(
        SYSCALL_HASHES.sol_panic,
        10_000,
        MM_HEAP_START,
        u64::MAX,
        0,
        0,
        0,
        &mut heap,
    );
    assert_eq!(halted, 1);
    assert_eq!(ec, ExitCode::OutOfCompute);
    assert!(cu_after <= 10_000);

    // 4e. `sol_set_return_data` with `len = 0x8000_0000_0000_0000` -> MUST `OutOfCompute`!
    let (halted, ec, cu_after, _, _) = run_direct_syscall(
        SYSCALL_HASHES.sol_set_return_data,
        10_000,
        MM_HEAP_START,
        0x8000_0000_0000_0000,
        0,
        0,
        0,
        &mut heap,
    );
    assert_eq!(halted, 1);
    assert_eq!(ec, ExitCode::OutOfCompute);
    assert!(cu_after <= 10_000);

    // 4f. `sol_log_pubkey` with `[0u8; 32]` -> Base58 `11111111111111111111111111111111`!
    heap[0..32].fill(0);
    let (halted, ec, _, logs, _) = run_direct_syscall(
        SYSCALL_HASHES.sol_log_pubkey,
        10_000,
        MM_HEAP_START,
        0,
        0,
        0,
        0,
        &mut heap,
    );
    assert_eq!(halted, 0);
    assert_eq!(ec, ExitCode::Ok);
    assert_eq!(
        logs,
        vec!["Program log: 11111111111111111111111111111111".to_string()]
    );

    // 4g. End-to-end `SvmEngine` program calling `sol_set_return_data("ok")` logs `Program return:`!
    let mut engine = SvmEngine::new().with_jit_mode(JitMode::Eager);
    let prog_id = [0u8; 32]; // base58 = "11111111111111111111111111111111"
    let custom_pid = [1u8; 32];
    let text = pack(&[
        // Store "ok" at [r10 - 8]
        enc(0x62, 10, 0, -8, u16::from_le_bytes(*b"ok") as i32), // stw [r10-8], "ok"
        enc(0xbf, 1, 10, 0, 0),
        enc(0x07, 1, 0, 0, -8),
        enc(0xb7, 2, 0, 0, 2),
        enc(0x85, 0, 0, 0, murmur3_32(b"sol_set_return_data") as i32),
        enc(0xb7, 0, 0, 0, 0),
        enc(0x95, 0, 0, 0, 0),
    ]);
    let _ = prog_id;
    engine
        .add_raw_program(custom_pid, Version::V0, &text, Vec::new())
        .unwrap();
    let mut cu = 50_000i64;
    let mut logs = Vec::new();
    let mut ret = ([0u8; 32], Vec::new());
    engine
        .invoke_instruction(&custom_pid, &[], &mut [], &mut cu, &mut logs, &mut ret, 1)
        .unwrap();
    assert_eq!(ret.1, b"ok");
    assert!(
        logs.iter().any(|l| l.starts_with("Program return: ") && l.ends_with(" b2s=")),
        "Expected Agave `Program return: <pid> b2s=` log, got {logs:?}"
    );
}

// ============================================================================
// 5. `builtins.rs` & `runtime.rs` Security & Agave Parity (CRITICAL)
// ============================================================================

fn mk_acc(
    key: [u8; 32],
    lamports: u64,
    data: Vec<u8>,
    owner: [u8; 32],
    is_signer: bool,
    is_writable: bool,
) -> InvokeAccount {
    InvokeAccount {
        key,
        is_signer,
        is_writable,
        account: RuntimeAccount {
            lamports,
            data,
            owner,
            executable: false,
            rent_epoch: 0,
        },
    }
}

#[test]
fn test_builtins_ata_and_system_security() {
    // The expected amounts below are at 5080 lamports per byte.
    let rent = RentData {
        lamports_per_byte_year: 5080,
        ..Default::default()
    };
    assert_eq!(rent.minimum_balance(165), 1_488_440);

    let funder = [11u8; 32];
    let wallet = [22u8; 32];
    let mint = [33u8; 32];
    let (ata_key, _) = find_program_address(
        &[&wallet, &SPL_TOKEN_PROGRAM_ID, &mint],
        &ATA_PROGRAM_ID,
    )
    .unwrap();

    // Valid initialized SPL Token mint (byte 45 = is_initialized = 1)
    let mut mint_data = vec![0u8; 82];
    mint_data[45] = 1;

    // 5a. CRITICAL: Read-only signer funder MUST NOT be allowed to mint lamports via ATA!
    // Real `spl_associated_token_account.so` CPIs into SystemProgram requesting `funder` writable,
    // which Agave/LiteSVM rejects with `PrivilegeEscalation`.
    let mut engine = SvmEngine::new();
    engine.set_rent(rent);
    let mut ro_funder_accs = vec![
        mk_acc(funder, 10_000_000, vec![], SYSTEM_PROGRAM_ID, true, false), // READ-ONLY signer!
        mk_acc(ata_key, 0, vec![], SYSTEM_PROGRAM_ID, false, true),
        mk_acc(wallet, 0, vec![], SYSTEM_PROGRAM_ID, false, false),
        mk_acc(mint, 1_461_600, mint_data.clone(), SPL_TOKEN_PROGRAM_ID, false, false),
        mk_acc(SYSTEM_PROGRAM_ID, 1, vec![], [0xFF; 32], false, false),
        mk_acc(SPL_TOKEN_PROGRAM_ID, 1, vec![], [0xFF; 32], false, false),
    ];
    let mut cu = 100_000i64;
    let mut logs = Vec::new();
    let mut ret = ([0u8; 32], Vec::new());
    let err = engine
        .invoke_instruction(
            &ATA_PROGRAM_ID,
            &[0],
            &mut ro_funder_accs,
            &mut cu,
            &mut logs,
            &mut ret,
            1,
        )
        .unwrap_err();
    assert_eq!(err, ExecError::PrivilegeEscalation);
    assert_eq!(ro_funder_accs[0].account.lamports, 10_000_000);
    assert_eq!(ro_funder_accs[1].account.lamports, 0);

    // 5b. Valid writable funder ATA creation transfers exact SIMD-0437 rent (1_488_440)!
    let mut ok_accs = vec![
        mk_acc(funder, 10_000_000, vec![], SYSTEM_PROGRAM_ID, true, true),
        mk_acc(ata_key, 0, vec![], SYSTEM_PROGRAM_ID, false, true),
        mk_acc(wallet, 0, vec![], SYSTEM_PROGRAM_ID, false, false),
        mk_acc(mint, 1_461_600, mint_data, SPL_TOKEN_PROGRAM_ID, false, false),
        mk_acc(SYSTEM_PROGRAM_ID, 1, vec![], [0xFF; 32], false, false),
        mk_acc(SPL_TOKEN_PROGRAM_ID, 1, vec![], [0xFF; 32], false, false),
    ];
    engine
        .invoke_instruction(&ATA_PROGRAM_ID, &[0], &mut ok_accs, &mut cu, &mut logs, &mut ret, 1)
        .unwrap();
    assert_eq!(ok_accs[1].account.lamports, 1_488_440);
    assert_eq!(ok_accs[0].account.lamports, 10_000_000 - 1_488_440);
    assert_eq!(ok_accs[1].account.owner, SPL_TOKEN_PROGRAM_ID);

    // 5c. `CreateIdempotent` succeeds on valid existing ATA, FAILS on wrong owner or wrong mint!
    engine
        .invoke_instruction(&ATA_PROGRAM_ID, &[1], &mut ok_accs, &mut cu, &mut logs, &mut ret, 1)
        .unwrap();
    let mut bad_owner_accs = ok_accs.clone();
    bad_owner_accs[1].account.owner = [99u8; 32];
    assert_eq!(
        engine
            .invoke_instruction(&ATA_PROGRAM_ID, &[1], &mut bad_owner_accs, &mut cu, &mut logs, &mut ret, 1)
            .unwrap_err(),
        ExecError::Builtin(BuiltinError::IllegalOwner)
    );
    let mut bad_wallet_accs = ok_accs.clone();
    bad_wallet_accs[1].account.data[32] ^= 0xFF;
    assert_eq!(
        engine
            .invoke_instruction(&ATA_PROGRAM_ID, &[1], &mut bad_wallet_accs, &mut cu, &mut logs, &mut ret, 1)
            .unwrap_err(),
        ExecError::Custom(0)
    );
    let mut bad_mint_accs = ok_accs.clone();
    bad_mint_accs[1].account.data[0] ^= 0xFF;
    assert_eq!(
        engine
            .invoke_instruction(&ATA_PROGRAM_ID, &[1], &mut bad_mint_accs, &mut cu, &mut logs, &mut ret, 1)
            .unwrap_err(),
        ExecError::Builtin(BuiltinError::InvalidAccountData)
    );

    // 5d. System Transfer from non-system-owned 0-data account MUST FAIL (`ExternalAccountLamportSpend`)!
    let mut non_sys_from = vec![
        mk_acc([1u8; 32], 5_000_000, vec![], [42u8; 32], true, true), // owner != SYSTEM_PROGRAM_ID!
        mk_acc([2u8; 32], 0, vec![], SYSTEM_PROGRAM_ID, false, true),
    ];
    let mut xfer_ix = Vec::new();
    xfer_ix.extend_from_slice(&2u32.to_le_bytes());
    xfer_ix.extend_from_slice(&1_000_000u64.to_le_bytes());
    let err = engine
        .invoke_instruction(
            &SYSTEM_PROGRAM_ID,
            &xfer_ix,
            &mut non_sys_from,
            &mut cu,
            &mut logs,
            &mut ret,
            1,
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ExternalAccountLamportSpend);

    // 5e. System Allocate > 10 MiB OOM cap MUST FAIL!
    let mut alloc_acc = vec![mk_acc([3u8; 32], 10_000_000, vec![], SYSTEM_PROGRAM_ID, true, true)];
    let mut alloc_ix = Vec::new();
    alloc_ix.extend_from_slice(&8u32.to_le_bytes());
    alloc_ix.extend_from_slice(&(10u64 * 1024 * 1024 + 1).to_le_bytes());
    assert!(execute_builtin_with_context(
        &SYSTEM_PROGRAM_ID,
        &mut alloc_acc,
        &alloc_ix,
        &[0u8; 32],
        &rent,
    )
    .is_err());

    // 5f. System Program 150 CU upfront charge!
    let mut low_cu = 100i64;
    let mut valid_xfer = vec![
        mk_acc([4u8; 32], 5_000_000, vec![], SYSTEM_PROGRAM_ID, true, true),
        mk_acc([5u8; 32], 0, vec![], SYSTEM_PROGRAM_ID, false, true),
    ];
    assert_eq!(
        engine
            .invoke_instruction(
                &SYSTEM_PROGRAM_ID,
                &xfer_ix,
                &mut valid_xfer,
                &mut low_cu,
                &mut logs,
                &mut ret,
                1,
            )
            .unwrap_err(),
        ExecError::OutOfCompute
    );

    // 5g. System `CreateAccountWithSeed` & `TransferWithSeed` end-to-end!
    let base = [0xAA; 32];
    let seed = "vault";
    let derived = Sha256::hash_slices(&[&base, seed.as_bytes(), &SYSTEM_PROGRAM_ID]);
    let mut cws_ix = Vec::new();
    cws_ix.extend_from_slice(&3u32.to_le_bytes()); // CreateAccountWithSeed
    cws_ix.extend_from_slice(&base);
    cws_ix.extend_from_slice(&(seed.len() as u64).to_le_bytes());
    cws_ix.extend_from_slice(seed.as_bytes());
    cws_ix.extend_from_slice(&2_000_000u64.to_le_bytes()); // lamports
    cws_ix.extend_from_slice(&0u64.to_le_bytes());         // space = 0 so TransferWithSeed can debit
    cws_ix.extend_from_slice(&SYSTEM_PROGRAM_ID);
    let mut cws_accs = vec![
        mk_acc(base, 5_000_000, vec![], SYSTEM_PROGRAM_ID, true, true),
        mk_acc(derived, 0, vec![], SYSTEM_PROGRAM_ID, false, true),
    ];
    engine
        .invoke_instruction(&SYSTEM_PROGRAM_ID, &cws_ix, &mut cws_accs, &mut cu, &mut logs, &mut ret, 1)
        .unwrap();
    assert_eq!(cws_accs[0].account.lamports, 3_000_000);
    assert_eq!(cws_accs[1].account.lamports, 2_000_000);

    let mut tws_ix = Vec::new();
    tws_ix.extend_from_slice(&11u32.to_le_bytes()); // TransferWithSeed
    tws_ix.extend_from_slice(&500_000u64.to_le_bytes());
    tws_ix.extend_from_slice(&(seed.len() as u64).to_le_bytes());
    tws_ix.extend_from_slice(seed.as_bytes());
    tws_ix.extend_from_slice(&SYSTEM_PROGRAM_ID);
    let mut tws_accs = vec![
        cws_accs[1].clone(),
        mk_acc(base, 3_000_000, vec![], SYSTEM_PROGRAM_ID, true, false),
        mk_acc([0xBB; 32], 0, vec![], SYSTEM_PROGRAM_ID, false, true),
    ];
    engine
        .invoke_instruction(&SYSTEM_PROGRAM_ID, &tws_ix, &mut tws_accs, &mut cu, &mut logs, &mut ret, 1)
        .unwrap();
    assert_eq!(tws_accs[0].account.lamports, 1_500_000);
    assert_eq!(tws_accs[2].account.lamports, 500_000);
}

#[test]
fn test_cpi_privilege_escalation_error_code() {
    // Minimal sBPF v0 caller that invokes System Transfer via `sol_invoke_signed_c` requesting
    // `is_signer` / `is_writable` on accounts[0] (which is non-signer, read-only in caller!).
    // Input layout with 1 account (`data_len = 0`):
    //   r1 + 16: acc0.key (32B)
    //   ix_data[0] = req_writable, ix_data[1] = req_signer
    //   Since acc0.data_len = 0: data_off = 96, realloc_pad = 10240, rent_epoch = 8 -> ix_data_len at 10344, ix_data at 10352!
    let text = pack(&[
        enc(0xbf, 6, 1, 0, 0),            // r6 = r1
        // Build SolAccountMeta (16B) at [r10 - 96]: pubkey_addr = r6+16, is_writable = [r6+10352], is_signer = [r6+10353]
        enc(0xbf, 7, 6, 0, 0),
        enc(0x07, 7, 0, 0, 16),
        enc(0x7b, 10, 7, -96, 0),         // meta.pubkey_addr
        enc(0x71, 7, 6, 10352, 0),        // req_writable
        enc(0x73, 10, 7, -88, 0),         // meta.is_writable
        enc(0x71, 7, 6, 10353, 0),        // req_signer
        enc(0x73, 10, 7, -87, 0),         // meta.is_signer
        // Zero 32B System Program ID at [r10 - 128..r10 - 96]
        enc(0x7a, 10, 0, -128, 0),
        enc(0x7a, 10, 0, -120, 0),
        enc(0x7a, 10, 0, -112, 0),
        enc(0x7a, 10, 0, -104, 0),
        // Build SolInstruction (40B) at [r10 - 64]:
        enc(0xbf, 7, 10, 0, 0),
        enc(0x07, 7, 0, 0, -128),
        enc(0x7b, 10, 7, -64, 0),         // program_id_addr = SYSTEM_PROGRAM_ID
        enc(0xbf, 7, 10, 0, 0),
        enc(0x07, 7, 0, 0, -96),
        enc(0x7b, 10, 7, -56, 0),         // accounts_addr
        enc(0xb7, 7, 0, 0, 1),
        enc(0x7b, 10, 7, -48, 0),         // accounts_len = 1
        enc(0xbf, 7, 10, 0, 0),
        enc(0x07, 7, 0, 0, -16),
        enc(0x7b, 10, 7, -40, 0),         // data_addr
        enc(0xb7, 7, 0, 0, 0),
        enc(0x7b, 10, 7, -32, 0),         // data_len = 0
        // Call sol_invoke_signed_c(&ix, &empty, 0, &empty, 0)
        enc(0xbf, 1, 10, 0, 0),
        enc(0x07, 1, 0, 0, -64),
        enc(0xbf, 2, 10, 0, 0),
        enc(0x07, 2, 0, 0, -16),
        enc(0xb7, 3, 0, 0, 0),
        enc(0xbf, 4, 10, 0, 0),
        enc(0x07, 4, 0, 0, -16),
        enc(0xb7, 5, 0, 0, 0),
        enc(0x85, 0, 0, 0, murmur3_32(b"sol_invoke_signed_c") as i32),
        enc(0xb7, 0, 0, 0, 0),
        enc(0x95, 0, 0, 0, 0),
    ]);

    let caller_pid = [0x55u8; 32];
    let mut engine = SvmEngine::new().with_jit_mode(JitMode::Eager);
    engine
        .add_raw_program(caller_pid, Version::V0, &text, Vec::new())
        .unwrap();

    for (label, ix_data) in [
        ("signer_escalation", [0u8, 1u8]),
        ("writable_escalation", [1u8, 0u8]),
    ] {
        let mut accs = vec![mk_acc([0x77; 32], 1_000_000, vec![], SYSTEM_PROGRAM_ID, false, false)];
        let mut cu = 100_000i64;
        let mut logs = Vec::new();
        let mut ret = ([0u8; 32], Vec::new());
        let err = engine
            .invoke_instruction(&caller_pid, &ix_data, &mut accs, &mut cu, &mut logs, &mut ret, 1)
            .unwrap_err();
        assert_eq!(
            err,
            ExecError::PrivilegeEscalation,
            "{label} must return ExecError::PrivilegeEscalation (not Custom(8)/Custom(5))!"
        );
    }
}

// ============================================================================
// 6. `try_emit_jlt_sub_fusion` sBPF v2/v3 Moved Memory Opcode Precise Exception
// ============================================================================

#[test]
fn test_jlt_sub_fusion_v2_moved_mem_precise_exception() {
    let cfg = cfg_for(Version::V2, false);
    // sBPF v2 program:
    //   pc 0: jlt64 r6, 16, +3       (0xa5 -> pc 4; r6 = 100 >= 16 so fallthrough)
    //   pc 1: ldxdw r7, [r8 + 0]     (0x9c = moved v2 LDX B8! r8 = 0 -> MUST FAULT!)
    //   pc 2: add64 r6, -16          (0x07 -> MUST NOT run before pc 1 faults!)
    //   pc 3: mov r0, r6
    //   pc 4: exit
    let text = pack(&[
        enc(0xa5, 6, 0, 3, 16),
        enc(0x9c, 7, 8, 0, 0),
        enc(0x07, 6, 0, 0, -16),
        enc(0xbf, 0, 6, 0, 0),
        enc(0x95, 0, 0, 0, 0),
    ]);

    for lazy in [false, true] {
        let compiled = SbpfCompiledProgram::compile_with_mode(
            cfg,
            &text,
            0,
            lazy,
            &|_| false,
            &|_| None,
        )
        .unwrap();
        let mut stack = vec![0u8; cfg.stack_frame_size * cfg.max_call_depth];
        let mut regs = [0u64; 11];
        regs[6] = 100;
        regs[8] = 0; // unmapped address -> AccessViolation at pc 1
        let mut ctx = make_sbpf_ctx(cfg, 10_000, regs, &mut stack, &mut [], false);
        let rc = unsafe {
            compiled
                .run_with_text(
                    &mut ctx,
                    0,
                    &text,
                    &|_| false,
                    &|_| None,
                    strict_fail_trampoline,
                )
                .unwrap()
        };
        assert_eq!(rc, SbpfExitCode::AccessViolation);
        assert_eq!(
            ctx.regs[6], 100,
            "Precise-exception violation: r6 was decremented before faulting v2 moved LDX (lazy={lazy})!"
        );
    }
}

// ============================================================================
// 7. `elf_so.rs` Bounds, `nchain` Cap & `SharedLibVm` Strict W^X Enforcement
// ============================================================================

fn build_crafted_so(strtab_va: u64, strsz: u64, nchain: u32) -> Vec<u8> {
    let mut elf = vec![0u8; 512];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELF64
    elf[5] = 1; // LE
    elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    elf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // phoff = 64
    elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // phentsize = 56
    elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // phnum = 1

    // PT_LOAD (RW) containing `.dynamic` at file offset 256 (size 128)
    let p = 64usize;
    elf[p..p + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[p + 4..p + 8].copy_from_slice(&2u32.to_le_bytes()); // PF_W
    elf[p + 8..p + 16].copy_from_slice(&256u64.to_le_bytes()); // p_offset
    elf[p + 16..p + 24].copy_from_slice(&256u64.to_le_bytes()); // p_vaddr != 0
    elf[p + 32..p + 40].copy_from_slice(&128u64.to_le_bytes()); // p_filesz

    // DT_HASH at offset 128 (`nbucket = 1, nchain = nchain`)
    elf[128..132].copy_from_slice(&1u32.to_le_bytes());
    elf[132..136].copy_from_slice(&nchain.to_le_bytes());

    // `.dynamic` entries at offset 256
    let entries: [(u64, u64); 5] = [
        (4, 128),        // DT_HASH
        (5, strtab_va),  // DT_STRTAB
        (6, 160),        // DT_SYMTAB
        (10, strsz),     // DT_STRSZ
        (0, 0),          // DT_NULL
    ];
    for (i, &(tag, val)) in entries.iter().enumerate() {
        let off = 256 + i * 16;
        elf[off..off + 8].copy_from_slice(&tag.to_le_bytes());
        elf[off + 8..off + 16].copy_from_slice(&val.to_le_bytes());
    }
    elf
}

#[test]
fn test_elf_so_bounds_and_wx_hardening() {
    // 7a. Out-of-bounds `DT_STRTAB + DT_STRSZ > elf.len()` -> MUST return `Err` (no panic!)
    let oob_strtab = build_crafted_so(400, 1024, 2);
    assert!(parse_and_audit_shared_lib(&oob_strtab).is_err());

    // 7b. Huge `nchain` DoS attempt -> MUST return `Err` immediately!
    let huge_nchain = build_crafted_so(400, 32, 0xFFFF_FFFF);
    assert!(parse_and_audit_shared_lib(&huge_nchain).is_err());

    // 7c. `SharedLibVm`: `SYS_mmap` with `PROT_WRITE | PROT_EXEC` (6) -> returns `-EACCES` (-13)!
    //     `SYS_mprotect` with `PROT_WRITE | PROT_EXEC` (6) -> returns `-EACCES` (-13)!
    //     `SYS_mmap` with 128 MiB -> returns `-ENOMEM` (-12)!
    let mut code = Vec::new();
    // 1. mmap(0, 4096, PROT_READ|PROT_WRITE|PROT_EXEC = 7) -> expect -13 in r12
    for insn in [
        X64Insn::MovImm32(X64Reg::Rax, 9),
        X64Insn::MovImm32(X64Reg::Rdi, 0),
        X64Insn::MovImm32(X64Reg::Rsi, 4096),
        X64Insn::MovImm32(X64Reg::Rdx, 7),
        X64Insn::Syscall,
        X64Insn::MovRR64(X64Reg::R12, X64Reg::Rax),
        // 2. Valid mmap(0, 4096, PROT_READ|PROT_WRITE = 3) -> base in r13
        X64Insn::MovImm32(X64Reg::Rax, 9),
        X64Insn::MovImm32(X64Reg::Rdi, 0),
        X64Insn::MovImm32(X64Reg::Rsi, 4096),
        X64Insn::MovImm32(X64Reg::Rdx, 3),
        X64Insn::Syscall,
        X64Insn::MovRR64(X64Reg::R13, X64Reg::Rax),
        // 3. mprotect(r13, 4096, PROT_READ|PROT_WRITE|PROT_EXEC = 7) -> expect -13 in r14
        X64Insn::MovImm32(X64Reg::Rax, 10),
        X64Insn::MovRR64(X64Reg::Rdi, X64Reg::R13),
        X64Insn::MovImm32(X64Reg::Rsi, 4096),
        X64Insn::MovImm32(X64Reg::Rdx, 7),
        X64Insn::Syscall,
        X64Insn::MovRR64(X64Reg::R14, X64Reg::Rax),
        // 4. mmap(0, 128 MiB, PROT_READ|PROT_WRITE = 3) -> expect -12 (-ENOMEM) in rbx
        X64Insn::MovImm32(X64Reg::Rax, 9),
        X64Insn::MovImm32(X64Reg::Rdi, 0),
        X64Insn::MovImm32(X64Reg::Rsi, 128 * 1024 * 1024),
        X64Insn::MovImm32(X64Reg::Rdx, 3),
        X64Insn::Syscall,
        X64Insn::MovRR64(X64Reg::Rbx, X64Reg::Rax),
        // Pack `(r12 == -13) | ((r14 == -13) << 1) | ((rbx == -12) << 2)`? Even simpler:
        // return `r12 + r14 + rbx` (must be -13 + -13 + -12 = -38)!
        X64Insn::MovRR64(X64Reg::Rax, X64Reg::R12),
        X64Insn::AddRR64(X64Reg::Rax, X64Reg::R14),
        X64Insn::AddRR64(X64Reg::Rax, X64Reg::Rbx),
        X64Insn::Ret,
    ] {
        encode_insn(insn, &mut code);
    }

    let dummy_lib = ParsedSharedLib {
        entry_vaddr: 0x1000,
        text_vaddr: 0x1000,
        text_bytes: code,
        rodata_vaddr: 0,
        rodata_bytes: Vec::new(),
        seg0_bytes: vec![0u8; 4096],
        dyn_vaddr: 0x2000,
        dyn_bytes: vec![0u8; 4096],
        dt_needed_count: 0,
        wx_strict: true,
        gnu_stack_nx: true,
        exports: Default::default(),
    };
    let mut vm = SharedLibVm::load(&dummy_lib);
    let ret = vm.call_symbol(0x1000, &[]).unwrap();
    assert_eq!(vm.wx_violations, 2, "Both W+X mmap and W+X mprotect must record wx_violations");
    assert_eq!(vm.mmap_count, 1, "Only the valid RW mmap should have succeeded!");
    assert_eq!(ret as i64, -38, "Expected -13 + -13 + -12 = -38, got {}", ret as i64);
}

// ============================================================================
// 8. `syscalls.rs`: `sol_memcpy_` Overlap, `sol_try_find_pda` 16 Seeds, CPI Shrink Zeroing
// ============================================================================

#[test]
fn test_syscalls_memcpy_overlap_pda16_cpi_shrink() {
    // 8a. `sol_memcpy_` overlapping `[dst, dst+16)` vs `[dst+4, dst+20)` -> `CopyOverlapping`!
    //     `sol_memmove_` on the same overlapping buffer -> `Ok`!
    let mk_memop_prog = |hash: u32| {
        pack(&[
            enc(0xbf, 1, 10, 0, 0),
            enc(0x07, 1, 0, 0, -64), // dst = r10 - 64
            enc(0xbf, 2, 10, 0, 0),
            enc(0x07, 2, 0, 0, -60), // src = r10 - 60 (overlaps!)
            enc(0xb7, 3, 0, 0, 16),  // len = 16
            enc(0x85, 0, 0, 0, hash as i32),
            enc(0xb7, 0, 0, 0, 0),
            enc(0x95, 0, 0, 0, 0),
        ])
    };
    let mut engine = SvmEngine::new().with_jit_mode(JitMode::Eager);
    let memcpy_pid = [0x61; 32];
    let memmove_pid = [0x62; 32];
    engine
        .add_raw_program(memcpy_pid, Version::V0, &mk_memop_prog(SYSCALL_HASHES.sol_memcpy), vec![])
        .unwrap();
    engine
        .add_raw_program(memmove_pid, Version::V0, &mk_memop_prog(SYSCALL_HASHES.sol_memmove), vec![])
        .unwrap();
    let mut cu = 50_000i64;
    let mut logs = Vec::new();
    let mut ret = ([0u8; 32], Vec::new());
    assert_eq!(
        engine
            .invoke_instruction(&memcpy_pid, &[], &mut [], &mut cu, &mut logs, &mut ret, 1)
            .unwrap_err(),
        ExecError::CopyOverlapping
    );
    engine
        .invoke_instruction(&memmove_pid, &[], &mut [], &mut cu, &mut logs, &mut ret, 1)
        .unwrap();

    // 8b. `sol_try_find_pda` with 16 seeds -> the bump is a 17th seed, so all 255 bumps fail (`r0 = 1`).
    let mut heap = vec![0u8; 4096];
    let (halted, ec, cu_after, _, _) = run_direct_syscall(
        SYSCALL_HASHES.sol_try_find_pda,
        500_000,
        MM_HEAP_START,
        16, // no room for the bump
        MM_HEAP_START + 512,
        MM_HEAP_START + 544,
        MM_HEAP_START + 576,
        &mut heap,
    );
    assert_eq!(halted, 0);
    assert_eq!(ec, ExitCode::Ok);
    assert_eq!(cu_after, 500_000 - 256 * 1_500, "16-seed find_pda pays for every bump");

    // 8c. CPI post-sync shrinks account from 32 bytes (0xAA) to 8 bytes and zeroes tail `[8..32]`!
    let callee_pid = [0x99; 32];
    let mut program = mk_acc(callee_pid, 1, vec![], [0; 32], false, false);
    program.account.executable = true;
    let mut caller_accs = vec![
        mk_acc([0x88; 32], 2_000_000, vec![0xAA; 32], [0x99; 32], false, true),
        program,
    ];
    let caller_pid = [0x98; 32];
    let mut ser = serialize_parameters_into(Vec::new(), &caller_pid, &caller_accs, &[]);
    let ser_len = ser.buffer.len() as u64;
    let ser_ptr = ser.buffer.as_mut_ptr() as u64;
    let data_off = ser.metas[0].data_off;
    assert_eq!(&ser.buffer[data_off..data_off + 32], &[0xAAu8; 32]);

    // Build a SolInstruction naming acc0 (writable), with its account info, and no data in heap and mock CPI callback that shrinks acc0 to 8 bytes
    let mut heap2 = vec![0u8; 4096];
    heap2[64..96].copy_from_slice(&callee_pid);
    heap2[0..8].copy_from_slice(&(MM_HEAP_START + 64).to_le_bytes()); // program_id_addr
    heap2[8..16].copy_from_slice(&(MM_HEAP_START + 128).to_le_bytes()); // accounts_addr
    heap2[16..24].copy_from_slice(&1u64.to_le_bytes()); // accounts_len
    heap2[128..136].copy_from_slice(&(MM_HEAP_START + 160).to_le_bytes()); // meta.pubkey_addr
    heap2[136] = 1; // meta.is_writable
    heap2[160..192].copy_from_slice(&[0x88; 32]);
    heap2[200..208].copy_from_slice(&(MM_HEAP_START + 160).to_le_bytes()); // info.key_addr
    heap2[216..224].copy_from_slice(&32u64.to_le_bytes()); // info.data_len
    heap2[24..32].copy_from_slice(&(MM_HEAP_START + 128).to_le_bytes()); // data_addr
    heap2[32..40].copy_from_slice(&0u64.to_le_bytes()); // data_len

    let mut stack = vec![0u8; 4096];
    let mut logs2 = Vec::new();
    let mut ret2 = ([0u8; 32], Vec::new());
    let mut cpi_shrink = |_: &[u8; 32],
                          _: &[u8],
                          _: &[([u8; 32], bool, bool)],
                          _: &[[u8; 32]],
                          accs: &mut [InvokeAccount],
                          _: &mut i64,
                          _: &mut Vec<String>,
                          _: &mut ([u8; 32], Vec<u8>),
                          _: usize|
     -> Result<(), u64> {
        accs[0].account.data.truncate(8);
        Ok(())
    };
    let mut state = SyscallState {
        program_id: caller_pid,
        stack_height: 1,
        clock: ClockData::default(),
        rent: RentData::default(),
        slot_hashes: None,
        logs: &mut logs2,
        return_data: &mut ret2,
        caller_accounts: &mut caller_accs,
        ser_input: &mut ser,
        cpi_cb: &mut cpi_shrink,
        custom_error: None,
        heap_pos: 0,
        alloc_free_cost: 0,
    };
    let mut ctx = JitContext::default();
    ctx.cu_remaining = 50_000;
    ctx.syscall_hash = SYSCALL_HASHES.sol_invoke_signed_c as u64;
    ctx.regs[1] = MM_HEAP_START;
    ctx.regs[2] = MM_HEAP_START + 200;
    ctx.regs[3] = 1;
    ctx.regs[4] = MM_HEAP_START + 128;
    ctx.regs[5] = 0;
    ctx.regions = [
        JitRegion { vaddr: MM_STACK_START, len: stack.len() as u64, host_ptr: stack.as_mut_ptr() as u64, writable: 1 },
        JitRegion { vaddr: MM_INPUT_START, len: ser_len, host_ptr: ser_ptr, writable: 1 },
        JitRegion { vaddr: MM_HEAP_START, len: heap2.len() as u64, host_ptr: heap2.as_mut_ptr() as u64, writable: 1 },
        JitRegion::default(),
    ];
    ctx.user_data = &mut state as *mut SyscallState<'_> as *mut std::ffi::c_void;

    let halted = unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) };
    drop(state);
    assert_eq!(halted, 0);
    assert_eq!(&ser.buffer[data_off..data_off + 8], &[0xAAu8; 8]);
    assert_eq!(
        &ser.buffer[data_off + 8..data_off + 32],
        &[0u8; 24],
        "CPI post-sync MUST zero shrunk tail bytes [data_off + new_len .. data_off + old_len]!"
    );
}
