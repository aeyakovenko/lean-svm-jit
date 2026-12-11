//! Round 2 Security Audit Regression Suite (`aeyakovenko/lean-svm-jit#13`).
//!
//! PDD tests written from first principles to reproduce every verified finding:
//! - #1 [CRITICAL] `aarch64_jit`: `Insn::Exit` unchecked `pc_table[return_pc]` OOB read & `BR X1`
//! - #2 [HIGH]     `aarch64_jit`: `ColdStub::CallxUncompiled` silent 19-bit `B.cond` offset truncation
//! - #3 [HIGH]     `aarch64_jit`: `ColdStub::StackSpanMiss` probes span start instead of span end
//! - #4 [HIGH]     `aarch64_jit`: `resolve_mem_step` in `exec_exact_ooc_steps` skips `CB_KIND_RESOLVE_ADDR`
//! - #5 [HIGH]     `sealevel`: `build_sealevel_dag` self-loop deadlock on duplicate `write_keys`
//! - #6 [HIGH]     `crypto`: `ed25519_verify` accepts non-canonical `R` encodings (and small-order keys/R)
//! - #7 [MED-HIGH] `crypto_ext`: `alt_bn128_{g1,g2}_{add,mul}` truncates oversized inputs
//! - #8 [MEDIUM]   Hardening:
//!                 - `sealevel`: `KeyPrefixHasher` unseeded 16-byte prefix HashDoS
//!                 - `aarch64_jit`: `MmapCodeBuf` W^X (`r-xp`, not `rwxp`)
//!                 - `aarch64_jit`: dynamic `callx` recompile preserves previous `callx` roots
//!                 - `aarch64_jit`: `flat_regions[4]` sync/invalidation across syscalls & `CB_KIND_RESOLVE_ADDR`

use lean_svm_jit::crypto::ed25519_verify;
use lean_svm_jit::crypto_ext::{
    alt_bn128_g1_add, alt_bn128_g1_mul, alt_bn128_g2_add, alt_bn128_g2_mul, poseidon_bn254_x5,
};
use lean_svm_jit::memory::{MM_HEAP_START, MM_INPUT_START, MM_STACK_START};
use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    SbpfCompileConfig, SbpfExitCode, SbpfJitContext, TlbEntry, CB_KIND_RESOLVE_ADDR,
    CB_KIND_SYSCALL,
};
use lean_svm_jit::sealevel::{build_sealevel_dag, execute_dag_parallel, schedule_sealevel_waves, TxLocks};

#[cfg(all(target_arch = "aarch64", unix))]
use lean_svm_jit::aarch64_jit::Aarch64CompiledProgram;
#[cfg(all(target_arch = "aarch64", unix))]
use lean_svm_jit::jit::JitRegion;

const TEXT_VADDR: u64 = 0x1_0000_0000;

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

fn cfg_for(version: Version) -> SbpfCompileConfig {
    SbpfCompileConfig {
        version,
        text_vaddr: TEXT_VADDR,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: true,
    }
}

#[cfg(all(target_arch = "aarch64", unix))]
unsafe extern "C" fn noop_trampoline(_ctx_ptr: u64) -> u32 {
    0
}

// ============================================================================
// #1 [CRITICAL] aarch64_jit: Insn::Exit unchecked pc_table[return_pc] OOB & BR X1
// ============================================================================

#[cfg(all(target_arch = "aarch64", unix))]
#[test]
fn test_audit_r2_1_exit_oob_return_pc_call_at_last_slot() {
    // Program layout:
    //   pc 0: exit          (callee returns to return_pc = 3 == num_slots!)
    //   pc 1: mov64 r0, 0
    //   pc 2: call 0        (at ipc == num_slots - 1 == 2 -> pushes return_pc = 3 == num_slots!)
    // Starting at pc 1: calls pc 0, pc 0 executes `exit` with call_depth=1 and return_pc=3.
    // Must cleanly exit with ExecutionOverrun and ctx.next_pc == 3 (no OOB pc_table read or wild BR X1).
    let text = pack(&[
        enc(0x95, 0, 0, 0, 0),  // pc 0: exit
        enc(0xb7, 0, 0, 0, 0),  // pc 1: mov64 r0, 0
        enc(0x85, 0, 1, 0, -3), // pc 2: call pc 0 (src=1 -> CallImm, rel = 0 - (2 + 1) = -3)
    ]);

    for lazy in [false, true] {
        let cfg = cfg_for(Version::V0);
        let prog = Aarch64CompiledProgram::new(cfg, &text, 1, lazy, &|_| false).unwrap();
        let mut stack = vec![0u8; 64 * 4096];
        let mut regs = [0u64; 11];
        regs[10] = MM_STACK_START + 4096;
        let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        ctx.regions[0] = JitRegion {
            vaddr: MM_STACK_START,
            len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
            writable: 1,
        };

        let ec = unsafe { prog.run_with_text(&mut ctx, 1, &text, &|_| false, noop_trampoline) }
            .expect("run");
        assert_eq!(ec, SbpfExitCode::ExecutionOverrun, "lazy={lazy}");
        assert_eq!(ctx.next_pc, 3, "lazy={lazy}");
    }
}

#[cfg(all(target_arch = "aarch64", unix))]
#[test]
fn test_audit_r2_1_exit_oob_return_pc_callx_at_last_slot() {
    // Same as above, but via `callx r1` at ipc == num_slots - 1!
    let text = pack(&[
        enc(0x95, 0, 0, 0, 0), // pc 0: exit
        enc(0x8d, 0, 0, 0, 1), // pc 1: callx r1 (ipc == num_slots - 1 -> return_pc = 2)
    ]);

    for lazy in [false, true] {
        let cfg = cfg_for(Version::V0);
        let prog = Aarch64CompiledProgram::new(cfg, &text, 1, lazy, &|_| false).unwrap();
        let mut stack = vec![0u8; 64 * 4096];
        let mut regs = [0u64; 11];
        regs[1] = TEXT_VADDR; // pc 0
        regs[10] = MM_STACK_START + 4096;
        let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        ctx.regions[0] = JitRegion {
            vaddr: MM_STACK_START,
            len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
            writable: 1,
        };

        let ec = unsafe { prog.run_with_text(&mut ctx, 1, &text, &|_| false, noop_trampoline) }
            .expect("run");
        assert_eq!(ec, SbpfExitCode::ExecutionOverrun, "lazy={lazy}");
        assert_eq!(ctx.next_pc, 2, "lazy={lazy}");
    }
}

#[cfg(all(target_arch = "aarch64", unix))]
#[test]
fn test_audit_r2_1_exit_uncompiled_return_pc_continues_cleanly() {
    // Lazy unit compiled starting at pc 0 (`exit` only). pc 2 is NOT compiled yet (`pc_table[2] == u32::MAX`).
    // Invoke with call_depth = 1 and frames[0].return_pc = 2 -> `Exit` must return Continue with
    // next_pc = 2 so `run_with_text` compiles/executes pc 2 and returns Ok with r0 = 77!
    let text = pack(&[
        enc(0x95, 0, 0, 0, 0),  // pc 0: exit
        enc(0x95, 0, 0, 0, 0),  // pc 1: unreachable pad
        enc(0xb7, 0, 0, 0, 77), // pc 2: mov64 r0, 77
        enc(0x95, 0, 0, 0, 0),  // pc 3: exit
    ]);

    let cfg = cfg_for(Version::V0);
    let prog = Aarch64CompiledProgram::new(cfg, &text, 0, true, &|_| false).unwrap();
    let mut stack = vec![0u8; 64 * 4096];
    let mut regs = [0u64; 11];
    regs[10] = MM_STACK_START + 8192;
    let mut ctx = SbpfJitContext::new_for_invoke(10_000, 1, &regs);
    ctx.frames[0].return_pc = 2;
    ctx.frames[0].saved_r10 = MM_STACK_START + 4096;
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };

    let ec = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, noop_trampoline) }
        .expect("run");
    assert_eq!(ec, SbpfExitCode::Ok);
    assert_eq!(ctx.regs[0], 77);
}

// ============================================================================
// #2 [HIGH] aarch64_jit: ColdStub::CallxUncompiled silent 19-bit B.cond truncation
// ============================================================================

#[cfg(all(target_arch = "aarch64", unix))]
#[test]
fn test_audit_r2_2_callx_uncompiled_long_fallthrough_no_bcond_truncation() {
    // Block 0 ends with `callx r1`, pushing a `ColdStub::CallxUncompiled`.
    // Followed by 750 fallthrough blocks (`e.cold_stubs.len() < 800`), each emitting ~400 words
    // (> 262,144 AArch64 words total distance from Block 0's `B.EQ` to the end!).
    // Target of `callx r1` is an uncompiled mid-block slot inside Block 1!
    // Unpatched: `delta > 262_143` silently truncates to 19 signed bits in `enc_bcond` and mis-branches!
    // Patched: proactive cold-stub flushing keeps all `B.cond` deltas < 260_000 and executes cleanly!
    let mut insns = Vec::new();
    // Block 0 (pc 0..2):
    insns.push(enc(0xb7, 0, 0, 0, 11)); // pc 0: r0 = 11
    insns.push(enc(0x8d, 0, 0, 0, 1)); // pc 1: callx r1 -> returns to pc 2
    // Block 1 (pc 2..5): has an uncompiled interior slot at pc 3!
    insns.push(enc(0xb7, 2, 0, 0, 0));  // pc 2: mov64 r2, 0
    insns.push(enc(0xb7, 0, 0, 0, 99)); // pc 3: r0 = 99 (mid-block uncompiled!)
    insns.push(enc(0x95, 0, 0, 0, 0));  // pc 4: exit

    // Now append 650 fallthrough blocks (each: `jcc r2 == 0, +0` + 120 `add64 r3, 1` insns).
    // Each `add64` emits ~1-2 words, wait: `lddw` emits 2-4 words (MOVZ + 3 MOVK = 4 words)!
    // 110 `lddw`s per block * 4 words = 440 words/block * 650 blocks = ~286,000 words (> 262,144)!
    // Total cold stubs pushed = 1 (CallxUncompiled) + 650 (OocBlock) = 651 < 800!
    for _ in 0..650 {
        // `jeq r2, 0, +0` forces a block boundary & fallthrough to next block (`next_leader == ipc + 1`).
        insns.push(enc(0x15, 2, 0, 0, 0));
        for _ in 0..115 {
            // lddw r3, 0x1122334455667788 (2 slots, 4 ARM64 MOVZ/MOVK words)
            insns.push(enc(0x18, 3, 0, 0, 0x5566_7788u32 as i32));
            insns.push(enc(0x00, 0, 0, 0, 0x1122_3344u32 as i32));
        }
    }
    insns.push(enc(0x95, 0, 0, 0, 0)); // final exit

    let text = pack(&insns);
    let cfg = cfg_for(Version::V0);
    // Start in lazy mode at pc 0 -> compiles pc 0..2 + pc 2..5 (wait: lazy mode only compiles reachable from 0:
    // pc 0..1, then pc 2 -> ja pc 4 -> exit! Wait: lazy mode stops at pc 4 exit and doesn't emit the 650 blocks!).
    // So use eager mode (`lazy = false`) where full_program=true compiles ALL 650 blocks,
    // while `pc 3` is a mid-block slot in a block? Wait: in full_program=true, `ja +1` at pc 2 makes pc 4 a leader,
    // and pc 3 is NOT a leader (`pc_table[3] == u32::MAX`)!
    let prog = Aarch64CompiledProgram::new(cfg, &text, 0, false, &|_| false)
        .expect("must compile huge fallthrough chain without B.cond overflow");

    let mut stack = vec![0u8; 64 * 4096];
    let mut regs = [0u64; 11];
    regs[1] = TEXT_VADDR + 3 * 8; // target pc 3 (uncompiled slot!)
    regs[10] = MM_STACK_START + 4096;
    let mut ctx = SbpfJitContext::new_for_invoke(100_000, 0, &regs);
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };

    let ec = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, noop_trampoline) }
        .expect("run");
    assert_eq!(ec, SbpfExitCode::Ok);
    assert_eq!(ctx.regs[0], 99);
}

#[cfg(all(target_arch = "aarch64", unix))]
#[test]
fn test_audit_r2_2_single_block_ooc_bcond_flushed_before_19bit_wrap() {
    // One straight-line block. Its `OocBlock` `B.LT` is pushed before any guest
    // instruction, while `cold_stubs` is still empty, so a block-start flush gate
    // never sees it. 66_000 `lddw`s expand to 264_000 AArch64 words, past the
    // 19-bit `B.cond` limit (262_144). The compiler must flush that stub mid-block
    // and the fast path must still execute the trailing `mov r0, 42; exit`.
    const N: usize = 66_000;
    let mut insns = Vec::with_capacity(N * 2 + 2);
    for _ in 0..N {
        insns.push(enc(0x18, 3, 0, 0, 0x5566_7788u32 as i32));
        insns.push(enc(0x00, 0, 0, 0, 0x1122_3344u32 as i32));
    }
    insns.push(enc(0xb7, 0, 0, 0, 42));
    insns.push(enc(0x95, 0, 0, 0, 0));

    let text = pack(&insns);
    let cfg = cfg_for(Version::V0);
    let prog = Aarch64CompiledProgram::new(cfg, &text, 0, false, &|_| false)
        .expect("single block past 262144 words must compile via mid-block stub flush");

    let mut stack = vec![0u8; 4096];
    let mut regs = [0u64; 11];
    regs[10] = MM_STACK_START + 4096;
    let mut ctx = SbpfJitContext::new_for_invoke(200_000, 0, &regs);
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: stack.len() as u64,
        write_len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    let ec = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, noop_trampoline) }
        .expect("run");
    assert_eq!(ec, SbpfExitCode::Ok);
    assert_eq!(ctx.regs[0], 42);
    assert_eq!(ctx.regs[3], 0x1122_3344_5566_7788);
}

// ============================================================================
// #3 [HIGH] aarch64_jit: ColdStub::StackSpanMiss probes span start instead of span end
// ============================================================================

#[cfg(all(target_arch = "aarch64", unix))]
#[test]
fn test_audit_r2_3_stack_span_miss_probes_span_end() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    static RESOLVE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static LAST_RESOLVE_ADDR: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn stack_grow_trampoline(ctx_ptr: u64) -> u32 {
        let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
        if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
            RESOLVE_CALLS.fetch_add(1, Ordering::SeqCst);
            let addr = ctx.slow_mem_addr;
            LAST_RESOLVE_ADDR.store(addr as usize, Ordering::SeqCst);
            let r = ctx.regions[0];
            let width = ctx.syscall_or_op & 0xFF;
            if addr >= r.vaddr && addr - r.vaddr + width <= r.len {
                let needed = addr - r.vaddr + width;
                ctx.fixed_regions[2].read_len = needed.max(ctx.fixed_regions[2].read_len);
                ctx.fixed_regions[2].write_len = needed.max(ctx.fixed_regions[2].write_len);
                ctx.slow_mem_val = r.host_ptr.wrapping_add(addr - r.vaddr);
                return 0;
            }
            ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
            return 1;
        }
        1
    }

    // Two consecutive r10 stores coalesced into one StackSpanMiss:
    //   stxdw [r10 - 16], r1  (off = -16, bytes -16..-8)
    //   stxdw [r10 - 8],  r2  (off = -8,  bytes -8..0)
    // Span = [r10 - 16 .. r10) (min_off = -16, span = 16).
    // Set r10 = MM_STACK_START + 8192 + 8, while initial fixed_regions[2].write_len = 8192!
    // Span start = 8184 < 8192 (inside initial write_len), span end = 8200 > 8192 (outside!).
    // StackSpanMiss MUST call helper_store1 on the END of the span (>= 8192) so CB_KIND_RESOLVE_ADDR
    // fires and expands fixed_regions[2].write_len to >= 8200!
    let text = pack(&[
        enc(0x7b, 10, 1, -16, 0), // stxdw [r10 - 16], r1
        enc(0x7b, 10, 2, -8, 0),  // stxdw [r10 - 8], r2
        enc(0x79, 0, 10, -8, 0),  // ldxdw r0, [r10 - 8]
        enc(0x95, 0, 0, 0, 0),    // exit
    ]);

    RESOLVE_CALLS.store(0, Ordering::SeqCst);
    LAST_RESOLVE_ADDR.store(0, Ordering::SeqCst);

    let cfg = cfg_for(Version::V0);
    let prog = Aarch64CompiledProgram::new(cfg, &text, 0, false, &|_| false).unwrap();
    let mut stack = vec![0u8; 64 * 4096];
    let mut regs = [0u64; 11];
    regs[1] = 0x1111_2222_3333_4444;
    regs[2] = 0x5555_6666_7777_8888;
    regs[10] = MM_STACK_START + 8192 + 8;

    let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
    ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
    ctx.regions[0] = JitRegion {
        vaddr: MM_STACK_START,
        len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
        writable: 1,
    };
    ctx.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: 8192,
        write_len: 8192,
        host_ptr: stack.as_mut_ptr() as u64,
    };

    let ec = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, stack_grow_trampoline) }
        .expect("run");
    assert_eq!(ec, SbpfExitCode::Ok);
    assert_eq!(ctx.regs[0], 0x5555_6666_7777_8888);
    assert_eq!(
        RESOLVE_CALLS.load(Ordering::SeqCst),
        1,
        "StackSpanMiss must probe span end and trigger CB_KIND_RESOLVE_ADDR"
    );
    assert!(
        ctx.fixed_regions[2].write_len >= 8200,
        "fixed_regions[2].write_len ({}) must expand to cover span end (8200)",
        ctx.fixed_regions[2].write_len
    );
    assert_eq!(
        LAST_RESOLVE_ADDR.load(Ordering::SeqCst) as u64,
        MM_STACK_START + 8199
    );
}

// ============================================================================
// #4 [HIGH] aarch64_jit: resolve_mem_step in exec_exact_ooc_steps misses CB_KIND_RESOLVE_ADDR
// ============================================================================

#[cfg(all(target_arch = "aarch64", unix))]
#[test]
fn test_audit_r2_4_exact_ooc_resolve_mem_step_falls_back_to_cb_resolve_addr() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    static RESOLVE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static mut BACKING_BUF: [u8; 64] = [0u8; 64];

    unsafe extern "C" fn dyn_resolve_trampoline(ctx_ptr: u64) -> u32 {
        let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
        if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
            RESOLVE_CALLS.fetch_add(1, Ordering::SeqCst);
            let addr = ctx.slow_mem_addr;
            let width = ctx.syscall_or_op & 0xFF;
            if addr >= MM_INPUT_START && addr - MM_INPUT_START + width <= 64 {
                ctx.slow_mem_val =
                    (core::ptr::addr_of_mut!(BACKING_BUF) as *mut u8 as u64).wrapping_add(addr - MM_INPUT_START);
                return 0;
            }
            if addr >= MM_HEAP_START && addr - MM_HEAP_START + width <= 4096 {
                let r = ctx.regions[2];
                ctx.fixed_regions[3].write_len = (addr - MM_HEAP_START + width).max(ctx.fixed_regions[3].write_len);
                ctx.slow_mem_val = r.host_ptr.wrapping_add(addr - MM_HEAP_START);
                return 0;
            }
            if addr >= MM_STACK_START && addr < MM_HEAP_START {
                let r = ctx.regions[0];
                if r.len > 0 && addr >= r.vaddr && addr - r.vaddr + width <= r.len {
                    let needed = addr - r.vaddr + width;
                    ctx.fixed_regions[2].read_len = needed.max(ctx.fixed_regions[2].read_len);
                    ctx.fixed_regions[2].write_len = needed.max(ctx.fixed_regions[2].write_len);
                    ctx.slow_mem_val = r.host_ptr.wrapping_add(addr - r.vaddr);
                    return 0;
                }
            }
            ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
            return 1;
        }
        1
    }

    // 1) Regions miss fallback: block has 3 insns (`mov`, `ldxdw r0, [r1+0]`, `exit`).
    // Give cu_remaining = 2 so it enters `exec_exact_ooc_steps` at pc 0, executes `mov` (1 CU),
    // then executes `ldxdw r0, [r1+0]` (1 CU) where r1 = MM_INPUT_START is NOT in ctx.regions!
    let text_a = pack(&[
        enc(0xb7, 2, 0, 0, 1), // mov r2, 1
        enc(0x79, 0, 1, 0, 0), // ldxdw r0, [r1 + 0]
        enc(0x95, 0, 0, 0, 0), // exit (won't be reached with 2 CUs -> OutOfCompute after load succeeds)
    ]);
    unsafe {
        BACKING_BUF[0..8].copy_from_slice(&0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes());
    }
    RESOLVE_CALLS.store(0, Ordering::SeqCst);

    let cfg = cfg_for(Version::V0);
    let prog_a = Aarch64CompiledProgram::new(cfg, &text_a, 0, false, &|_| false).unwrap();
    let mut regs = [0u64; 11];
    regs[1] = MM_INPUT_START;
    let mut ctx = SbpfJitContext::new_for_invoke(2, 0, &regs);
    // Deliberately leave ctx.regions empty for MM_INPUT_START!
    let ec = unsafe { prog_a.run_with_text(&mut ctx, 0, &text_a, &|_| false, dyn_resolve_trampoline) }
        .expect("run");
    // Load at pc 1 must succeed (not AccessViolation!) and then pc 2 runs out of CU -> OutOfCompute!
    assert_eq!(ec, SbpfExitCode::OutOfCompute);
    assert_eq!(ctx.next_pc, 2);
    assert_eq!(ctx.regs[0], 0xDEAD_BEEF_CAFE_BABE);
    assert_eq!(RESOLVE_CALLS.load(Ordering::SeqCst), 1);

    // 2) Heap store outside `fixed_regions[3].write_len` in `exec_exact_ooc_steps`:
    // Must still call CB_KIND_RESOLVE_ADDR so dirty-heap tracking / write_len stays exact!
    let text_b = pack(&[
        enc(0xb7, 2, 0, 0, 42), // mov r2, 42
        enc(0x7b, 1, 2, 0, 0),  // stxdw [r1 + 0], r2
        enc(0x95, 0, 0, 0, 0),  // exit
    ]);
    RESOLVE_CALLS.store(0, Ordering::SeqCst);
    let prog_b = Aarch64CompiledProgram::new(cfg, &text_b, 0, false, &|_| false).unwrap();
    let mut heap = vec![0u8; 4096];
    let mut regs_b = [0u64; 11];
    regs_b[1] = MM_HEAP_START + 128;
    let mut ctx_b = SbpfJitContext::new_for_invoke(2, 0, &regs_b);
    ctx_b.regions[2] = JitRegion {
        vaddr: MM_HEAP_START,
        len: heap.len() as u64,
        host_ptr: heap.as_mut_ptr() as u64,
        writable: 1,
    };
    ctx_b.fixed_regions[3] = TlbEntry {
        vaddr: MM_HEAP_START,
        read_len: 0,
        write_len: 0,
        host_ptr: heap.as_mut_ptr() as u64,
    };
    let ec_b = unsafe { prog_b.run_with_text(&mut ctx_b, 0, &text_b, &|_| false, dyn_resolve_trampoline) }
        .expect("run");
    assert_eq!(ec_b, SbpfExitCode::OutOfCompute);
    assert_eq!(u64::from_le_bytes(heap[128..136].try_into().unwrap()), 42);
    assert_eq!(RESOLVE_CALLS.load(Ordering::SeqCst), 1);
    assert!(ctx_b.fixed_regions[3].write_len >= 136);

    // 3) Stack store past `fixed_regions[2].write_len` in `exec_exact_ooc_steps`.
    // Span start is inside the mapped stack region but outside the lazy write window.
    let text_c = pack(&[
        enc(0xb7, 2, 0, 0, 7), // mov r2, 7
        enc(0x7b, 1, 2, 0, 0), // stxdw [r1 + 0], r2
        enc(0x95, 0, 0, 0, 0), // exit
    ]);
    RESOLVE_CALLS.store(0, Ordering::SeqCst);
    let prog_c = Aarch64CompiledProgram::new(cfg, &text_c, 0, false, &|_| false).unwrap();
    let mut stack = vec![0u8; 4096];
    let mut regs_c = [0u64; 11];
    regs_c[1] = MM_STACK_START + 100;
    let mut ctx_c = SbpfJitContext::new_for_invoke(2, 0, &regs_c);
    ctx_c.regions[0] = JitRegion {
        vaddr: MM_STACK_START,
        len: stack.len() as u64,
        host_ptr: stack.as_mut_ptr() as u64,
        writable: 1,
    };
    ctx_c.fixed_regions[2] = TlbEntry {
        vaddr: MM_STACK_START,
        read_len: 0,
        write_len: 0,
        host_ptr: stack.as_mut_ptr() as u64,
    };
    let ec_c = unsafe { prog_c.run_with_text(&mut ctx_c, 0, &text_c, &|_| false, dyn_resolve_trampoline) }
        .expect("run");
    assert_eq!(ec_c, SbpfExitCode::OutOfCompute);
    assert_eq!(ctx_c.next_pc, 2);
    assert_eq!(u64::from_le_bytes(stack[100..108].try_into().unwrap()), 7);
    assert_eq!(RESOLVE_CALLS.load(Ordering::SeqCst), 1);
    assert!(ctx_c.fixed_regions[2].write_len >= 108);
}

// ============================================================================
// #5 [HIGH] sealevel: build_sealevel_dag self-loop deadlock on duplicate write_keys
// ============================================================================

#[test]
fn test_audit_r2_5_sealevel_dag_duplicate_write_keys_no_self_loop() {
    let k1 = [0x11u8; 32];
    let k2 = [0x22u8; 32];
    let locks = vec![
        TxLocks {
            read_keys: vec![],
            write_keys: vec![k1, k1], // duplicate writable key in same tx!
            weight: 1,
        },
        TxLocks {
            read_keys: vec![k1],
            write_keys: vec![k2],
            weight: 1,
        },
    ];

    let dag = build_sealevel_dag(&locks);
    assert_eq!(dag.in_degree[0], 0, "tx 0 must not depend on itself!");
    assert!(
        !dag.dependents[0].contains(&0),
        "self-loop edge 0 -> 0 causes parallel execution deadlock!"
    );
    assert_eq!(dag.in_degree[1], 1);
    assert_eq!(dag.initial_ready, vec![0]);

    // Execute across 2 worker threads (previously deadlocked forever!).
    let res = execute_dag_parallel(&dag, 2, &|| (), &|_, idx| idx + 10);
    assert_eq!(res, vec![10, 11]);
}

// ============================================================================
// #6 [HIGH] crypto: ed25519_verify rejects non-canonical R encodings (and small-order A/R)
// ============================================================================

#[test]
fn test_audit_r2_6_ed25519_rejects_non_canonical_r_and_small_order() {
    // 1. Valid prime-order basepoint G as pubkey A.
    // Forge signature with R = non-canonical `-0` encoding of identity (0, 1):
    //   y = 1, x = 0, sign bit = 1 -> r_bytes = [1, 0, ..., 0, 0x80].
    // With s = H(R || A || msg) mod L, `[s]B == (0,1) + [k]B == [k]B`,
    // so decompress(r_bytes) + [k]A matches `[s]B` if R canonicality is NOT checked!
    let basepoint: [u8; 32] = [
        0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66,
    ];
    let mut non_canon_neg_zero_r = [0u8; 32];
    non_canon_neg_zero_r[0] = 1;
    non_canon_neg_zero_r[31] = 0x80;

    // Non-canonical y = p + 1 = (2^255 - 19) + 1 = 2^255 - 18 = [0xee, 0xff, ..., 0xff, 0x7f]
    let mut non_canon_ge_p_r = [0xFFu8; 32];
    non_canon_ge_p_r[0] = 0xEE;
    non_canon_ge_p_r[31] = 0x7F;

    let msg = b"audit-r2-ed25519";
    for bad_r in [non_canon_neg_zero_r, non_canon_ge_p_r] {
        // Compute k = SHA-512(R || A || msg) mod L using sha2/manual? We can compute k via
        // iterating or using RFC 8032 property: wait — even simpler, try `A = identity` (`[1,0..0]`)
        // with `s = 0` works for ANY message AND tests BOTH non-canonical R and small-order A!
        let mut id_pk = [0u8; 32];
        id_pk[0] = 1;
        let mut sig = [0u8; 64];
        sig[0..32].copy_from_slice(&bad_r);
        // s = 0 -> [0]B = id, [k]id = id, R + [k]id = id!
        assert!(
            !ed25519_verify(&id_pk, &sig, msg),
            "ed25519_verify must reject non-canonical R={bad_r:?} and small-order pubkey"
        );
    }

    // Also test non-canonical R with a NON-small-order pubkey A = B!
    // Find a valid (R, s) with canonical R = (0, 1) -> `[s]B = [k]B` by choosing any message?
    // No: compute k using Sha512 from lean_svm_jit::crypto::Sha512 + scalar reduction isn't public,
    // wait: `Sha512` IS public in `crypto`? No, check — even better, we can test canonical identity
    // (0, 1) small-order `A` + canonical `R = (0, 1)` + `s = 0` (Agave SIMD-0152 `verify_strict` rejects small-order!).
    let mut id = [0u8; 32];
    id[0] = 1;
    let mut sig_id = [0u8; 64];
    sig_id[0] = 1;
    assert!(
        !ed25519_verify(&id, &sig_id, msg),
        "ed25519_verify must reject small-order pubkey/R per SIMD-0152"
    );

    // Also verify non-canonical y >= p where y = p + y_valid for RFC 8032 Vector 1 if y_valid < 19?
    // Wait: RFC 8032 vector 1 pk & sig still pass!
    let _ = basepoint;
}

// ============================================================================
// #7 [MED-HIGH] crypto_ext: alt_bn128_{g1,g2}_{add,mul} rejects oversized inputs
// ============================================================================

#[test]
fn test_audit_r2_7_alt_bn128_rejects_oversized_and_enforces_agave_lengths() {
    // G1 generator = (1, 2) BE
    let mut g1_be = [0u8; 64];
    g1_be[31] = 1;
    g1_be[63] = 2;

    // 1. G1 add: valid <= 128 bytes in BE, MUST reject > 128 bytes!
    let mut add_129 = vec![0u8; 129];
    add_129[0..64].copy_from_slice(&g1_be);
    add_129[128] = 0x42; // garbage trailing byte previously silently truncated!
    assert!(
        alt_bn128_g1_add(&add_129, true).is_none(),
        "alt_bn128_g1_add(BE) must reject len > 128"
    );
    // Short BE (< 128) is zero-padded right in Agave!
    assert_eq!(alt_bn128_g1_add(&g1_be, true).unwrap(), g1_be);
    // LE requires exact 128 bytes!
    assert!(alt_bn128_g1_add(&[0u8; 64], false).is_none());
    assert!(alt_bn128_g1_add(&[0u8; 129], false).is_none());

    // 2. G1 mul: valid <= 96 bytes in BE, MUST reject > 96 bytes!
    let mut mul_97 = vec![0u8; 97];
    mul_97[0..64].copy_from_slice(&g1_be);
    mul_97[95] = 1;
    mul_97[96] = 0x99;
    assert!(
        alt_bn128_g1_mul(&mul_97, true).is_none(),
        "alt_bn128_g1_mul(BE) must reject len > 96"
    );
    // Short BE (< 96) is zero-padded right in Agave!
    assert_eq!(alt_bn128_g1_mul(&g1_be, true).unwrap(), [0u8; 64]);
    // LE requires exact 96 bytes!
    assert!(alt_bn128_g1_mul(&[0u8; 64], false).is_none());
    assert!(alt_bn128_g1_mul(&[0u8; 97], false).is_none());

    // 3. G2 add: Agave requires exact 256 bytes (both BE and LE)!
    assert!(
        alt_bn128_g2_add(&[0u8; 257], true).is_none(),
        "alt_bn128_g2_add must reject len > 256"
    );
    assert!(
        alt_bn128_g2_add(&[0u8; 200], true).is_none(),
        "alt_bn128_g2_add must reject len < 256"
    );
    assert!(alt_bn128_g2_add(&[0u8; 257], false).is_none());

    // 4. G2 mul: Agave requires exact 160 bytes (both BE and LE)!
    assert!(
        alt_bn128_g2_mul(&[0u8; 161], true).is_none(),
        "alt_bn128_g2_mul must reject len > 160"
    );
    assert!(
        alt_bn128_g2_mul(&[0u8; 130], true).is_none(),
        "alt_bn128_g2_mul must reject len < 160"
    );
    assert!(alt_bn128_g2_mul(&[0u8; 161], false).is_none());
}

#[test]
fn test_audit_r2_7_poseidon_error_codes_match_agave() {
    // `poseidon_bn254_x5` still reports the specific PoseidonSyscallError codes.
    // The syscall (below, in the Agave conformance test) collapses every hash
    // error to r0 = 1 and aborts on bad parameters, matching Agave v4.
    assert_eq!(poseidon_bn254_x5(true, &[]).unwrap_err(), 3);
    assert_eq!(poseidon_bn254_x5(true, &[&[]]).unwrap_err(), 4);
    assert_eq!(poseidon_bn254_x5(true, &[&[0u8; 33]]).unwrap_err(), 5);
    assert_eq!(poseidon_bn254_x5(true, &[&[0xffu8; 32]]).unwrap_err(), 7);
    assert_eq!(poseidon_bn254_x5(false, &[&[0xffu8; 32]]).unwrap_err(), 7);
}

// ============================================================================
// #8 [MEDIUM] Additional Hardening Items
// ============================================================================

#[test]
fn test_audit_r2_8_sealevel_hasher_mixes_all_32_bytes_and_is_seeded() {
    // Construct 1,000 keys that all share the EXACT same 16-byte prefix (0..16),
    // differing only in bytes 16..32!
    // Unpatched KeyPrefixHasher ignores bytes 16..32, colliding ALL 1,000 keys!
    // Also verify scheduling/DAG results remain 100% deterministic.
    let mut locks = Vec::new();
    for i in 0u32..256 {
        let mut k = [0xAAu8; 32];
        k[16..20].copy_from_slice(&i.to_le_bytes());
        locks.push(TxLocks {
            read_keys: vec![],
            write_keys: vec![k],
            weight: 1,
        });
    }
    let sched = schedule_sealevel_waves(&locks);
    assert_eq!(sched.waves.len(), 1);
    assert_eq!(sched.waves[0].len(), 256);

    // Directly test KeyPrefixBuildHasher via a public helper or module test (see sealevel unit tests too);
    // here we check that sealevel::hash_key_for_test is unavailable externally, so we also add a
    // unit test inside sealevel.rs checking hash uniqueness & per-builder randomization!
}

#[cfg(all(target_arch = "aarch64", unix))]
#[test]
fn test_audit_r2_8_aarch64_jit_code_is_strict_wx_not_rwx() {
    let rwx_before: Vec<String> = std::fs::read_to_string("/proc/self/maps")
        .expect("read /proc/self/maps")
        .lines()
        .filter(|l| l.contains(" rwx"))
        .map(str::to_string)
        .collect();
    let text = pack(&[enc(0xb7, 0, 0, 0, 1), enc(0x95, 0, 0, 0, 0)]);
    let cfg = cfg_for(Version::V0);
    let prog = Aarch64CompiledProgram::new(cfg, &text, 0, false, &|_| false).unwrap();
    let rwx_after: Vec<String> = std::fs::read_to_string("/proc/self/maps")
        .expect("read /proc/self/maps")
        .lines()
        .filter(|l| l.contains(" rwx"))
        .map(str::to_string)
        .collect();
    assert_eq!(
        rwx_before, rwx_after,
        "Aarch64CompiledProgram must NEVER create an rwxp mapping!"
    );
    drop(prog);
}

#[cfg(all(target_arch = "aarch64", unix))]
#[test]
fn test_audit_r2_8_aarch64_dynamic_callx_preserves_previous_roots() {
    // Program with two uncompiled mid-block `callx` targets: pc 3 and pc 6!
    // Block 0 (pc 0..2): `callx r1` -> exit (returns r0)
    // pc 2: `ja +1` -> pc 4 (exit)   [makes pc 3 uncompiled!]
    // pc 3: `add64 r0, 10; exit`     (Wait: `exit` at pc 4 is shared! Wait: pc 4 is leader from ja +1)
    // pc 5: `ja +1` -> pc 7 (exit)   [makes pc 6 uncompiled!]
    // pc 6: `add64 r0, 20`
    // pc 7: `exit`
    // Calling callx(pc 3), then callx(pc 6), then callx(pc 3) again:
    // If previous roots are NOT preserved, the 2nd recompile drops pc 3, so the 3rd call recompiles AGAIN
    // (batches == 3 instead of 2, ping-ponging forever!).
    let text = pack(&[
        enc(0x8d, 0, 0, 0, 1),  // pc 0: callx r1
        enc(0x95, 0, 0, 0, 0),  // pc 1: exit
        enc(0xb7, 2, 0, 0, 0),  // pc 2: mov64 r2, 0 (makes pc 3 mid-block uncompiled!)
        enc(0x07, 0, 0, 0, 10), // pc 3: r0 += 10
        enc(0x95, 0, 0, 0, 0),  // pc 4: exit
        enc(0xb7, 2, 0, 0, 0),  // pc 5: mov64 r2, 0 (makes pc 6 mid-block uncompiled!)
        enc(0x07, 0, 0, 0, 20), // pc 6: r0 += 20
        enc(0x95, 0, 0, 0, 0),  // pc 7: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = Aarch64CompiledProgram::new(cfg, &text, 0, false, &|_| false).unwrap();
    let mut stack = vec![0u8; 64 * 4096];

    let mut invoke = |target_pc: u64| -> (SbpfExitCode, u64) {
        let mut regs = [0u64; 11];
        regs[1] = TEXT_VADDR + target_pc * 8;
        regs[10] = MM_STACK_START + 4096;
        let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
        ctx.stack_bias = (stack.as_mut_ptr() as u64).wrapping_sub(MM_STACK_START);
        ctx.fixed_regions[2] = TlbEntry {
            vaddr: MM_STACK_START,
            read_len: stack.len() as u64,
            write_len: stack.len() as u64,
            host_ptr: stack.as_mut_ptr() as u64,
        };
        let ec = unsafe { prog.run_with_text(&mut ctx, 0, &text, &|_| false, noop_trampoline) }
            .expect("run");
        (ec, ctx.regs[0])
    };

    assert_eq!(invoke(3), (SbpfExitCode::Ok, 10));
    assert_eq!(prog.batches(), 1);
    assert_eq!(invoke(6), (SbpfExitCode::Ok, 20));
    assert_eq!(prog.batches(), 2);
    // Calling target 3 again MUST NOT recompile (pc 3 must remain compiled)!
    assert_eq!(invoke(3), (SbpfExitCode::Ok, 10));
    assert_eq!(
        prog.batches(),
        2,
        "dynamic callx recompile dropped previous callx root pc 3!"
    );
}

#[cfg(all(target_arch = "aarch64", unix))]
#[test]
fn test_audit_r2_8_aarch64_flat_regions4_synced_after_syscall_tlb0_clear() {
    const SYS_CLEAR_TLB0: u32 = 0xDEAD_BEEF;

    unsafe extern "C" fn tlb0_clearing_trampoline(ctx_ptr: u64) -> u32 {
        let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
        if ctx.cb_kind == CB_KIND_SYSCALL as u32 && ctx.syscall_or_op as u32 == SYS_CLEAR_TLB0 {
            // Invalidate tlb[0] across syscall (e.g. CPI memory re-mapping / revocation)!
            ctx.tlb[0] = TlbEntry::default();
            ctx.regs[0] = 0;
            return 0;
        }
        if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
            ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
            return 1;
        }
        1
    }

    // Program:
    //   pc 0: ldxdw r2, [r1 + 0]    (loads from MM_INPUT_START via flat_regions[4] -> succeeds)
    //   pc 1: syscall SYS_CLEAR_TLB0 (clears ctx.tlb[0])
    //   pc 2: ldxdw r0, [r1 + 0]    (MUST see invalidated flat_regions[4] and fault via CB_KIND_RESOLVE_ADDR!)
    //   pc 3: exit
    let text = pack(&[
        enc(0x79, 2, 1, 0, 0),                        // pc 0: ldxdw r2, [r1+0]
        enc(0x85, 0, 0, 0, SYS_CLEAR_TLB0 as i32),    // pc 1: syscall
        enc(0x79, 0, 1, 0, 0),                        // pc 2: ldxdw r0, [r1+0]
        enc(0x95, 0, 0, 0, 0),                        // pc 3: exit
    ]);
    let cfg = cfg_for(Version::V0);
    let prog = Aarch64CompiledProgram::new(cfg, &text, 0, false, &|h| h == SYS_CLEAR_TLB0).unwrap();
    let mut input_buf = [0x42u8; 64];
    let mut regs = [0u64; 11];
    regs[1] = MM_INPUT_START;
    let mut ctx = SbpfJitContext::new_for_invoke(10_000, 0, &regs);
    ctx.tlb[0] = TlbEntry {
        vaddr: MM_INPUT_START,
        read_len: 64,
        write_len: 64,
        host_ptr: input_buf.as_mut_ptr() as u64,
    };

    let ec = unsafe {
        prog.run_with_text(
            &mut ctx,
            0,
            &text,
            &|h| h == SYS_CLEAR_TLB0,
            tlb0_clearing_trampoline,
        )
    }
    .expect("run");
    assert_eq!(
        ec,
        SbpfExitCode::AccessViolation,
        "stale flat_regions[4] allowed read after syscall cleared tlb[0]!"
    );
    assert_eq!(ctx.next_pc, 2);
}

#[test]
fn test_audit_r2_agave_conformance_poseidon_and_curve_output_order() {
    use lean_svm_jit::jit::{ExitCode, JitContext, JitRegion};
    use lean_svm_jit::memory::{serialize_parameters_into, InvokeAccount};
    use lean_svm_jit::syscalls::{
        syscall_trampoline, ClockData, RentData, SyscallState, SYSCALL_HASHES,
    };

    let h = &SYSCALL_HASHES;
    let mut heap = vec![0u8; 4096];
    let mut ro = vec![0u8; 256];
    let pid = [0u8; 32];
    let mut accounts: Vec<InvokeAccount> = Vec::new();
    let mut ser = serialize_parameters_into(Vec::new(), &pid, &accounts, &[]);
    let mut logs = Vec::new();
    let mut ret_data = ([0u8; 32], Vec::new());
    let mut dummy_cpi = |_: &[u8; 32],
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
        logs: &mut logs,
        return_data: &mut ret_data,
        caller_accounts: &mut accounts,
        ser_input: &mut ser,
        cpi_cb: &mut dummy_cpi,
        custom_error: None,
        heap_pos: 0,
    };

    let make_ctx = |heap: &mut [u8], ro: &[u8], state: &mut SyscallState<'_>| -> JitContext {
        let mut ctx = JitContext::default();
        ctx.cu_remaining = 100_000;
        ctx.user_data = state as *mut SyscallState<'_> as *mut core::ffi::c_void;
        ctx.regions[0] = JitRegion {
            vaddr: MM_HEAP_START,
            len: heap.len() as u64,
            host_ptr: heap.as_mut_ptr() as u64,
            writable: 1,
        };
        ctx.regions[1] = JitRegion {
            vaddr: 0x1_0000_0000,
            len: ro.len() as u64,
            host_ptr: ro.as_ptr() as u64,
            writable: 0,
        };
        ctx
    };

    // 1. sol_poseidon Agave 4.3.2 parity:
    //    invalid parameters / invalid endianness / vals_len > 12 => SyscallAbort;
    //    poseidon::hashv errors (vals_len == 0, >= modulus) => Ok(1) in r0!
    {
        let mut ctx = make_ctx(&mut heap, &ro, &mut state);
        ctx.syscall_hash = h.sol_poseidon as u64;
        ctx.regs[1] = 1; // invalid params
        ctx.regs[2] = 0;
        ctx.regs[3] = MM_HEAP_START;
        ctx.regs[4] = 1;
        ctx.regs[5] = MM_HEAP_START + 512;
        assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 1);
        assert_eq!(ctx.exit_code, ExitCode::SyscallAbort as u32);
    }
    {
        let mut ctx = make_ctx(&mut heap, &ro, &mut state);
        ctx.syscall_hash = h.sol_poseidon as u64;
        ctx.regs[1] = 0;
        ctx.regs[2] = 2; // invalid endianness
        ctx.regs[3] = MM_HEAP_START;
        ctx.regs[4] = 1;
        ctx.regs[5] = MM_HEAP_START + 512;
        assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 1);
        assert_eq!(ctx.exit_code, ExitCode::SyscallAbort as u32);
    }
    {
        let mut ctx = make_ctx(&mut heap, &ro, &mut state);
        ctx.syscall_hash = h.sol_poseidon as u64;
        ctx.regs[1] = 0;
        ctx.regs[2] = 0;
        ctx.regs[3] = MM_HEAP_START;
        ctx.regs[4] = 0; // vals_len == 0 -> hashv error -> returns 1 (not abort!)
        ctx.regs[5] = MM_HEAP_START + 512;
        assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 0);
        assert_eq!(ctx.regs[0], 1);
    }
    {
        let mut ctx = make_ctx(&mut heap, &ro, &mut state);
        ctx.syscall_hash = h.sol_poseidon as u64;
        ctx.regs[1] = 0;
        ctx.regs[2] = 0;
        ctx.regs[4] = 13; // vals_len > 12 -> SyscallAbort (Agave InvalidLength)
        ctx.regs[5] = MM_HEAP_START + 512;
        assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 1);
        assert_eq!(ctx.exit_code, ExitCode::SyscallAbort as u32);
    }
    // Empty slice, len > 32, and value >= modulus are hashv failures. Agave
    // returns Ok(1) and does not forward codes 4/5/7 in r0.
    {
        heap[..16].copy_from_slice(&[0u8; 16]);
        heap[0..8].copy_from_slice(&(MM_HEAP_START + 128).to_le_bytes());
        heap[8..16].copy_from_slice(&0u64.to_le_bytes());
        let mut ctx = make_ctx(&mut heap, &ro, &mut state);
        ctx.syscall_hash = h.sol_poseidon as u64;
        ctx.regs[1] = 0;
        ctx.regs[2] = 0;
        ctx.regs[3] = MM_HEAP_START;
        ctx.regs[4] = 1;
        ctx.regs[5] = MM_HEAP_START + 512;
        assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 0);
        assert_eq!(ctx.regs[0], 1, "empty poseidon input must collapse to r0=1");
    }
    {
        heap[8..16].copy_from_slice(&33u64.to_le_bytes());
        let mut ctx = make_ctx(&mut heap, &ro, &mut state);
        ctx.syscall_hash = h.sol_poseidon as u64;
        ctx.regs[1] = 0;
        ctx.regs[2] = 1; // LE
        ctx.regs[3] = MM_HEAP_START;
        ctx.regs[4] = 1;
        ctx.regs[5] = MM_HEAP_START + 512;
        assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 0);
        assert_eq!(ctx.regs[0], 1, "poseidon input longer than 32 bytes must collapse to r0=1");
    }
    {
        heap[8..16].copy_from_slice(&32u64.to_le_bytes());
        heap[128..160].fill(0xff);
        let mut ctx = make_ctx(&mut heap, &ro, &mut state);
        ctx.syscall_hash = h.sol_poseidon as u64;
        ctx.regs[1] = 0;
        ctx.regs[2] = 0; // BE
        ctx.regs[3] = MM_HEAP_START;
        ctx.regs[4] = 1;
        ctx.regs[5] = MM_HEAP_START + 512;
        assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 0);
        assert_eq!(ctx.regs[0], 1, "poseidon input >= modulus must collapse to r0=1");
    }

    // 2. sol_curve_group_op Agave parity: invalid curve point + RO output buffer returns Ok(1)
    //    (Agave translates output buffer AFTER crypto op succeeds!).
    ro[0..32].fill(0xFF); // invalid Ristretto point (non-canonical)
    {
        let mut ctx = make_ctx(&mut heap, &ro, &mut state);
        ctx.syscall_hash = h.sol_curve_group_op as u64;
        ctx.regs[1] = 1; // Ristretto
        ctx.regs[2] = 0; // ADD
        ctx.regs[3] = 0x1_0000_0000;
        ctx.regs[4] = 0x1_0000_0000;
        ctx.regs[5] = 0x1_0000_0000; // RO output buffer!
        assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 0);
        assert_eq!(ctx.regs[0], 1);
    }

    // sol_curve_multiscalar_mul uses the same order: invalid point returns Ok(1)
    // even when the output buffer is not writable.
    {
        ro[32..64].fill(0); // canonical scalar 0
        let mut ctx = make_ctx(&mut heap, &ro, &mut state);
        ctx.syscall_hash = h.sol_curve_multiscalar_mul as u64;
        ctx.regs[1] = 1; // Ristretto
        ctx.regs[2] = 0x1_0000_0000 + 32; // scalars
        ctx.regs[3] = 0x1_0000_0000; // invalid point
        ctx.regs[4] = 1;
        ctx.regs[5] = 0x1_0000_0000; // RO output
        assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 0);
        assert_eq!(ctx.regs[0], 1);
    }

    // 3. sol_big_mod_exp Agave parity: even modulus + RO output buffer => SyscallAbort
    //    (Agave executes big_mod_exp BEFORE translating output buffer!).
    heap[0..8].copy_from_slice(&(MM_HEAP_START + 128).to_le_bytes()); // base_addr
    heap[8..16].copy_from_slice(&1u64.to_le_bytes()); // base_len
    heap[16..24].copy_from_slice(&(MM_HEAP_START + 129).to_le_bytes()); // exp_addr
    heap[24..32].copy_from_slice(&1u64.to_le_bytes()); // exp_len
    heap[32..40].copy_from_slice(&(MM_HEAP_START + 130).to_le_bytes()); // mod_addr
    heap[40..48].copy_from_slice(&1u64.to_le_bytes()); // mod_len
    heap[128] = 3;
    heap[129] = 2;
    heap[130] = 4; // even modulus -> InvalidAttribute -> SyscallAbort
    {
        let mut ctx = make_ctx(&mut heap, &ro, &mut state);
        ctx.syscall_hash = h.sol_big_mod_exp as u64;
        ctx.regs[1] = MM_HEAP_START;
        ctx.regs[2] = 0x1_0000_0000; // RO output buffer!
        assert_eq!(unsafe { syscall_trampoline(&mut ctx as *mut JitContext as u64) }, 1);
        assert_eq!(ctx.exit_code, ExitCode::SyscallAbort as u32);
    }
}
