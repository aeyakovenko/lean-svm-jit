//! Audit Round 20 P0 Regression Suite — Executable sBPF Reproduction & Parity Tests
//!
//! Every single theoretical runtime/consensus/sandbox bug found in Round 20 is verified
//! with an executable sBPF program comparing Eager JIT & Lazy JIT against an exact
//! reference sBPF interpreter (and Agave/SvmStepEquiv semantics):
//!
//! 1. CRITICAL-1: `preheader_zero_mask` vs `blk2_hot_entry` (Host OOB R/W sandbox escape).
//! 2. CRITICAL-2: Bypassed mid-window store clobbering `dirty_checks` slot (RCE bounds bypass).
//! 3. CRITICAL-3: `try_emit_lea_fusion` updating `vn_reg`/`const_reg_val` before
//!    `is_dead_rce_addr_def` elides `lea` (Pass 18E & Pass 17C guest register corruption).
//! 4. CRITICAL-4: `r10` & callee-saved register corruption on shrink-wrapped callees
//!    (Trigger A: `ResolveMemFault` resuming at interior leader; Trigger B: `callx` into
//!    interior leader of `PureLeaf` / `R6Only` / `PureLeafSuperblock`).
//! 5. CRITICAL-5: `find_fault_pc_in_block` codegen desync in BOTH Lazy and Eager
//!    (`PureLeafSuperblock`, single hot block with redundant `mov`, Lazy mode-0 block).
//! 6. HIGH-1: `LBL_CALL_REG_HELPER` consensus divergences (unaligned target, trap priority
//!    at max call depth, and `LDDW` second-slot target across Eager / Lazy / Adhoc).
//! 7. HIGH-2: `emit_block_body` Pattern `0b` (`!e.eager` bare `Jcc rel32 = 0`).
//! 8. MEDIUM-1: `run_with_text_profiled` failing to unbias `fr.saved_r10` when `use_host_r10`.
//! 9. MEDIUM-2: Pass 19D missing `t_exit` superblock-interior check, AND Pass 20C
//!    `cur_prev_rcx_r10` host heap R/W on Eager resume after `ResolveMemFault`.

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode,
    SbpfJitContext, TlbEntry, tlb_bucket,
};

const TEXT_VADDR: u64 = 0x1_0000_0000;
const MM_STACK_START: u64 = 0x2_0000_0000;
const MM_HEAP_START: u64 = 0x3_0000_0000;
const A1: u64 = 0x4_0000_0000;
const A2: u64 = 0x4_0010_0000;
const SLOW_VADDR: u64 = 0x4_0020_0000;

fn enc(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> u64 {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    u64::from_le_bytes(b)
}

fn enc_lddw(dst: u8, val: u64) -> [u64; 2] {
    [
        enc(0x18, dst, 0, 0, (val & 0xFFFF_FFFF) as u32 as i32),
        enc(0x00, 0, 0, 0, (val >> 32) as u32 as i32),
    ]
}

fn pack(insns: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 8);
    for &w in insns {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn default_cfg() -> SbpfCompileConfig {
    SbpfCompileConfig {
        version: Version::V0,
        text_vaddr: TEXT_VADDR,
        max_call_depth: 64,
        stack_frame_size: 4096,
        validate_on_compile: false,
    }
}

fn stack_len(cfg: SbpfCompileConfig) -> usize {
    cfg.stack_frame_size * cfg.max_call_depth
}

fn make_ctx(
    cfg: SbpfCompileConfig,
    cu: i64,
    mut regs: [u64; 11],
    stack: &mut [u8],
    a1: &mut [u8],
    a2: &mut [u8],
) -> SbpfJitContext {
    let stack_r10 = MM_STACK_START + cfg.stack_frame_size as u64;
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
            write_len: a1.len() as u64,
            host_ptr: a1.as_mut_ptr() as u64,
        };
    }
    if !a2.is_empty() {
        ctx.tlb[tlb_bucket(A2)] = TlbEntry {
            vaddr: A2,
            read_len: a2.len() as u64,
            write_len: a2.len() as u64,
            host_ptr: a2.as_mut_ptr() as u64,
        };
    }
    ctx
}

unsafe extern "C" fn fail_on_miss_trampoline(ctx_ptr: u64) -> u32 {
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

struct SlowMemTable {
    regions: Vec<(u64, *mut u8, usize, bool)>,
}

unsafe extern "C" fn cow_slow_mem_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        return 1;
    }
    if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        let tbl = &*(ctx.user_data as *const SlowMemTable);
        let addr = ctx.slow_mem_addr;
        let is_store = ((ctx.syscall_or_op >> 8) & 1) != 0;
        let width = (ctx.syscall_or_op & 0xFF) as usize;
        for &(base, ptr, len, writable) in &tbl.regions {
            if addr >= base && addr.saturating_sub(base) + (width as u64) <= (len as u64) {
                if is_store && !writable {
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return 1;
                }
                let off = (addr - base) as usize;
                let p = ptr.add(off);
                if is_store {
                    let v = ctx.slow_mem_val.to_le_bytes();
                    std::ptr::copy_nonoverlapping(v.as_ptr(), p, width);
                } else {
                    let mut v = [0u8; 8];
                    std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), width);
                    ctx.slow_mem_val = u64::from_le_bytes(v);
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
// Minimal Exact sBPF V0 Reference Interpreter (matching Agave / SvmStepEquiv)
// ============================================================================

#[derive(Debug, Clone)]
struct InterpResult {
    exit_code: SbpfExitCode,
    regs: [u64; 11],
    cu_remaining: i64,
    next_pc: u64,
}

fn interp_run(
    cfg: SbpfCompileConfig,
    text: &[u8],
    start_pc: usize,
    cu_budget: i64,
    mut regs: [u64; 11],
    regions: &mut [(u64, Vec<u8>, bool)],
    lookup_internal: &dyn Fn(u32) -> Option<usize>,
) -> InterpResult {
    let num_slots = text.len() / 8;
    // Mark LDDW second slots (identical to LeanSvmJit/SvmStepEquiv prog.insns[pc] == None).
    let mut is_lddw_hi = vec![false; num_slots];
    {
        let mut p = 0;
        while p < num_slots {
            if text[p * 8] == 0x18 && p + 1 < num_slots {
                is_lddw_hi[p + 1] = true;
                p += 2;
            } else {
                p += 1;
            }
        }
    }

    let mut pc = start_pc;
    let mut cu = cu_budget;
    let mut frames: Vec<([u64; 5], usize)> = Vec::new();
    regs[10] = MM_STACK_START + cfg.stack_frame_size as u64;

    let read_mem = |regions: &[(u64, Vec<u8>, bool)], addr: u64, w: usize| -> Option<u64> {
        for (base, data, _) in regions {
            if addr >= *base && addr.saturating_sub(*base) + (w as u64) <= (data.len() as u64) {
                let off = (addr - *base) as usize;
                let mut buf = [0u8; 8];
                buf[..w].copy_from_slice(&data[off..off + w]);
                return Some(u64::from_le_bytes(buf));
            }
        }
        None
    };
    let write_mem = |regions: &mut [(u64, Vec<u8>, bool)], addr: u64, w: usize, val: u64| -> bool {
        for (base, data, writable) in regions {
            if addr >= *base && addr.saturating_sub(*base) + (w as u64) <= (data.len() as u64) {
                if !*writable {
                    return false;
                }
                let off = (addr - *base) as usize;
                let bytes = val.to_le_bytes();
                data[off..off + w].copy_from_slice(&bytes[..w]);
                return true;
            }
        }
        false
    };

    loop {
        if cu <= 0 {
            return InterpResult { exit_code: SbpfExitCode::OutOfCompute, regs, cu_remaining: cu, next_pc: pc as u64 };
        }
        if pc >= num_slots {
            cu -= 1;
            return InterpResult { exit_code: SbpfExitCode::ExecutionOverrun, regs, cu_remaining: cu, next_pc: pc as u64 };
        }
        cu -= 1;
        let off = pc * 8;
        let opc = text[off];
        let dst = (text[off + 1] & 0x0F) as usize;
        let src = (text[off + 1] >> 4) as usize;
        let o16 = i16::from_le_bytes([text[off + 2], text[off + 3]]);
        let imm_s = i32::from_le_bytes(text[off + 4..off + 8].try_into().unwrap());
        let imm_u = imm_s as u32;
        let imm64 = imm_s as i64 as u64;

        match opc {
            0x18 => {
                if pc + 1 >= num_slots {
                    return InterpResult { exit_code: SbpfExitCode::ExecutionOverrun, regs, cu_remaining: cu, next_pc: pc as u64 };
                }
                let hi = u32::from_le_bytes(text[(pc + 1) * 8 + 4..(pc + 1) * 8 + 8].try_into().unwrap());
                regs[dst] = (imm_u as u64) | ((hi as u64) << 32);
                pc += 2;
            }
            // ALU64
            0x07 => { regs[dst] = regs[dst].wrapping_add(imm64); pc += 1; }
            0x0f => { regs[dst] = regs[dst].wrapping_add(regs[src]); pc += 1; }
            0x17 => { regs[dst] = regs[dst].wrapping_sub(imm64); pc += 1; }
            0x1f => { regs[dst] = regs[dst].wrapping_sub(regs[src]); pc += 1; }
            0x57 => { regs[dst] &= imm64; pc += 1; }
            0x67 => { regs[dst] = regs[dst].wrapping_shl(imm_u & 63); pc += 1; }
            0x77 => { regs[dst] = regs[dst].wrapping_shr(imm_u & 63); pc += 1; }
            0xb7 => { regs[dst] = imm64; pc += 1; }
            0xbf => { regs[dst] = regs[src]; pc += 1; }
            // ALU32
            0x04 => { regs[dst] = (regs[dst] as u32).wrapping_add(imm_u) as i32 as i64 as u64; pc += 1; }
            0xb4 => { regs[dst] = imm_u as u64; pc += 1; }
            0x37 => {
                if imm64 == 0 {
                    return InterpResult { exit_code: SbpfExitCode::DivideByZero, regs, cu_remaining: cu, next_pc: pc as u64 };
                }
                regs[dst] /= imm64;
                pc += 1;
            }
            0x3f => {
                if regs[src] == 0 {
                    return InterpResult { exit_code: SbpfExitCode::DivideByZero, regs, cu_remaining: cu, next_pc: pc as u64 };
                }
                regs[dst] /= regs[src];
                pc += 1;
            }
            // LDX
            0x71 | 0x69 | 0x61 | 0x79 => {
                let w = match opc { 0x71 => 1, 0x69 => 2, 0x61 => 4, _ => 8 };
                let addr = regs[src].wrapping_add(o16 as i64 as u64);
                match read_mem(regions, addr, w) {
                    Some(v) => { regs[dst] = v; pc += 1; }
                    None => return InterpResult { exit_code: SbpfExitCode::AccessViolation, regs, cu_remaining: cu, next_pc: pc as u64 },
                }
            }
            // STX
            0x73 | 0x6b | 0x63 | 0x7b => {
                let w = match opc { 0x73 => 1, 0x6b => 2, 0x63 => 4, _ => 8 };
                let addr = regs[dst].wrapping_add(o16 as i64 as u64);
                if !write_mem(regions, addr, w, regs[src]) {
                    return InterpResult { exit_code: SbpfExitCode::AccessViolation, regs, cu_remaining: cu, next_pc: pc as u64 };
                }
                pc += 1;
            }
            // ST_IMM
            0x72 | 0x6a | 0x62 | 0x7a => {
                let w = match opc { 0x72 => 1, 0x6a => 2, 0x62 => 4, _ => 8 };
                let addr = regs[dst].wrapping_add(o16 as i64 as u64);
                if !write_mem(regions, addr, w, imm64) {
                    return InterpResult { exit_code: SbpfExitCode::AccessViolation, regs, cu_remaining: cu, next_pc: pc as u64 };
                }
                pc += 1;
            }
            // Jumps
            0x05 => { pc = ((pc as isize) + 1 + (o16 as isize)) as usize; }
            0x15 | 0x1d | 0x25 | 0x2d | 0x35 | 0x3d | 0x55 | 0x5d | 0xa5 | 0xad | 0xb5 | 0xbd => {
                let rhs = if (opc & 0x08) != 0 { regs[src] } else { imm64 };
                let lhs = regs[dst];
                let taken = match opc >> 4 {
                    0x1 => lhs == rhs,
                    0x2 => lhs > rhs,
                    0x3 => lhs >= rhs,
                    0x5 => lhs != rhs,
                    0xa => lhs < rhs,
                    0xb => lhs <= rhs,
                    _ => unreachable!(),
                };
                if taken {
                    pc = ((pc as isize) + 1 + (o16 as isize)) as usize;
                } else {
                    pc += 1;
                }
            }
            // CALL internal (relative when src==1 or via lookup_internal)
            0x85 => {
                let tgt = if src == 1 {
                    let t = (pc as isize) + 1 + (imm_s as isize);
                    if t >= 0 && (t as usize) < num_slots { Some(t as usize) } else { None }
                } else {
                    lookup_internal(imm_u)
                };
                let Some(t) = tgt else {
                    return InterpResult { exit_code: SbpfExitCode::CallOutsideTextSegment, regs, cu_remaining: cu, next_pc: pc as u64 };
                };
                if frames.len() + 1 >= cfg.max_call_depth {
                    return InterpResult { exit_code: SbpfExitCode::CallDepthExceeded, regs, cu_remaining: cu, next_pc: pc as u64 };
                }
                frames.push(([regs[6], regs[7], regs[8], regs[9], regs[10]], pc + 1));
                regs[10] = regs[10].wrapping_add(cfg.stack_frame_size as u64);
                pc = t;
            }
            // CALLX (exact SvmStepEquiv.lean:1142-1158 semantics!)
            0x8d => {
                let target_reg = (imm_u & 0x0F) as usize;
                let vaddr = regs[target_reg];
                if vaddr < cfg.text_vaddr {
                    return InterpResult { exit_code: SbpfExitCode::CallOutsideTextSegment, regs, cu_remaining: cu, next_pc: pc as u64 };
                }
                let diff = vaddr - cfg.text_vaddr;
                if (diff & 7) != 0 {
                    return InterpResult { exit_code: SbpfExitCode::CallOutsideTextSegment, regs, cu_remaining: cu, next_pc: pc as u64 };
                }
                let t = (diff >> 3) as usize;
                if t >= num_slots || is_lddw_hi[t] {
                    return InterpResult { exit_code: SbpfExitCode::CallOutsideTextSegment, regs, cu_remaining: cu, next_pc: pc as u64 };
                }
                if frames.len() + 1 >= cfg.max_call_depth {
                    return InterpResult { exit_code: SbpfExitCode::CallDepthExceeded, regs, cu_remaining: cu, next_pc: pc as u64 };
                }
                frames.push(([regs[6], regs[7], regs[8], regs[9], regs[10]], pc + 1));
                regs[10] = regs[10].wrapping_add(cfg.stack_frame_size as u64);
                pc = t;
            }
            // EXIT
            0x95 | 0x9d => {
                if let Some((saved, ret_pc)) = frames.pop() {
                    regs[6] = saved[0];
                    regs[7] = saved[1];
                    regs[8] = saved[2];
                    regs[9] = saved[3];
                    regs[10] = saved[4];
                    pc = ret_pc;
                } else {
                    return InterpResult { exit_code: SbpfExitCode::Ok, regs, cu_remaining: cu, next_pc: pc as u64 };
                }
            }
            other => panic!("interp_run: unsupported opcode 0x{other:02x} at pc={pc}"),
        }
    }
}

// ============================================================================
// CRITICAL-1: `preheader_zero_mask` vs `blk2_hot_entry` (Host OOB Read Escape)
// ============================================================================
#[test]
fn repro_critical1_preheader_zero_mask_blk2_hot_entry() {
    let cfg = default_cfg();
    // Rotated 2-block loop (`inverted_latch_exit`) with `blk2_hot_entry == true`:
    //   pc 0:  jeq r5, 1, +8      -> pc 9 (blk2 = `ja -7` -> pc 3!)
    //   pc 1:  mov r4, 0          (sets cur_prev_zero_mask bit 4!)
    //   pc 2:  mov r0, 0          (falls through to start_pc = 3)
    //   pc 3:  mov r6, r1         <- loop header (ONLY 1 branch pred: pc 9 -> multi_branch_targets[3]=false!)
    //   pc 4:  add r6, r4
    //   pc 5:  ldxb r7, [r6 + 0]  <- accesses [r1 + r4]!
    //   pc 6:  add r0, r7
    //   pc 7:  add r4, 1
    //   pc 8:  jge r4, r3, +1     -> pc 10 (inverted latch exit)
    //   pc 9:  ja -7              -> pc 3 (blk2_hot_entry targeted by pc 0!)
    //   pc 10: exit
    let text = pack(&[
        enc(0x15, 5, 0, 8, 1),   // pc 0: jeq r5, 1, +8 -> pc 9
        enc(0xb7, 4, 0, 0, 0),   // pc 1: mov r4, 0
        enc(0xb7, 0, 0, 0, 0),   // pc 2: mov r0, 0
        enc(0xbf, 6, 1, 0, 0),   // pc 3: mov r6, r1
        enc(0x0f, 6, 4, 0, 0),   // pc 4: add r6, r4
        enc(0x71, 7, 6, 0, 0),   // pc 5: ldxb r7, [r6+0]
        enc(0x0f, 0, 7, 0, 0),   // pc 6: add r0, r7
        enc(0x07, 4, 0, 0, 1),   // pc 7: add r4, 1
        enc(0x3d, 4, 3, 1, 0),   // pc 8: jge r4, r3, +1 -> pc 10
        enc(0x05, 0, 0, -7, 0),  // pc 9: ja -7 -> pc 3
        enc(0x95, 0, 0, 0, 0),   // pc 10: exit
    ]);

    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    // Backing host buffer: guest A1 is ONLY 64 bytes (`backing[0..64]`), while host canary 0xAB
    // sits 64 KiB out-of-bounds at `backing[0x10000]`!
    let mut backing = vec![0u8; 0x10040];
    backing[0x10000] = 0xAB;

    let mut regs = [0u64; 11];
    regs[1] = A1;
    regs[3] = 0x10001; // bound = 0x10001
    regs[4] = 0x10000; // non-zero IV = 0x10000 -> N = 1 iteration, reads OOB [A1 + 0x10000]!
    regs[5] = 1;       // jump directly to pc 9 (`blk2_hot_entry`), bypassing `mov r4, 0`!

    let mut interp_regions = vec![
        (MM_STACK_START, vec![0u8; stack_len(cfg)], true),
        (A1, backing[..64].to_vec(), true),
    ];
    let iref = interp_run(cfg, &text, 0, 10_000, regs, &mut interp_regions, &|_| None);
    assert_eq!(iref.exit_code, SbpfExitCode::AccessViolation);

    let mut stack_e = vec![0u8; stack_len(cfg)];
    let mut ctx_e = make_ctx(cfg, 10_000, regs, &mut stack_e, &mut backing[..64], &mut []);
    let rc_e = unsafe { eager.run_with_text(&mut ctx_e, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

    let mut stack_l = vec![0u8; stack_len(cfg)];
    let mut ctx_l = make_ctx(cfg, 10_000, regs, &mut stack_l, &mut backing[..64], &mut []);
    let rc_l = unsafe { lazy.run_with_text(&mut ctx_l, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

    assert_eq!(
        rc_e, iref.exit_code,
        "CRITICAL-1 Eager host OOB sandbox escape! got rc={rc_e:?} r0=0x{:x} (canary=0xAB), expected AccessViolation",
        ctx_e.regs[0]
    );
    assert_eq!(ctx_e.cu_remaining, iref.cu_remaining, "CRITICAL-1 Eager CU mismatch");
    assert_eq!(rc_l, iref.exit_code, "CRITICAL-1 Lazy mismatch");
    assert_eq!(ctx_l.cu_remaining, iref.cu_remaining, "CRITICAL-1 Lazy CU mismatch");
}

// ============================================================================
// CRITICAL-2: Bypassed Mid-Window Store Clobbering `dirty_checks` Slot
// ============================================================================
#[test]
fn repro_critical2_rce_bypass_store_clobbers_dirty_checks() {
    let cfg = default_cfg();
    //   pc 0: stxdw [r10 - 16], r1   <- records vn_stack(-16) = r1 with in_win = false
    //   pc 1: mov r5, 0              <- zero value to overwrite [r10 - 16] with
    //   pc 2: ldxdw r2, [r1 + 0]     <- starts 1-base RCE window on r1; loads r2 = vm_r10 - 16
    //   pc 3: stxdw [r2 + 0], r5     <- BYPASSED store! Overwrites [r10 - 16] = 0!
    //                                   Before fix: only marks vn_stack dirty (in_win=false)!
    //   pc 4: ldxdw r6, [r10 - 16]   <- schedules PREHEADER dirty_check([r10-16] == r1), aliases r6 -> r1!
    //   pc 5: ldxdw r7, [r6 + 0]     <- reads [r6 + 0] = [0 + 0] -> MUST AccessViolation!
    //                                   Before fix: reads RCE [rax + 0] = [r1 + 0] without trapping!
    //   pc 6: mov r0, r7
    //   pc 7: exit
    let text = pack(&[
        enc(0x7b, 10, 1, -16, 0), // pc 0
        enc(0xb7, 5, 0, 0, 0),    // pc 1
        enc(0x79, 2, 1, 0, 0),    // pc 2
        enc(0x7b, 2, 5, 0, 0),    // pc 3
        enc(0x79, 6, 10, -16, 0), // pc 4
        enc(0x79, 7, 6, 0, 0),    // pc 5
        enc(0xbf, 0, 7, 0, 0),    // pc 6
        enc(0x95, 0, 0, 0, 0),    // pc 7
    ]);

    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    let target_slot_vaddr = MM_STACK_START + (cfg.stack_frame_size as u64) - 16;
    let mut a1 = vec![0u8; 64];
    a1[0..8].copy_from_slice(&target_slot_vaddr.to_le_bytes());

    let mut regs = [0u64; 11];
    regs[1] = A1;

    let mut interp_regions = vec![
        (MM_STACK_START, vec![0u8; stack_len(cfg)], true),
        (A1, a1.clone(), true),
    ];
    let iref = interp_run(cfg, &text, 0, 10_000, regs, &mut interp_regions, &|_| None);
    assert_eq!(iref.exit_code, SbpfExitCode::AccessViolation);
    assert_eq!(iref.next_pc, 5);

    let mut stack_e = vec![0u8; stack_len(cfg)];
    let mut a1_e = a1.clone();
    let mut ctx_e = make_ctx(cfg, 10_000, regs, &mut stack_e, &mut a1_e, &mut []);
    let rc_e = unsafe { eager.run_with_text(&mut ctx_e, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

    let mut stack_l = vec![0u8; stack_len(cfg)];
    let mut a1_l = a1.clone();
    let mut ctx_l = make_ctx(cfg, 10_000, regs, &mut stack_l, &mut a1_l, &mut []);
    let rc_l = unsafe { lazy.run_with_text(&mut ctx_l, 0, &text, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

    assert_eq!(
        rc_e, iref.exit_code,
        "CRITICAL-2 Eager RCE bounds-check bypass! got rc={rc_e:?} r0=0x{:x}, expected AccessViolation at pc=5",
        ctx_e.regs[0]
    );
    assert_eq!(ctx_e.next_pc, iref.next_pc, "CRITICAL-2 Eager fault_pc mismatch");
    assert_eq!(ctx_e.cu_remaining, iref.cu_remaining, "CRITICAL-2 Eager CU mismatch");
    assert_eq!(rc_l, iref.exit_code, "CRITICAL-2 Lazy mismatch");
    assert_eq!(ctx_l.cu_remaining, iref.cu_remaining, "CRITICAL-2 Lazy CU mismatch");
}

// ============================================================================
// CRITICAL-3: `try_emit_lea_fusion` Updates `vn_reg`/`const_reg_val` Before
//             `is_dead_rce_addr_def` Elides `lea` (Pass 18E & Pass 17C)
// ============================================================================
#[test]
fn repro_critical3_lea_fusion_dead_addr_def_vn_and_const() {
    let cfg = default_cfg();

    // Variant A (Pass 18E `mov r4, r3` elided because `vn_reg[4]` was updated to `vn(r1)+8`
    // even though `lea r4, [r1+8]` was elided by `is_dead_rce_addr_def`!):
    // Need `superblock_total_k > 0`: prepend a forward `jeq r5, 99, +exit` so blocks merge into a superblock!
    let lddw_dead = enc_lddw(4, 0xDEAD_BEEF_CAFE_BABEu64);
    let text_a = pack(&[
        enc(0x15, 5, 0, 12, 99), // pc 0: jeq r5, 99, +12 -> pc 13 (forms superblock!)
        enc(0xbf, 3, 1, 0, 0),   // pc 1: mov r3, r1
        enc(0x07, 3, 0, 0, 8),   // pc 2: add r3, 8          -> vn_reg[3] = vn(r1) + 8
        lddw_dead[0],            // pc 3: lddw r4, 0xDEADBEEFCAFEBABE
        lddw_dead[1],            // pc 4
        enc(0x79, 8, 1, 0, 0),   // pc 5: ldxdw r8, [r1+0]   -> starts RCE window on r1!
        enc(0xbf, 4, 1, 0, 0),   // pc 6: mov r4, r1         \ Pattern D LEA fusion + is_dead_rce_addr_def!
        enc(0x07, 4, 0, 0, 8),   // pc 7: add r4, 8          / elides lea, BUT sets vn_reg[4] = vn(r1)+8!
        enc(0x79, 2, 4, 0, 0),   // pc 8: ldxdw r2, [r4+0]   -> RCE reads [rax+8]
        enc(0xbf, 4, 3, 0, 0),   // pc 9: mov r4, r3         -> Pass 18E sees vn[4]==vn[3] and ELIDES mov!
        enc(0x79, 9, 1, 16, 0),  // pc 10: ldxdw r9, [r1+16] -> extends RCE window past pc 9
        enc(0xbf, 0, 4, 0, 0),   // pc 11: mov r0, r4
        enc(0x95, 0, 0, 0, 0),   // pc 12: exit
        enc(0xb7, 0, 0, 0, 0),   // pc 13: mov r0, 0
        enc(0x95, 0, 0, 0, 0),   // pc 14: exit
    ]);

    let eager_a = SbpfCompiledProgram::compile_with_mode(cfg, &text_a, 0, false, &|_| false, &|_| None).unwrap();
    let lazy_a = SbpfCompiledProgram::compile_with_mode(cfg, &text_a, 0, true, &|_| false, &|_| None).unwrap();

    let mut a1 = vec![0x11u8; 64];
    let mut regs = [0u64; 11];
    regs[1] = A1;

    let mut interp_regions = vec![
        (MM_STACK_START, vec![0u8; stack_len(cfg)], true),
        (A1, a1.clone(), true),
    ];
    let iref_a = interp_run(cfg, &text_a, 0, 10_000, regs, &mut interp_regions, &|_| None);
    assert_eq!(iref_a.exit_code, SbpfExitCode::Ok);
    assert_eq!(iref_a.regs[0], A1 + 8);

    let mut stack_e = vec![0u8; stack_len(cfg)];
    let mut ctx_e = make_ctx(cfg, 10_000, regs, &mut stack_e, &mut a1, &mut []);
    let rc_e = unsafe { eager_a.run_with_text(&mut ctx_e, 0, &text_a, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

    let mut stack_l = vec![0u8; stack_len(cfg)];
    let mut ctx_l = make_ctx(cfg, 10_000, regs, &mut stack_l, &mut a1, &mut []);
    let rc_l = unsafe { lazy_a.run_with_text(&mut ctx_l, 0, &text_a, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

    assert_eq!(rc_e, SbpfExitCode::Ok);
    assert_eq!(
        ctx_e.regs[0], iref_a.regs[0],
        "CRITICAL-3A Eager guest register corruption! r0=0x{:x}, expected 0x{:x} (r1+8)",
        ctx_e.regs[0], iref_a.regs[0]
    );
    assert_eq!(ctx_e.cu_remaining, iref_a.cu_remaining);
    assert_eq!(rc_l, SbpfExitCode::Ok);
    assert_eq!(ctx_l.regs[0], iref_a.regs[0]);

    // Variant B (Pass 17C `const_reg_val` elision of `lddw r4, A1 + 8`):
    let lddw_a1 = enc_lddw(1, A1);
    let lddw_a1_p8 = enc_lddw(4, A1 + 8);
    let text_b = pack(&[
        enc(0x15, 5, 0, 12, 99), // pc 0: jeq r5, 99, +12 -> pc 13 (forms superblock)
        lddw_a1[0],              // pc 1: lddw r1, A1        -> const_reg_val[1] = Some(A1)
        lddw_a1[1],              // pc 2
        enc(0xb7, 4, 0, 0, 0x1234), // pc 3: mov r4, 0x1234
        enc(0x79, 8, 1, 0, 0),   // pc 4: ldxdw r8, [r1+0]   -> starts RCE window on r1
        enc(0xbf, 4, 1, 0, 0),   // pc 5: mov r4, r1         \ elides lea, BUT sets const_reg_val[4]=Some(A1+8)!
        enc(0x07, 4, 0, 0, 8),   // pc 6: add r4, 8          /
        enc(0x79, 2, 4, 0, 0),   // pc 7: ldxdw r2, [r4+0]
        lddw_a1_p8[0],           // pc 8: lddw r4, A1+8      -> Pass 17C sees prev_const==Some(A1+8) and ELIDES lddw!
        lddw_a1_p8[1],           // pc 9
        enc(0x79, 9, 1, 16, 0),  // pc 10: ldxdw r9, [r1+16]
        enc(0xbf, 0, 4, 0, 0),   // pc 11: mov r0, r4
        enc(0x95, 0, 0, 0, 0),   // pc 12: exit
        enc(0xb7, 0, 0, 0, 0),   // pc 13: mov r0, 0
        enc(0x95, 0, 0, 0, 0),   // pc 14: exit
    ]);

    let eager_b = SbpfCompiledProgram::compile_with_mode(cfg, &text_b, 0, false, &|_| false, &|_| None).unwrap();
    let mut interp_regions_b = vec![
        (MM_STACK_START, vec![0u8; stack_len(cfg)], true),
        (A1, a1.clone(), true),
    ];
    let iref_b = interp_run(cfg, &text_b, 0, 10_000, [0u64; 11], &mut interp_regions_b, &|_| None);
    assert_eq!(iref_b.exit_code, SbpfExitCode::Ok);
    assert_eq!(iref_b.regs[0], A1 + 8);

    let mut stack_eb = vec![0u8; stack_len(cfg)];
    let mut ctx_eb = make_ctx(cfg, 10_000, [0u64; 11], &mut stack_eb, &mut a1, &mut []);
    let rc_eb = unsafe { eager_b.run_with_text(&mut ctx_eb, 0, &text_b, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

    assert_eq!(rc_eb, SbpfExitCode::Ok);
    assert_eq!(
        ctx_eb.regs[0], iref_b.regs[0],
        "CRITICAL-3B Eager Pass 17C const-elision corruption! r0=0x{:x}, expected 0x{:x}",
        ctx_eb.regs[0], iref_b.regs[0]
    );
}

// ============================================================================
// CRITICAL-4: `r10` & Callee-Saved Register Corruption on Shrink-Wrapped Callees
// ============================================================================
#[test]
fn repro_critical4_shrink_wrapped_callee_r10_corruption() {
    let cfg = default_cfg();
    let callee_hash: u32 = 0x1122_3344;

    // Trigger A: Multi-block `PureLeaf` callee hitting valid slow-path `ResolveMemFault`
    // where `fault_pc + 1` is an interior block leader!
    // Caller (pc 0..=4):
    //   pc 0: st_imm64 [r10 - 8], 0x12345678
    //   pc 1: call callee (pc 5)
    //   pc 2: ldxdw r2, [r10 - 8]  <- MUST read 0x12345678! If r10 corrupted by +4096, reads 0!
    //   pc 3: add r0, r2
    //   pc 4: exit
    // Multi-block PureLeaf callee (pc 5..=9):
    //   pc 5: jeq r3, 1, +2        -> pc 8 (makes pc 8 an interior block leader!)
    //   pc 6: mov r0, 10
    //   pc 7: ldxdw r4, [r1 + 0]   <- r1 = SLOW_VADDR -> triggers ResolveMemFault! fault_pc+1 == 8!
    //   pc 8: add r0, r4           <- interior block leader (PureLeaf exit does NOT unbump r10!)
    //   pc 9: exit
    let text_a = pack(&[
        enc(0x7a, 10, 0, -8, 0x1234_5678), // pc 0
        enc(0x85, 0, 0, 0, callee_hash as i32), // pc 1
        enc(0x79, 2, 10, -8, 0),           // pc 2
        enc(0x0f, 0, 2, 0, 0),             // pc 3
        enc(0x95, 0, 0, 0, 0),             // pc 4
        // Callee at pc 5:
        enc(0x15, 3, 0, 2, 1),             // pc 5: jeq r3, 1, +2 -> pc 8
        enc(0xb7, 0, 0, 0, 10),            // pc 6
        enc(0x79, 4, 1, 0, 0),             // pc 7: ldxdw r4, [r1+0] (SLOW_VADDR -> ResolveMemFault)
        enc(0x0f, 0, 4, 0, 0),             // pc 8: interior block leader!
        enc(0x95, 0, 0, 0, 0),             // pc 9: PureLeaf exit!
    ]);
    let lookup_a = |h: u32| if h == callee_hash { Some(5usize) } else { None };
    let eager_a = SbpfCompiledProgram::compile_with_mode(cfg, &text_a, 0, false, &|_| false, &lookup_a).unwrap();

    let mut slow_buf = vec![0u8; 64];
    slow_buf[0..8].copy_from_slice(&5u64.to_le_bytes());
    let tbl = SlowMemTable {
        regions: vec![(SLOW_VADDR, slow_buf.as_mut_ptr(), slow_buf.len(), true)],
    };
    let mut regs = [0u64; 11];
    regs[1] = SLOW_VADDR;
    regs[3] = 0;

    let mut interp_regions = vec![
        (MM_STACK_START, vec![0u8; stack_len(cfg)], true),
        (SLOW_VADDR, slow_buf.clone(), true),
    ];
    let iref_a = interp_run(cfg, &text_a, 0, 10_000, regs, &mut interp_regions, &lookup_a);
    assert_eq!(iref_a.exit_code, SbpfExitCode::Ok);
    assert_eq!(iref_a.regs[0], 0x1234_5678 + 15);

    let mut stack_e = vec![0u8; stack_len(cfg)];
    let mut ctx_e = make_ctx(cfg, 10_000, regs, &mut stack_e, &mut [], &mut []);
    ctx_e.user_data = &tbl as *const SlowMemTable as *mut std::ffi::c_void;
    let rc_e = unsafe {
        eager_a
            .run_with_text(&mut ctx_e, 0, &text_a, &|_| false, &lookup_a, cow_slow_mem_trampoline)
            .unwrap()
    };

    assert_eq!(rc_e, SbpfExitCode::Ok);
    assert_eq!(
        ctx_e.regs[0], iref_a.regs[0],
        "CRITICAL-4 Trigger A (PureLeaf ResolveMemFault -> interior leader) corrupted caller r10! got r0=0x{:x}, expected 0x{:x}, r10=0x{:x}",
        ctx_e.regs[0], iref_a.regs[0], ctx_e.regs[10]
    );
    assert_eq!(ctx_e.regs[10], iref_a.regs[10], "CRITICAL-4 Trigger A final r10 mismatch");
    assert_eq!(ctx_e.cu_remaining, iref_a.cu_remaining, "CRITICAL-4 Trigger A CU mismatch");

    // Trigger B: `callx` targeting an INTERIOR block leader of a shrink-wrapped (`R6Only`) callee!
    // Use `jeq r1, 1, +2` (skipping 2 insns, NOT 1-insn diamond!) so pc 10 is its own hot block
    // (`pc_offsets[10] != 0`) rather than merged into a superblock!
    // Caller (pc 0..=6):
    //   pc 0: st_imm64 [r10 - 8], 0x12345678
    //   pc 1: mov r6, 0x5555
    //   pc 2: call callee (pc 7)    <- ensures callee is detected as R6Only shrink-wrapped!
    //   pc 3: callx r2              <- r2 = TEXT_VADDR + 8 * 10 (interior block leader of R6Only callee!)
    //   pc 4: ldxdw r3, [r10 - 8]   <- MUST read 0x12345678! Before fix: r10 += 4096 -> reads 0!
    //   pc 5: add r0, r3
    //   pc 6: exit
    // Multi-block R6Only callee (pc 7..=11):
    //   pc 7: jeq r1, 1, +2         -> pc 10 (makes pc 10 an interior block leader, NOT 1-insn diamond!)
    //   pc 8: mov r6, 0x9999
    //   pc 9: add r6, 1
    //   pc 10: mov r0, 77           <- interior block leader with pc_offsets[10] != 0!
    //   pc 11: exit                 <- R6Only exit restores r6, does NOT unbump r10!
    let text_b = pack(&[
        enc(0x7a, 10, 0, -8, 0x1234_5678), // pc 0
        enc(0xb7, 6, 0, 0, 0x5555),        // pc 1
        enc(0x85, 0, 0, 0, callee_hash as i32), // pc 2: call pc 7
        enc(0x8d, 0, 0, 0, 2),             // pc 3: callx r2 (pc 10!)
        enc(0x79, 3, 10, -8, 0),           // pc 4: ldxdw r3, [r10 - 8]
        enc(0x0f, 0, 3, 0, 0),             // pc 5: add r0, r3
        enc(0x95, 0, 0, 0, 0),             // pc 6: exit
        // Callee at pc 7:
        enc(0x15, 1, 0, 2, 1),             // pc 7: jeq r1, 1, +2 -> pc 10
        enc(0xb7, 6, 0, 0, 0x9999),        // pc 8: mov r6, 0x9999 (makes callee R6Only!)
        enc(0x07, 6, 0, 0, 1),             // pc 9: add r6, 1
        enc(0xb7, 0, 0, 0, 77),            // pc 10: interior block leader!
        enc(0x95, 0, 0, 0, 0),             // pc 11: R6Only exit!
    ]);
    let lookup_b = |h: u32| if h == callee_hash { Some(7usize) } else { None };
    let eager_b = SbpfCompiledProgram::compile_with_mode(cfg, &text_b, 0, false, &|_| false, &lookup_b).unwrap();

    let mut regs_b = [0u64; 11];
    regs_b[2] = TEXT_VADDR + 8 * 10; // interior leader pc 10!

    let mut interp_regions_b = vec![(MM_STACK_START, vec![0u8; stack_len(cfg)], true)];
    let iref_b = interp_run(cfg, &text_b, 0, 10_000, regs_b, &mut interp_regions_b, &lookup_b);
    assert_eq!(iref_b.exit_code, SbpfExitCode::Ok);
    assert_eq!(iref_b.regs[0], 0x1234_5678 + 77);
    assert_eq!(iref_b.regs[6], 0x5555);

    let mut stack_eb = vec![0u8; stack_len(cfg)];
    let mut ctx_eb = make_ctx(cfg, 10_000, regs_b, &mut stack_eb, &mut [], &mut []);
    let rc_eb = unsafe {
        eager_b
            .run_with_text(&mut ctx_eb, 0, &text_b, &|_| false, &lookup_b, fail_on_miss_trampoline)
            .unwrap()
    };

    assert_eq!(rc_eb, SbpfExitCode::Ok);
    assert_eq!(
        ctx_eb.regs[0], iref_b.regs[0],
        "CRITICAL-4 Trigger B (callx into R6Only interior leader) corrupted caller r10! got r0=0x{:x}, expected 0x{:x}, r10=0x{:x}",
        ctx_eb.regs[0], iref_b.regs[0], ctx_eb.regs[10]
    );
    assert_eq!(ctx_eb.regs[6], iref_b.regs[6], "CRITICAL-4 Trigger B r6 corrupted");
    assert_eq!(ctx_eb.regs[10], iref_b.regs[10], "CRITICAL-4 Trigger B final r10 mismatch");
    assert_eq!(ctx_eb.cu_remaining, iref_b.cu_remaining, "CRITICAL-4 Trigger B CU mismatch");
}

// ============================================================================
// CRITICAL-5: `find_fault_pc_in_block` Codegen Desync (Lazy & Eager!)
// ============================================================================
#[test]
fn repro_critical5_find_fault_pc_codegen_desync() {
    let cfg = default_cfg();

    // Variant A (Lazy mode-0 AND Eager single hot block):
    // A single block with a redundant `mov r2, r3` (using fresh VN id from `r8`, `< 0xFFFE`!)
    // AND redundant `lddw r4, 0x112233445566` BEFORE a slow-mem load!
    // During real compilation, `superblock_total_k == 0` (both Lazy mode-0 AND Eager single block!),
    // so Pass 18E / 17C do NOT elide `mov r2, r3` / `lddw`.
    // During `find_fault_pc_in_block`, line 16085 sets `e.superblock_total_k = insn_count` (> 0!),
    // so Pass 18E & 17C ELIDE them -> byte offsets shift -> returns wrong `(start_pc, 0)`!
    let lddw_c = enc_lddw(4, 0x1122_3344_5566_7788u64);
    let text_a = pack(&[
        enc(0x79, 8, 1, 0, 0),   // pc 0: ldxdw r8, [r1+0] (starts RCE window on r1; fresh VN for r8!)
        enc(0xbf, 2, 8, 0, 0),   // pc 1: mov r2, r8       (vn_reg[2] = vn_reg[8])
        enc(0xbf, 3, 8, 0, 0),   // pc 2: mov r3, r8       (vn_reg[3] = vn_reg[8])
        enc(0xbf, 2, 3, 0, 0),   // pc 3: mov r2, r3       (redundant VN inside RCE window!)
        lddw_c[0],               // pc 4: lddw r4, 0x1122334455667788
        lddw_c[1],               // pc 5
        lddw_c[0],               // pc 6: lddw r4, 0x1122334455667788 (Pass 17C elidable when superblock_total_k>0!)
        lddw_c[1],               // pc 7
        enc(0x79, 9, 1, 8, 0),   // pc 8: ldxdw r9, [r1+8]
        enc(0x79, 0, 5, 0, 0),   // pc 9: ldxdw r0, [r5+0] (SLOW_VADDR -> ResolveMemFault!)
        enc(0x0f, 0, 8, 0, 0),   // pc 10: add r0, r8
        enc(0x95, 0, 0, 0, 0),   // pc 11: exit
    ]);

    let eager_a = SbpfCompiledProgram::compile_with_mode(cfg, &text_a, 0, false, &|_| false, &|_| None).unwrap();
    let lazy_a = SbpfCompiledProgram::compile_with_mode(cfg, &text_a, 0, true, &|_| false, &|_| None).unwrap();

    let mut a1 = vec![0u8; 64];
    a1[0..8].copy_from_slice(&100u64.to_le_bytes());
    let mut slow_buf = vec![0u8; 64];
    slow_buf[0..8].copy_from_slice(&42u64.to_le_bytes());
    let tbl = SlowMemTable {
        regions: vec![
            (A1, a1.as_mut_ptr(), a1.len(), true),
            (SLOW_VADDR, slow_buf.as_mut_ptr(), slow_buf.len(), true),
        ],
    };

    let mut regs = [0u64; 11];
    regs[1] = A1;
    regs[5] = SLOW_VADDR;

    let mut interp_regions = vec![
        (MM_STACK_START, vec![0u8; stack_len(cfg)], true),
        (A1, a1.clone(), true),
        (SLOW_VADDR, slow_buf.clone(), true),
    ];
    let iref_a = interp_run(cfg, &text_a, 0, 10_000, regs, &mut interp_regions, &|_| None);
    assert_eq!(iref_a.exit_code, SbpfExitCode::Ok);
    assert_eq!(iref_a.regs[0], 142);

    let mut stack_e = vec![0u8; stack_len(cfg)];
    let mut ctx_e = make_ctx(cfg, 10_000, regs, &mut stack_e, &mut a1, &mut []);
    ctx_e.user_data = &tbl as *const SlowMemTable as *mut std::ffi::c_void;
    let rc_e = unsafe {
        eager_a
            .run_with_text(&mut ctx_e, 0, &text_a, &|_| false, &|_| None, cow_slow_mem_trampoline)
            .unwrap()
    };

    let mut stack_l = vec![0u8; stack_len(cfg)];
    let mut ctx_l = make_ctx(cfg, 10_000, regs, &mut stack_l, &mut a1, &mut []);
    ctx_l.user_data = &tbl as *const SlowMemTable as *mut std::ffi::c_void;
    let rc_l = unsafe {
        lazy_a
            .run_with_text(&mut ctx_l, 0, &text_a, &|_| false, &|_| None, cow_slow_mem_trampoline)
            .unwrap()
    };

    assert_eq!(rc_e, SbpfExitCode::Ok, "CRITICAL-5A Eager failed: rc={rc_e:?}");
    assert_eq!(ctx_e.regs[0], iref_a.regs[0], "CRITICAL-5A Eager r0 mismatch (wrong fault_pc decoded!)");
    assert_eq!(ctx_e.cu_remaining, iref_a.cu_remaining, "CRITICAL-5A Eager CU refund mismatch!");
    assert_eq!(rc_l, SbpfExitCode::Ok, "CRITICAL-5A Lazy failed: rc={rc_l:?}");
    assert_eq!(ctx_l.regs[0], iref_a.regs[0], "CRITICAL-5A Lazy r0 mismatch (wrong fault_pc decoded!)");
    assert_eq!(ctx_l.cu_remaining, iref_a.cu_remaining, "CRITICAL-5A Lazy CU refund mismatch!");

    // Variant B (Eager `PureLeafSuperblock` cold fallback with 5B `call LBL_PUSH_LEAF_FROM_SLOT`
    // that `find_fault_pc_in_block` fails to emit -> `probe_off > after` -> returns `(start_pc, 0)`!):
    let callee_hash: u32 = 0x5566_7788;
    let lddw_heap = enc_lddw(1, MM_HEAP_START);
    let text_b = pack(&[
        enc(0x85, 0, 0, 0, callee_hash as i32), // pc 0: call PureLeafSuperblock (pc 2)
        enc(0x95, 0, 0, 0, 0),                  // pc 1: exit
        // PureLeafSuperblock callee at pc 2..=6:
        enc(0x15, 2, 0, 3, 99),                 // pc 2: jeq r2, 99, +3 -> pc 6 (2-block superblock)
        lddw_heap[0],                           // pc 3: lddw r1, MM_HEAP_START
        lddw_heap[1],                           // pc 4
        enc(0x71, 0, 1, 0, 0),                  // pc 5: ldxb r0, [r1+0] (1B load: ret_off = 5+3+5 = 13 > after=12!)
        enc(0x95, 0, 0, 0, 0),                  // pc 6: exit
    ]);
    let lookup_b = |h: u32| if h == callee_hash { Some(2usize) } else { None };
    let eager_b = SbpfCompiledProgram::compile_with_mode(cfg, &text_b, 0, false, &|_| false, &lookup_b).unwrap();

    let mut heap_buf = vec![0u8; 64];
    heap_buf[0] = 0x5A;
    let tbl_b = SlowMemTable {
        regions: vec![(MM_HEAP_START, heap_buf.as_mut_ptr(), heap_buf.len(), true)],
    };

    let mut interp_regions_b = vec![
        (MM_STACK_START, vec![0u8; stack_len(cfg)], true),
        (MM_HEAP_START, heap_buf.clone(), true),
    ];
    let iref_b = interp_run(cfg, &text_b, 0, 10_000, [0u64; 11], &mut interp_regions_b, &lookup_b);
    assert_eq!(iref_b.exit_code, SbpfExitCode::Ok);
    assert_eq!(iref_b.regs[0], 0x5A);

    let mut stack_eb = vec![0u8; stack_len(cfg)];
    let mut ctx_eb = make_ctx(cfg, 10_000, [0u64; 11], &mut stack_eb, &mut [], &mut []);
    ctx_eb.user_data = &tbl_b as *const SlowMemTable as *mut std::ffi::c_void;
    let rc_eb = unsafe {
        eager_b
            .run_with_text(&mut ctx_eb, 0, &text_b, &|_| false, &lookup_b, cow_slow_mem_trampoline)
            .unwrap()
    };

    assert_eq!(rc_eb, SbpfExitCode::Ok, "CRITICAL-5B PureLeafSuperblock failed: rc={rc_eb:?}");
    assert_eq!(
        ctx_eb.regs[0], iref_b.regs[0],
        "CRITICAL-5B PureLeafSuperblock wrong fault_pc! r0=0x{:x}, expected 0x{:x}",
        ctx_eb.regs[0], iref_b.regs[0]
    );
    assert_eq!(ctx_eb.cu_remaining, iref_b.cu_remaining, "CRITICAL-5B PureLeafSuperblock CU mismatch!");
}

// ============================================================================
// HIGH-1: `LBL_CALL_REG_HELPER` Consensus Divergences
// ============================================================================
#[test]
fn repro_high1_callx_unaligned_priority_lddw_second_slot() {
    let cfg = default_cfg();

    // (a) Unaligned target `r1 = TEXT_VADDR + 1`:
    // Before fix: `shr rax, 3` truncates `+1` to `pc = 0`, executing pc 0 instead of trapping!
    let text_a = pack(&[
        enc(0x8d, 0, 0, 0, 1), // pc 0: callx r1
        enc(0x95, 0, 0, 0, 0), // pc 1: exit
    ]);
    let eager_a = SbpfCompiledProgram::compile_with_mode(cfg, &text_a, 0, false, &|_| false, &|_| None).unwrap();
    let lazy_a = SbpfCompiledProgram::compile_with_mode(cfg, &text_a, 0, true, &|_| false, &|_| None).unwrap();

    let mut regs_a = [0u64; 11];
    regs_a[1] = TEXT_VADDR + 1;
    let mut interp_reg_a = vec![(MM_STACK_START, vec![0u8; stack_len(cfg)], true)];
    let iref_a = interp_run(cfg, &text_a, 0, 1_000, regs_a, &mut interp_reg_a, &|_| None);
    assert_eq!(iref_a.exit_code, SbpfExitCode::CallOutsideTextSegment);

    let mut stack_ea = vec![0u8; stack_len(cfg)];
    let mut ctx_ea = make_ctx(cfg, 1_000, regs_a, &mut stack_ea, &mut [], &mut []);
    let rc_ea = unsafe { eager_a.run_with_text(&mut ctx_ea, 0, &text_a, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

    let mut stack_la = vec![0u8; stack_len(cfg)];
    let mut ctx_la = make_ctx(cfg, 1_000, regs_a, &mut stack_la, &mut [], &mut []);
    let rc_la = unsafe { lazy_a.run_with_text(&mut ctx_la, 0, &text_a, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

    assert_eq!(rc_ea, SbpfExitCode::CallOutsideTextSegment, "HIGH-1(a) Eager accepted unaligned callx! got {rc_ea:?}");
    assert_eq!(ctx_ea.cu_remaining, iref_a.cu_remaining, "HIGH-1(a) Eager CU mismatch");
    assert_eq!(rc_la, SbpfExitCode::CallOutsideTextSegment, "HIGH-1(a) Lazy accepted unaligned callx! got {rc_la:?}");
    assert_eq!(ctx_la.cu_remaining, iref_a.cu_remaining, "HIGH-1(a) Lazy CU mismatch");
}

#[test]
fn repro_high1b_callx_trap_priority_at_max_depth() {
    let cfg = default_cfg();
    // (b) `callx` at max call depth (`max_call_depth = 2`) with invalid target `r1 = 0x9999`:
    // Exact SvmStepEquiv.lean:1142-1158 priority: target validity checked BEFORE CallDepthExceeded!
    let mut cfg_d2 = cfg;
    cfg_d2.max_call_depth = 2;
    let callee_h: u32 = 0xAABB_CCDD;
    let text_b = pack(&[
        enc(0x85, 0, 0, 0, callee_h as i32), // pc 0: call pc 2 (now call_depth == 1 == max-1)
        enc(0x95, 0, 0, 0, 0),               // pc 1: exit
        enc(0x8d, 0, 0, 0, 1),               // pc 2: callx r1 (invalid target 0x9999 at max depth!)
        enc(0x95, 0, 0, 0, 0),               // pc 3: exit
    ]);
    let lookup_b = |h: u32| if h == callee_h { Some(2usize) } else { None };
    let eager_b = SbpfCompiledProgram::compile_with_mode(cfg_d2, &text_b, 0, false, &|_| false, &lookup_b).unwrap();
    let lazy_b = SbpfCompiledProgram::compile_with_mode(cfg_d2, &text_b, 0, true, &|_| false, &lookup_b).unwrap();

    let mut regs_b = [0u64; 11];
    regs_b[1] = 0x9999;
    let mut interp_reg_b = vec![(MM_STACK_START, vec![0u8; stack_len(cfg_d2)], true)];
    let iref_b = interp_run(cfg_d2, &text_b, 0, 1_000, regs_b, &mut interp_reg_b, &lookup_b);
    assert_eq!(iref_b.exit_code, SbpfExitCode::CallOutsideTextSegment);

    let mut stack_eb = vec![0u8; stack_len(cfg_d2)];
    let mut ctx_eb = make_ctx(cfg_d2, 1_000, regs_b, &mut stack_eb, &mut [], &mut []);
    let rc_eb = unsafe { eager_b.run_with_text(&mut ctx_eb, 0, &text_b, &|_| false, &lookup_b, fail_on_miss_trampoline).unwrap() };

    let mut stack_lb = vec![0u8; stack_len(cfg_d2)];
    let mut ctx_lb = make_ctx(cfg_d2, 1_000, regs_b, &mut stack_lb, &mut [], &mut []);
    let rc_lb = unsafe { lazy_b.run_with_text(&mut ctx_lb, 0, &text_b, &|_| false, &lookup_b, fail_on_miss_trampoline).unwrap() };

    assert_eq!(rc_eb, SbpfExitCode::CallOutsideTextSegment, "HIGH-1(b) Eager trap priority mismatch! got {rc_eb:?}");
    assert_eq!(rc_lb, SbpfExitCode::CallOutsideTextSegment, "HIGH-1(b) Lazy trap priority mismatch! got {rc_lb:?}");
}

#[test]
fn repro_high1c_callx_lddw_second_slot() {
    let cfg = default_cfg();
    // (c) `callx` targeting second slot of an `LDDW` instruction (`TEXT_VADDR + 8 * 2`):
    let lddw_tricky: [u64; 2] = [
        enc(0x18, 2, 0, 0, 0x1111), // pc 1: lddw r2, ...
        enc(0x95, 0, 0, 0, 0),      // pc 2: LDDW second slot (bytes look like `exit`!)
    ];
    let text_c = pack(&[
        enc(0x8d, 0, 0, 0, 1), // pc 0: callx r1 (r1 = TEXT_VADDR + 8 * 2 -> LDDW slot 1!)
        lddw_tricky[0],        // pc 1: LDDW slot 0
        lddw_tricky[1],        // pc 2: LDDW slot 1 (MUST NOT BE CALLABLE!)
        enc(0x95, 0, 0, 0, 0), // pc 3: exit
    ]);
    let eager_c = SbpfCompiledProgram::compile_with_mode(cfg, &text_c, 0, false, &|_| false, &|_| None).unwrap();
    let lazy_c = SbpfCompiledProgram::compile_with_mode(cfg, &text_c, 0, true, &|_| false, &|_| None).unwrap();

    let mut regs_c = [0u64; 11];
    regs_c[1] = TEXT_VADDR + 8 * 2;
    let mut interp_reg_c = vec![(MM_STACK_START, vec![0u8; stack_len(cfg)], true)];
    let iref_c = interp_run(cfg, &text_c, 0, 1_000, regs_c, &mut interp_reg_c, &|_| None);
    assert_eq!(iref_c.exit_code, SbpfExitCode::CallOutsideTextSegment);

    let mut stack_ec = vec![0u8; stack_len(cfg)];
    let mut ctx_ec = make_ctx(cfg, 1_000, regs_c, &mut stack_ec, &mut [], &mut []);
    let rc_ec = unsafe { eager_c.run_with_text(&mut ctx_ec, 0, &text_c, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

    let mut stack_lc = vec![0u8; stack_len(cfg)];
    let mut ctx_lc = make_ctx(cfg, 1_000, regs_c, &mut stack_lc, &mut [], &mut []);
    let rc_lc = unsafe { lazy_c.run_with_text(&mut ctx_lc, 0, &text_c, &|_| false, &|_| None, fail_on_miss_trampoline).unwrap() };

    assert_eq!(rc_ec, SbpfExitCode::CallOutsideTextSegment, "HIGH-1(c) Eager executed LDDW second slot! got {rc_ec:?}");
    assert_eq!(rc_lc, SbpfExitCode::CallOutsideTextSegment, "HIGH-1(c) Lazy executed LDDW second slot! got {rc_lc:?}");
}

// ============================================================================
// HIGH-2: `emit_block_body` Pattern `0b` (`!e.eager` emitting bare `Jcc rel32=0`)
// ============================================================================
#[test]
fn repro_high2_pattern_0b_lazy_and_find_fault_pc() {
    let cfg = default_cfg();
    // Pattern 0b: `mov r2, 1; jeq r1, 0, +1; mov r2, 0; jne r2, 0, +3` followed by a slow-mem load!
    // In Lazy (`!e.eager`), `compile_region_batch` has `superblock_total_k == 0` so Pattern 0b
    // does not fire during compilation, BUT `find_fault_pc_in_block` sets `superblock_total_k > 0`
    // AND `!e.eager`, triggering the broken `!e.eager` branch (bare 6B `Jcc rel32=0`) and desyncing
    // fault_pc / CU / decoded op!
    let text = pack(&[
        enc(0xb7, 2, 0, 0, 1),  // pc 0: mov r2, 1
        enc(0x15, 1, 0, 1, 0),  // pc 1: jeq r1, 0, +1 -> pc 3
        enc(0xb7, 2, 0, 0, 0),  // pc 2: mov r2, 0
        enc(0x55, 2, 0, 3, 0),  // pc 3: jne r2, 0, +3 -> pc 7
        enc(0x79, 0, 5, 0, 0),  // pc 4: ldxdw r0, [r5+0] (SLOW_VADDR -> ResolveMemFault!)
        enc(0x07, 0, 0, 0, 1),  // pc 5: add r0, 1
        enc(0x95, 0, 0, 0, 0),  // pc 6: exit
        enc(0xb7, 0, 0, 0, 99), // pc 7: mov r0, 99
        enc(0x95, 0, 0, 0, 0),  // pc 8: exit
    ]);
    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &|_| None).unwrap();
    let lazy = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, true, &|_| false, &|_| None).unwrap();

    let mut slow_buf = vec![0u8; 64];
    slow_buf[0..8].copy_from_slice(&50u64.to_le_bytes());
    let tbl = SlowMemTable {
        regions: vec![(SLOW_VADDR, slow_buf.as_mut_ptr(), slow_buf.len(), true)],
    };
    let mut regs = [0u64; 11];
    regs[1] = 7; // non-zero -> falls through to pc 4!
    regs[5] = SLOW_VADDR;

    let mut interp_regions = vec![
        (MM_STACK_START, vec![0u8; stack_len(cfg)], true),
        (SLOW_VADDR, slow_buf.clone(), true),
    ];
    let iref = interp_run(cfg, &text, 0, 10_000, regs, &mut interp_regions, &|_| None);
    assert_eq!(iref.exit_code, SbpfExitCode::Ok);
    assert_eq!(iref.regs[0], 51);

    let mut stack_e = vec![0u8; stack_len(cfg)];
    let mut ctx_e = make_ctx(cfg, 10_000, regs, &mut stack_e, &mut [], &mut []);
    ctx_e.user_data = &tbl as *const SlowMemTable as *mut std::ffi::c_void;
    let rc_e = unsafe { eager.run_with_text(&mut ctx_e, 0, &text, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };

    let mut stack_l = vec![0u8; stack_len(cfg)];
    let mut ctx_l = make_ctx(cfg, 10_000, regs, &mut stack_l, &mut [], &mut []);
    ctx_l.user_data = &tbl as *const SlowMemTable as *mut std::ffi::c_void;
    let rc_l = unsafe { lazy.run_with_text(&mut ctx_l, 0, &text, &|_| false, &|_| None, cow_slow_mem_trampoline).unwrap() };

    assert_eq!(rc_e, SbpfExitCode::Ok);
    assert_eq!(ctx_e.regs[0], iref.regs[0], "HIGH-2 Eager r0 mismatch");
    assert_eq!(ctx_e.cu_remaining, iref.cu_remaining, "HIGH-2 Eager CU mismatch");
    assert_eq!(rc_l, SbpfExitCode::Ok);
    assert_eq!(ctx_l.regs[0], iref.regs[0], "HIGH-2 Lazy r0 mismatch");
    assert_eq!(ctx_l.cu_remaining, iref.cu_remaining, "HIGH-2 Lazy CU mismatch");
}

// ============================================================================
// MEDIUM-1: `run_with_text_profiled` Fails to Unbias `fr.saved_r10`
// ============================================================================
#[test]
fn repro_medium1_run_with_text_profiled_saved_r10_unbias() {
    let cfg = default_cfg();
    let callee_h: u32 = 0x3344_5566;
    // Caller calls callee; callee hits CallOutsideTextSegment (direct trap, NOT TrapDivZeroRip!)
    // at call_depth == 1 so `run_with_text_profiled` returns immediately at line 19297.
    // `ctx.frames[0].saved_r10` MUST be VM-space `MM_STACK_START + 4096`, NOT biased host ptr!
    let text = pack(&[
        enc(0x85, 0, 0, 0, callee_h as i32), // pc 0: call pc 2
        enc(0x95, 0, 0, 0, 0),               // pc 1: exit
        enc(0x85, 0, 0, 0, 0x7777_7777),     // pc 2: call unresolved -> CallOutsideTextSegment!
        enc(0x95, 0, 0, 0, 0),               // pc 3: exit
    ]);
    let lookup = |h: u32| if h == callee_h { Some(2usize) } else { None };
    let eager = SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, false, &|_| false, &lookup).unwrap();

    let mut stack = vec![0u8; stack_len(cfg)];
    let mut ctx = make_ctx(cfg, 10_000, [0u64; 11], &mut stack, &mut [], &mut []);
    let (rc, _steps) = unsafe {
        eager
            .run_with_text_profiled(&mut ctx, 0, &text, &|_| false, &lookup, fail_on_miss_trampoline, &mut |_, _| {})
            .unwrap()
    };
    assert_eq!(rc, SbpfExitCode::UnsupportedInstruction);
    assert_eq!(ctx.call_depth, 1);
    let expected_saved_r10 = MM_STACK_START + cfg.stack_frame_size as u64;
    assert_eq!(
        ctx.frames[0].saved_r10, expected_saved_r10,
        "MEDIUM-1 run_with_text_profiled left frames[0].saved_r10 biased by stack_bias! got 0x{:x}, expected 0x{:x}",
        ctx.frames[0].saved_r10, expected_saved_r10
    );
}

// ============================================================================
// MEDIUM-2A & 2B: Pass 19D Interior-Target Check + Pass 20C `rcx_is_host_r10`
//                 Host Heap R/W Sandbox Escape on Resume After ResolveMemFault
// ============================================================================
#[test]
fn repro_medium2_pass19d_and_pass20c_rcx_host_heap_read() {
    let cfg = default_cfg();

    // MEDIUM-2A (Pass 19D): `mov r2, 10; jeq r1, r2, +2` where `t_exit` lands INSIDE
    // the SAME superblock (e.g. a diamond skip inside a superblock)!
    // Check if Pass 19D fires when `t_exit` is inside `[start_pc, superblock_end_pc)`:
    //   pc 0: jeq r5, 99, +7  -> pc 8 (forms superblock pc 0..8? Wait: pc 4 is targeted by pc 2,
    //                          Wait: diamond skip `o16 == 1` is skipped by `jo16 != 1`, so try `o16 == 2`
    //                          with a 2-insn body or superblock containing target!)
    // Actually superblock formation stops at any `branch_targets[next]` EXCEPT 1-insn diamond skip (`o16 == 1`)!
    // Wait: can `t_exit` be inside `[start_pc, superblock_end_pc)` with `jo16 != 1`?
    // YES! Backward jump `t_exit == start_pc` (loop backedge inside superblock) OR `t_exit` inside
    // a merged diamond's target (`o16 == 2` if there's an intermediate `mov r3, 0` between `mov r2, 10`
    // and `jeq r1, r2, -3` -> `t_exit == start_pc`!!)!
    let text_19d = pack(&[
        enc(0x15, 5, 0, 6, 99), // pc 0: jeq r5, 99, +6 -> pc 7 (superblock start_pc = 0!)
        enc(0x07, 1, 0, 0, 1),  // pc 1: add r1, 1
        enc(0xb7, 2, 0, 0, 3),  // pc 2: mov r2, 3 (rk = r2)
        enc(0x5d, 1, 2, -4, 0), // pc 3: jne r1, r2, -4 -> pc 0 (`t_exit == 0 == start_pc`! INSIDE superblock!)
        enc(0xb7, 2, 0, 0, 0),  // pc 4: mov r2, 0 (makes r2 dead after pc 3!)
        enc(0xbf, 0, 1, 0, 0),  // pc 5: mov r0, r1
        enc(0x95, 0, 0, 0, 0),  // pc 6: exit
        enc(0xb7, 0, 0, 0, 77), // pc 7: mov r0, 77
        enc(0x95, 0, 0, 0, 0),  // pc 8: exit
    ]);
    let eager_19d = SbpfCompiledProgram::compile_with_mode(cfg, &text_19d, 0, false, &|_| false, &|_| None).unwrap();
    let mut interp_reg_19d = vec![(MM_STACK_START, vec![0u8; stack_len(cfg)], true)];
    let iref_19d = interp_run(cfg, &text_19d, 0, 10_000, [0u64; 11], &mut interp_reg_19d, &|_| None);
    assert_eq!(iref_19d.exit_code, SbpfExitCode::Ok);
    assert_eq!(iref_19d.regs[0], 3);

    let mut stack_19d = vec![0u8; stack_len(cfg)];
    let mut ctx_19d = make_ctx(cfg, 10_000, [0u64; 11], &mut stack_19d, &mut [], &mut []);
    let rc_19d = unsafe {
        eager_19d
            .run_with_text(&mut ctx_19d, 0, &text_19d, &|_| false, &|_| None, fail_on_miss_trampoline)
            .unwrap()
    };
    assert_eq!(rc_19d, SbpfExitCode::Ok);
    assert_eq!(ctx_19d.regs[0], iref_19d.regs[0], "MEDIUM-2A Pass 19D r0 mismatch");
    assert_eq!(ctx_19d.cu_remaining, iref_19d.cu_remaining, "MEDIUM-2A Pass 19D CU mismatch");

    // MEDIUM-2B (Pass 20C `cur_prev_rcx_r10` Host Heap R/W Sandbox Escape!):
    // Block 0 (pc 0..=1): non-loop prefix so pc 6's backward jump lands at pc 0 (NOT pc 1 -> no hoisted loop!)
    // Block 1 (pc 2..=6):
    //   pc 2: stxdw [r10 - 8], r1         -> sets e.rcx_is_host_r10 = true!
    //   pc 3..4: lddw r2, MM_HEAP_START   -> preserves rcx_is_host_r10 = true
    //   pc 5: ldxdw r3, [r2 + 0]          -> const_fixed path preserves rcx_is_host_r10 = true!
    //                                        Unmapped in fixed_regions[3] -> hits ResolveMemFault at pc 5!
    //   pc 6: jeq r9, 1, -7               -> backward branch to pc 0 (stops superblock merging!),
    //                                        preserves rcx_is_host_r10 = true, prev_ft_end = Some(7)!
    // Block 2 (start_pc = 7):
    //   !branch_targets[7] && !call_targets[7] && cur_prev_ft_end == Some(7) && cur_prev_rcx_r10 == true!
    //   Pass 20C sets `e.rcx_is_host_r10 = true` at entry of pc 7!
    //   pc 7: ldxdw r0, [r10 - 8]         -> emits `mov r8, [rcx - 8]`!
    //   pc 8: exit
    let lddw_heap = enc_lddw(2, MM_HEAP_START);
    let text_20c = pack(&[
        enc(0xb7, 1, 0, 0, 0x1337),   // pc 0: mov r1, 0x1337
        enc(0x15, 9, 0, 6, 99),       // pc 1: jeq r9, 99, +6 -> pc 8 (makes pc 2 a separate block!)
        enc(0x7b, 10, 1, -8, 0),      // pc 2: stxdw [r10 - 8], r1 (sets rcx_is_host_r10 = true!)
        lddw_heap[0],                 // pc 3: lddw r2, MM_HEAP_START
        lddw_heap[1],                 // pc 4
        enc(0x79, 3, 2, 0, 0),        // pc 5: ldxdw r3, [r2 + 0] -> ResolveMemFault!
        enc(0x15, 9, 0, -7, 1),       // pc 6: jeq r9, 1, -7 -> pc 0 (not taken since r9 == 0)
        enc(0x79, 0, 10, -8, 0),      // pc 7: ldxdw r0, [r10 - 8] (Pass 20C uses [rcx - 8]!)
        enc(0x95, 0, 0, 0, 0),        // pc 8: exit
    ]);
    let eager_20c = SbpfCompiledProgram::compile_with_mode(cfg, &text_20c, 0, false, &|_| false, &|_| None).unwrap();

    let mut heap_buf = vec![0u8; 64];
    heap_buf[0..8].copy_from_slice(&42u64.to_le_bytes());
    let tbl_20c = SlowMemTable {
        regions: vec![(MM_HEAP_START, heap_buf.as_mut_ptr(), heap_buf.len(), true)],
    };

    let mut interp_reg_20c = vec![
        (MM_STACK_START, vec![0u8; stack_len(cfg)], true),
        (MM_HEAP_START, heap_buf.clone(), true),
    ];
    let iref_20c = interp_run(cfg, &text_20c, 0, 10_000, [0u64; 11], &mut interp_reg_20c, &|_| None);
    assert_eq!(iref_20c.exit_code, SbpfExitCode::Ok);
    assert_eq!(iref_20c.regs[0], 0x1337);

    let mut stack_20c = vec![0u8; stack_len(cfg)];
    let mut ctx_20c = make_ctx(cfg, 10_000, [0u64; 11], &mut stack_20c, &mut [], &mut []);
    ctx_20c.user_data = &tbl_20c as *const SlowMemTable as *mut std::ffi::c_void;
    let rc_20c = unsafe {
        eager_20c
            .run_with_text(&mut ctx_20c, 0, &text_20c, &|_| false, &|_| None, cow_slow_mem_trampoline)
            .unwrap()
    };

    assert_eq!(rc_20c, SbpfExitCode::Ok);
    assert_eq!(
        ctx_20c.regs[0], iref_20c.regs[0],
        "MEDIUM-2B Pass 20C HOST HEAP READ! got r0=0x{:x} (leaked host heap!), expected 0x{:x}",
        ctx_20c.regs[0], iref_20c.regs[0]
    );
    assert_eq!(ctx_20c.cu_remaining, iref_20c.cu_remaining);
}

// ============================================================================
// Issue #16: fused jumps, folded tails, entry-point frames and loop exits
// ============================================================================

/// Runs `text` in the reference interpreter, Eager and Lazy, and requires the same exit code and
/// compute units, and after a normal exit the same registers and account bytes.
fn check_against_interpreter(name: &str, text: &[u8], entry: usize, mut regs: [u64; 11], a1: &[u8], a2: &[u8]) {
    let cfg = default_cfg();
    // `call` names its target by slot number in these programs.
    let call_target = |imm: u32| Some(imm as usize);
    regs[1] = A1;
    regs[2] = A2;
    let mut regions = vec![
        (MM_STACK_START, vec![0u8; stack_len(cfg)], true),
        (A1, a1.to_vec(), true),
        (A2, a2.to_vec(), true),
    ];
    let want = interp_run(cfg, text, entry, 10_000, regs, &mut regions, &call_target);
    for lazy in [false, true] {
        let prog =
            SbpfCompiledProgram::compile_with_mode(cfg, text, entry, lazy, &|_| false, &call_target).unwrap();
        let mut stack = vec![0u8; stack_len(cfg)];
        let (mut m1, mut m2) = (a1.to_vec(), a2.to_vec());
        let table = SlowMemTable {
            regions: vec![
                (A1, m1.as_mut_ptr(), m1.len(), true),
                (A2, m2.as_mut_ptr(), m2.len(), true),
            ],
        };
        let mut ctx = make_ctx(cfg, 10_000, regs, &mut stack, &mut m1, &mut m2);
        ctx.user_data = &table as *const SlowMemTable as *mut std::ffi::c_void;
        let rc = unsafe {
            prog.run_with_text(&mut ctx, entry, text, &|_| false, &call_target, cow_slow_mem_trampoline).unwrap()
        };
        assert_eq!(rc, want.exit_code, "{name}, lazy={lazy}: exit code");
        assert_eq!(ctx.cu_remaining, want.cu_remaining, "{name}, lazy={lazy}: compute units");
        if rc == SbpfExitCode::Ok {
            assert_eq!(ctx.regs[..10], want.regs[..10], "{name}, lazy={lazy}: registers");
            assert_eq!(m1, regions[1].1, "{name}, lazy={lazy}: account 1");
            assert_eq!(m2, regions[2].1, "{name}, lazy={lazy}: account 2");
            assert!(stack == regions[0].1, "{name}, lazy={lazy}: stack");
        }
    }
}

fn numbered_bytes(first: u8) -> Vec<u8> {
    (0..64u8).map(|i| first.wrapping_add(i)).collect()
}

#[test]
fn issue16_moved_pointer_between_length_check_and_subtraction() {
    // `r6 = r1 + 8` sits between `jlt r3, 4` and `r3 -= 4`, and is then used inside the window of r1.
    let text = pack(&[
        enc(0x79, 5, 1, 0, 0),    // 0: r5 = [r1]
        enc(0xa5, 3, 0, 8, 4),    // 1: if r3 < 4 goto 10
        enc(0xbf, 6, 1, 0, 0),    // 2: r6 = r1
        enc(0x07, 6, 0, 0, 8),    // 3: r6 += 8
        enc(0x07, 3, 0, 0, -4),   // 4: r3 -= 4
        enc(0x79, 7, 6, 0, 0),    // 5: r7 = [r6]
        enc(0x79, 8, 1, 16, 0),   // 6: r8 = [r1 + 16]
        enc(0x7b, 1, 7, 24, 0),   // 7: [r1 + 24] = r7
        enc(0xb7, 0, 0, 0, 1),    // 8
        enc(0x95, 0, 0, 0, 0),    // 9
        enc(0xb7, 0, 0, 0, 2),    // 10
        enc(0x95, 0, 0, 0, 0),    // 11
    ]);
    for len in [0u64, 3, 4, 9] {
        let mut regs = [0u64; 11];
        regs[3] = len;
        check_against_interpreter("moved pointer", &text, 0, regs, &numbered_bytes(1), &numbered_bytes(101));
    }
}

#[test]
fn issue16_doubled_register_between_length_check_and_subtraction() {
    // `r6 = r4; r6 += r6` must read the new r6, not the old one.
    let text = pack(&[
        enc(0xa5, 3, 0, 5, 4),    // 0: if r3 < 4 goto 6
        enc(0xbf, 6, 4, 0, 0),    // 1: r6 = r4
        enc(0x0f, 6, 6, 0, 0),    // 2: r6 += r6
        enc(0x07, 3, 0, 0, -4),   // 3: r3 -= 4
        enc(0xbf, 0, 6, 0, 0),    // 4: r0 = r6
        enc(0x95, 0, 0, 0, 0),    // 5
        enc(0xb7, 0, 0, 0, 2),    // 6
        enc(0x95, 0, 0, 0, 0),    // 7
    ]);
    let mut regs = [0u64; 11];
    regs[3] = 9;
    regs[4] = 21;
    regs[6] = 1_000;
    check_against_interpreter("doubled register", &text, 0, regs, &numbered_bytes(1), &numbered_bytes(101));
}

#[test]
fn issue16_folded_tail_that_falls_through() {
    // The block 1..=2 gets a copy of 7..=8, whose last jump goes to 3, the next block in memory.
    let text = pack(&[
        enc(0x15, 3, 0, 4, 1),    // 0: if r3 == 1 goto 5
        enc(0x07, 4, 0, 0, 1),    // 1: r4 += 1
        enc(0x05, 0, 0, 4, 0),    // 2: goto 7
        enc(0x07, 0, 0, 0, 100),  // 3: r0 += 100
        enc(0x95, 0, 0, 0, 0),    // 4
        enc(0xb7, 0, 0, 0, 9),    // 5
        enc(0x95, 0, 0, 0, 0),    // 6
        enc(0xb7, 0, 0, 0, 5),    // 7: r0 = 5
        enc(0x05, 0, 0, -6, 0),   // 8: goto 3
    ]);
    for r3 in [0u64, 1] {
        let mut regs = [0u64; 11];
        regs[3] = r3;
        check_against_interpreter("folded tail", &text, 0, regs, &numbered_bytes(1), &numbered_bytes(101));
    }
}

#[test]
fn issue16_entry_point_after_function_without_exit() {
    // The function at 1 ends in a call, and the entry point 3 follows it directly.
    let text = pack(&[
        enc(0x95, 0, 0, 0, 0),    // 0
        enc(0xb7, 6, 0, 0, 1),    // 1: r6 = 1
        enc(0x85, 0, 0, 0, 8),    // 2: call 8
        enc(0xb7, 7, 0, 0, 5),    // 3: entry: r7 = 5
        enc(0x15, 3, 0, 1, 0),    // 4: if r3 == 0 goto 6
        enc(0x85, 0, 0, 0, 1),    // 5: call 1
        enc(0x07, 0, 0, 0, 42),   // 6: r0 += 42
        enc(0x95, 0, 0, 0, 0),    // 7
        enc(0xb7, 3, 0, 0, 0),    // 8: r3 = 0
        enc(0x95, 0, 0, 0, 0),    // 9
    ]);
    for r3 in [0u64, 1] {
        let mut regs = [0u64; 11];
        regs[3] = r3;
        check_against_interpreter("entry point", &text, 3, regs, &numbered_bytes(1), &numbered_bytes(101));
    }
}

#[test]
fn issue16_loop_exits_with_a_second_way_into_the_loop() {
    // 8-byte copy loop 1..=7; block 7 is also entered from 0. The loop leaves to 8, the next block.
    let copy = pack(&[
        enc(0x15, 5, 0, 6, 1),    // 0: if r5 == 1 goto 7
        enc(0x79, 7, 1, 0, 0),    // 1: r7 = [r1]
        enc(0x7b, 2, 7, 0, 0),    // 2: [r2] = r7
        enc(0x07, 1, 0, 0, 8),    // 3
        enc(0x07, 2, 0, 0, 8),    // 4
        enc(0x07, 4, 0, 0, 1),    // 5: r4 += 1
        enc(0x3d, 4, 3, 1, 0),    // 6: if r4 >= r3 goto 8
        enc(0x05, 0, 0, -7, 0),   // 7: goto 1
        enc(0xbf, 0, 4, 0, 0),    // 8
        enc(0x95, 0, 0, 0, 0),    // 9
    ]);
    // 8-byte compare loop 1..=7; block 4 is also entered from 0. A mismatch leaves to 8.
    let compare = pack(&[
        enc(0x15, 5, 0, 3, 1),    // 0: if r5 == 1 goto 4
        enc(0x79, 6, 1, 0, 0),    // 1: r6 = [r1]
        enc(0x79, 7, 2, 0, 0),    // 2: r7 = [r2]
        enc(0x5d, 6, 7, 4, 0),    // 3: if r6 != r7 goto 8
        enc(0x07, 1, 0, 0, 8),    // 4
        enc(0x07, 2, 0, 0, 8),    // 5
        enc(0x07, 4, 0, 0, 1),    // 6: r4 += 1
        enc(0xad, 4, 3, -7, 0),   // 7: if r4 < r3 goto 1
        enc(0xbf, 0, 4, 0, 0),    // 8
        enc(0x95, 0, 0, 0, 0),    // 9
    ]);
    let left = numbered_bytes(1);
    let mut right = left.clone();
    right[41] ^= 0x80;
    for (r3, r5) in [(1u64, 0u64), (4, 0), (7, 0), (7, 1)] {
        let mut regs = [0u64; 11];
        regs[3] = r3;
        regs[5] = r5;
        check_against_interpreter("copy loop", &copy, 0, regs, &left, &numbered_bytes(101));
        check_against_interpreter("compare loop", &compare, 0, regs, &left, &right);
    }
}

/// Random straight-line programs with side exits, made of the pieces that the block compiler fuses:
/// length checks with instructions before their subtraction, derived pointers, and shared tails.
#[test]
fn issue16_random_fused_blocks_match_interpreter() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut pick = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) % n
    };
    for case in 0..4_000 {
        let mut code: Vec<u64> = Vec::new();
        let mut side_exits: Vec<usize> = Vec::new();
        let mut tails: Vec<usize> = Vec::new();
        for _ in 0..3 + pick(8) {
            let data = 5 + pick(5) as u8;
            let base = 1 + pick(2) as u8;
            let any = [1, 2, 3, 4, 5, 6, 7, 8, 9][pick(9) as usize];
            let off = 8 * pick(6) as i16;
            match pick(8) {
                0 | 1 => code.push(enc([0x79, 0x71][pick(2) as usize], data, base, off, 0)),
                2 => code.push(enc([0x7b, 0x73][pick(2) as usize], base, data, off, 0)),
                3 | 4 => {
                    let len = 3 + pick(2) as u8;
                    let k = 1 + pick(6) as i32;
                    side_exits.push(code.len());
                    code.push(enc(0xa5, len, 0, 0, k));
                    match pick(4) {
                        0 => {}
                        1 => code.push(enc(0xbf, data, base, 0, 0)),
                        2 => {
                            code.push(enc(0xbf, data, base, 0, 0));
                            code.push(enc(0x07, data, 0, 0, 8 * pick(4) as i32));
                        }
                        _ => {
                            code.push(enc(0xbf, data, any, 0, 0));
                            code.push(enc(0x0f, data, [data, any][pick(2) as usize], 0, 0));
                        }
                    }
                    code.push(enc(0x07, len, 0, 0, -k));
                    if pick(2) == 0 {
                        code.push(enc(0x79, 5 + pick(5) as u8, data, 0, 0));
                    }
                }
                5 => {
                    side_exits.push(code.len());
                    code.push(enc([0x15, 0x55, 0x25][pick(3) as usize], any, 0, 0, pick(4) as i32));
                }
                6 => {
                    tails.push(code.len());
                    code.push(enc(0x05, 0, 0, 0, 0));
                }
                _ => {
                    code.push(enc(0xbf, data, base, 0, 0));
                    code.push(enc(0x07, data, 0, 0, off as i32));
                    code.push(enc(0x79, 5 + pick(5) as u8, data, 0, 0));
                }
            }
        }
        code.push(enc(0xb7, 0, 0, 0, 1));
        code.push(enc(0x95, 0, 0, 0, 0));
        let jump_to = |from: usize, to: usize| ((to as i16 - from as i16 - 1) as u16 as u64) << 16;
        for at in side_exits {
            if pick(3) != 0 || code.len() % 2 == 0 {
                code[at] |= jump_to(at, code.len());
                code.push(enc(0xb7, 0, 0, 0, 2 + at as i32));
                code.push(enc(0x95, 0, 0, 0, 0));
            } else {
                code[at] |= jump_to(at, code.len() - 1);
            }
        }
        for at in tails {
            code[at] |= jump_to(at, code.len());
            code.push(enc(0x07, 4, 0, 0, 1));
            code.push(enc(0x05, 0, 0, 0, 0) | jump_to(code.len(), at + 1));
        }
        let text = pack(&code);
        let mut regs = [0u64; 11];
        regs[3] = pick(24);
        regs[4] = pick(24);
        for r in 5..10 {
            regs[r] = [0, 1, A1 + 8, A2 + 16][pick(4) as usize];
        }
        check_against_interpreter(&format!("case {case}"), &text, 0, regs, &numbered_bytes(1), &numbered_bytes(101));
    }
}

// ============================================================================
// Issue #67: a callee without a frame of its own that is left for code compiled elsewhere
// ============================================================================

/// The caller keeps values in r6..r9 and on its stack around three calls. The callee saves little or nothing, by what it
/// uses, and leaves through `exit_shape` for a target near or far: far is outside the code that is compiled with it. There
/// it uses all registers and its stack, so that they have to be as after a plain call.
#[test]
fn issue67_a_callee_is_left_in_every_way_near_and_far() {
    const CALLEE: usize = 24;
    // What the callee uses, which decides what is saved for it.
    let uses: [(&str, &[u64]); 7] = [
        ("nothing", &[]),
        ("r6", &[enc(0xb7, 6, 0, 0, 61)]),
        ("stack", &[enc(0x7b, 10, 1, -16, 0)]),
        ("r6 and stack", &[enc(0xb7, 6, 0, 0, 61), enc(0x7b, 10, 1, -16, 0)]),
        ("r6, r7", &[enc(0xb7, 6, 0, 0, 61), enc(0xb7, 7, 0, 0, 71)]),
        ("r6, r7, r8", &[enc(0xb7, 6, 0, 0, 61), enc(0xb7, 7, 0, 0, 71), enc(0xb7, 8, 0, 0, 81)]),
        ("all", &[enc(0xb7, 6, 0, 0, 61), enc(0xb7, 7, 0, 0, 71), enc(0xb7, 8, 0, 0, 81), enc(0xb7, 9, 0, 0, 91)]),
    ];
    // Code that jumps to the target or goes on behind it. `LEAVE` stands for the offset.
    const LEAVE: i16 = i16::MAX;
    let shapes: [(&str, &[u64]); 11] = [
        ("ja", &[enc(0x05, 0, 0, LEAVE, 0)]),
        ("jeq", &[enc(0x1d, 3, 4, LEAVE, 0)]),
        ("jne, then ja", &[enc(0x5d, 3, 4, 1, 0), enc(0x05, 0, 0, LEAVE, 0)]),
        ("loop, left at its head", &[enc(0x1d, 3, 4, LEAVE, 0), enc(0x07, 5, 0, 0, 1), enc(0xa5, 5, 0, -3, 15)]),
        ("loop, left in the middle", &[
            enc(0x07, 5, 0, 0, 1),
            enc(0x1d, 5, 3, LEAVE, 0),
            enc(0x07, 0, 0, 0, 3),
            enc(0xa5, 5, 0, -4, 15),
        ]),
        ("loop, left at its end", &[enc(0x07, 5, 0, 0, 1), enc(0xa5, 5, 0, -2, 15), enc(0x05, 0, 0, LEAVE, 0)]),
        ("loop over account bytes", &[
            enc(0xbf, 0, 1, 0, 0),
            enc(0x0f, 0, 5, 0, 0),
            enc(0x71, 0, 0, 0, 0),
            enc(0x1d, 0, 3, LEAVE, 0),
            enc(0x07, 5, 0, 0, 1),
            enc(0xa5, 5, 0, -6, 15),
        ]),
        ("loop that compares two accounts", &[
            enc(0xbf, 0, 1, 0, 0),
            enc(0x0f, 0, 5, 0, 0),
            enc(0x71, 0, 0, 0, 0),
            enc(0xbf, 4, 2, 0, 0),
            enc(0x0f, 4, 5, 0, 0),
            enc(0x71, 4, 4, 0, 0),
            enc(0x5d, 0, 4, LEAVE, 0),
            enc(0x07, 5, 0, 0, 1),
            enc(0xa5, 5, 0, -9, 32),
        ]),
        ("length check", &[enc(0xa5, 3, 0, LEAVE, 4), enc(0x07, 3, 0, 0, -4), enc(0xbf, 0, 3, 0, 0)]),
        ("overflow check", &[
            enc(0xbf, 5, 3, 0, 0),
            enc(0x0f, 5, 4, 0, 0),
            enc(0xb7, 0, 0, 0, 1),
            enc(0xad, 5, 3, 1, 0),
            enc(0xb7, 0, 0, 0, 0),
            enc(0x57, 0, 0, 0, 1),
            enc(0x55, 0, 0, LEAVE, 0),
            enc(0x15, 5, 0, 1, 0),
            enc(0x07, 5, 0, 0, 1),
        ]),
        ("comparison as a number", &[
            enc(0xb7, 0, 0, 0, 1),
            enc(0x1d, 3, 4, 1, 0),
            enc(0xb7, 0, 0, 0, 0),
            enc(0x55, 0, 0, LEAVE, 0),
        ]),
    ];
    for (used, prologue) in uses {
        for (shape, code) in shapes {
            for distance in [40usize, 255, 256, 300, 700] {
                let mut text = vec![
                    enc(0xb7, 6, 0, 0, 1006),
                    enc(0xb7, 7, 0, 0, 1007),
                    enc(0xb7, 8, 0, 0, 1008),
                    enc(0xb7, 9, 0, 0, 1009),
                    enc(0x7a, 10, 0, -8, 7),
                ];
                for round in 0..3 {
                    text.push(enc(0xb7, 5, 0, 0, 0));
                    text.push(enc(0x85, 0, 0, 0, CALLEE as i32));
                    text.push(enc(0x7b, 10, 0, -24 - 8 * round, 0));
                }
                text.push(enc(0x79, 5, 10, -8, 0));
                text.push(enc(0x95, 0, 0, 0, 0));
                text.resize(CALLEE, enc(0x95, 0, 0, 0, 0));
                text.extend(prologue);
                for insn in code {
                    let leave = (insn >> 16) as u16 as i16 == LEAVE;
                    let off = (CALLEE + distance - text.len() - 1) as u64;
                    text.push(if leave { (insn & !0xffff_0000) | (off << 16) } else { *insn });
                }
                text.push(enc(0x07, 0, 0, 0, 2));
                text.resize(CALLEE + distance, enc(0x95, 0, 0, 0, 0));
                text.extend([
                    enc(0x7b, 10, 6, -8, 0),
                    enc(0x7b, 10, 7, -16, 0),
                    enc(0x7b, 10, 8, -32, 0),
                    enc(0x7b, 10, 9, -40, 0),
                    enc(0xb7, 6, 0, 0, 62),
                    enc(0xb7, 7, 0, 0, 72),
                    enc(0xb7, 8, 0, 0, 82),
                    enc(0xb7, 9, 0, 0, 92),
                    enc(0xb7, 0, 0, 0, 5),
                    enc(0x95, 0, 0, 0, 0),
                ]);
                let text = pack(&text);
                let (one, mut two) = (numbered_bytes(1), numbered_bytes(1));
                two[20] = 0;
                for (r3, r4) in [(0, 0), (9, 9), (9, 4), (3, 8), (u64::MAX, 2), (12, u64::MAX)] {
                    let mut regs = [0u64; 11];
                    regs[3] = r3;
                    regs[4] = r4;
                    let name = format!("callee uses {used}, {shape}, target {distance} on, r3 = {r3}, r4 = {r4}");
                    check_against_interpreter(&name, &text, 0, regs, &one, &two);
                }
            }
        }
    }
}
