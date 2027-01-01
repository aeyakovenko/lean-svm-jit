//! One check before a group of memory accesses (`find_rce_window`) stands for the checks of all of
//! them (#82). The scan that counts the accesses and the code that emits them each follow which
//! registers point into the checked span, and must agree at every access: if not, the code reads a
//! pointer that is gone, or the compiler stops. Each program runs in the interpreter of this file
//! and in the Eager and the Lazy engine: same result, same registers, same memory, same compute.

use lean_svm_jit::sbpf::Version;
use lean_svm_jit::sbpf_jit::{
    tlb_bucket, SbpfCompileConfig, SbpfCompiledProgram, SbpfExitCode, SbpfJitContext, TlbEntry,
    CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM,
};

const TEXT_VADDR: u64 = 0x1_0000_0000;
const MM_STACK_START: u64 = 0x2_0000_0000;
const A1: u64 = 0x4_0000_0000;
const A2: u64 = 0x4_0010_0000;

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
            return InterpResult {
                exit_code: SbpfExitCode::OutOfCompute,
                regs,
                cu_remaining: cu,
            };
        }
        if pc >= num_slots {
            cu -= 1;
            return InterpResult {
                exit_code: SbpfExitCode::ExecutionOverrun,
                regs,
                cu_remaining: cu,
            };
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
                    return InterpResult {
                        exit_code: SbpfExitCode::ExecutionOverrun,
                        regs,
                        cu_remaining: cu,
                    };
                }
                let hi = u32::from_le_bytes(
                    text[(pc + 1) * 8 + 4..(pc + 1) * 8 + 8].try_into().unwrap(),
                );
                regs[dst] = (imm_u as u64) | ((hi as u64) << 32);
                pc += 2;
            }
            // ALU64
            0x07 => {
                regs[dst] = regs[dst].wrapping_add(imm64);
                pc += 1;
            }
            0x0f => {
                regs[dst] = regs[dst].wrapping_add(regs[src]);
                pc += 1;
            }
            0x47 => {
                regs[dst] |= imm64;
                pc += 1;
            }
            0x4f => {
                regs[dst] |= regs[src];
                pc += 1;
            }
            0x5f => {
                regs[dst] &= regs[src];
                pc += 1;
            }
            0xaf => {
                regs[dst] ^= regs[src];
                pc += 1;
            }
            0x27 => {
                regs[dst] = regs[dst].wrapping_mul(imm64);
                pc += 1;
            }
            0xbc => {
                regs[dst] = regs[src] as u32 as u64;
                pc += 1;
            }
            0x0c => {
                regs[dst] = (regs[dst] as u32).wrapping_add(regs[src] as u32) as i32 as i64 as u64;
                pc += 1;
            }
            0x17 => {
                regs[dst] = regs[dst].wrapping_sub(imm64);
                pc += 1;
            }
            0x1f => {
                regs[dst] = regs[dst].wrapping_sub(regs[src]);
                pc += 1;
            }
            0x57 => {
                regs[dst] &= imm64;
                pc += 1;
            }
            0x67 => {
                regs[dst] = regs[dst].wrapping_shl(imm_u & 63);
                pc += 1;
            }
            0x77 => {
                regs[dst] = regs[dst].wrapping_shr(imm_u & 63);
                pc += 1;
            }
            0xb7 => {
                regs[dst] = imm64;
                pc += 1;
            }
            0xbf => {
                regs[dst] = regs[src];
                pc += 1;
            }
            // ALU32
            0x04 => {
                regs[dst] = (regs[dst] as u32).wrapping_add(imm_u) as i32 as i64 as u64;
                pc += 1;
            }
            0xb4 => {
                regs[dst] = imm_u as u64;
                pc += 1;
            }
            0x37 => {
                if imm64 == 0 {
                    return InterpResult {
                        exit_code: SbpfExitCode::DivideByZero,
                        regs,
                        cu_remaining: cu,
                    };
                }
                regs[dst] /= imm64;
                pc += 1;
            }
            0x3f => {
                if regs[src] == 0 {
                    return InterpResult {
                        exit_code: SbpfExitCode::DivideByZero,
                        regs,
                        cu_remaining: cu,
                    };
                }
                regs[dst] /= regs[src];
                pc += 1;
            }
            // LDX
            0x71 | 0x69 | 0x61 | 0x79 => {
                let w = match opc {
                    0x71 => 1,
                    0x69 => 2,
                    0x61 => 4,
                    _ => 8,
                };
                let addr = regs[src].wrapping_add(o16 as i64 as u64);
                match read_mem(regions, addr, w) {
                    Some(v) => {
                        regs[dst] = v;
                        pc += 1;
                    }
                    None => {
                        return InterpResult {
                            exit_code: SbpfExitCode::AccessViolation,
                            regs,
                            cu_remaining: cu,
                        }
                    }
                }
            }
            // STX
            0x73 | 0x6b | 0x63 | 0x7b => {
                let w = match opc {
                    0x73 => 1,
                    0x6b => 2,
                    0x63 => 4,
                    _ => 8,
                };
                let addr = regs[dst].wrapping_add(o16 as i64 as u64);
                if !write_mem(regions, addr, w, regs[src]) {
                    return InterpResult {
                        exit_code: SbpfExitCode::AccessViolation,
                        regs,
                        cu_remaining: cu,
                    };
                }
                pc += 1;
            }
            // ST_IMM
            0x72 | 0x6a | 0x62 | 0x7a => {
                let w = match opc {
                    0x72 => 1,
                    0x6a => 2,
                    0x62 => 4,
                    _ => 8,
                };
                let addr = regs[dst].wrapping_add(o16 as i64 as u64);
                if !write_mem(regions, addr, w, imm64) {
                    return InterpResult {
                        exit_code: SbpfExitCode::AccessViolation,
                        regs,
                        cu_remaining: cu,
                    };
                }
                pc += 1;
            }
            // Jumps
            0x05 => {
                pc = ((pc as isize) + 1 + (o16 as isize)) as usize;
            }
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
                    if t >= 0 && (t as usize) < num_slots {
                        Some(t as usize)
                    } else {
                        None
                    }
                } else {
                    lookup_internal(imm_u)
                };
                let Some(t) = tgt else {
                    return InterpResult {
                        exit_code: SbpfExitCode::CallOutsideTextSegment,
                        regs,
                        cu_remaining: cu,
                    };
                };
                if frames.len() + 1 >= cfg.max_call_depth {
                    return InterpResult {
                        exit_code: SbpfExitCode::CallDepthExceeded,
                        regs,
                        cu_remaining: cu,
                    };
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
                    return InterpResult {
                        exit_code: SbpfExitCode::CallOutsideTextSegment,
                        regs,
                        cu_remaining: cu,
                    };
                }
                let diff = vaddr - cfg.text_vaddr;
                if (diff & 7) != 0 {
                    return InterpResult {
                        exit_code: SbpfExitCode::CallOutsideTextSegment,
                        regs,
                        cu_remaining: cu,
                    };
                }
                let t = (diff >> 3) as usize;
                if t >= num_slots || is_lddw_hi[t] {
                    return InterpResult {
                        exit_code: SbpfExitCode::CallOutsideTextSegment,
                        regs,
                        cu_remaining: cu,
                    };
                }
                if frames.len() + 1 >= cfg.max_call_depth {
                    return InterpResult {
                        exit_code: SbpfExitCode::CallDepthExceeded,
                        regs,
                        cu_remaining: cu,
                    };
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
                    return InterpResult {
                        exit_code: SbpfExitCode::Ok,
                        regs,
                        cu_remaining: cu,
                    };
                }
            }
            other => panic!("interp_run: unsupported opcode 0x{other:02x} at pc={pc}"),
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn pick<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.below(v.len() as u64) as usize]
    }
}

const DATA: usize = 192;
const PAD: usize = 1 << 17;
const SLOTS: [i16; 4] = [-8, -16, -24, -32];

/// Random body: pointers in r1, r2 (and copies), values, spills, sums, branches forward.
fn gen(r: &mut Rng) -> Vec<u64> {
    let mut t: Vec<u64> = Vec::new();
    let n = 6 + r.below(26);
    let nregs = 4 + r.below(6);
    let off = |r: &mut Rng| -> i16 {
        match r.below(12) {
            0 => 180 + r.below(20) as i16,
            1 => -(r.below(16) as i16),
            _ => (r.below(12) * 8) as i16,
        }
    };
    if r.below(3) == 0 {
        let d = r.below(nregs) as u8;
        let v = r.pick(&[A1, A2]);
        t.extend(enc_lddw(d, v));
        if r.below(2) == 0 {
            t.extend(enc_lddw(r.below(nregs) as u8, v));
        }
    }
    let mut ends: Vec<usize> = Vec::new();
    for _ in 0..n {
        let d = r.below(nregs) as u8;
        let s = r.below(nregs) as u8;
        let p = if r.below(4) == 0 {
            s
        } else {
            r.pick(&[1u8, 1, 2, 3])
        };
        match r.below(44) {
            0..=6 => {
                let o = off(r);
                t.push(enc(r.pick(&[0x79, 0x79, 0x61, 0x69, 0x71]), d, p, o, 0))
            }
            7..=9 => {
                let o = off(r);
                t.push(enc(r.pick(&[0x7b, 0x7b, 0x63, 0x73]), p, s, o, 0))
            }
            10 => {
                let o = off(r);
                t.push(enc(
                    r.pick(&[0x7a, 0x62, 0x72]),
                    p,
                    0,
                    o,
                    r.below(100) as i32,
                ))
            }
            11..=14 => t.push(enc(0xbf, d, s, 0, 0)),
            15 | 16 => t.push(enc(
                r.pick(&[0x07, 0x17]),
                d,
                0,
                0,
                r.pick(&[0, 1, 8, 16, 24, 8, -8, 40000]),
            )),
            17 => {
                t.push(enc(0xbf, d, s, 0, 0));
                t.push(enc(
                    r.pick(&[0x07, 0x17]),
                    d,
                    0,
                    0,
                    r.pick(&[8, 16, -8, 32]),
                ))
            }
            18 => {
                let b = r.below(nregs) as u8;
                t.push(enc(0xbf, d, s, 0, 0));
                t.push(enc(0x0f, d, b, 0, 0));
                if r.below(2) == 0 {
                    t.push(enc(0x07, d, 0, 0, r.pick(&[8, 16])))
                }
            }
            19 => t.push(enc(0x0f, d, s, 0, 0)),
            20..=22 => t.push(enc(0x7b, 10, s, r.pick(&SLOTS), 0)),
            23..=25 => t.push(enc(0x79, d, 10, r.pick(&SLOTS), 0)),
            26 => t.extend(enc_lddw(d, r.pick(&[A1, A2, 5, 1 << 40]))),
            27 => t.push(enc(r.pick(&[0xb7, 0xb4]), d, 0, 0, r.pick(&[0, 1, 1, 8]))),
            28 => {
                t.push(enc(
                    r.pick(&[0x15, 0x55, 0x25, 0xa5]),
                    d,
                    0,
                    1,
                    r.below(3) as i32,
                ));
                t.push(enc(
                    r.pick(&[0xb7, 0xbf, 0x07, 0x0f]),
                    s,
                    r.below(nregs) as u8,
                    0,
                    1,
                ))
            }
            29 => {
                ends.push(t.len());
                t.push(enc(r.pick(&[0x15, 0x55, 0x1d, 0x2d, 0xa5]), d, s, 0, 0))
            }
            30 => {
                let x = d;
                t.push(enc(0xb7, x, 0, 0, 1));
                t.push(enc(r.pick(&[0x15, 0x55, 0xa5]), s, 0, 1, 3));
                t.push(enc(0xb7, x, 0, 0, 0));
                if r.below(2) == 0 {
                    t.push(enc(r.pick(&[0x55, 0x15]), x, 0, 1, 0));
                    t.push(enc(0x07, r.below(nregs) as u8, 0, 0, 1))
                }
            }
            31 => {
                let o = off(r);
                t.push(enc(0x79, d, p, o, 0));
                t.push(enc(r.pick(&[0x07, 0x17, 0x0f, 0x1f, 0x47]), d, s, 0, 5));
                t.push(enc(0x7b, p, d, o, 0))
            }
            32 => t.push(enc(
                r.pick(&[0x67, 0x77, 0x27, 0x57, 0x5f, 0xaf, 0xbc, 0x0c, 0x04, 0x4f]),
                d,
                s,
                0,
                r.pick(&[1, 2, 3, 32]),
            )),
            34 => {
                let k = r.pick(&[32760, 32768, 40000, 65536, i32::MIN]);
                t.push(enc(r.pick(&[0x07, 0x17]), d, 0, 0, k))
            }
            35 => {
                let k = r.pick(&[32760, 32768, 40000]);
                t.push(enc(0xbf, d, p, 0, 0));
                t.push(enc(0x07, d, 0, 0, k));
                if r.below(2) == 0 {
                    t.push(enc(0xbf, s, d, 0, 0));
                }
                t.push(enc(0x17, d, 0, 0, k - 8))
            }
            36 => {
                let b = r.below(nregs) as u8;
                let (x, y) = (r.below(nregs) as u8, r.below(nregs) as u8);
                for z in [x, y] {
                    t.push(enc(0xbf, z, p, 0, 0));
                    t.push(enc(0x0f, z, b, 0, 0));
                }
                t.push(enc(0x79, r.below(nregs) as u8, x, 0, 0));
                t.push(enc(0x79, r.below(nregs) as u8, y, 8, 0))
            }
            37 | 38 => {
                t.push(enc(0xbf, d, 10, 0, 0));
                t.push(enc(
                    r.pick(&[0x07, 0x07, 0x17]),
                    d,
                    0,
                    0,
                    r.pick(&[-8, -16, -24, -32, -40, 8]),
                ))
            }
            39 => {
                let x = r.pick(&SLOTS);
                t.push(enc(0x7b, 10, p, x, 0));
                t.push(enc(0x7b, p, s, 8, 0));
                t.push(enc(0x79, d, 10, x, 0));
                t.push(enc(0x79, s, d, 16, 0))
            }
            40 => {
                let x = r.pick(&SLOTS);
                t.push(enc(
                    r.pick(&[0x7a, 0x62, 0x73]),
                    10,
                    s,
                    x + r.pick(&[0, 4]),
                    3,
                ))
            }
            41 => {
                let x = r.pick(&SLOTS);
                t.push(enc(0x79, d, 10, x, 0));
                t.push(enc(r.pick(&[0x07, 0x0f]), d, s, 0, 8));
                t.push(enc(0x7b, 10, d, x, 0))
            }
            42 => {
                ends.push(t.len());
                t.push(enc(r.pick(&[0xa5, 0xad, 0x2d]), d, s, 0, 8));
                if r.below(2) == 0 {
                    t.push(enc(0xbf, r.below(nregs) as u8, s, 0, 0));
                }
                t.push(enc(r.pick(&[0x17, 0x17, 0x1f]), d, s, 0, 8))
            }
            43 => {
                let b = r.below(nregs) as u8;
                t.push(enc(0xbf, d, s, 0, 0));
                t.push(enc(r.pick(&[0x67, 0x27]), d, 0, 0, r.pick(&[1, 2, 3])));
                t.push(enc(0x0f, d, b, 0, 0))
            }
            _ => {
                let b = r.below(nregs) as u8;
                t.push(enc(0xa5, d, 0, 2, 4));
                t.push(enc(0x17, d, 0, 0, 4));
                t.push(enc(0xbf, b, s, 0, 0))
            }
        }
    }
    let exit = t.len();
    for e in ends {
        t[e] |= ((exit - e - 1) as u64) << 16;
    }
    if r.below(2) == 0 {
        for k in 0..10 {
            t.push(enc(0x7b, 10, k, -72 - 8 * k as i16, 0));
        }
    }
    // The last branches with a fixed distance may point just behind the exit: one more exit there.
    t.push(enc(0x95, 0, 0, 0, 0));
    t.push(enc(0x95, 0, 0, 0, 0));
    t
}

/// The same program in the encoding of V2; what V2 computes otherwise becomes a `mov r9, r9`.
fn to_v2(t: &[u64]) -> Vec<u64> {
    let mut out = t.to_vec();
    let mut i = 0;
    while i < t.len() {
        let op = t[i] as u8;
        let with = |op: u8| (t[i] & !0xFF) | op as u64;
        out[i] = match op {
            0x71 => with(0x2c),
            0x69 => with(0x3c),
            0x61 => with(0x8c),
            0x79 => with(0x9c),
            0x73 => with(0x2f),
            0x6b => with(0x3f),
            0x63 => with(0x8f),
            0x7b => with(0x9f),
            0x72 => with(0x27),
            0x6a => with(0x37),
            0x62 => with(0x87),
            0x7a => with(0x97),
            0x17 => enc(
                0x07,
                (t[i] >> 8) as u8 & 15,
                0,
                0,
                ((t[i] >> 32) as i32).wrapping_neg(),
            ),
            0x18 => {
                out[i + 1] = enc(0xf7, (t[i] >> 8) as u8 & 15, 0, 0, (t[i + 1] >> 32) as i32);
                out[i] = with(0xb4);
                i += 2;
                continue;
            }
            _ => t[i],
        };
        i += 1;
    }
    out
}

fn check(t: &[u64], seed: u64) -> Option<String> {
    let mut cfg = default_cfg();
    cfg.version = [
        Version::V0,
        Version::V0,
        Version::V0,
        Version::V1,
        Version::V2,
        Version::V3,
        Version::V4,
        Version::V0,
    ][(seed % 8) as usize];
    let plain: Vec<u64> = if cfg.version == Version::V2 {
        t.iter()
            .map(|&w| {
                if matches!(w as u8, 0x04 | 0x0c | 0x27 | 0xbc)
                    || (w as u8 == 0x17 && (w >> 32) as i32 == i32::MIN)
                {
                    enc(0xbf, 9, 9, 0, 0)
                } else {
                    w
                }
            })
            .collect()
    } else {
        t.to_vec()
    };
    let ref_text = pack(&plain);
    let text = if cfg.version == Version::V2 {
        pack(&to_v2(&plain))
    } else {
        pack(t)
    };
    let mut r = Rng(seed ^ 0xABCD);
    let mut regs = [0u64; 11];
    for x in regs.iter_mut().take(10) {
        *x = r.pick(&[0, 1, 8, 16, 7, A1, A2, A2 + 8]);
    }
    regs[1] = A1 + r.pick(&[0, 0, 0, 8, 64]);
    regs[2] = r.pick(&[A2, A2, A1, A1 + 8]);
    regs[3] = r.pick(&[A1, A2, regs[1], regs[2]]);
    let fill = |base: u64| {
        let mut v: Vec<u8> = Vec::with_capacity(DATA);
        let mut q = Rng(seed ^ base);
        while v.len() < DATA {
            let w = q.pick(&[0u64, 1, 3, A1, A2, A1 + 16, A2 + 8, 0x77]);
            v.extend(w.to_le_bytes());
        }
        v
    };
    let (d1, d2) = (fill(A1), fill(A2));
    let v2 = cfg.version == Version::V2;
    let cu = if !v2 && r.below(8) == 0 {
        1 + r.below(t.len() as u64) as i64
    } else {
        10_000
    };
    let mut ir = vec![
        (MM_STACK_START, vec![0u8; stack_len(cfg)], true),
        (A1, d1.clone(), true),
        (A2, d2.clone(), true),
    ];
    let want = interp_run(cfg, &ref_text, 0, cu, regs, &mut ir, &|_| None);
    for lazy in [false, true] {
        let prog = match std::panic::catch_unwind(|| {
            SbpfCompiledProgram::compile_with_mode(cfg, &text, 0, lazy, &|_| false, &|_| None)
                .unwrap()
        }) {
            Ok(p) => p,
            Err(e) => {
                return Some(format!(
                    "PANIC lazy={lazy}: {}",
                    e.downcast_ref::<String>().cloned().unwrap_or_default()
                ))
            }
        };
        let mut b1 = vec![0xC5u8; PAD * 2 + DATA];
        b1[PAD..PAD + DATA].copy_from_slice(&d1);
        let mut b2 = vec![0xC5u8; PAD * 2 + DATA];
        b2[PAD..PAD + DATA].copy_from_slice(&d2);
        let mut stack = vec![0u8; stack_len(cfg)];
        let (rc, ctx) = {
            let (p1, p2) = (b1[PAD..].as_mut_ptr(), b2[PAD..].as_mut_ptr());
            let (s1, s2) = unsafe {
                (
                    std::slice::from_raw_parts_mut(p1, DATA),
                    std::slice::from_raw_parts_mut(p2, DATA),
                )
            };
            let tbl = SlowMemTable {
                regions: vec![
                    (A1, p1, DATA, true),
                    (A2, p2, DATA, true),
                    (MM_STACK_START, stack.as_mut_ptr(), stack.len(), true),
                ],
            };
            let mut ctx = make_ctx(cfg, cu, regs, &mut stack, s1, s2);
            ctx.user_data = &tbl as *const SlowMemTable as *mut std::ffi::c_void;
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                prog.run_with_text(
                    &mut ctx,
                    0,
                    &text,
                    &|_| false,
                    &|_| None,
                    cow_slow_mem_trampoline,
                )
                .unwrap()
            }));
            match run {
                Ok(rc) => (rc, ctx),
                Err(e) => {
                    return Some(format!(
                        "PANIC lazy={lazy}: {}",
                        e.downcast_ref::<String>().cloned().unwrap_or_default()
                    ))
                }
            }
        };
        let canary = |b: &[u8]| b[..PAD].iter().chain(&b[PAD + DATA..]).any(|&x| x != 0xC5);
        if canary(&b1) || canary(&b2) {
            return Some(format!("HOST WRITE OUTSIDE lazy={lazy}"));
        }
        if rc != want.exit_code {
            return Some(format!(
                "EXIT lazy={lazy}: {rc:?}, should be {:?}",
                want.exit_code
            ));
        }
        if !v2
            && ctx.cu_remaining != want.cu_remaining
            && want.exit_code != SbpfExitCode::OutOfCompute
        {
            return Some(format!(
                "CU lazy={lazy}: {} should be {}",
                ctx.cu_remaining, want.cu_remaining
            ));
        }
        if rc == SbpfExitCode::Ok && ctx.regs[0] != want.regs[0] {
            return Some(format!(
                "R0 lazy={lazy}: {:x} should be {:x}",
                ctx.regs[0], want.regs[0]
            ));
        }
        if b1[PAD..PAD + DATA] != ir[1].1 || b2[PAD..PAD + DATA] != ir[2].1 {
            return Some(format!("MEMORY lazy={lazy}"));
        }
        if want.exit_code == SbpfExitCode::Ok && stack != ir[0].1 {
            return Some(format!("STACK lazy={lazy} {:?}", cfg.version));
        }
    }
    None
}

/// Each shortcut of the emitter that could lose or keep a pointer where the scan did not.
#[test]
fn the_emitter_follows_the_scan_of_a_window() {
    let [a_lo, a_hi] = enc_lddw(1, A1);
    let [b_lo, b_hi] = enc_lddw(3, A1);
    let ldx = |d, s, o| enc(0x79, d, s, o, 0);
    let stx = |d, s, o| enc(0x7b, d, s, o, 0);
    let mov = |d, s| enc(0xbf, d, s, 0, 0);
    let add = |d, k| enc(0x07, d, 0, 0, k);
    let branch = enc(0xa5, 0, 0, 1, 3);
    let exit = enc(0x95, 0, 0, 0, 0);
    let cases: Vec<(&str, Vec<u64>)> = vec![
        (
            "a mov between two equal constants",
            vec![
                b_lo,
                b_hi,
                a_lo,
                a_hi,
                ldx(2, 1, 88),
                mov(3, 1),
                ldx(3, 3, 0),
                stx(1, 4, 8),
                branch,
                mov(9, 9),
                exit,
                exit,
            ],
        ),
        (
            "the same, with a store",
            vec![
                b_lo,
                b_hi,
                a_lo,
                a_hi,
                stx(1, 1, 48),
                mov(3, 1),
                branch,
                mov(9, 9),
                ldx(3, 3, 24),
                stx(1, 1, 16),
                exit,
                exit,
            ],
        ),
        (
            "a pointer read twice from the frame",
            vec![
                ldx(2, 10, -8),
                ldx(0, 2, 32),
                ldx(1, 10, -8),
                ldx(4, 1, 40),
                ldx(1, 2, 0),
                branch,
                mov(9, 9),
                exit,
                exit,
            ],
        ),
        (
            "a pointer moved far away and back",
            vec![
                stx(2, 2, 72),
                mov(0, 1),
                add(0, 32768),
                enc(0x17, 0, 0, 0, 32760),
                stx(1, 1, 72),
                ldx(4, 0, 24),
                ldx(0, 2, 24),
                exit,
                exit,
            ],
        ),
        (
            "two bases at a known distance",
            vec![
                mov(4, 1),
                add(4, 32768),
                mov(2, 4),
                ldx(4, 1, 64),
                stx(2, 3, 40),
                ldx(1, 1, 80),
                exit,
                exit,
            ],
        ),
        (
            "an add to a pointer in the frame",
            vec![
                stx(10, 1, -8),
                ldx(2, 1, 16),
                ldx(2, 10, -8),
                add(2, 8),
                stx(10, 2, -8),
                ldx(2, 10, -8),
                ldx(3, 2, 8),
                exit,
                exit,
            ],
        ),
    ];
    let wrong: Vec<String> = cases
        .iter()
        .filter_map(|(name, t)| {
            (0..400).find_map(|seed| check(t, seed).map(|m| format!("{name}, seed {seed}: {m}")))
        })
        .collect();
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `SEEDS` and `FIRST_SEED` run more or others.
#[test]
fn random_windows_agree_with_the_interpreter() {
    let env = |k: &str, d: u64| {
        std::env::var(k)
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(d)
    };
    let (n, first) = (env("SEEDS", 4_000), env("FIRST_SEED", 0));
    for seed in first..first + n {
        if let Some(m) = check(&gen(&mut Rng(seed)), seed) {
            panic!("seed {seed}: {m}");
        }
    }
}
