//! Optimizing Trace-Batched Lazy JIT + Replay-Stage Safe Multi-Program Batch Cache (`ReplayBatchCache`).
//!
//! ## Classic JIT Optimizations Implemented (All Semantics-Preserving & Formally Backed):
//! 1. **Static `r10` Stack Bounds-Check Elimination (BCE)** (`LeanSvmJit.BountyProofs.stack_r10_static_bounds_safe`):
//!    For sBPF v0 & v3 (`r10` read-only), every `[r10 + off]` load/store with `-4096 <= off` and
//!    `off + width <= 0` is statically proven inside the current 4 KiB stack frame. Compiles to
//!    `mov rcx, [r15 + CTX_STACK_BIAS_OFF]; add rcx, rbp; mov dst, [rcx + off]` (0 branches!),
//!    and keeps `rcx = r10_host` live across consecutive stack ops & pure ALU instructions
//!    (turning 8-spill Rust/LLVM prologues from ~160 x86 insns + 32 branches into 10 insns + 0 branches!).
//! 2. **Intra-Block Contiguous Base-Pointer Span Coalescing (RCE)** (`LeanSvmJit.BountyProofs.coalesced_span_bounds_iff`):
//!    Consecutive loads (or consecutive stores) off the same non-`r10` base register (`r1`, `r6`, etc.)
//!    are coalesced into ONE single region lookup & bounds check covering `[base + min_off, base + max_end)`,
//!    followed by direct 1-instruction `[rcx + (off - min_off)]` loads/stores.
//! 3. **Input-First Region Ordering**:
//!    Since `r10` stack accesses bypass region scanning entirely, non-`r10` checked accesses probe
//!    Region 1 (Input / Account Data) FIRST, then Stack (0), Heap (2), and Rodata (3).
//! 4. **Peephole Idioms**:
//!    - `mov r, 0` → `xor r32, r32` (2B, 0-cycle zeroing idiom)
//!    - Identity ALU immediates (`+0`, `-0`, `|0`, `^0`, `<<0`, `>>0`, `& -1`, `*1`) → elided (0B)
//!    - Power-of-2 unsigned `DivImm`/`ModImm` → `shr` / `and` (1 cycle vs ~35 cycles for x86 `div`)
//!    - Non-zero immediate `DivImm`/`ModImm` & non-`{0,-1}` `SdivImm`/`SmodImm` → skip `#DE` guards!
//! 5. **Trace-Batched Lazy Compilation + Direct `jmp rel32` / `jcc rel32` Backpatching (TB Chaining)**:
//!    Compiles up to `MAX_TRACE_BLOCKS = 16` contiguous forward blocks per miss with ONE shared
//!    prologue/epilogue and ONE `mprotect(RW -> RX)` window, 0-byte fallthroughs, direct `jmp rel32` /
//!    `jcc rel32` to already-compiled blocks, and automatic backpatching of cold edges once targets compile!
//! 6. **Replay-Stage Safe Multi-Program Batch Cache (`ReplayBatchCache`)**:
//!    Single upfront fixed allocation (`FixedNativeArena` + fixed-capacity program slot pool + scratch)
//!    safely caching compiled traces across a batch of `N` transactions (and multiple programs) using
//!    monotonic `(program_id, program_epoch, arena_epoch)` keys — `0` heap allocs, `0` `mmap`s, and
//!    `0` `mprotect`s on tx #2..#N, with instant O(1) invalidation on program upgrade or arena wrap!

use std::collections::HashMap;

use crate::jit::{
    map_reg, ExitCode, JitContext, JitRegion, CTX_CALLX_TBL_OFF, CTX_CALL_DEPTH_OFF, CTX_CU_OFF,
    CTX_EXIT_CODE_OFF, CTX_FRAMES_OFF, CTX_NEXT_PC_OFF, CTX_NUM_SLOTS_OFF, CTX_REGIONS_OFF,
    CTX_REGS_OFF, CTX_STACK_BIAS_OFF, CTX_SYSCALL_OFF, CTX_TRAMPOLINE_OFF, EXIT_CODE_CONTINUE,
    FRAME_STRIDE, MAX_CALL_DEPTH, REGION_STRIDE,
};
use crate::memory::{MM_HEAP_START, MM_INPUT_START, MM_STACK_START, STACK_FRAME_SIZE};
use crate::sbpf::{
    jump_target_pc, parse_elf, verify_loaded_elf, AluOp, BasicBlock, EndianKind, Insn as SbpfInsn,
    JmpCond, MemWidth, VerifiedProgram, Version,
};
use crate::x64::{self, Cond, Insn as X64Insn, Reg};

const MAX_TRACE_BLOCKS: usize = 16;
/// Hard anti-DoS cap on total sBPF instructions compiled per trace (even if an attacker crafts a
/// single 100,000-instruction branchless basic block!). Guarantees every trace fits strictly inside
/// the upfront pre-allocated `OptTraceScratch` buffers with ZERO heap reallocations (`≤ 512 * 66` items).
pub const MAX_TRACE_INSNS: usize = 512;

const LBL_EPILOGUE: usize = 0;
const LBL_EPILOGUE_NOSTORE: usize = 1;
const LBL_TRAP_OOC: usize = 2;
const LBL_TRAP_DIV: usize = 3;
const LBL_TRAP_ACCESS: usize = 4;
const LBL_TRAP_DEPTH: usize = 5;
const LBL_TRAP_CALLX: usize = 6;
const LBL_TRAP_OVERRUN: usize = 7;
const LBL_HELPER_MEM_READ: usize = 8;
const LBL_HELPER_MEM_WRITE: usize = 9;
const LBL_TRACE_BASE: usize = 16; // 16 .. 16 + MAX_TRACE_BLOCKS
const LBL_EAGER_BASE: usize = 0x1000_0000;
const LBL_LOCAL_BASE: usize = 0x2000_0000;

const ALL_GUEST_REGS: [(usize, Reg); 11] = [
    (0, Reg::R8),
    (1, Reg::Rdi),
    (2, Reg::Rsi),
    (3, Reg::R9),
    (4, Reg::R10),
    (5, Reg::R11),
    (6, Reg::Rbx),
    (7, Reg::R12),
    (8, Reg::R13),
    (9, Reg::R14),
    (10, Reg::Rbp),
];

#[inline]
const fn sext32_to_64(imm: i32) -> u64 {
    (imm as i64) as u64
}

#[inline]
const fn zext32(x: u64) -> u64 {
    x & 0xFFFF_FFFF
}

#[inline]
const fn map_jmp_cond(c: JmpCond) -> Cond {
    match c {
        JmpCond::Eq => Cond::E,
        JmpCond::Ne => Cond::Ne,
        JmpCond::Gt => Cond::A,
        JmpCond::Ge => Cond::Ae,
        JmpCond::Lt => Cond::B,
        JmpCond::Le => Cond::Be,
        JmpCond::Sgt => Cond::G,
        JmpCond::Sge => Cond::Ge,
        JmpCond::Slt => Cond::L,
        JmpCond::Sle => Cond::Le,
        JmpCond::Set => Cond::Ne,
    }
}

#[derive(Debug, Clone, Copy)]
enum OptItem {
    Insn(X64Insn),
    Label(usize),
    JmpLbl(usize),
    JccLbl(Cond, usize),
    /// Internal leaf `call rel32` to shared L1i-hot memory-translation helper.
    CallLbl(usize),
    /// Direct 5-byte `jmp rel32` to an already-compiled external native address in the shared arena.
    JmpExtAddr(u64),
    /// Direct 6-byte `jcc rel32` to an already-compiled external native address in the shared arena.
    JccExtAddr(Cond, u64),
    /// Patchable 5-byte `jmp rel32` currently targeting a cold miss stub `miss_lbl`, recorded for
    /// backpatching once `tgt_pc` is compiled!
    JmpPatchable { miss_lbl: usize, tgt_pc: usize },
    /// Patchable 6-byte `jcc rel32` currently targeting a cold miss stub `miss_lbl`, recorded for
    /// backpatching once `tgt_pc` is compiled!
    JccPatchable { cc: Cond, miss_lbl: usize, tgt_pc: usize },
}

impl OptItem {
    #[inline]
    const fn byte_len(self) -> usize {
        match self {
            Self::Insn(i) => x64::encoded_len(i),
            Self::Label(_) => 0,
            Self::JmpLbl(_) | Self::CallLbl(_) | Self::JmpExtAddr(_) | Self::JmpPatchable { .. } => 5,
            Self::JccLbl(_, _) | Self::JccExtAddr(_, _) | Self::JccPatchable { .. } => 6,
        }
    }
}

struct OptEmitter {
    items: Vec<OptItem>,
    next_lbl: usize,
    /// Deferred cold miss stubs `(miss_lbl, tgt_pc)` emitted right before epilogue/traps.
    miss_stubs: Vec<(usize, usize)>,
    used_mem_read: bool,
    used_mem_write: bool,
}

impl OptEmitter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            next_lbl: LBL_LOCAL_BASE,
            miss_stubs: Vec::with_capacity(64),
            used_mem_read: false,
            used_mem_write: false,
        }
    }

    fn reset(&mut self) {
        self.items.clear();
        self.next_lbl = LBL_LOCAL_BASE;
        self.miss_stubs.clear();
        self.used_mem_read = false;
        self.used_mem_write = false;
    }

    #[inline]
    fn emit(&mut self, i: X64Insn) {
        self.items.push(OptItem::Insn(i));
    }

    #[inline]
    fn emit_all(&mut self, insns: &[X64Insn]) {
        for &i in insns {
            self.items.push(OptItem::Insn(i));
        }
    }

    #[inline]
    fn label(&mut self, id: usize) {
        self.items.push(OptItem::Label(id));
    }

    #[inline]
    fn jmp(&mut self, id: usize) {
        self.items.push(OptItem::JmpLbl(id));
    }

    #[inline]
    fn jcc(&mut self, cc: Cond, id: usize) {
        self.items.push(OptItem::JccLbl(cc, id));
    }

    #[inline]
    fn call_lbl(&mut self, id: usize) {
        self.items.push(OptItem::CallLbl(id));
    }

    #[inline]
    fn fresh_label(&mut self) -> usize {
        let id = self.next_lbl;
        self.next_lbl += 1;
        id
    }

    fn add_miss_stub(&mut self, tgt_pc: usize) -> usize {
        for &(lbl, pc) in &self.miss_stubs {
            if pc == tgt_pc {
                return lbl;
            }
        }
        let lbl = self.fresh_label();
        self.miss_stubs.push((lbl, tgt_pc));
        lbl
    }
}

fn emit_load_guest_regs(e: &mut OptEmitter) {
    for &(idx, xr) in &ALL_GUEST_REGS {
        e.emit(X64Insn::Load64(xr, Reg::R15, CTX_REGS_OFF + (idx as i32) * 8));
    }
}

fn emit_store_guest_regs(e: &mut OptEmitter) {
    for &(idx, xr) in &ALL_GUEST_REGS {
        e.emit(X64Insn::Store64(Reg::R15, xr, CTX_REGS_OFF + (idx as i32) * 8));
    }
}

/// Build the 1-time shared native entry trampoline (`extern "C" fn(ctx_ptr: *mut u8, body_addr: u64)`):
/// sets up a standard System V AMD64 frame pointer (`push rbp; mov rbp, rsp`), saves callee-saved regs,
/// sets `r15 = ctx`, loads guest regs `r0..r10`, and jumps to `body_addr`.
#[cfg(all(target_arch = "x86_64", unix))]
fn build_shared_entry_trampoline() -> Vec<u8> {
    let mut e = OptEmitter::with_capacity(32);
    e.emit_all(&[
        X64Insn::PushReg(Reg::Rbp),
        X64Insn::MovRR64(Reg::Rbp, Reg::Rsp),
        X64Insn::PushReg(Reg::Rbx),
        X64Insn::PushReg(Reg::R12),
        X64Insn::PushReg(Reg::R13),
        X64Insn::PushReg(Reg::R14),
        X64Insn::PushReg(Reg::R15),
        X64Insn::PushReg(Reg::Rax),
        X64Insn::MovRR64(Reg::R15, Reg::Rdi),
        X64Insn::MovRR64(Reg::Rax, Reg::Rsi),
    ]);
    emit_load_guest_regs(&mut e);
    e.emit(X64Insn::JmpReg(Reg::Rax));
    let mut bytes = Vec::with_capacity(128);
    for &item in &e.items {
        if let OptItem::Insn(i) = item {
            x64::encode_insn(i, &mut bytes);
        }
    }
    bytes
}

fn emit_prologue(e: &mut OptEmitter) {
    e.emit_all(&[
        X64Insn::PushReg(Reg::Rbp),
        X64Insn::MovRR64(Reg::Rbp, Reg::Rsp),
        X64Insn::PushReg(Reg::Rbx),
        X64Insn::PushReg(Reg::R12),
        X64Insn::PushReg(Reg::R13),
        X64Insn::PushReg(Reg::R14),
        X64Insn::PushReg(Reg::R15),
        X64Insn::PushReg(Reg::Rax),
        X64Insn::MovRR64(Reg::R15, Reg::Rdi),
    ]);
    emit_load_guest_regs(e);
}

/// Shared L1i-hot leaf helper for O(1) bit-shift (`slot = vm_addr >> 32`) guest bounds checking:
/// Input: `rax = vm_addr`, `rcx = span_bytes`.
/// Output: `rcx = host_ptr(rax)` (clobbers only `rax`/`rcx`/`rdx`; 0 guest regs touched).
/// Dispatches directly by 4 GiB Solana virtual address slot (`4=Input`, `2=Stack`, `3=Heap`,
/// `0..2=Rodata` for reads) — ZERO region loop and ZERO miss restores!
/// On out-of-bounds / RO-write fault: discards the 8-byte leaf return address via `pop rdx`
/// and jumps to `LBL_TRAP_ACCESS`.
fn emit_mem_helper(e: &mut OptEmitter, is_store: bool) {
    e.label(if is_store { LBL_HELPER_MEM_WRITE } else { LBL_HELPER_MEM_READ });
    let trap_lbl = e.fresh_label();
    let r_input_lbl = e.fresh_label();
    let r_stack_lbl = e.fresh_label();
    let r_heap_lbl = e.fresh_label();
    let r_rodata_lbl = e.fresh_label();

    // 1-instruction bit-shift dispatch on 4 GiB Solana address slot!
    e.emit_all(&[
        X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
        X64Insn::ShrImm64(Reg::Rdx, 32),
        X64Insn::CmpImm64(Reg::Rdx, 4),
    ]);
    e.jcc(Cond::E, r_input_lbl);
    e.emit(X64Insn::CmpImm64(Reg::Rdx, 2));
    e.jcc(Cond::E, r_stack_lbl);
    e.emit(X64Insn::CmpImm64(Reg::Rdx, 3));
    e.jcc(Cond::E, r_heap_lbl);
    if !is_store {
        e.emit(X64Insn::CmpImm64(Reg::Rdx, 2));
        e.jcc(Cond::B, r_rodata_lbl);
    }
    e.label(trap_lbl);
    e.emit(X64Insn::PopReg(Reg::Rdx));
    e.jmp(LBL_TRAP_ACCESS);

    let emit_single_region = |e: &mut OptEmitter, lbl: usize, r_idx: usize| {
        let r_off = CTX_REGIONS_OFF + (r_idx as i32) * REGION_STRIDE;
        e.label(lbl);
        e.emit_all(&[
            X64Insn::Load64(Reg::Rdx, Reg::R15, r_off),
            X64Insn::SubRR64(Reg::Rax, Reg::Rdx),
        ]);
        e.jcc(Cond::B, trap_lbl);
        e.emit_all(&[
            X64Insn::Load64(Reg::Rdx, Reg::R15, r_off + 8),
            X64Insn::CmpRR64(Reg::Rdx, Reg::Rcx),
        ]);
        e.jcc(Cond::B, trap_lbl);
        e.emit_all(&[
            X64Insn::SubRR64(Reg::Rdx, Reg::Rcx),
            X64Insn::CmpRR64(Reg::Rax, Reg::Rdx),
        ]);
        e.jcc(Cond::A, trap_lbl);
        if is_store {
            e.emit_all(&[
                X64Insn::Load64(Reg::Rdx, Reg::R15, r_off + 24),
                X64Insn::TestRR64(Reg::Rdx, Reg::Rdx),
            ]);
            e.jcc(Cond::E, trap_lbl);
        }
        e.emit_all(&[
            X64Insn::Load64(Reg::Rcx, Reg::R15, r_off + 16),
            X64Insn::AddRR64(Reg::Rcx, Reg::Rax),
            X64Insn::Ret,
        ]);
    };

    emit_single_region(e, r_input_lbl, 1);
    emit_single_region(e, r_stack_lbl, 0);
    emit_single_region(e, r_heap_lbl, 2);
    if !is_store {
        emit_single_region(e, r_rodata_lbl, 3);
    }
}

fn emit_miss_stubs_and_epilogue(e: &mut OptEmitter) {
    // Emit cold miss stubs out-of-line so hot trace code stays maximally dense in L1 i-cache!
    let stubs_len = e.miss_stubs.len();
    for i in 0..stubs_len {
        let (lbl, tgt_pc) = e.miss_stubs[i];
        e.label(lbl);
        e.emit_all(&[
            X64Insn::MovImm64(Reg::Rax, tgt_pc as u64),
            X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
            X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE),
        ]);
        e.jmp(LBL_EPILOGUE);
    }

    e.label(LBL_EPILOGUE);
    emit_store_guest_regs(e);
    e.label(LBL_EPILOGUE_NOSTORE);
    e.emit_all(&[
        X64Insn::PopReg(Reg::Rax),
        X64Insn::PopReg(Reg::R15),
        X64Insn::PopReg(Reg::R14),
        X64Insn::PopReg(Reg::R13),
        X64Insn::PopReg(Reg::R12),
        X64Insn::PopReg(Reg::Rbx),
        X64Insn::PopReg(Reg::Rbp),
        X64Insn::Ret,
    ]);
    for &(lbl, code) in &[
        (LBL_TRAP_OOC, ExitCode::OutOfCompute),
        (LBL_TRAP_DIV, ExitCode::DivByZeroOrOverflow),
        (LBL_TRAP_ACCESS, ExitCode::AccessViolation),
        (LBL_TRAP_DEPTH, ExitCode::CallDepthExceeded),
        (LBL_TRAP_CALLX, ExitCode::InvalidCallTarget),
        (LBL_TRAP_OVERRUN, ExitCode::ExecutionOverrun),
    ] {
        e.label(lbl);
        e.emit(X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, code as i32));
        e.jmp(LBL_EPILOGUE);
    }
    if e.used_mem_read {
        emit_mem_helper(e, false);
    }
    if e.used_mem_write {
        emit_mem_helper(e, true);
    }
}

/// Checked region translation for `[rax, rax + span)` leaving `rcx = host_ptr(rax)`.
/// Calls the shared L1i-hot leaf helper (10 bytes at call site instead of ~180 bytes inline!),
/// probing **Input (Region 1) FIRST**, then Stack (0), Heap (2), and Rodata (3 for loads only).
#[inline]
fn emit_checked_span_translate(e: &mut OptEmitter, is_store: bool, span: i32) {
    e.emit(X64Insn::MovImm32(Reg::Rcx, span as u32));
    if is_store {
        e.used_mem_write = true;
        e.call_lbl(LBL_HELPER_MEM_WRITE);
    } else {
        e.used_mem_read = true;
        e.call_lbl(LBL_HELPER_MEM_READ);
    }
}

#[inline]
fn emit_direct_load(e: &mut OptEmitter, w: MemWidth, xd: Reg, disp: i32) {
    let insn = match w {
        MemWidth::B1 => X64Insn::Load8z(xd, Reg::Rcx, disp),
        MemWidth::B2 => X64Insn::Load16z(xd, Reg::Rcx, disp),
        MemWidth::B4 => X64Insn::Load32(xd, Reg::Rcx, disp),
        MemWidth::B8 => X64Insn::Load64(xd, Reg::Rcx, disp),
    };
    e.emit(insn);
}

#[inline]
fn emit_direct_store_reg(e: &mut OptEmitter, w: MemWidth, xs: Reg, disp: i32) {
    let insn = match w {
        MemWidth::B1 => X64Insn::Store8(Reg::Rcx, xs, disp),
        MemWidth::B2 => X64Insn::Store16(Reg::Rcx, xs, disp),
        MemWidth::B4 => X64Insn::Store32(Reg::Rcx, xs, disp),
        MemWidth::B8 => X64Insn::Store64(Reg::Rcx, xs, disp),
    };
    e.emit(insn);
}

#[inline]
fn emit_direct_store_imm(e: &mut OptEmitter, w: MemWidth, imm: i32, disp: i32) {
    match w {
        MemWidth::B1 => {
            e.emit(X64Insn::MovImm32(Reg::Rax, imm as u32));
            e.emit(X64Insn::Store8(Reg::Rcx, Reg::Rax, disp));
        }
        MemWidth::B2 => {
            e.emit(X64Insn::MovImm32(Reg::Rax, imm as u32));
            e.emit(X64Insn::Store16(Reg::Rcx, Reg::Rax, disp));
        }
        MemWidth::B4 => {
            e.emit(X64Insn::MovImm32(Reg::Rax, imm as u32));
            e.emit(X64Insn::Store32(Reg::Rcx, Reg::Rax, disp));
        }
        MemWidth::B8 => {
            if imm == 0 {
                e.emit(X64Insn::XorRR32(Reg::Rax, Reg::Rax));
            } else {
                e.emit(X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm)));
            }
            e.emit(X64Insn::Store64(Reg::Rcx, Reg::Rax, disp));
        }
    }
}

/// Statically proven safe `[r10 + off]` stack-frame access predicate (matches Lean 4 theorem
/// `LeanSvmJit.BountyProofs.stack_r10_static_bounds_safe`).
#[inline]
pub const fn is_static_r10_stack_access(ver: Version, base: u8, off: i16, w: MemWidth) -> bool {
    !ver.manual_stack_frame_bump()
        && base == 10
        && (off as i32) >= -(STACK_FRAME_SIZE as i32)
        && (off as i32) + (w.bytes() as i32) <= 0
}

fn emit_udiv64(e: &mut OptEmitter, dst: Reg, is_mod: bool, check_zero: bool) {
    if check_zero {
        e.emit(X64Insn::TestRR64(Reg::Rcx, Reg::Rcx));
        e.jcc(Cond::E, LBL_TRAP_DIV);
    }
    e.emit_all(&[
        X64Insn::MovRR64(Reg::Rax, dst),
        X64Insn::XorRR32(Reg::Rdx, Reg::Rdx),
        X64Insn::Div64(Reg::Rcx),
        X64Insn::MovRR64(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_udiv32(e: &mut OptEmitter, dst: Reg, is_mod: bool, check_zero: bool) {
    if check_zero {
        e.emit(X64Insn::TestRR32(Reg::Rcx, Reg::Rcx));
        e.jcc(Cond::E, LBL_TRAP_DIV);
    }
    e.emit_all(&[
        X64Insn::MovRR32(Reg::Rax, dst),
        X64Insn::XorRR32(Reg::Rdx, Reg::Rdx),
        X64Insn::Div32(Reg::Rcx),
        X64Insn::MovRR32(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_sdiv64(e: &mut OptEmitter, dst: Reg, is_mod: bool, check_zero: bool, check_neg1: bool) {
    if check_zero {
        e.emit(X64Insn::TestRR64(Reg::Rcx, Reg::Rcx));
        e.jcc(Cond::E, LBL_TRAP_DIV);
    }
    if check_neg1 {
        let do_div = e.fresh_label();
        e.emit(X64Insn::CmpImm64(Reg::Rcx, -1));
        e.jcc(Cond::Ne, do_div);
        e.emit_all(&[
            X64Insn::MovImm64(Reg::Rdx, 0x8000_0000_0000_0000),
            X64Insn::CmpRR64(dst, Reg::Rdx),
        ]);
        e.jcc(Cond::E, LBL_TRAP_DIV);
        e.label(do_div);
    }
    e.emit_all(&[
        X64Insn::MovRR64(Reg::Rax, dst),
        X64Insn::Cqo,
        X64Insn::Idiv64(Reg::Rcx),
        X64Insn::MovRR64(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_sdiv32(e: &mut OptEmitter, dst: Reg, is_mod: bool, check_zero: bool, check_neg1: bool) {
    if check_zero {
        e.emit(X64Insn::TestRR32(Reg::Rcx, Reg::Rcx));
        e.jcc(Cond::E, LBL_TRAP_DIV);
    }
    if check_neg1 {
        let do_div = e.fresh_label();
        e.emit(X64Insn::CmpImm32(Reg::Rcx, -1));
        e.jcc(Cond::Ne, do_div);
        e.emit(X64Insn::CmpImm32(dst, i32::MIN));
        e.jcc(Cond::E, LBL_TRAP_DIV);
        e.label(do_div);
    }
    e.emit_all(&[
        X64Insn::MovRR32(Reg::Rax, dst),
        X64Insn::Cdq,
        X64Insn::Idiv32(Reg::Rcx),
        X64Insn::MovRR32(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_push_call_frame(ver: Version, e: &mut OptEmitter, ret_pc: usize) {
    let bump: i32 = if ver.manual_stack_frame_bump() {
        0
    } else if ver.stack_frame_gaps() {
        8192
    } else {
        4096
    };
    e.emit_all(&[
        X64Insn::Load32(Reg::Rcx, Reg::R15, CTX_CALL_DEPTH_OFF),
        X64Insn::CmpImm32(Reg::Rcx, MAX_CALL_DEPTH - 1),
    ]);
    e.jcc(Cond::Ae, LBL_TRAP_DEPTH);
    e.emit_all(&[
        X64Insn::MovRR64(Reg::Rdx, Reg::Rcx),
        X64Insn::AddImm32(Reg::Rdx, 1),
        X64Insn::Store32(Reg::R15, Reg::Rdx, CTX_CALL_DEPTH_OFF),
        X64Insn::MovImm32(Reg::Rdx, FRAME_STRIDE as u32),
        X64Insn::ImulRR64(Reg::Rcx, Reg::Rdx),
        X64Insn::AddRR64(Reg::Rcx, Reg::R15),
        X64Insn::Store64(Reg::Rcx, Reg::Rbx, CTX_FRAMES_OFF),
        X64Insn::Store64(Reg::Rcx, Reg::R12, CTX_FRAMES_OFF + 8),
        X64Insn::Store64(Reg::Rcx, Reg::R13, CTX_FRAMES_OFF + 16),
        X64Insn::Store64(Reg::Rcx, Reg::R14, CTX_FRAMES_OFF + 24),
        X64Insn::Store64(Reg::Rcx, Reg::Rbp, CTX_FRAMES_OFF + 32),
        X64Insn::MovImm64(Reg::Rdx, ret_pc as u64),
        X64Insn::Store64(Reg::Rcx, Reg::Rdx, CTX_FRAMES_OFF + 40),
    ]);
    if bump != 0 {
        e.emit(X64Insn::AddImm64(Reg::Rbp, bump));
    }
}

/// Emit an unconditional control-flow transfer to `tgt_pc` using:
/// 1. 0-byte fallthrough if `allow_fallthrough && Some(tgt_pc) == next_trace_pc`
trait BodyAddrLookup {
    fn get_addr(&self, pc: usize) -> u64;
}

impl BodyAddrLookup for [u64] {
    #[inline]
    fn get_addr(&self, pc: usize) -> u64 {
        self.get(pc).copied().unwrap_or(0)
    }
}

impl BodyAddrLookup for Vec<u64> {
    #[inline]
    fn get_addr(&self, pc: usize) -> u64 {
        self.get(pc).copied().unwrap_or(0)
    }
}

impl BodyAddrLookup for [std::sync::atomic::AtomicU64] {
    #[inline]
    fn get_addr(&self, pc: usize) -> u64 {
        self.get(pc)
            .map(|a| a.load(std::sync::atomic::Ordering::Relaxed))
            .unwrap_or(0)
    }
}

/// 2. Direct `jmp LBL_TRACE_BASE + idx` if `tgt_pc` is inside the current trace
/// 3. Direct `jmp rel32` to `existing_body_addrs[tgt_pc]` (on x86_64 native arena!)
/// 4. Patchable `jmp rel32` to a cold miss stub (backpatched when `tgt_pc` compiles!)
fn emit_trace_jmp<A: BodyAddrLookup + ?Sized>(
    e: &mut OptEmitter,
    tgt_pc: usize,
    trace_pcs: &[usize],
    next_trace_pc: Option<usize>,
    existing_body_addrs: &A,
    allow_fallthrough: bool,
    native_direct_patching: bool,
    eager_mode: bool,
) {
    if allow_fallthrough && next_trace_pc == Some(tgt_pc) {
        return;
    }
    if eager_mode {
        e.jmp(LBL_EAGER_BASE + tgt_pc);
        return;
    }
    if let Some(idx) = trace_pcs.iter().position(|&p| p == tgt_pc) {
        e.jmp(LBL_TRACE_BASE + idx);
        return;
    }
    if native_direct_patching {
        let ext = existing_body_addrs.get_addr(tgt_pc);
        if ext != 0 {
            e.items.push(OptItem::JmpExtAddr(ext));
        } else {
            let miss_lbl = e.add_miss_stub(tgt_pc);
            e.items.push(OptItem::JmpPatchable { miss_lbl, tgt_pc });
        }
    } else {
        let miss_lbl = e.add_miss_stub(tgt_pc);
        e.jmp(miss_lbl);
    }
}

/// Emit a conditional branch (`jcc cond, tgt_pc`) followed by fallthrough to `next_pc`!
fn emit_trace_jcc<A: BodyAddrLookup + ?Sized>(
    e: &mut OptEmitter,
    cc: Cond,
    tgt_pc: usize,
    next_pc: usize,
    trace_pcs: &[usize],
    next_trace_pc: Option<usize>,
    existing_body_addrs: &A,
    native_direct_patching: bool,
    eager_mode: bool,
) {
    if eager_mode {
        e.jcc(cc, LBL_EAGER_BASE + tgt_pc);
        if next_trace_pc != Some(next_pc) {
            e.jmp(LBL_EAGER_BASE + next_pc);
        }
        return;
    }
    if let Some(idx) = trace_pcs.iter().position(|&p| p == tgt_pc) {
        e.jcc(cc, LBL_TRACE_BASE + idx);
    } else if native_direct_patching {
        let ext = existing_body_addrs.get_addr(tgt_pc);
        if ext != 0 {
            e.items.push(OptItem::JccExtAddr(cc, ext));
        } else {
            let miss_lbl = e.add_miss_stub(tgt_pc);
            e.items.push(OptItem::JccPatchable { cc, miss_lbl, tgt_pc });
        }
    } else {
        let miss_lbl = e.add_miss_stub(tgt_pc);
        e.jcc(cc, miss_lbl);
    }
    emit_trace_jmp(
        e,
        next_pc,
        trace_pcs,
        next_trace_pc,
        existing_body_addrs,
        true,
        native_direct_patching,
        false,
    );
}

fn compile_block_opt<A: BodyAddrLookup + ?Sized>(
    prog: &VerifiedProgram,
    blk: BasicBlock,
    trace_idx: usize,
    trace_pcs: &[usize],
    next_trace_pc: Option<usize>,
    existing_body_addrs: &A,
    native_direct_patching: bool,
    eager_mode: bool,
    e: &mut OptEmitter,
) {
    let ver = prog.version;
    let text_vaddr = prog.text_vaddr;

    if eager_mode {
        e.label(LBL_EAGER_BASE + blk.start_pc);
    } else {
        e.label(LBL_TRACE_BASE + trace_idx);
    }
    // Exact Agave basic-block CU metering (0 CU delta!)
    e.emit(X64Insn::SubMemImm64(Reg::R15, CTX_CU_OFF, blk.insn_count as i32));
    e.jcc(Cond::L, LBL_TRAP_OOC);

    // Tracks whether `rcx` currently holds `stack_bias + rbp` (`r10` host pointer)
    let mut rcx_is_r10_host = false;
    let mut pc = blk.start_pc;
    let mut terminated = false;

    while pc < blk.end_pc {
        let Some(insn) = prog.insns[pc] else {
            pc += 1;
            continue;
        };
        let next_pc = pc + insn.slots();

        // === Optimization 1: Static `r10` Stack Bounds-Check Elimination (0 branches!) ===
        match insn {
            SbpfInsn::Ldx { w, dst, src, off } if is_static_r10_stack_access(ver, src, off, w) => {
                if !rcx_is_r10_host {
                    e.emit(X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_STACK_BIAS_OFF));
                    e.emit(X64Insn::AddRR64(Reg::Rcx, Reg::Rbp));
                    rcx_is_r10_host = true;
                }
                emit_direct_load(e, w, map_reg(dst), off as i32);
                pc = next_pc;
                continue;
            }
            SbpfInsn::Stx { w, dst, src, off } if is_static_r10_stack_access(ver, dst, off, w) => {
                if !rcx_is_r10_host {
                    e.emit(X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_STACK_BIAS_OFF));
                    e.emit(X64Insn::AddRR64(Reg::Rcx, Reg::Rbp));
                    rcx_is_r10_host = true;
                }
                emit_direct_store_reg(e, w, map_reg(src), off as i32);
                pc = next_pc;
                continue;
            }
            SbpfInsn::StImm { w, dst, off, imm } if is_static_r10_stack_access(ver, dst, off, w) => {
                if !rcx_is_r10_host {
                    e.emit(X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_STACK_BIAS_OFF));
                    e.emit(X64Insn::AddRR64(Reg::Rcx, Reg::Rbp));
                    rcx_is_r10_host = true;
                }
                emit_direct_store_imm(e, w, imm, off as i32);
                pc = next_pc;
                continue;
            }
            _ => {}
        }

        // === Optimization 2: Intra-Block Contiguous Base-Pointer Span Coalescing (RCE) ===
        match insn {
            SbpfInsn::Ldx { w, dst: first_dst, src: base, off } => {
                // Scan consecutive `Ldx` on the same `base` (up to `max_end - min_off <= 65536`)
                let mut min_off = off as i32;
                let mut max_end = (off as i32) + (w.bytes() as i32);
                let mut run_end_pc = next_pc;
                let mut run_count = 1usize;
                if first_dst != base {
                    let mut scan = next_pc;
                    while scan < blk.end_pc {
                        let Some(SbpfInsn::Ldx { w: w2, dst: d2, src: s2, off: o2 }) = prog.insns[scan] else {
                            break;
                        };
                        if s2 != base {
                            break;
                        }
                        let new_min = min_off.min(o2 as i32);
                        let new_max = max_end.max((o2 as i32) + (w2.bytes() as i32));
                        if new_max - new_min > 65536 {
                            break;
                        }
                        min_off = new_min;
                        max_end = new_max;
                        run_count += 1;
                        scan += 1;
                        run_end_pc = scan;
                        if d2 == base {
                            break; // base overwritten after this load
                        }
                    }
                }
                let span = max_end - min_off;
                e.emit(X64Insn::MovRR64(Reg::Rax, map_reg(base)));
                if min_off != 0 {
                    e.emit(X64Insn::AddImm64(Reg::Rax, min_off));
                }
                emit_checked_span_translate(e, false, span);
                let mut cur = pc;
                for _ in 0..run_count {
                    if let Some(SbpfInsn::Ldx { w: wi, dst: di, off: oi, .. }) = prog.insns[cur] {
                        emit_direct_load(e, wi, map_reg(di), (oi as i32) - min_off);
                    }
                    cur += 1;
                }
                rcx_is_r10_host = false;
                pc = run_end_pc;
                continue;
            }
            SbpfInsn::Stx { w, dst: base, off, .. } | SbpfInsn::StImm { w, dst: base, off, .. } => {
                // Scan consecutive `Stx` / `StImm` on the same `base`
                let mut min_off = off as i32;
                let mut max_end = (off as i32) + (w.bytes() as i32);
                let mut run_end_pc = next_pc;
                let mut run_count = 1usize;
                let mut scan = next_pc;
                while scan < blk.end_pc {
                    let (s_base, s_off, s_w) = match prog.insns[scan] {
                        Some(SbpfInsn::Stx { w: w2, dst: b2, off: o2, .. })
                        | Some(SbpfInsn::StImm { w: w2, dst: b2, off: o2, .. }) => (b2, o2, w2),
                        _ => break,
                    };
                    if s_base != base {
                        break;
                    }
                    let new_min = min_off.min(s_off as i32);
                    let new_max = max_end.max((s_off as i32) + (s_w.bytes() as i32));
                    if new_max - new_min > 65536 {
                        break;
                    }
                    min_off = new_min;
                    max_end = new_max;
                    run_count += 1;
                    scan += 1;
                    run_end_pc = scan;
                }
                let span = max_end - min_off;
                e.emit(X64Insn::MovRR64(Reg::Rax, map_reg(base)));
                if min_off != 0 {
                    e.emit(X64Insn::AddImm64(Reg::Rax, min_off));
                }
                emit_checked_span_translate(e, true, span);
                let mut cur = pc;
                for _ in 0..run_count {
                    match prog.insns[cur] {
                        Some(SbpfInsn::Stx { w: wi, src: si, off: oi, .. }) => {
                            emit_direct_store_reg(e, wi, map_reg(si), (oi as i32) - min_off);
                        }
                        Some(SbpfInsn::StImm { w: wi, off: oi, imm: ii, .. }) => {
                            emit_direct_store_imm(e, wi, ii, (oi as i32) - min_off);
                        }
                        _ => {}
                    }
                    cur += 1;
                }
                rcx_is_r10_host = false;
                pc = run_end_pc;
                continue;
            }
            _ => {}
        }

        // === Optimization 3: Peephole ALU + Direct Trace Transfers ===
        match insn {
            SbpfInsn::Alu64Imm { op, dst, imm } => {
                let xd = map_reg(dst);
                if dst == 10 {
                    rcx_is_r10_host = false;
                }
                match op {
                    AluOp::Add => {
                        if imm != 0 {
                            e.emit(X64Insn::AddImm64(xd, imm));
                        }
                    }
                    AluOp::Sub => {
                        if ver.swap_sub_imm() {
                            e.emit_all(&[
                                X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm)),
                                X64Insn::SubRR64(Reg::Rax, xd),
                                X64Insn::MovRR64(xd, Reg::Rax),
                            ]);
                        } else if imm != 0 {
                            e.emit(X64Insn::SubImm64(xd, imm));
                        }
                    }
                    AluOp::Mul => {
                        if imm == 0 {
                            e.emit(X64Insn::XorRR32(xd, xd));
                        } else if imm != 1 {
                            e.emit_all(&[
                                X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm)),
                                X64Insn::ImulRR64(xd, Reg::Rax),
                            ]);
                        }
                    }
                    AluOp::Div => {
                        let d = if ver.enable_pqr() { zext32(sext32_to_64(imm)) } else { sext32_to_64(imm) };
                        if d == 0 {
                            e.jmp(LBL_TRAP_DIV);
                        } else if d.is_power_of_two() {
                            let sh = d.trailing_zeros() as u8;
                            if sh != 0 {
                                e.emit(X64Insn::ShrImm64(xd, sh));
                            }
                        } else {
                            e.emit(X64Insn::MovImm64(Reg::Rcx, d));
                            emit_udiv64(e, xd, false, false);
                            rcx_is_r10_host = false;
                        }
                    }
                    AluOp::Mod => {
                        let d = if ver.enable_pqr() { zext32(sext32_to_64(imm)) } else { sext32_to_64(imm) };
                        if d == 0 {
                            e.jmp(LBL_TRAP_DIV);
                        } else if d.is_power_of_two() && (d - 1) <= i32::MAX as u64 {
                            e.emit(X64Insn::AndImm64(xd, (d - 1) as i32));
                        } else {
                            e.emit(X64Insn::MovImm64(Reg::Rcx, d));
                            emit_udiv64(e, xd, true, false);
                            rcx_is_r10_host = false;
                        }
                    }
                    AluOp::Sdiv => {
                        if imm == 0 {
                            e.jmp(LBL_TRAP_DIV);
                        } else {
                            e.emit(X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)));
                            emit_sdiv64(e, xd, false, false, imm == -1);
                            rcx_is_r10_host = false;
                        }
                    }
                    AluOp::Smod => {
                        if imm == 0 {
                            e.jmp(LBL_TRAP_DIV);
                        } else {
                            e.emit(X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)));
                            emit_sdiv64(e, xd, true, false, imm == -1);
                            rcx_is_r10_host = false;
                        }
                    }
                    AluOp::Or => {
                        if imm != 0 {
                            e.emit(X64Insn::OrImm64(xd, imm));
                        }
                    }
                    AluOp::And => {
                        if imm == 0 {
                            e.emit(X64Insn::XorRR32(xd, xd));
                        } else if imm != -1 {
                            e.emit(X64Insn::AndImm64(xd, imm));
                        }
                    }
                    AluOp::Xor => {
                        if imm != 0 {
                            e.emit(X64Insn::XorImm64(xd, imm));
                        }
                    }
                    AluOp::Mov => {
                        if imm == 0 {
                            e.emit(X64Insn::XorRR32(xd, xd));
                        } else {
                            e.emit(X64Insn::MovImm64(xd, sext32_to_64(imm)));
                        }
                    }
                    AluOp::Neg => e.emit(X64Insn::Neg64(xd)),
                    AluOp::Lsh => {
                        let sh = ((imm as u32) & 63) as u8;
                        if sh != 0 {
                            e.emit(X64Insn::ShlImm64(xd, sh));
                        }
                    }
                    AluOp::Rsh => {
                        let sh = ((imm as u32) & 63) as u8;
                        if sh != 0 {
                            e.emit(X64Insn::ShrImm64(xd, sh));
                        }
                    }
                    AluOp::Arsh => {
                        let sh = ((imm as u32) & 63) as u8;
                        if sh != 0 {
                            e.emit(X64Insn::SarImm64(xd, sh));
                        }
                    }
                    AluOp::Uhmul => {
                        e.emit_all(&[
                            X64Insn::MovRR64(Reg::Rax, xd),
                            X64Insn::MovImm32(Reg::Rcx, imm as u32),
                            X64Insn::Mul64(Reg::Rcx),
                            X64Insn::MovRR64(xd, Reg::Rdx),
                        ]);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Shmul => {
                        e.emit_all(&[
                            X64Insn::MovRR64(Reg::Rax, xd),
                            X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)),
                            X64Insn::Imul64(Reg::Rcx),
                            X64Insn::MovRR64(xd, Reg::Rdx),
                        ]);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Hor64 => {
                        if imm != 0 {
                            let hi = ((imm as u32) as u64) << 32;
                            e.emit_all(&[
                                X64Insn::MovImm64(Reg::Rax, hi),
                                X64Insn::OrRR64(xd, Reg::Rax),
                            ]);
                        }
                    }
                }
            }
            SbpfInsn::Alu64Reg { op, dst, src } => {
                let xd = map_reg(dst);
                let xs = map_reg(src);
                match op {
                    AluOp::Add => e.emit(X64Insn::AddRR64(xd, xs)),
                    AluOp::Sub => e.emit(X64Insn::SubRR64(xd, xs)),
                    AluOp::Mul => e.emit(X64Insn::ImulRR64(xd, xs)),
                    AluOp::Div => {
                        e.emit(X64Insn::MovRR64(Reg::Rcx, xs));
                        emit_udiv64(e, xd, false, true);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Mod => {
                        e.emit(X64Insn::MovRR64(Reg::Rcx, xs));
                        emit_udiv64(e, xd, true, true);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Sdiv => {
                        e.emit(X64Insn::MovRR64(Reg::Rcx, xs));
                        emit_sdiv64(e, xd, false, true, true);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Smod => {
                        e.emit(X64Insn::MovRR64(Reg::Rcx, xs));
                        emit_sdiv64(e, xd, true, true, true);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Or => e.emit(X64Insn::OrRR64(xd, xs)),
                    AluOp::And => e.emit(X64Insn::AndRR64(xd, xs)),
                    AluOp::Xor => e.emit(X64Insn::XorRR64(xd, xs)),
                    AluOp::Mov => {
                        if dst != src {
                            e.emit(X64Insn::MovRR64(xd, xs));
                        }
                    }
                    AluOp::Neg => e.emit(X64Insn::Neg64(xd)),
                    AluOp::Lsh => {
                        e.emit_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::ShlCl64(xd)]);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Rsh => {
                        e.emit_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::ShrCl64(xd)]);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Arsh => {
                        e.emit_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::SarCl64(xd)]);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Uhmul => e.emit_all(&[
                        X64Insn::MovRR64(Reg::Rax, xd),
                        X64Insn::Mul64(xs),
                        X64Insn::MovRR64(xd, Reg::Rdx),
                    ]),
                    AluOp::Shmul => e.emit_all(&[
                        X64Insn::MovRR64(Reg::Rax, xd),
                        X64Insn::Imul64(xs),
                        X64Insn::MovRR64(xd, Reg::Rdx),
                    ]),
                    AluOp::Hor64 => {}
                }
            }
            SbpfInsn::Alu32Imm { op, dst, imm } => {
                let xd = map_reg(dst);
                let maybe_sext = |e: &mut OptEmitter| {
                    if !ver.explicit_sign_ext() {
                        e.emit(X64Insn::Movsx64_32(xd, xd));
                    }
                };
                match op {
                    AluOp::Add => {
                        e.emit(X64Insn::AddImm32(xd, imm));
                        maybe_sext(e);
                    }
                    AluOp::Sub => {
                        if ver.swap_sub_imm() {
                            e.emit_all(&[
                                X64Insn::MovImm32(Reg::Rax, imm as u32),
                                X64Insn::SubRR32(Reg::Rax, xd),
                                X64Insn::MovRR32(xd, Reg::Rax),
                            ]);
                        } else {
                            e.emit(X64Insn::SubImm32(xd, imm));
                        }
                        maybe_sext(e);
                    }
                    AluOp::Mul => {
                        e.emit_all(&[
                            X64Insn::MovImm32(Reg::Rax, imm as u32),
                            X64Insn::ImulRR32(xd, Reg::Rax),
                        ]);
                        if !ver.enable_pqr() {
                            maybe_sext(e);
                        }
                    }
                    AluOp::Div => {
                        let d = imm as u32;
                        if d == 0 {
                            e.jmp(LBL_TRAP_DIV);
                        } else if d.is_power_of_two() {
                            e.emit(X64Insn::ShrImm32(xd, d.trailing_zeros() as u8));
                        } else {
                            e.emit(X64Insn::MovImm32(Reg::Rcx, d));
                            emit_udiv32(e, xd, false, false);
                            rcx_is_r10_host = false;
                        }
                    }
                    AluOp::Mod => {
                        let d = imm as u32;
                        if d == 0 {
                            e.jmp(LBL_TRAP_DIV);
                        } else if d.is_power_of_two() && (d - 1) <= i32::MAX as u32 {
                            e.emit(X64Insn::AndImm32(xd, (d - 1) as i32));
                        } else {
                            e.emit(X64Insn::MovImm32(Reg::Rcx, d));
                            emit_udiv32(e, xd, true, false);
                            rcx_is_r10_host = false;
                        }
                    }
                    AluOp::Sdiv => {
                        if imm == 0 {
                            e.jmp(LBL_TRAP_DIV);
                        } else {
                            e.emit(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                            emit_sdiv32(e, xd, false, false, imm == -1);
                            rcx_is_r10_host = false;
                        }
                    }
                    AluOp::Smod => {
                        if imm == 0 {
                            e.jmp(LBL_TRAP_DIV);
                        } else {
                            e.emit(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                            emit_sdiv32(e, xd, true, false, imm == -1);
                            rcx_is_r10_host = false;
                        }
                    }
                    AluOp::Or => e.emit(X64Insn::OrImm32(xd, imm)),
                    AluOp::And => e.emit(X64Insn::AndImm32(xd, imm)),
                    AluOp::Xor => e.emit(X64Insn::XorImm32(xd, imm)),
                    AluOp::Mov => {
                        if imm == 0 {
                            e.emit(X64Insn::XorRR32(xd, xd));
                        } else {
                            e.emit(X64Insn::MovImm32(xd, imm as u32));
                        }
                    }
                    AluOp::Neg => e.emit(X64Insn::Neg32(xd)),
                    AluOp::Lsh => e.emit(X64Insn::ShlImm32(xd, ((imm as u32) & 31) as u8)),
                    AluOp::Rsh => e.emit(X64Insn::ShrImm32(xd, ((imm as u32) & 31) as u8)),
                    AluOp::Arsh => e.emit(X64Insn::SarImm32(xd, ((imm as u32) & 31) as u8)),
                    AluOp::Uhmul | AluOp::Shmul | AluOp::Hor64 => {}
                }
            }
            SbpfInsn::Alu32Reg { op, dst, src } => {
                let xd = map_reg(dst);
                let xs = map_reg(src);
                let maybe_sext = |e: &mut OptEmitter| {
                    if !ver.explicit_sign_ext() {
                        e.emit(X64Insn::Movsx64_32(xd, xd));
                    }
                };
                match op {
                    AluOp::Add => {
                        e.emit(X64Insn::AddRR32(xd, xs));
                        maybe_sext(e);
                    }
                    AluOp::Sub => {
                        e.emit(X64Insn::SubRR32(xd, xs));
                        maybe_sext(e);
                    }
                    AluOp::Mul => {
                        e.emit(X64Insn::ImulRR32(xd, xs));
                        if !ver.enable_pqr() {
                            maybe_sext(e);
                        }
                    }
                    AluOp::Div => {
                        e.emit(X64Insn::MovRR32(Reg::Rcx, xs));
                        emit_udiv32(e, xd, false, true);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Mod => {
                        e.emit(X64Insn::MovRR32(Reg::Rcx, xs));
                        emit_udiv32(e, xd, true, true);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Sdiv => {
                        e.emit(X64Insn::MovRR32(Reg::Rcx, xs));
                        emit_sdiv32(e, xd, false, true, true);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Smod => {
                        e.emit(X64Insn::MovRR32(Reg::Rcx, xs));
                        emit_sdiv32(e, xd, true, true, true);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Or => e.emit(X64Insn::OrRR32(xd, xs)),
                    AluOp::And => e.emit(X64Insn::AndRR32(xd, xs)),
                    AluOp::Xor => e.emit(X64Insn::XorRR32(xd, xs)),
                    AluOp::Mov => {
                        if ver.explicit_sign_ext() {
                            e.emit(X64Insn::Movsx64_32(xd, xs));
                        } else {
                            e.emit(X64Insn::MovRR32(xd, xs));
                        }
                    }
                    AluOp::Neg => e.emit(X64Insn::Neg32(xd)),
                    AluOp::Lsh => {
                        e.emit_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::ShlCl32(xd)]);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Rsh => {
                        e.emit_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::ShrCl32(xd)]);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Arsh => {
                        e.emit_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::SarCl32(xd)]);
                        rcx_is_r10_host = false;
                    }
                    AluOp::Uhmul | AluOp::Shmul | AluOp::Hor64 => {}
                }
            }
            SbpfInsn::Endian { kind, dst } => {
                let xd = map_reg(dst);
                match kind {
                    EndianKind::Le16 => e.emit(X64Insn::AndImm64(xd, 0xFFFF)),
                    EndianKind::Le32 => e.emit(X64Insn::MovRR32(xd, xd)),
                    EndianKind::Le64 => {}
                    EndianKind::Be16 => e.emit_all(&[
                        X64Insn::AndImm64(xd, 0xFFFF),
                        X64Insn::Rol16Imm(xd, 8),
                    ]),
                    EndianKind::Be32 => e.emit(X64Insn::Bswap32(xd)),
                    EndianKind::Be64 => e.emit(X64Insn::Bswap64(xd)),
                }
            }
            SbpfInsn::Lddw { dst, imm } => {
                let xd = map_reg(dst);
                if imm == 0 {
                    e.emit(X64Insn::XorRR32(xd, xd));
                } else {
                    e.emit(X64Insn::MovImm64(xd, imm));
                }
            }
            SbpfInsn::Ja { off } => {
                emit_trace_jmp(
                    e,
                    jump_target_pc(pc, off),
                    trace_pcs,
                    next_trace_pc,
                    existing_body_addrs,
                    true,
                    native_direct_patching,
                    eager_mode,
                );
            }
            SbpfInsn::Jcc64Imm { cond, dst, off, imm } => {
                let xd = map_reg(dst);
                match cond {
                    JmpCond::Set => e.emit(X64Insn::TestImm64(xd, imm)),
                    _ => {
                        if imm == 0 && matches!(cond, JmpCond::Eq | JmpCond::Ne) {
                            e.emit(X64Insn::TestRR64(xd, xd));
                        } else {
                            e.emit(X64Insn::CmpImm64(xd, imm));
                        }
                    }
                }
                emit_trace_jcc(
                    e,
                    map_jmp_cond(cond),
                    jump_target_pc(pc, off),
                    next_pc,
                    trace_pcs,
                    next_trace_pc,
                    existing_body_addrs,
                    native_direct_patching,
                    eager_mode,
                );
            }
            SbpfInsn::Jcc64Reg { cond, dst, src, off } => {
                let xd = map_reg(dst);
                let xs = map_reg(src);
                match cond {
                    JmpCond::Set => e.emit(X64Insn::TestRR64(xd, xs)),
                    _ => e.emit(X64Insn::CmpRR64(xd, xs)),
                }
                emit_trace_jcc(
                    e,
                    map_jmp_cond(cond),
                    jump_target_pc(pc, off),
                    next_pc,
                    trace_pcs,
                    next_trace_pc,
                    existing_body_addrs,
                    native_direct_patching,
                    eager_mode,
                );
            }
            SbpfInsn::Jcc32Imm { cond, dst, off, imm } => {
                let xd = map_reg(dst);
                match cond {
                    JmpCond::Set => e.emit(X64Insn::TestImm32(xd, imm)),
                    _ => {
                        if imm == 0 && matches!(cond, JmpCond::Eq | JmpCond::Ne) {
                            e.emit(X64Insn::TestRR32(xd, xd));
                        } else {
                            e.emit(X64Insn::CmpImm32(xd, imm));
                        }
                    }
                }
                emit_trace_jcc(
                    e,
                    map_jmp_cond(cond),
                    jump_target_pc(pc, off),
                    next_pc,
                    trace_pcs,
                    next_trace_pc,
                    existing_body_addrs,
                    native_direct_patching,
                    eager_mode,
                );
            }
            SbpfInsn::Jcc32Reg { cond, dst, src, off } => {
                let xd = map_reg(dst);
                let xs = map_reg(src);
                match cond {
                    JmpCond::Set => e.emit(X64Insn::TestRR32(xd, xs)),
                    _ => e.emit(X64Insn::CmpRR32(xd, xs)),
                }
                emit_trace_jcc(
                    e,
                    map_jmp_cond(cond),
                    jump_target_pc(pc, off),
                    next_pc,
                    trace_pcs,
                    next_trace_pc,
                    existing_body_addrs,
                    native_direct_patching,
                    eager_mode,
                );
            }
            SbpfInsn::CallImm { target_pc } => {
                emit_push_call_frame(ver, e, next_pc);
                emit_trace_jmp(
                    e,
                    target_pc,
                    trace_pcs,
                    next_trace_pc,
                    existing_body_addrs,
                    true,
                    native_direct_patching,
                    eager_mode,
                );
            }
            SbpfInsn::CallSyscall { hash } => {
                emit_store_guest_regs(e);
                e.emit_all(&[
                    X64Insn::MovImm64(Reg::Rax, hash as u64),
                    X64Insn::Store64(Reg::R15, Reg::Rax, CTX_SYSCALL_OFF),
                    X64Insn::MovImm64(Reg::Rax, next_pc as u64),
                    X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
                    X64Insn::MovRR64(Reg::Rbp, Reg::Rsp),
                    X64Insn::AddImm64(Reg::Rbp, 48),
                    X64Insn::MovRR64(Reg::Rdi, Reg::R15),
                    X64Insn::Load64(Reg::Rax, Reg::R15, CTX_TRAMPOLINE_OFF),
                    X64Insn::CallReg(Reg::Rax),
                    X64Insn::TestRR32(Reg::Rax, Reg::Rax),
                ]);
                e.jcc(Cond::Ne, LBL_EPILOGUE_NOSTORE);
                emit_load_guest_regs(e);
                emit_trace_jmp(
                    e,
                    next_pc,
                    trace_pcs,
                    next_trace_pc,
                    existing_body_addrs,
                    true,
                    native_direct_patching,
                    eager_mode,
                );
            }
            SbpfInsn::CallReg { reg } => {
                let xr = map_reg(reg);
                e.emit_all(&[
                    X64Insn::MovRR64(Reg::Rax, xr),
                    X64Insn::MovImm64(Reg::Rcx, text_vaddr),
                    X64Insn::SubRR64(Reg::Rax, Reg::Rcx),
                ]);
                e.jcc(Cond::B, LBL_TRAP_CALLX);
                e.emit(X64Insn::TestImm64(Reg::Rax, 7));
                e.jcc(Cond::Ne, LBL_TRAP_CALLX);
                e.emit_all(&[
                    X64Insn::ShrImm64(Reg::Rax, 3),
                    X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_NUM_SLOTS_OFF),
                    X64Insn::CmpRR64(Reg::Rax, Reg::Rcx),
                ]);
                e.jcc(Cond::Ae, LBL_TRAP_CALLX);
                e.emit(X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF));
                emit_push_call_frame(ver, e, next_pc);
                if eager_mode {
                    e.emit_all(&[
                        X64Insn::Load64(Reg::Rax, Reg::R15, CTX_NEXT_PC_OFF),
                        X64Insn::ShlImm64(Reg::Rax, 3),
                        X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
                        X64Insn::AddRR64(Reg::Rcx, Reg::Rax),
                        X64Insn::Load64(Reg::Rax, Reg::Rcx, 0),
                        X64Insn::TestRR64(Reg::Rax, Reg::Rax),
                    ]);
                    e.jcc(Cond::E, LBL_TRAP_CALLX);
                    e.emit(X64Insn::JmpReg(Reg::Rax));
                } else {
                    let miss_lbl = e.fresh_label();
                    e.emit_all(&[
                        X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
                        X64Insn::TestRR64(Reg::Rcx, Reg::Rcx),
                    ]);
                    e.jcc(Cond::E, miss_lbl);
                    e.emit_all(&[
                        X64Insn::Load64(Reg::Rax, Reg::R15, CTX_NEXT_PC_OFF),
                        X64Insn::ShlImm64(Reg::Rax, 3),
                        X64Insn::AddRR64(Reg::Rcx, Reg::Rax),
                        X64Insn::Load64(Reg::Rax, Reg::Rcx, 0),
                        X64Insn::TestRR64(Reg::Rax, Reg::Rax),
                    ]);
                    e.jcc(Cond::E, miss_lbl);
                    e.emit(X64Insn::JmpReg(Reg::Rax));
                    e.label(miss_lbl);
                    e.emit(X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE));
                    e.jmp(LBL_EPILOGUE);
                }
            }
            SbpfInsn::Exit => {
                let pop_lbl = e.fresh_label();
                e.emit_all(&[
                    X64Insn::Load32(Reg::Rcx, Reg::R15, CTX_CALL_DEPTH_OFF),
                    X64Insn::TestRR32(Reg::Rcx, Reg::Rcx),
                ]);
                e.jcc(Cond::Ne, pop_lbl);
                e.emit(X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, 0));
                e.jmp(LBL_EPILOGUE);
                e.label(pop_lbl);
                e.emit_all(&[
                    X64Insn::SubImm32(Reg::Rcx, 1),
                    X64Insn::Store32(Reg::R15, Reg::Rcx, CTX_CALL_DEPTH_OFF),
                    X64Insn::MovImm32(Reg::Rdx, FRAME_STRIDE as u32),
                    X64Insn::ImulRR64(Reg::Rcx, Reg::Rdx),
                    X64Insn::AddRR64(Reg::Rcx, Reg::R15),
                    X64Insn::Load64(Reg::Rbx, Reg::Rcx, CTX_FRAMES_OFF),
                    X64Insn::Load64(Reg::R12, Reg::Rcx, CTX_FRAMES_OFF + 8),
                    X64Insn::Load64(Reg::R13, Reg::Rcx, CTX_FRAMES_OFF + 16),
                    X64Insn::Load64(Reg::R14, Reg::Rcx, CTX_FRAMES_OFF + 24),
                    X64Insn::Load64(Reg::Rbp, Reg::Rcx, CTX_FRAMES_OFF + 32),
                    X64Insn::Load64(Reg::Rax, Reg::Rcx, CTX_FRAMES_OFF + 40),
                ]);
                let miss_lbl = e.fresh_label();
                e.emit_all(&[
                    X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_NUM_SLOTS_OFF),
                    X64Insn::CmpRR64(Reg::Rax, Reg::Rcx),
                ]);
                e.jcc(Cond::Ae, LBL_TRAP_OVERRUN);
                e.emit_all(&[
                    X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
                    X64Insn::TestRR64(Reg::Rcx, Reg::Rcx),
                ]);
                e.jcc(Cond::E, miss_lbl);
                e.emit_all(&[
                    X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
                    X64Insn::ShlImm64(Reg::Rdx, 3),
                    X64Insn::AddRR64(Reg::Rcx, Reg::Rdx),
                    X64Insn::Load64(Reg::Rdx, Reg::Rcx, 0),
                    X64Insn::TestRR64(Reg::Rdx, Reg::Rdx),
                ]);
                e.jcc(Cond::E, miss_lbl);
                e.emit(X64Insn::JmpReg(Reg::Rdx));
                e.label(miss_lbl);
                e.emit_all(&[
                    X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
                    X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE),
                ]);
                e.jmp(LBL_EPILOGUE);
            }
            SbpfInsn::Ldx { .. } | SbpfInsn::Stx { .. } | SbpfInsn::StImm { .. } => unreachable!(),
        }

        terminated = insn.is_block_terminator();
        pc = next_pc;
    }

    if !terminated {
        if blk.end_pc >= prog.num_slots {
            e.jmp(LBL_TRAP_OVERRUN);
        } else {
            emit_trace_jmp(
                e,
                blk.end_pc,
                trace_pcs,
                next_trace_pc,
                existing_body_addrs,
                true,
                native_direct_patching,
                eager_mode,
            );
        }
    } else if eager_mode && blk.end_pc >= prog.num_slots {
        match prog.insns[blk.end_pc - 1] {
            Some(SbpfInsn::Ja { .. })
            | Some(SbpfInsn::Exit)
            | Some(SbpfInsn::CallImm { .. })
            | Some(SbpfInsn::CallReg { .. }) => {}
            _ => e.jmp(LBL_TRAP_OVERRUN),
        }
    }
}

fn block_at_capped(prog: &VerifiedProgram, pc: usize, max_insns: usize) -> Option<BasicBlock> {
    if pc >= prog.num_slots || max_insns == 0 {
        return None;
    }
    if let Some(idx) = prog.pc_to_block[pc] {
        let blk = prog.blocks[idx];
        if blk.insn_count <= max_insns {
            return Some(blk);
        }
    }
    prog.insns[pc]?;
    let mut cur = pc;
    let mut count = 0usize;
    while cur < prog.num_slots && count < max_insns {
        if let Some(insn) = prog.insns[cur] {
            count += 1;
            cur += insn.slots();
            if insn.is_block_terminator() || (cur < prog.num_slots && prog.is_leader[cur]) {
                break;
            }
        } else {
            cur += 1;
        }
    }
    Some(BasicBlock {
        start_pc: pc,
        end_pc: cur,
        insn_count: count,
    })
}

/// Reusable trace assembler scratch (ZERO heap allocations per trace compile!).
struct OptTraceScratch {
    emitter: OptEmitter,
    trace_pcs: Vec<usize>,
    trace_blks: Vec<BasicBlock>,
    local_offs: Vec<usize>,
    body_offs: Vec<usize>,
    bytes: Vec<u8>,
    /// `(rel32_offset_inside_bytes, target_abs_addr)` for already-compiled external targets.
    self_patches: Vec<(usize, u64)>,
    /// `(rel32_offset_inside_bytes, target_pc)` for not-yet-compiled external targets.
    new_backpatches: Vec<(usize, usize)>,
    /// Temporary buffer of `(arena_rel32_off, trace_body_off)` for backpatching incoming edges.
    #[allow(dead_code)]
    incoming_patches: Vec<(usize, usize)>,
}

impl OptTraceScratch {
    /// Pre-allocate hard-bounded scratch capacities guaranteed to fit any trace of
    /// `≤ MAX_TRACE_INSNS` (512) sBPF instructions without EVER reallocating!
    fn new(max_items: usize, max_bytes: usize) -> Self {
        Self {
            emitter: OptEmitter::with_capacity(max_items.max(40_960)),
            trace_pcs: Vec::with_capacity(MAX_TRACE_BLOCKS),
            trace_blks: Vec::with_capacity(MAX_TRACE_BLOCKS),
            local_offs: Vec::with_capacity(8_192),
            body_offs: Vec::with_capacity(MAX_TRACE_BLOCKS),
            bytes: Vec::with_capacity(max_bytes.max(512 * 1024)),
            self_patches: Vec::with_capacity(128),
            new_backpatches: Vec::with_capacity(128),
            incoming_patches: Vec::with_capacity(1024),
        }
    }

    /// Greedily form a forward trace starting at `start_pc` (up to `MAX_TRACE_BLOCKS` uncompiled
    /// blocks AND strictly `≤ MAX_TRACE_INSNS` sBPF instructions total — anti-DoS!), following
    /// fallthroughs & unconditional `Ja` jumps, and compile it in ONE pass with ZERO heap allocs!
    fn compile_trace<A: BodyAddrLookup + ?Sized>(
        &mut self,
        prog: &VerifiedProgram,
        start_pc: usize,
        existing_body_addrs: &A,
        native_direct_patching: bool,
    ) -> bool {
        self.trace_pcs.clear();
        self.trace_blks.clear();

        let mut cur = start_pc;
        let mut total_insns = 0usize;
        while self.trace_pcs.len() < MAX_TRACE_BLOCKS && total_insns < MAX_TRACE_INSNS {
            if cur >= prog.num_slots {
                break;
            }
            if existing_body_addrs.get_addr(cur) != 0 {
                break;
            }
            if self.trace_pcs.contains(&cur) {
                break;
            }
            let budget = MAX_TRACE_INSNS - total_insns;
            let Some(blk) = block_at_capped(prog, cur, budget) else {
                break;
            };
            // Don't split a small block awkwardly if we already have blocks in the trace
            if !self.trace_pcs.is_empty() && total_insns + blk.insn_count > MAX_TRACE_INSNS {
                break;
            }
            total_insns += blk.insn_count;
            self.trace_pcs.push(cur);
            self.trace_blks.push(blk);

            // Pick the primary next block in execution order for contiguous L1 i-cache layout:
            let last_insn = blk
                .end_pc
                .checked_sub(1)
                .and_then(|p| prog.insns[p])
                .or_else(|| blk.end_pc.checked_sub(2).and_then(|p| prog.insns[p]));
            let next_candidate = match last_insn {
                Some(SbpfInsn::Ja { off }) => {
                    let last_pc = blk.end_pc - 1;
                    Some(jump_target_pc(last_pc, off))
                }
                Some(SbpfInsn::Exit) | Some(SbpfInsn::CallReg { .. }) => None,
                Some(SbpfInsn::CallImm { .. }) => {
                    if blk.end_pc < prog.num_slots {
                        Some(blk.end_pc)
                    } else {
                        None
                    }
                }
                _ => {
                    if blk.end_pc < prog.num_slots {
                        Some(blk.end_pc)
                    } else {
                        None
                    }
                }
            };
            match next_candidate {
                Some(nxt) => cur = nxt,
                None => break,
            }
        }

        if self.trace_pcs.is_empty() {
            return false;
        }

        self.emitter.reset();
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        emit_prologue(&mut self.emitter);
        // On x86_64, traces are entered via the shared arena entry trampoline (0 per-trace prologue bytes!).
        let n_blks = self.trace_blks.len();
        for idx in 0..n_blks {
            let blk = self.trace_blks[idx];
            let next_trace_pc = self.trace_pcs.get(idx + 1).copied();
            compile_block_opt(
                prog,
                blk,
                idx,
                &self.trace_pcs,
                next_trace_pc,
                existing_body_addrs,
                native_direct_patching,
                false,
                &mut self.emitter,
            );
        }
        emit_miss_stubs_and_epilogue(&mut self.emitter);

        // Two-pass zero-alloc assembly
        let local_count = self.emitter.next_lbl.saturating_sub(LBL_LOCAL_BASE);
        self.local_offs.clear();
        self.local_offs.resize(local_count, 0);
        self.body_offs.clear();
        self.body_offs.resize(n_blks, 0);
        let mut global_offs = [0usize; 10];

        let mut pos = 0usize;
        for &item in &self.emitter.items {
            match item {
                OptItem::Label(id) => {
                    if id < 10 {
                        global_offs[id] = pos;
                    } else if id >= LBL_LOCAL_BASE {
                        self.local_offs[id - LBL_LOCAL_BASE] = pos;
                    } else if id >= LBL_TRACE_BASE && id < LBL_TRACE_BASE + n_blks {
                        self.body_offs[id - LBL_TRACE_BASE] = pos;
                    }
                }
                _ => pos += item.byte_len(),
            }
        }

        let resolve = |id: usize, local_offs: &[usize], body_offs: &[usize]| -> usize {
            if id < 10 {
                global_offs[id]
            } else if id >= LBL_LOCAL_BASE {
                local_offs[id - LBL_LOCAL_BASE]
            } else if id >= LBL_TRACE_BASE && id < LBL_TRACE_BASE + n_blks {
                body_offs[id - LBL_TRACE_BASE]
            } else {
                0
            }
        };

        self.bytes.clear();
        self.self_patches.clear();
        self.new_backpatches.clear();

        let mut cur_off = 0usize;
        for &item in &self.emitter.items {
            match item {
                OptItem::Label(_) => {}
                OptItem::Insn(i) => {
                    let s = self.bytes.len();
                    x64::encode_insn(i, &mut self.bytes);
                    cur_off += self.bytes.len() - s;
                }
                OptItem::JmpLbl(id) => {
                    let tgt = resolve(id, &self.local_offs, &self.body_offs);
                    let next_pos = cur_off + 5;
                    let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                    x64::encode_insn(X64Insn::JmpRel32(rel), &mut self.bytes);
                    cur_off = next_pos;
                }
                OptItem::CallLbl(id) => {
                    let tgt = resolve(id, &self.local_offs, &self.body_offs);
                    let next_pos = cur_off + 5;
                    let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                    x64::encode_insn(X64Insn::CallRel32(rel), &mut self.bytes);
                    cur_off = next_pos;
                }
                OptItem::JccLbl(cc, id) => {
                    let tgt = resolve(id, &self.local_offs, &self.body_offs);
                    let next_pos = cur_off + 6;
                    let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                    x64::encode_insn(X64Insn::JccRel32(cc, rel), &mut self.bytes);
                    cur_off = next_pos;
                }
                OptItem::JmpExtAddr(abs_tgt) => {
                    self.self_patches.push((cur_off + 1, abs_tgt));
                    x64::encode_insn(X64Insn::JmpRel32(0), &mut self.bytes);
                    cur_off += 5;
                }
                OptItem::JccExtAddr(cc, abs_tgt) => {
                    self.self_patches.push((cur_off + 2, abs_tgt));
                    x64::encode_insn(X64Insn::JccRel32(cc, 0), &mut self.bytes);
                    cur_off += 6;
                }
                OptItem::JmpPatchable { miss_lbl, tgt_pc } => {
                    let tgt = resolve(miss_lbl, &self.local_offs, &self.body_offs);
                    let next_pos = cur_off + 5;
                    let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                    self.new_backpatches.push((cur_off + 1, tgt_pc));
                    x64::encode_insn(X64Insn::JmpRel32(rel), &mut self.bytes);
                    cur_off = next_pos;
                }
                OptItem::JccPatchable { cc, miss_lbl, tgt_pc } => {
                    let tgt = resolve(miss_lbl, &self.local_offs, &self.body_offs);
                    let next_pos = cur_off + 6;
                    let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                    self.new_backpatches.push((cur_off + 2, tgt_pc));
                    x64::encode_insn(X64Insn::JccRel32(cc, rel), &mut self.bytes);
                    cur_off = next_pos;
                }
            }
        }
        true
    }
}

/// Configuration for a Replay-Stage multi-program batch JIT cache (`ReplayBatchCache`).
#[derive(Debug, Clone, Copy)]
pub struct ReplayBatchConfig {
    /// Single upfront fixed W^X executable arena shared across ALL programs & `N` txs in the batch.
    pub code_arena_bytes: usize,
    pub stack_bytes: usize,
    pub heap_bytes: usize,
    pub input_bytes: usize,
    pub max_backpatches_per_program: usize,
}

impl Default for ReplayBatchConfig {
    fn default() -> Self {
        Self {
            code_arena_bytes: 16 * 1024 * 1024, // 16 MiB single upfront W^X mmap
            stack_bytes: 64 * 8192,             // 512 KiB (fits both v0 with gaps & v3!)
            heap_bytes: 32 * 1024,              // 32 KiB Solana heap
            input_bytes: 128 * 1024,            // 128 KiB serialized input slab
            max_backpatches_per_program: 8_192,
        }
    }
}

/// Per-program slot inside `ReplayBatchCache`, epoch-stamped for instant safe invalidation on
/// program upgrade OR arena wrap.
pub struct BatchProgramEntry {
    pub program_id: [u8; 32],
    pub program_epoch: u64,
    pub arena_epoch: u64,
    pub verified: VerifiedProgram,
    pub rodata: Vec<u8>,
    pub rodata_vaddr: u64,
    /// Native body point (post-prologue, for direct TB chaining & `callx`/`exit`).
    body_addrs: Vec<u64>,
    dirty_pcs: Vec<usize>,
    /// Pending `(arena_rel32_offset, target_pc)` backpatch edges waiting for `target_pc` to compile.
    #[allow(dead_code)]
    pending_backpatches: Vec<(usize, usize)>,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_trace_ranges: Vec<(usize, usize)>,
    pub traces_compiled: usize,
    pub blocks_compiled: usize,
    pub backpatches_applied: usize,
}

impl BatchProgramEntry {
    fn clear_compiled(&mut self, new_arena_epoch: u64) {
        for &pc in &self.dirty_pcs {
            self.body_addrs[pc] = 0;
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            {
                self.emu_trace_ranges[pc] = (0, 0);
            }
        }
        self.dirty_pcs.clear();
        self.pending_backpatches.clear();
        self.arena_epoch = new_arena_epoch;
    }
}

/// Telemetry counters for batch-of-`N`-tx execution.
#[derive(Debug, Default, Clone, Copy)]
pub struct BatchJitStats {
    pub txs_executed: usize,
    pub traces_compiled: usize,
    pub blocks_compiled: usize,
    pub backpatches_applied: usize,
    pub cache_hits: usize,
    pub arena_wraps: usize,
    pub mmaps: usize,
    pub mprotects: usize,
}

/// **Replay-Stage Safe Multi-Program Batch Lazy JIT (`ReplayBatchCache`)**.
///
/// Mirrors Solana's Replay Stage (`ProgramCacheForTxBatch`):
/// - Allocates ONE fixed W^X executable arena (`FixedNativeArena`) + reusable scratch & guest
///   memory slabs upfront.
/// - Safely caches trace-compiled, direct-backpatched native x86-64 code across a batch of `N`
///   transactions (across multiple programs!), invalidated atomically on program deploy/upgrade
///   (`program_epoch`) or arena wrap (`arena_epoch`).
/// - Executes tx #2..#N with **0 heap allocations, 0 `mmap`s, 0 `mprotect`s**, static `r10` stack
///   BCE, intra-block span RCE, peepholes, and direct `jmp rel32`/`jcc rel32` TB chaining!
pub struct ReplayBatchCache {
    pub ctx: JitContext,
    pub stack_buf: Vec<u8>,
    pub heap_buf: Vec<u8>,
    pub input_buf: Vec<u8>,
    #[cfg(all(target_arch = "x86_64", unix))]
    arena: x64::FixedNativeArena,
    #[cfg(all(target_arch = "x86_64", unix))]
    trampoline_addr: u64,
    #[cfg(all(target_arch = "x86_64", unix))]
    trampoline_bytes: Vec<u8>,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_slab: Vec<u8>,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_used: usize,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_epoch: u64,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_wraps: usize,
    scratch: OptTraceScratch,
    programs: Vec<BatchProgramEntry>,
    id_to_slot: HashMap<[u8; 32], usize>,
    next_program_epoch: u64,
    max_backpatches_per_program: usize,
    pub stats: BatchJitStats,
}

impl ReplayBatchCache {
    pub fn new(cfg: ReplayBatchConfig) -> Result<Self, &'static str> {
        #[cfg(all(target_arch = "x86_64", unix))]
        let (arena, trampoline_addr, trampoline_bytes) = {
            let mut arena = x64::FixedNativeArena::new(cfg.code_arena_bytes)?;
            let tb = build_shared_entry_trampoline();
            let (addr, _) = arena.append_or_wrap(&tb)?;
            (arena, addr, tb)
        };
        Ok(Self {
            ctx: JitContext::default(),
            stack_buf: vec![0u8; cfg.stack_bytes],
            heap_buf: vec![0u8; cfg.heap_bytes],
            input_buf: vec![0u8; cfg.input_bytes],
            #[cfg(all(target_arch = "x86_64", unix))]
            arena,
            #[cfg(all(target_arch = "x86_64", unix))]
            trampoline_addr,
            #[cfg(all(target_arch = "x86_64", unix))]
            trampoline_bytes,
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_slab: vec![0u8; cfg.code_arena_bytes],
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_used: 0,
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_epoch: 1,
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_wraps: 0,
            scratch: OptTraceScratch::new(32_768, 256 * 1024),
            programs: Vec::new(),
            id_to_slot: HashMap::new(),
            next_program_epoch: 1,
            max_backpatches_per_program: cfg.max_backpatches_per_program,
            stats: BatchJitStats {
                mmaps: 1,
                ..BatchJitStats::default()
            },
        })
    }

    #[inline]
    pub fn arena_epoch(&self) -> u64 {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.arena.epoch()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            self.emu_epoch
        }
    }

    #[inline]
    pub fn arena_used(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.arena.used()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            self.emu_used
        }
    }

    #[inline]
    pub fn mprotect_count(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.arena.mprotect_count()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            0
        }
    }

    /// Register or upgrade an ELF program for this batch/slot.
    /// Monotonically bumps `program_epoch` so any stale compiled traces for `program_id` are
    /// immediately invalidated (ZERO stale-program execution possible!).
    pub fn register_elf(&mut self, program_id: [u8; 32], elf_bytes: &[u8]) -> Result<usize, String> {
        let elf = parse_elf(elf_bytes).map_err(|e| format!("{e:?}"))?;
        let verified = verify_loaded_elf(&elf).map_err(|e| format!("{e:?}"))?;
        Ok(self.register_verified(program_id, verified, elf.rodata, elf.rodata_vaddr))
    }

    /// Register or upgrade a pre-verified program. Returns its `slot_idx`.
    pub fn register_verified(
        &mut self,
        program_id: [u8; 32],
        verified: VerifiedProgram,
        rodata: Vec<u8>,
        rodata_vaddr: u64,
    ) -> usize {
        let num_slots = verified.num_slots;
        let prog_epoch = self.next_program_epoch;
        self.next_program_epoch += 1;
        let cur_arena_epoch = self.arena_epoch();

        let entry = BatchProgramEntry {
            program_id,
            program_epoch: prog_epoch,
            arena_epoch: cur_arena_epoch,
            verified,
            rodata,
            rodata_vaddr,
            body_addrs: vec![0u64; num_slots + 2],
            dirty_pcs: Vec::with_capacity(num_slots.min(4096)),
            pending_backpatches: Vec::with_capacity(self.max_backpatches_per_program),
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_trace_ranges: vec![(0, 0); num_slots],
            traces_compiled: 0,
            blocks_compiled: 0,
            backpatches_applied: 0,
        };

        if let Some(&slot) = self.id_to_slot.get(&program_id) {
            self.programs[slot] = entry;
            slot
        } else {
            let slot = self.programs.len();
            self.programs.push(entry);
            self.id_to_slot.insert(program_id, slot);
            slot
        }
    }

    /// Invalidate all compiled code across the batch in O(touched blocks) while keeping the single
    /// upfront W^X `mmap` arena alive (e.g., at a slot boundary if desired).
    pub fn reset_arena_cache(&mut self) {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.arena.reset();
            let (addr, _) = self
                .arena
                .append_or_wrap(&self.trampoline_bytes)
                .expect("reinstall shared entry trampoline");
            self.trampoline_addr = addr;
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            self.emu_used = 0;
            self.emu_epoch = self.emu_epoch.wrapping_add(1);
        }
        let ep = self.arena_epoch();
        for p in &mut self.programs {
            p.clear_compiled(ep);
        }
    }

    pub fn program_epoch(&self, slot: usize) -> u64 {
        self.programs[slot].program_epoch
    }

    pub fn program_entry(&self, slot: usize) -> &BatchProgramEntry {
        &self.programs[slot]
    }

    /// Execute one transaction against registered program `slot` using the cached optimized
    /// trace-batched lazy JIT (**ZERO heap allocations, ZERO `mmap`s, ZERO `mprotect`s once warm!**).
    ///
    /// Caller writes serialized input into `self.input_buf[..input_len]` prior to calling.
    pub unsafe fn execute_tx(
        &mut self,
        slot: usize,
        cu_limit: i64,
        input_len: usize,
        trampoline: unsafe extern "C" fn(u64) -> u32,
        user_data: *mut std::ffi::c_void,
    ) -> Result<ExitCode, x64::HardwareTrap> {
        if input_len > self.input_buf.len() || slot >= self.programs.len() {
            return Err(x64::HardwareTrap::GeneralProtection(0, 0));
        }

        let cur_arena_epoch = self.arena_epoch();
        if self.programs[slot].arena_epoch != cur_arena_epoch {
            self.programs[slot].clear_compiled(cur_arena_epoch);
        }

        let ver = self.programs[slot].verified.version;
        let frame_mult = if ver.stack_frame_gaps() { 2 } else { 1 };
        let req_stack = (MAX_CALL_DEPTH as usize) * STACK_FRAME_SIZE * frame_mult;
        if req_stack > self.stack_buf.len() {
            return Err(x64::HardwareTrap::StackFault(0));
        }

        // Fast zero only the stack/heap bytes used by this tx
        self.stack_buf[..req_stack].fill(0);
        self.heap_buf.fill(0);

        let rodata_len = self.programs[slot].rodata.len() as u64;
        let rodata_ptr = if rodata_len == 0 {
            0
        } else {
            self.programs[slot].rodata.as_ptr() as u64
        };
        let rodata_vaddr = self.programs[slot].rodata_vaddr;
        let num_slots = self.programs[slot].verified.num_slots;
        let entry_pc = self.programs[slot].verified.entry_pc;

        self.ctx.cu_remaining = cu_limit;
        self.ctx.exit_code = 0;
        self.ctx.call_depth = 0;
        self.ctx.next_pc = 0;
        self.ctx.syscall_hash = 0;
        self.ctx.trampoline_ptr = trampoline as usize as u64;
        self.ctx.num_slots = num_slots as u64;
        self.ctx.regs = [0u64; 11];
        self.ctx.regs[1] = MM_INPUT_START;
        self.ctx.regs[10] = if ver.manual_stack_frame_bump() {
            MM_STACK_START + req_stack as u64
        } else {
            MM_STACK_START + STACK_FRAME_SIZE as u64
        };
        self.ctx.regions = [
            JitRegion {
                vaddr: MM_STACK_START,
                len: req_stack as u64,
                host_ptr: self.stack_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_INPUT_START,
                len: input_len as u64,
                host_ptr: self.input_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_HEAP_START,
                len: self.heap_buf.len() as u64,
                host_ptr: self.heap_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: rodata_vaddr,
                len: rodata_len,
                host_ptr: rodata_ptr,
                writable: 0,
            },
        ];
        self.ctx.user_data = user_data;
        self.ctx.stack_bias = self.ctx.regions[0]
            .host_ptr
            .wrapping_sub(self.ctx.regions[0].vaddr);

        let mut cur_pc = entry_pc;
        let mut hit_all = true;

        let res = loop {
            if cur_pc >= num_slots {
                self.ctx.exit_code = ExitCode::ExecutionOverrun as u32;
                break Ok(ExitCode::ExecutionOverrun);
            }

            #[cfg(all(target_arch = "x86_64", unix))]
            {
                let mut body_addr = self.programs[slot].body_addrs[cur_pc];
                if body_addr == 0 {
                    hit_all = false;
                    // Compile a hot forward trace starting at `cur_pc`!
                    let ok = {
                        let p = &self.programs[slot];
                        self.scratch
                            .compile_trace(&p.verified, cur_pc, &p.body_addrs, true)
                    };
                    if !ok {
                        self.ctx.exit_code = ExitCode::InvalidCallTarget as u32;
                        break Ok(ExitCode::InvalidCallTarget);
                    }

                    // Collect any pending incoming backpatch edges targeting blocks in this new trace!
                    self.scratch.incoming_patches.clear();
                    {
                        let p = &mut self.programs[slot];
                        let trace_pcs = &self.scratch.trace_pcs;
                        let body_offs = &self.scratch.body_offs;
                        let mut i = 0usize;
                        while i < p.pending_backpatches.len() {
                            let (arena_rel_off, tgt_pc) = p.pending_backpatches[i];
                            if let Some(t_idx) = trace_pcs.iter().position(|&x| x == tgt_pc) {
                                self.scratch
                                    .incoming_patches
                                    .push((arena_rel_off, body_offs[t_idx]));
                                p.pending_backpatches.swap_remove(i);
                            } else {
                                i += 1;
                            }
                        }
                    }

                    // Check if the trace would trigger an arena wrap; if so, cleanly reset the arena
                    // and reinstall the shared entry trampoline at offset 0 BEFORE appending!
                    let aligned_next = (self.arena.used() + 15) & !15;
                    let will_wrap = aligned_next + self.scratch.bytes.len().max(1) > self.arena.capacity();
                    if will_wrap {
                        self.arena.reset();
                        let (t_addr, _) = self
                            .arena
                            .append_or_wrap(&self.trampoline_bytes)
                            .expect("reinstall shared entry trampoline on wrap");
                        self.trampoline_addr = t_addr;
                        let ep = self.arena.epoch();
                        self.programs[slot].clear_compiled(ep);
                        self.stats.arena_wraps += 1;
                        // Recompile trace cleanly with empty `body_addrs` (no stale external patches!)
                        let p = &self.programs[slot];
                        self.scratch
                            .compile_trace(&p.verified, cur_pc, &p.body_addrs, true);
                        self.scratch.incoming_patches.clear();
                    }

                    let (base_addr, _) = self
                        .arena
                        .append_and_patch(
                            &self.scratch.bytes,
                            &self.scratch.self_patches,
                            &self.scratch.incoming_patches,
                        )
                        .expect("trace fits in fixed upfront batch arena");

                    let arena_base = self.arena.base_addr();
                    let trace_arena_off = (base_addr - arena_base) as usize;
                    let backpatched_now = self.scratch.incoming_patches.len();

                    let p = &mut self.programs[slot];
                    // Register body address for EVERY block in the trace!
                    for (t_idx, &t_pc) in self.scratch.trace_pcs.iter().enumerate() {
                        let b_addr = base_addr + (self.scratch.body_offs[t_idx] as u64);
                        if p.body_addrs[t_pc] == 0 {
                            p.dirty_pcs.push(t_pc);
                        }
                        p.body_addrs[t_pc] = b_addr;
                    }
                    body_addr = p.body_addrs[cur_pc];
                    // Record new outgoing cold backpatch sites (bounded by upfront capacity -> 0 heap allocs!)
                    for &(rel_off, tgt_pc) in &self.scratch.new_backpatches {
                        if p.pending_backpatches.len() < p.pending_backpatches.capacity() {
                            p.pending_backpatches.push((trace_arena_off + rel_off, tgt_pc));
                        }
                    }
                    let n_blks = self.scratch.trace_pcs.len();
                    p.traces_compiled += 1;
                    p.blocks_compiled += n_blks;
                    p.backpatches_applied += backpatched_now;
                    self.stats.traces_compiled += 1;
                    self.stats.blocks_compiled += n_blks;
                    self.stats.backpatches_applied += backpatched_now;
                }

                self.ctx.callx_table = self.programs[slot].body_addrs.as_ptr() as u64;
                x64::FixedNativeArena::call_trampoline(
                    self.trampoline_addr,
                    &mut self.ctx as *mut JitContext as *mut u8,
                    body_addr,
                );
            }

            #[cfg(not(all(target_arch = "x86_64", unix)))]
            {
                // On non-x86_64 (aarch64): execute the exact optimized trace bytes via our verified
                // x86-64 machine-code executor out of the pre-allocated `emu_slab` (0 heap allocs!).
                self.ctx.callx_table = 0;
                let mut range = self.programs[slot].emu_trace_ranges[cur_pc];
                if range.1 == 0 {
                    hit_all = false;
                    let ok = {
                        let p = &self.programs[slot];
                        self.scratch
                            .compile_trace(&p.verified, cur_pc, &p.body_addrs, false)
                    };
                    if !ok {
                        self.ctx.exit_code = ExitCode::InvalidCallTarget as u32;
                        break Ok(ExitCode::InvalidCallTarget);
                    }
                    let len = self.scratch.bytes.len();
                    let aligned = (self.emu_used + 15) & !15;
                    let (off, wrapped) = if aligned + len <= self.emu_slab.len() {
                        (aligned, false)
                    } else {
                        self.emu_wraps += 1;
                        self.emu_epoch = self.emu_epoch.wrapping_add(1);
                        self.stats.arena_wraps += 1;
                        (0, true)
                    };
                    self.emu_slab[off..off + len].copy_from_slice(&self.scratch.bytes);
                    self.emu_used = off + len;
                    let new_epoch = self.emu_epoch;
                    let p = &mut self.programs[slot];
                    if wrapped {
                        p.clear_compiled(new_epoch);
                    }
                    range = (off, len);
                    p.emu_trace_ranges[cur_pc] = range;
                    if p.body_addrs[cur_pc] == 0 {
                        p.body_addrs[cur_pc] = 1;
                        p.dirty_pcs.push(cur_pc);
                    }
                    let n_blks = self.scratch.trace_pcs.len();
                    p.traces_compiled += 1;
                    p.blocks_compiled += n_blks;
                    self.stats.traces_compiled += 1;
                    self.stats.blocks_compiled += n_blks;
                }
                let code = &self.emu_slab[range.0..range.0 + range.1];
                x64::exec_x64_bytes(code, &mut self.ctx as *mut JitContext as u64, trampoline)?;
            }

            if self.ctx.exit_code as i32 == EXIT_CODE_CONTINUE {
                cur_pc = self.ctx.next_pc as usize;
                continue;
            }
            break Ok(ExitCode::from_u32(self.ctx.exit_code));
        };

        self.stats.txs_executed += 1;
        if hit_all {
            self.stats.cache_hits += 1;
        }
        self.stats.mprotects = self.mprotect_count();
        res
    }
}

// ============================================================================
// Production DoS-Immune Caller-Preallocated Fixed-Memory Batch JIT Cache
// ============================================================================

/// Error returned when a caller submits an input or program that exceeds the strictly fixed
/// upfront memory budget of `FixedBatchJitCache` (fails cleanly instead of ever allocating!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixedBatchError {
    /// `input_len > cfg.input_bytes`.
    InputExceedsFixedSlab,
    /// `prog.num_slots + 2 > cfg.pc_table_pool_slots`.
    ProgramExceedsPcPool,
    /// Required stack (`64 * 4096` or `64 * 8192`) exceeds `cfg.stack_bytes`.
    StackExceedsFixedSlab,
    /// Underlying x86-64 hardware trap (never triggered on verified bytecode).
    HardwareTrap(x64::HardwareTrap),
}

/// Strictly fixed upfront memory budget for a production validator replay-stage thread.
///
/// Every single buffer inside [`FixedBatchJitCache`] is allocated **ONCE** in
/// `FixedBatchJitCache::new(cfg)` as a non-growable `Box<[T]>` slab (plus 1 upfront W^X
/// `FixedNativeArena` `mmap`). After initialization, **ZERO** heap allocations and **ZERO**
/// `mmap` syscalls can EVER occur — regardless of how many programs, upgrades, evictions,
/// arena wraps, or adversarial giant basic blocks are executed!
#[derive(Debug, Clone, Copy)]
pub struct FixedBatchConfig {
    /// Maximum number of distinct programs cached simultaneously before deterministic LRU eviction.
    pub max_programs: usize,
    /// Fixed pooled `u64` `body_addrs` table capacity shared across all cached programs.
    pub pc_table_pool_slots: usize,
    /// Fixed pooled `dirty_pcs` tracking capacity shared across all cached programs.
    pub dirty_pool_cap: usize,
    /// Fixed pooled pending `(arena_rel32_off, target_pc)` backpatch capacity.
    pub backpatch_pool_cap: usize,
    /// Single upfront W^X executable code arena (`FixedNativeArena`, 1 `mmap` total).
    pub code_arena_bytes: usize,
    /// Fixed guest stack slab (`64 * 8192 = 512 KiB` handles both sBPF v0 with gaps & v3).
    pub stack_bytes: usize,
    /// Fixed guest heap slab (`32 KiB` default, up to `256 KiB`).
    pub heap_bytes: usize,
    /// Fixed serialized input slab.
    pub input_bytes: usize,
}

impl Default for FixedBatchConfig {
    fn default() -> Self {
        Self {
            max_programs: 64,
            pc_table_pool_slots: 524_288,       // 4 MiB fixed body_addrs pool
            dirty_pool_cap: 65_536,             // 512 KiB fixed dirty-pc pool
            backpatch_pool_cap: 32_768,         // 512 KiB fixed backpatch pool
            code_arena_bytes: 16 * 1024 * 1024, // 16 MiB fixed W^X arena (1 mmap)
            stack_bytes: 64 * 8192,             // 512 KiB
            heap_bytes: 32 * 1024,              // 32 KiB
            input_bytes: 128 * 1024,            // 128 KiB
        }
    }
}

impl FixedBatchConfig {
    /// Exact deterministic total upfront memory budget (in bytes) allocated once at init.
    pub const fn total_upfront_bytes(&self) -> usize {
        self.code_arena_bytes
            + self.stack_bytes
            + self.heap_bytes
            + self.input_bytes
            + self.pc_table_pool_slots * core::mem::size_of::<u64>()
            + self.dirty_pool_cap * core::mem::size_of::<usize>()
            + self.backpatch_pool_cap * core::mem::size_of::<(usize, usize)>()
            + self.max_programs * core::mem::size_of::<FixedCacheSlot>()
            + 40_960 * core::mem::size_of::<OptItem>()
            + 8_192 * core::mem::size_of::<usize>()
            + 512 * 1024
    }
}

/// Fixed-size cache slot descriptor (stored in a non-growable `Box<[FixedCacheSlot]>`).
#[derive(Debug, Default, Clone, Copy)]
pub struct FixedCacheSlot {
    pub occupied: bool,
    pub program_id: [u8; 32],
    pub program_epoch: u64,
    pub version: u8,
    pub num_slots: usize,
    pub entry_pc: usize,
    pub cache_epoch: u64,
    pub last_used: u64,
    pub pc_base: usize,
    pub pc_cap: usize,
    pub dirty_base: usize,
    pub dirty_len: usize,
    pub dirty_cap: usize,
    pub dirty_overflowed: bool,
    pub bp_base: usize,
    pub bp_len: usize,
    pub bp_cap: usize,
    pub traces_compiled: usize,
    pub blocks_compiled: usize,
    pub backpatches_applied: usize,
}

/// Telemetry counters for `FixedBatchJitCache`.
#[derive(Debug, Default, Clone, Copy)]
pub struct FixedBatchStats {
    pub txs_executed: usize,
    pub traces_compiled: usize,
    pub blocks_compiled: usize,
    pub backpatches_applied: usize,
    pub cache_hits: usize,
    pub slot_evictions: usize,
    pub upgrade_invalidations: usize,
    pub pool_wraps: usize,
    pub arena_wraps: usize,
    pub mmaps: usize,
    pub mprotects: usize,
}

/// **Production DoS-Immune Caller-Preallocated Fixed-Memory Batch JIT Cache (`FixedBatchJitCache`)**.
///
/// Mirrors `LeanSvmJit.BountyProofs.fixed_batch_cache_bounded_memory`:
/// - Caller pre-allocates the ENTIRE cache + execution memory ONCE at thread startup via
///   [`FixedBatchJitCache::new`].
/// - Every internal pool is a non-growable `Box<[T]>` (ZERO `HashMap`, ZERO `Vec` growth!).
/// - Borrows `&VerifiedProgram` and `rodata: &[u8]` directly from the validator's program store —
///   binding new programs, upgrading programs (`program_epoch`), evicting LRU slots (`max_programs`),
///   wrapping the fixed PC pool or fixed W^X arena (`cache_epoch`), and compiling adversarial
///   100,000-instruction basic blocks (`MAX_TRACE_INSNS = 512` chunking) perform **LITERAL ZERO
///   HEAP ALLOCATIONS AND ZERO `mmap` SYSCALLS**!
pub struct FixedBatchJitCache {
    pub ctx: JitContext,
    pub stack_buf: Box<[u8]>,
    pub heap_buf: Box<[u8]>,
    pub input_buf: Box<[u8]>,
    slots: Box<[FixedCacheSlot]>,
    pc_table_pool: Box<[u64]>,
    pc_pool_used: usize,
    dirty_pool: Box<[usize]>,
    dirty_pool_used: usize,
    backpatch_pool: Box<[(usize, usize)]>,
    bp_pool_used: usize,
    #[cfg(all(target_arch = "x86_64", unix))]
    arena: x64::FixedNativeArena,
    #[cfg(all(target_arch = "x86_64", unix))]
    trampoline_addr: u64,
    #[cfg(all(target_arch = "x86_64", unix))]
    trampoline_bytes: Box<[u8]>,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_slab: Box<[u8]>,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_used: usize,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_trace_ranges: Box<[(usize, usize)]>,
    scratch: OptTraceScratch,
    cache_epoch: u64,
    lru_tick: u64,
    pub stats: FixedBatchStats,
}

impl FixedBatchJitCache {
    /// Pre-allocate the ENTIRE batch JIT cache & execution workspace ONCE upfront.
    pub fn new(cfg: FixedBatchConfig) -> Result<Self, &'static str> {
        if cfg.max_programs == 0 || cfg.pc_table_pool_slots < 4 {
            return Err("invalid FixedBatchConfig");
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        let (arena, trampoline_addr, trampoline_bytes) = {
            let mut arena = x64::FixedNativeArena::new(cfg.code_arena_bytes)?;
            let tb = build_shared_entry_trampoline().into_boxed_slice();
            let (addr, _) = arena.append_or_wrap(&tb)?;
            (arena, addr, tb)
        };
        Ok(Self {
            ctx: JitContext::default(),
            stack_buf: vec![0u8; cfg.stack_bytes].into_boxed_slice(),
            heap_buf: vec![0u8; cfg.heap_bytes].into_boxed_slice(),
            input_buf: vec![0u8; cfg.input_bytes].into_boxed_slice(),
            slots: vec![FixedCacheSlot::default(); cfg.max_programs].into_boxed_slice(),
            pc_table_pool: vec![0u64; cfg.pc_table_pool_slots].into_boxed_slice(),
            pc_pool_used: 0,
            dirty_pool: vec![0usize; cfg.dirty_pool_cap].into_boxed_slice(),
            dirty_pool_used: 0,
            backpatch_pool: vec![(0usize, 0usize); cfg.backpatch_pool_cap].into_boxed_slice(),
            bp_pool_used: 0,
            #[cfg(all(target_arch = "x86_64", unix))]
            arena,
            #[cfg(all(target_arch = "x86_64", unix))]
            trampoline_addr,
            #[cfg(all(target_arch = "x86_64", unix))]
            trampoline_bytes,
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_slab: vec![0u8; cfg.code_arena_bytes].into_boxed_slice(),
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_used: 0,
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_trace_ranges: vec![(0usize, 0usize); cfg.pc_table_pool_slots].into_boxed_slice(),
            scratch: OptTraceScratch::new(40_960, 512 * 1024),
            cache_epoch: 1,
            lru_tick: 0,
            stats: FixedBatchStats {
                mmaps: 1,
                ..FixedBatchStats::default()
            },
        })
    }

    #[inline]
    pub fn cache_epoch(&self) -> u64 {
        self.cache_epoch
    }

    #[inline]
    pub fn mprotect_count(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.arena.mprotect_count()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            0
        }
    }

    #[inline]
    pub fn arena_used(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.arena.used()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            self.emu_used
        }
    }

    #[inline]
    pub fn pc_pool_used(&self) -> usize {
        self.pc_pool_used
    }

    /// Deterministically reset ALL fixed pools & the single upfront W^X arena in place
    /// (bumps `cache_epoch`, ZERO heap allocations, ZERO `mmap` syscalls!).
    pub fn reset_all(&mut self) {
        self.cache_epoch = self.cache_epoch.wrapping_add(1);
        if self.pc_pool_used > 0 {
            self.pc_table_pool[..self.pc_pool_used].fill(0);
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            self.emu_trace_ranges[..self.pc_pool_used].fill((0, 0));
        }
        self.pc_pool_used = 0;
        self.dirty_pool_used = 0;
        self.bp_pool_used = 0;
        for s in self.slots.iter_mut() {
            s.occupied = false;
            s.dirty_len = 0;
            s.dirty_overflowed = false;
            s.bp_len = 0;
        }
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.arena.reset();
            let (addr, _) = self
                .arena
                .append_or_wrap(&self.trampoline_bytes)
                .expect("reinstall shared entry trampoline");
            self.trampoline_addr = addr;
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            self.emu_used = 0;
        }
    }

    fn zero_slot_pcs(&mut self, slot_idx: usize) {
        let s = self.slots[slot_idx];
        if s.dirty_overflowed {
            // Defense against cross-program stale-pointer escape when a program executes more
            // distinct basic blocks than `dirty_cap`: wipe the ENTIRE slice deterministically.
            self.pc_table_pool[s.pc_base..s.pc_base + s.pc_cap].fill(0);
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            {
                self.emu_trace_ranges[s.pc_base..s.pc_base + s.pc_cap].fill((0, 0));
            }
        } else {
            for i in 0..s.dirty_len {
                let pc = self.dirty_pool[s.dirty_base + i];
                self.pc_table_pool[s.pc_base + pc] = 0;
                #[cfg(not(all(target_arch = "x86_64", unix)))]
                {
                    self.emu_trace_ranges[s.pc_base + pc] = (0, 0);
                }
            }
        }
        self.slots[slot_idx].dirty_len = 0;
        self.slots[slot_idx].dirty_overflowed = false;
        self.slots[slot_idx].bp_len = 0;
    }

    /// Look up or bind `(program_id, program_epoch, version, num_slots, entry_pc)` into a fixed
    /// cache slot with ZERO heap allocations (handling cache hit, program upgrade / version-change
    /// invalidation, LRU eviction, or deterministic fixed-pool wrap cleanly!).
    fn bind_slot(
        &mut self,
        program_id: &[u8; 32],
        program_epoch: u64,
        version: u8,
        num_slots: usize,
        entry_pc: usize,
    ) -> Result<usize, FixedBatchError> {
        let needed_pcs = num_slots + 2;
        if needed_pcs > self.pc_table_pool.len() {
            return Err(FixedBatchError::ProgramExceedsPcPool);
        }
        self.lru_tick = self.lru_tick.wrapping_add(1);
        let tick = self.lru_tick;

        // 1. Scan fixed L1-hot slot array for existing `program_id`
        for idx in 0..self.slots.len() {
            let s = self.slots[idx];
            if s.occupied && s.cache_epoch == self.cache_epoch && s.program_id == *program_id {
                if s.program_epoch == program_epoch
                    && s.version == version
                    && s.num_slots == num_slots
                    && s.entry_pc == entry_pc
                    && needed_pcs <= s.pc_cap
                {
                    self.slots[idx].last_used = tick;
                    return Ok(idx);
                }
                // Program upgraded (or ISA version / layout changed)! Immediately wipe ALL stale
                // compiled trace pointers in place (including full-slice wipe on `dirty_overflowed`).
                self.stats.upgrade_invalidations += 1;
                self.zero_slot_pcs(idx);
                if needed_pcs <= s.pc_cap {
                    self.slots[idx].program_epoch = program_epoch;
                    self.slots[idx].version = version;
                    self.slots[idx].num_slots = num_slots;
                    self.slots[idx].entry_pc = entry_pc;
                    self.slots[idx].last_used = tick;
                    return Ok(idx);
                }
                // Upgraded program grew past previous slice: free slot and allocate fresh slice below.
                self.slots[idx].occupied = false;
                break;
            }
        }

        // 2. Pick an unoccupied slot OR evict the LRU slot (0 heap allocs!)
        let mut chosen = None;
        let mut lru_idx = 0usize;
        let mut lru_val = u64::MAX;
        for idx in 0..self.slots.len() {
            let s = self.slots[idx];
            if !s.occupied || s.cache_epoch != self.cache_epoch {
                chosen = Some(idx);
                break;
            }
            if s.last_used < lru_val {
                lru_val = s.last_used;
                lru_idx = idx;
            }
        }
        let slot_idx = match chosen {
            Some(i) => i,
            None => {
                self.stats.slot_evictions += 1;
                self.zero_slot_pcs(lru_idx);
                // Fast reuse if victim's existing PC slice already fits!
                if needed_pcs <= self.slots[lru_idx].pc_cap {
                    self.slots[lru_idx].program_id = *program_id;
                    self.slots[lru_idx].program_epoch = program_epoch;
                    self.slots[lru_idx].version = version;
                    self.slots[lru_idx].num_slots = num_slots;
                    self.slots[lru_idx].entry_pc = entry_pc;
                    self.slots[lru_idx].cache_epoch = self.cache_epoch;
                    self.slots[lru_idx].last_used = tick;
                    return Ok(lru_idx);
                }
                lru_idx
            }
        };

        // 3. Bump-allocate slices from the fixed upfront pools; wrap deterministically if full!
        let max_progs = self.slots.len();
        let dirty_cap = (self.dirty_pool.len() / max_progs).max(1).min(num_slots.max(1));
        let bp_cap = (self.backpatch_pool.len() / max_progs).max(1);

        if self.pc_pool_used + needed_pcs > self.pc_table_pool.len()
            || self.dirty_pool_used + dirty_cap > self.dirty_pool.len()
            || self.bp_pool_used + bp_cap > self.backpatch_pool.len()
        {
            self.stats.pool_wraps += 1;
            self.reset_all();
        }

        let pc_base = self.pc_pool_used;
        self.pc_pool_used += needed_pcs;
        let dirty_base = self.dirty_pool_used;
        self.dirty_pool_used += dirty_cap;
        let bp_base = self.bp_pool_used;
        self.bp_pool_used += bp_cap;

        self.slots[slot_idx] = FixedCacheSlot {
            occupied: true,
            program_id: *program_id,
            program_epoch,
            version,
            num_slots,
            entry_pc,
            cache_epoch: self.cache_epoch,
            last_used: tick,
            pc_base,
            pc_cap: needed_pcs,
            dirty_base,
            dirty_len: 0,
            dirty_cap,
            dirty_overflowed: false,
            bp_base,
            bp_len: 0,
            bp_cap,
            traces_compiled: 0,
            blocks_compiled: 0,
            backpatches_applied: 0,
        };
        Ok(slot_idx)
    }

    /// Execute one transaction against a borrowed `VerifiedProgram` inside this strictly fixed,
    /// caller-preallocated batch cache (**LITERAL ZERO HEAP ALLOCATIONS & ZERO `mmap`s**!).
    ///
    /// Caller writes serialized input into `self.input_buf[..input_len]` before calling.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn execute_borrowed_tx(
        &mut self,
        program_id: &[u8; 32],
        program_epoch: u64,
        prog: &VerifiedProgram,
        rodata: &[u8],
        rodata_vaddr: u64,
        cu_limit: i64,
        input_len: usize,
        trampoline: unsafe extern "C" fn(u64) -> u32,
        user_data: *mut std::ffi::c_void,
    ) -> Result<ExitCode, FixedBatchError> {
        if input_len > self.input_buf.len() {
            return Err(FixedBatchError::InputExceedsFixedSlab);
        }
        let frame_mult = if prog.version.stack_frame_gaps() { 2 } else { 1 };
        let req_stack = (MAX_CALL_DEPTH as usize) * STACK_FRAME_SIZE * frame_mult;
        if req_stack > self.stack_buf.len() {
            return Err(FixedBatchError::StackExceedsFixedSlab);
        }

        let prog_ver = prog.version as u8;
        let mut slot_idx =
            self.bind_slot(program_id, program_epoch, prog_ver, prog.num_slots, prog.entry_pc)?;

        self.stack_buf[..req_stack].fill(0);
        self.heap_buf.fill(0);

        self.ctx.cu_remaining = cu_limit;
        self.ctx.exit_code = 0;
        self.ctx.call_depth = 0;
        self.ctx.next_pc = 0;
        self.ctx.syscall_hash = 0;
        self.ctx.trampoline_ptr = trampoline as usize as u64;
        self.ctx.num_slots = prog.num_slots as u64;
        self.ctx.regs = [0u64; 11];
        self.ctx.regs[1] = MM_INPUT_START;
        self.ctx.regs[10] = if prog.version.manual_stack_frame_bump() {
            MM_STACK_START + req_stack as u64
        } else {
            MM_STACK_START + STACK_FRAME_SIZE as u64
        };
        self.ctx.regions = [
            JitRegion {
                vaddr: MM_STACK_START,
                len: req_stack as u64,
                host_ptr: self.stack_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_INPUT_START,
                len: input_len as u64,
                host_ptr: self.input_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_HEAP_START,
                len: self.heap_buf.len() as u64,
                host_ptr: self.heap_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: rodata_vaddr,
                len: rodata.len() as u64,
                host_ptr: if rodata.is_empty() { 0 } else { rodata.as_ptr() as u64 },
                writable: 0,
            },
        ];
        self.ctx.user_data = user_data;
        self.ctx.stack_bias = self.ctx.regions[0]
            .host_ptr
            .wrapping_sub(self.ctx.regions[0].vaddr);

        let mut cur_pc = prog.entry_pc;
        let mut hit_all = true;

        let res = loop {
            if cur_pc >= prog.num_slots {
                self.ctx.exit_code = ExitCode::ExecutionOverrun as u32;
                break Ok(ExitCode::ExecutionOverrun);
            }

            #[cfg(all(target_arch = "x86_64", unix))]
            {
                let pc_base = self.slots[slot_idx].pc_base;
                let pc_cap = self.slots[slot_idx].pc_cap;
                let mut body_addr = self.pc_table_pool[pc_base + cur_pc];
                if body_addr == 0 {
                    hit_all = false;
                    let ok = self.scratch.compile_trace(
                        prog,
                        cur_pc,
                        &self.pc_table_pool[pc_base..pc_base + pc_cap],
                        true,
                    );
                    if !ok {
                        self.ctx.exit_code = ExitCode::InvalidCallTarget as u32;
                        break Ok(ExitCode::InvalidCallTarget);
                    }

                    // Check if fixed arena would wrap -> reset cleanly (0 allocs, 0 mmaps!)
                    let aligned_next = (self.arena.used() + 15) & !15;
                    if aligned_next + self.scratch.bytes.len().max(1) > self.arena.capacity() {
                        self.stats.arena_wraps += 1;
                        self.reset_all();
                        slot_idx = self.bind_slot(
                            program_id,
                            program_epoch,
                            prog_ver,
                            prog.num_slots,
                            prog.entry_pc,
                        )?;
                        let nb = self.slots[slot_idx].pc_base;
                        let nc = self.slots[slot_idx].pc_cap;
                        self.scratch.compile_trace(
                            prog,
                            cur_pc,
                            &self.pc_table_pool[nb..nb + nc],
                            true,
                        );
                    }

                    // Collect incoming backpatches for this slot (hard-capped -> 0 heap allocs!)
                    self.scratch.incoming_patches.clear();
                    let bp_base = self.slots[slot_idx].bp_base;
                    let mut bp_len = self.slots[slot_idx].bp_len;
                    let mut i = 0usize;
                    while i < bp_len {
                        let (arena_rel_off, tgt_pc) = self.backpatch_pool[bp_base + i];
                        if let Some(t_idx) = self.scratch.trace_pcs.iter().position(|&x| x == tgt_pc)
                        {
                            if self.scratch.incoming_patches.len()
                                < self.scratch.incoming_patches.capacity()
                            {
                                self.scratch
                                    .incoming_patches
                                    .push((arena_rel_off, self.scratch.body_offs[t_idx]));
                            }
                            bp_len -= 1;
                            self.backpatch_pool[bp_base + i] = self.backpatch_pool[bp_base + bp_len];
                        } else {
                            i += 1;
                        }
                    }
                    self.slots[slot_idx].bp_len = bp_len;

                    let (base_addr, _) = self
                        .arena
                        .append_and_patch(
                            &self.scratch.bytes,
                            &self.scratch.self_patches,
                            &self.scratch.incoming_patches,
                        )
                        .expect("capped trace fits in fixed upfront arena");

                    let trace_arena_off = (base_addr - self.arena.base_addr()) as usize;
                    let backpatched_now = self.scratch.incoming_patches.len();
                    let s_pc_base = self.slots[slot_idx].pc_base;
                    let s_dirty_base = self.slots[slot_idx].dirty_base;
                    let s_dirty_cap = self.slots[slot_idx].dirty_cap;
                    let s_bp_base = self.slots[slot_idx].bp_base;
                    let s_bp_cap = self.slots[slot_idx].bp_cap;

                    for (t_idx, &t_pc) in self.scratch.trace_pcs.iter().enumerate() {
                        let b_addr = base_addr + (self.scratch.body_offs[t_idx] as u64);
                        if self.pc_table_pool[s_pc_base + t_pc] == 0 {
                            if self.slots[slot_idx].dirty_len < s_dirty_cap {
                                let dl = self.slots[slot_idx].dirty_len;
                                self.dirty_pool[s_dirty_base + dl] = t_pc;
                                self.slots[slot_idx].dirty_len = dl + 1;
                            } else {
                                self.slots[slot_idx].dirty_overflowed = true;
                            }
                        }
                        self.pc_table_pool[s_pc_base + t_pc] = b_addr;
                    }
                    body_addr = self.pc_table_pool[s_pc_base + cur_pc];

                    for &(rel_off, tgt_pc) in &self.scratch.new_backpatches {
                        let bl = self.slots[slot_idx].bp_len;
                        if bl < s_bp_cap {
                            self.backpatch_pool[s_bp_base + bl] = (trace_arena_off + rel_off, tgt_pc);
                            self.slots[slot_idx].bp_len = bl + 1;
                        }
                    }
                    let n_blks = self.scratch.trace_pcs.len();
                    self.slots[slot_idx].traces_compiled += 1;
                    self.slots[slot_idx].blocks_compiled += n_blks;
                    self.slots[slot_idx].backpatches_applied += backpatched_now;
                    self.stats.traces_compiled += 1;
                    self.stats.blocks_compiled += n_blks;
                    self.stats.backpatches_applied += backpatched_now;
                }

                let cur_pc_base = self.slots[slot_idx].pc_base;
                self.ctx.callx_table = self.pc_table_pool[cur_pc_base..].as_ptr() as u64;
                x64::FixedNativeArena::call_trampoline(
                    self.trampoline_addr,
                    &mut self.ctx as *mut JitContext as *mut u8,
                    body_addr,
                );
            }

            #[cfg(not(all(target_arch = "x86_64", unix)))]
            {
                self.ctx.callx_table = 0;
                let pc_base = self.slots[slot_idx].pc_base;
                let pc_cap = self.slots[slot_idx].pc_cap;
                let mut range = self.emu_trace_ranges[pc_base + cur_pc];
                if range.1 == 0 {
                    hit_all = false;
                    let ok = self.scratch.compile_trace(
                        prog,
                        cur_pc,
                        &self.pc_table_pool[pc_base..pc_base + pc_cap],
                        false,
                    );
                    if !ok {
                        self.ctx.exit_code = ExitCode::InvalidCallTarget as u32;
                        break Ok(ExitCode::InvalidCallTarget);
                    }
                    let len = self.scratch.bytes.len();
                    let aligned = (self.emu_used + 15) & !15;
                    let off = if aligned + len <= self.emu_slab.len() {
                        aligned
                    } else {
                        self.stats.arena_wraps += 1;
                        self.reset_all();
                        slot_idx = self.bind_slot(
                            program_id,
                            program_epoch,
                            prog_ver,
                            prog.num_slots,
                            prog.entry_pc,
                        )?;
                        0
                    };
                    self.emu_slab[off..off + len].copy_from_slice(&self.scratch.bytes);
                    self.emu_used = off + len;
                    let s_pc_base = self.slots[slot_idx].pc_base;
                    let s_dirty_base = self.slots[slot_idx].dirty_base;
                    let s_dirty_cap = self.slots[slot_idx].dirty_cap;
                    range = (off, len);
                    self.emu_trace_ranges[s_pc_base + cur_pc] = range;
                    if self.pc_table_pool[s_pc_base + cur_pc] == 0 {
                        self.pc_table_pool[s_pc_base + cur_pc] = 1;
                        let dl = self.slots[slot_idx].dirty_len;
                        if dl < s_dirty_cap {
                            self.dirty_pool[s_dirty_base + dl] = cur_pc;
                            self.slots[slot_idx].dirty_len = dl + 1;
                        } else {
                            self.slots[slot_idx].dirty_overflowed = true;
                        }
                    }
                    let n_blks = self.scratch.trace_pcs.len();
                    self.slots[slot_idx].traces_compiled += 1;
                    self.slots[slot_idx].blocks_compiled += n_blks;
                    self.stats.traces_compiled += 1;
                    self.stats.blocks_compiled += n_blks;
                }
                let code = &self.emu_slab[range.0..range.0 + range.1];
                x64::exec_x64_bytes(code, &mut self.ctx as *mut JitContext as u64, trampoline)
                    .map_err(FixedBatchError::HardwareTrap)?;
            }

            if self.ctx.exit_code as i32 == EXIT_CODE_CONTINUE {
                cur_pc = self.ctx.next_pc as usize;
                continue;
            }
            break Ok(ExitCode::from_u32(self.ctx.exit_code));
        };

        self.stats.txs_executed += 1;
        if hit_all {
            self.stats.cache_hits += 1;
        }
        self.stats.mprotects = self.mprotect_count();
        res
    }
}

/// **Optimizing Eager O(N) JIT compiler** (used by `JitProgram` when `mode == JitMode::Eager`).
///
/// Preserves 100% of every Lean-4-proven safety & exact-CU invariant while applying:
/// - Static `r10` stack BCE (`stack_r10_static_bounds_safe`, 0 branches, live `rcx = r10_host`),
/// - Intra-block contiguous base-pointer span RCE (`coalesced_span_bounds_iff`),
/// - Shared L1i-hot leaf memory-translation helpers (10B call site vs ~180B inline — ~8-10x smaller
///   code & ~8-10x faster eager compile on 2+ MiB mainnet ELFs!),
/// - Proven ALU/shift/pow2 peepholes (`peephole_pow2_udiv_mod_exact`),
/// - 0-byte fallthroughs and flat `Vec<usize>` two-pass assembly (zero `HashMap`).
pub(crate) fn compile_program_opt(prog: &VerifiedProgram) -> crate::jit::AssembledCode {
    let mut e = OptEmitter::with_capacity(prog.num_slots * 4 + 128);
    emit_prologue(&mut e);
    e.jmp(LBL_EAGER_BASE + prog.entry_pc);

    let n_blks = prog.blocks.len();
    const EMPTY_ADDRS: &[u64] = &[];
    for i in 0..n_blks {
        let blk = prog.blocks[i];
        let next_pc = prog.blocks.get(i + 1).map(|b| b.start_pc);
        compile_block_opt(prog, blk, 0, &[], next_pc, EMPTY_ADDRS, false, true, &mut e);
    }
    emit_miss_stubs_and_epilogue(&mut e);

    let local_count = e.next_lbl.saturating_sub(LBL_LOCAL_BASE);
    let mut global_offs = [0usize; 10];
    let mut pc_offsets = vec![None; prog.num_slots];
    let mut local_offs = vec![0usize; local_count];

    let mut pos = 0usize;
    for &item in &e.items {
        match item {
            OptItem::Label(id) => {
                if id < 10 {
                    global_offs[id] = pos;
                } else if id >= LBL_LOCAL_BASE {
                    local_offs[id - LBL_LOCAL_BASE] = pos;
                } else if id >= LBL_EAGER_BASE {
                    let pc = id - LBL_EAGER_BASE;
                    if pc < prog.num_slots {
                        pc_offsets[pc] = Some(pos);
                    }
                }
            }
            _ => pos += item.byte_len(),
        }
    }

    let resolve = |id: usize| -> usize {
        if id < 10 {
            global_offs[id]
        } else if id >= LBL_LOCAL_BASE {
            local_offs[id - LBL_LOCAL_BASE]
        } else if id >= LBL_EAGER_BASE {
            let pc = id - LBL_EAGER_BASE;
            pc_offsets.get(pc).and_then(|&o| o).unwrap_or(0)
        } else {
            0
        }
    };

    let mut bytes = Vec::with_capacity(pos);
    let mut cur = 0usize;
    for &item in &e.items {
        match item {
            OptItem::Label(_) => {}
            OptItem::Insn(i) => {
                let s = bytes.len();
                x64::encode_insn(i, &mut bytes);
                cur += bytes.len() - s;
            }
            OptItem::JmpLbl(id) => {
                let tgt = resolve(id);
                let next_pos = cur + 5;
                let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                x64::encode_insn(X64Insn::JmpRel32(rel), &mut bytes);
                cur = next_pos;
            }
            OptItem::CallLbl(id) => {
                let tgt = resolve(id);
                let next_pos = cur + 5;
                let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                x64::encode_insn(X64Insn::CallRel32(rel), &mut bytes);
                cur = next_pos;
            }
            OptItem::JccLbl(cc, id) => {
                let tgt = resolve(id);
                let next_pos = cur + 6;
                let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                x64::encode_insn(X64Insn::JccRel32(cc, rel), &mut bytes);
                cur = next_pos;
            }
            OptItem::JmpExtAddr(_)
            | OptItem::JccExtAddr(_, _)
            | OptItem::JmpPatchable { .. }
            | OptItem::JccPatchable { .. } => unreachable!("not emitted in eager mode"),
        }
    }
    crate::jit::AssembledCode { bytes, pc_offsets }
}

/// Per-program optimizing trace-batched lazy JIT engine for `JitProgram` (`JitMode::OnTheFly` on
/// `x86_64`), safely re-entrant across nested self-CPIs AND safely shareable across concurrent
/// threads:
/// - Backed by `DualMappedLazyArena` (dual-mapped RW+RX on Linux, monotonic page-sealing fallback
///   on other Unix/seccomp hosts): live executable pages NEVER lose `PROT_EXEC` while executing!
/// - `body_addrs` is a fixed `Box<[AtomicU64]>` published with `Release` stores (read atomically by
///   native x86-64 `callx` dispatch without holding the mutex).
/// - In-place backpatching (`incoming_patches` / `deferred_patches`) and arena `reset()` execute
///   ONLY when `active_depth == 0`; if an arena fills while `active_depth > 0`, it is retired into
///   `retired_arenas` until the last active frame exits.
#[cfg(all(target_arch = "x86_64", unix))]
pub(crate) struct LazyProgramEngine {
    arena: Option<x64::DualMappedLazyArena>,
    retired_arenas: Vec<x64::DualMappedLazyArena>,
    trampoline_addr: u64,
    trampoline_bytes: Box<[u8]>,
    body_addrs: Box<[std::sync::atomic::AtomicU64]>,
    dirty_pcs: Vec<usize>,
    pending_backpatches: Vec<(usize, usize)>,
    deferred_patches: Vec<(u32, u32)>,
    scratch: Option<OptTraceScratch>,
    active_depth: usize,
}

#[cfg(all(target_arch = "x86_64", unix))]
impl LazyProgramEngine {
    const ARENA_CAP: usize = 4 * 1024 * 1024; // 4 MiB pooled W^X arena per active program
    const MAX_BACKPATCHES: usize = 16_384;

    pub(crate) fn new(num_slots: usize) -> Self {
        let mut body_addrs = Vec::with_capacity(num_slots + 2);
        body_addrs.resize_with(num_slots + 2, || std::sync::atomic::AtomicU64::new(0));
        Self {
            arena: None,
            retired_arenas: Vec::new(),
            trampoline_addr: 0,
            trampoline_bytes: build_shared_entry_trampoline().into_boxed_slice(),
            body_addrs: body_addrs.into_boxed_slice(),
            dirty_pcs: Vec::new(),
            pending_backpatches: Vec::new(),
            deferred_patches: Vec::new(),
            scratch: None,
            active_depth: 0,
        }
    }

    fn install_trampoline(
        arena: &mut x64::DualMappedLazyArena,
        trampoline_bytes: &[u8],
    ) -> Result<u64, ExitCode> {
        let (addr, wrapped) = arena
            .append_and_patch(trampoline_bytes, &[], &[])
            .map_err(|_| ExitCode::ExecutionOverrun)?;
        if wrapped || addr == 0 {
            return Err(ExitCode::ExecutionOverrun);
        }
        Ok(addr)
    }

    pub(crate) fn clear(&mut self) {
        if self.active_depth > 0 {
            return;
        }
        for pc in self.dirty_pcs.drain(..) {
            self.body_addrs[pc].store(0, std::sync::atomic::Ordering::Release);
        }
        self.pending_backpatches.clear();
        self.deferred_patches.clear();
        self.retired_arenas.clear();
        if let Some(arena) = &mut self.arena {
            arena.reset().expect("reset lazy arena");
            self.trampoline_addr = Self::install_trampoline(arena, &self.trampoline_bytes)
                .expect("reinstall shared trampoline");
        }
    }

    pub(crate) fn enter_frame(&mut self) {
        self.active_depth += 1;
    }

    pub(crate) fn exit_frame(&mut self) {
        self.active_depth = self.active_depth.saturating_sub(1);
        if self.active_depth == 0 && !self.retired_arenas.is_empty() {
            self.retired_arenas.clear();
        }
    }

    /// Look up or trace-compile `cur_pc` (up to `MAX_TRACE_BLOCKS = 16`, `MAX_TRACE_INSNS = 512`),
    /// returning `(trampoline_addr, body_addr, callx_table_ptr, newly_compiled_blocks)`.
    pub(crate) fn get_or_compile(
        &mut self,
        prog: &VerifiedProgram,
        cur_pc: usize,
    ) -> Result<(u64, u64, u64, usize), ExitCode> {
        if self.active_depth == 0 && !self.deferred_patches.is_empty() {
            if let Some(arena) = &mut self.arena {
                arena.patch_abs_rel32(&self.deferred_patches);
            }
            self.deferred_patches.clear();
        }

        let mut body_addr = self.body_addrs[cur_pc].load(std::sync::atomic::Ordering::Acquire);
        let mut newly_compiled = 0usize;
        if body_addr == 0 {
            if self.arena.is_none() {
                let mut arena = x64::DualMappedLazyArena::new_pooled(Self::ARENA_CAP)
                    .map_err(|_| ExitCode::ExecutionOverrun)?;
                let t_addr = Self::install_trampoline(&mut arena, &self.trampoline_bytes)?;
                self.trampoline_addr = t_addr;
                self.arena = Some(arena);
            }
            if self.scratch.is_none() {
                self.scratch = Some(OptTraceScratch::new(40_960, 512 * 1024));
            }

            let scratch = self.scratch.as_mut().unwrap();
            let ok = scratch.compile_trace(prog, cur_pc, &*self.body_addrs, true);
            if !ok {
                return Err(ExitCode::InvalidCallTarget);
            }

            // Check if arena would overflow -> safe reset (if active_depth == 0) or retire
            // (if concurrent threads or outer self-CPI frames are active!).
            let arena_ref = self.arena.as_ref().unwrap();
            if !arena_ref.fits_next(scratch.bytes.len()) {
                for pc in self.dirty_pcs.drain(..) {
                    self.body_addrs[pc].store(0, std::sync::atomic::Ordering::Release);
                }
                self.pending_backpatches.clear();
                self.deferred_patches.clear();
                if self.active_depth == 0 {
                    let arena = self.arena.as_mut().unwrap();
                    arena.reset().map_err(|_| ExitCode::ExecutionOverrun)?;
                    self.trampoline_addr =
                        Self::install_trampoline(arena, &self.trampoline_bytes)?;
                } else {
                    // Concurrent thread or re-entrant self-CPI active: keep old arena live until
                    // all in-flight frames exit!
                    if let Some(old) = self.arena.take() {
                        self.retired_arenas.push(old);
                    }
                    let mut fresh = x64::DualMappedLazyArena::new_pooled(Self::ARENA_CAP)
                        .map_err(|_| ExitCode::ExecutionOverrun)?;
                    let t_addr = Self::install_trampoline(&mut fresh, &self.trampoline_bytes)?;
                    self.trampoline_addr = t_addr;
                    self.arena = Some(fresh);
                }
                // Recompile with fresh empty `body_addrs`
                let ok2 = self
                    .scratch
                    .as_mut()
                    .unwrap()
                    .compile_trace(prog, cur_pc, &*self.body_addrs, true);
                if !ok2 {
                    return Err(ExitCode::InvalidCallTarget);
                }
            }

            let allow_in_place_patch = self.active_depth == 0;
            let scratch = self.scratch.as_mut().unwrap();
            scratch.incoming_patches.clear();
            let mut matched_deferred: Vec<(usize, usize)> = Vec::new();
            let mut i = 0usize;
            while i < self.pending_backpatches.len() {
                let (arena_rel_off, tgt_pc) = self.pending_backpatches[i];
                if let Some(t_idx) = scratch.trace_pcs.iter().position(|&x| x == tgt_pc) {
                    if allow_in_place_patch {
                        if scratch.incoming_patches.len() < scratch.incoming_patches.capacity() {
                            scratch
                                .incoming_patches
                                .push((arena_rel_off, scratch.body_offs[t_idx]));
                        }
                    } else {
                        matched_deferred.push((arena_rel_off, scratch.body_offs[t_idx]));
                    }
                    self.pending_backpatches.swap_remove(i);
                } else {
                    i += 1;
                }
            }

            let arena = self.arena.as_mut().unwrap();
            let incoming: &[(usize, usize)] = if allow_in_place_patch {
                &scratch.incoming_patches
            } else {
                &[]
            };
            let (base_addr, wrapped) = arena
                .append_and_patch(&scratch.bytes, &scratch.self_patches, incoming)
                .map_err(|_| ExitCode::ExecutionOverrun)?;
            if wrapped || base_addr == 0 {
                return Err(ExitCode::ExecutionOverrun);
            }
            let trace_arena_off = (base_addr - arena.base_addr()) as usize;
            let is_dual = arena.is_dual_mapped();

            if is_dual && !matched_deferred.is_empty() {
                for (arena_rel_off, local_tgt_off) in matched_deferred {
                    if self.deferred_patches.len() < Self::MAX_BACKPATCHES {
                        self.deferred_patches.push((
                            arena_rel_off as u32,
                            (trace_arena_off + local_tgt_off) as u32,
                        ));
                    }
                }
            }

            for (t_idx, &t_pc) in scratch.trace_pcs.iter().enumerate() {
                let b_addr = base_addr + (scratch.body_offs[t_idx] as u64);
                if self.body_addrs[t_pc].load(std::sync::atomic::Ordering::Relaxed) == 0 {
                    self.dirty_pcs.push(t_pc);
                }
                self.body_addrs[t_pc].store(b_addr, std::sync::atomic::Ordering::Release);
            }
            if is_dual {
                for &(rel_off, tgt_pc) in &scratch.new_backpatches {
                    if self.pending_backpatches.len() < Self::MAX_BACKPATCHES {
                        self.pending_backpatches.push((trace_arena_off + rel_off, tgt_pc));
                    }
                }
            }
            newly_compiled = scratch.trace_pcs.len();
            body_addr = self.body_addrs[cur_pc].load(std::sync::atomic::Ordering::Acquire);
        }
        Ok((
            self.trampoline_addr,
            body_addr,
            self.body_addrs.as_ptr() as u64,
            newly_compiled,
        ))
    }
}
