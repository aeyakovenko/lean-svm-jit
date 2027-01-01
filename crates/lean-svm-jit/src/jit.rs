//! Verified single-pass O(N) Eager AND compositional On-the-Fly Lazy Basic-Block
//! sBPF v0..v3 → native x86-64 JIT compiler (zero external dependencies).
//!
//! Mirrors `LeanSvmJit/Jit.lean` **bit-for-bit** — every emitted x86-64 byte is
//! conformance-tested against the Lean 4 verified compiler, and all safety properties
//! (`#UD`, `#DE`, `#GP`, `#SS`-freedom, sandbox isolation, CU termination, branch/ALU
//! semantic refinement) are formally proven in `LeanSvmJit/SafetyProofs.lean`.

#[cfg(not(all(target_arch = "x86_64", unix)))]
use std::collections::HashMap;

use crate::sbpf::{
    AluOp, BasicBlock, EndianKind, Insn as SbpfInsn, JmpCond, MemWidth, VerifiedProgram, Version,
    jump_target_pc,
};
use crate::x64::{self, Cond, Insn as X64Insn, Reg};

// === Shared `JitContext` ABI Constants (identical to LeanSvmJit/Jit.lean) ===

pub const CTX_CU_OFF: i32 = 0;
pub const CTX_EXIT_CODE_OFF: i32 = 8;
pub const CTX_CALL_DEPTH_OFF: i32 = 12;
pub const CTX_NEXT_PC_OFF: i32 = 16;
pub const CTX_SYSCALL_OFF: i32 = 24;
pub const CTX_TRAMPOLINE_OFF: i32 = 32;
pub const CTX_CALLX_TBL_OFF: i32 = 40;
pub const CTX_NUM_SLOTS_OFF: i32 = 48;
pub const CTX_REGS_OFF: i32 = 56;
pub const CTX_REGIONS_OFF: i32 = 144;
pub const CTX_FRAMES_OFF: i32 = 272;
pub const CTX_STACK_BIAS_OFF: i32 = 3352;
pub const CTX_INPUT_IS_SPLIT_OFF: i32 = 3360;
pub const CTX_MISS_ADDR_OFF: i32 = 3368;
pub const CTX_MISS_SPAN_OFF: i32 = 3376;
pub const CTX_MISS_HOST_OFF: i32 = 3384;
pub const CTX_PREVIOUS_INPUT_OFF: i32 = 3392;

/// `syscall_hash` of the calls that ask for another part of the input or the stack (no `u32` hash is this big).
pub const INPUT_MISS_LOAD: u64 = -1i64 as u64;
pub const INPUT_MISS_STORE: u64 = -2i64 as u64;

pub const REGION_STRIDE: i32 = 32;
pub const FRAME_STRIDE: i32 = 48;
pub const MAX_CALL_DEPTH: i32 = 64;
pub const EXIT_CODE_CONTINUE: i32 = -1;

/// Exit codes matching `LeanSvmJit.Sbpf.ExitCode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ExitCode {
    Ok = 0,
    OutOfCompute = 1,
    DivByZeroOrOverflow = 2,
    AccessViolation = 3,
    CallDepthExceeded = 4,
    InvalidCallTarget = 5,
    ExecutionOverrun = 6,
    SyscallAbort = 7,
}

impl ExitCode {
    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Ok,
            1 => Self::OutOfCompute,
            2 => Self::DivByZeroOrOverflow,
            3 => Self::AccessViolation,
            4 => Self::CallDepthExceeded,
            5 => Self::InvalidCallTarget,
            6 => Self::ExecutionOverrun,
            _ => Self::SyscallAbort,
        }
    }
}

/// 32-byte region descriptor inside `JitContext` (4 regions: stack, input, heap, rodata).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct JitRegion {
    pub vaddr: u64,
    pub len: u64,
    pub host_ptr: u64,
    pub writable: u64,
}

/// 48-byte shadow call frame inside `JitContext`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct JitCallFrame {
    pub saved_r6: u64,
    pub saved_r7: u64,
    pub saved_r8: u64,
    pub saved_r9: u64,
    pub saved_r10: u64,
    pub return_pc: u64,
}

/// Exact `#[repr(C)]` runtime context passed in `rdi` → immutable `r15`.
/// Every field offset matches `CTX_*_OFF` in `LeanSvmJit/Jit.lean` (verified by unit test!).
#[repr(C)]
pub struct JitContext {
    pub cu_remaining: i64,             // offset 0
    pub exit_code: u32,                // offset 8
    pub call_depth: u32,               // offset 12
    pub next_pc: u64,                  // offset 16
    pub syscall_hash: u64,             // offset 24
    pub trampoline_ptr: u64,           // offset 32
    pub callx_table: u64,              // offset 40
    pub num_slots: u64,                // offset 48
    pub regs: [u64; 11],               // offset 56..144
    pub regions: [JitRegion; 4],       // offset 144..272 (0=stack, 1=input, 2=heap, 3=rodata)
    pub frames: [JitCallFrame; 64],    // offset 272..3344
    /// Opaque host pointer for syscall handler state (never accessed by guest JIT code).
    pub user_data: *mut std::ffi::c_void, // offset 3344
    /// Precomputed `regions[0].host_ptr.wrapping_sub(regions[0].vaddr)` for statically-proven
    /// zero-branch `r10` stack-frame accesses (offset 3352; preserves all Lean offsets 0..3344).
    pub stack_bias: u64,
    /// 1 if `regions[1]` is only the input region used last and `regions[0]` the part of the stack
    /// used so far, and generated code has to ask the trampoline when an access is not inside them
    /// ([`crate::memory::InputMap`]). 0 if they are the whole input and the whole stack.
    pub input_is_split: u64, // offset 3360
    /// Address, span and (as the answer) host address of an access that generated code asks about.
    /// Bits 32.. of the span name the merged accesses, see `sbpf::AccessRun::tag`.
    pub miss_addr: u64, // offset 3368
    pub miss_span: u64, // offset 3376
    pub miss_host: u64, // offset 3384
    /// The input region that was `regions[1]` before, if the input is split. Programs go back and
    /// forth between two accounts a lot, and generated code finds both without asking.
    pub previous_input: JitRegion, // offset 3392
}

const _: () = assert!(std::mem::offset_of!(JitContext, previous_input) == CTX_PREVIOUS_INPUT_OFF as usize);

impl Default for JitContext {
    fn default() -> Self {
        Self {
            cu_remaining: 0,
            exit_code: 0,
            call_depth: 0,
            next_pc: 0,
            syscall_hash: 0,
            trampoline_ptr: 0,
            callx_table: 0,
            num_slots: 0,
            regs: [0u64; 11],
            regions: [JitRegion::default(); 4],
            frames: [JitCallFrame::default(); 64],
            user_data: std::ptr::null_mut(),
            stack_bias: 0,
            input_is_split: 0,
            miss_addr: 0,
            miss_span: 0,
            miss_host: 0,
            previous_input: JitRegion::default(),
        }
    }
}

/// Zero-spill mapping from sBPF register `0..10` to x86-64 register.
#[inline]
pub const fn map_reg(r: u8) -> Reg {
    match r {
        0 => Reg::R8,
        1 => Reg::Rdi,
        2 => Reg::Rsi,
        3 => Reg::R9,
        4 => Reg::R10,
        5 => Reg::R11,
        6 => Reg::Rbx,
        7 => Reg::R12,
        8 => Reg::R13,
        9 => Reg::R14,
        _ => Reg::Rbp,
    }
}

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

const LBL_EPILOGUE: usize = 0;
const LBL_EPILOGUE_NOSTORE: usize = 1;
const LBL_TRAP_OOC: usize = 2;
const LBL_TRAP_DIV: usize = 3;
const LBL_TRAP_ACCESS: usize = 4;
const LBL_TRAP_DEPTH: usize = 5;
const LBL_TRAP_CALLX: usize = 6;
const LBL_TRAP_OVERRUN: usize = 7;
const LBL_BLOCK_BASE: usize = 16;
const LBL_LOCAL_BASE: usize = 1_000_000;

/// Compilation strategy:
/// - `Eager`: compiles the entire verified program in a single O(N) pass into one native buffer.
/// - `OnTheFly`: compiles basic blocks lazily ONLY as they are executed (ideal for huge programs
///   where each transaction executes a small hot path).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitMode {
    Eager,
    OnTheFly,
}

#[derive(Debug, Clone, Copy)]
enum JitItem {
    Insn(X64Insn),
    Label(usize),
    JmpLbl(usize),
    JccLbl(Cond, usize),
}

impl JitItem {
    #[inline]
    const fn byte_len(self) -> usize {
        match self {
            Self::Insn(i) => x64::encoded_len(i),
            Self::Label(_) => 0,
            Self::JmpLbl(_) => 5,
            Self::JccLbl(_, _) => 6,
        }
    }
}

struct Emitter {
    items: Vec<JitItem>,
    next_lbl: usize,
    blk_start_pc: usize,
}

impl Emitter {
    fn new(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            next_lbl: LBL_LOCAL_BASE,
            blk_start_pc: 0,
        }
    }
    #[inline]
    fn emit(&mut self, i: X64Insn) {
        self.items.push(JitItem::Insn(i));
    }
    #[inline]
    fn emit_all(&mut self, insns: &[X64Insn]) {
        for &i in insns {
            self.items.push(JitItem::Insn(i));
        }
    }
    #[inline]
    fn label(&mut self, id: usize) {
        self.items.push(JitItem::Label(id));
    }
    #[inline]
    fn jmp(&mut self, id: usize) {
        self.items.push(JitItem::JmpLbl(id));
    }
    #[inline]
    fn jcc(&mut self, cc: Cond, id: usize) {
        self.items.push(JitItem::JccLbl(cc, id));
    }
    #[inline]
    fn fresh_label(&mut self) -> usize {
        let id = self.next_lbl;
        self.next_lbl += 1;
        id
    }
}

#[inline]
const fn sext32_to_64(imm: i32) -> u64 {
    (imm as i64) as u64
}

#[inline]
const fn zext32(x: u64) -> u64 {
    x & 0xFFFF_FFFF
}

fn emit_load_guest_regs(e: &mut Emitter) {
    for &(idx, xr) in &ALL_GUEST_REGS {
        e.emit(X64Insn::Load64(xr, Reg::R15, CTX_REGS_OFF + (idx as i32) * 8));
    }
}

fn emit_store_guest_regs(e: &mut Emitter) {
    for &(idx, xr) in &ALL_GUEST_REGS {
        e.emit(X64Insn::Store64(Reg::R15, xr, CTX_REGS_OFF + (idx as i32) * 8));
    }
}

fn emit_prologue(e: &mut Emitter) {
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

fn emit_epilogue_and_traps(e: &mut Emitter) {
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
}

/// Guest registers a host call may change (`rbp` because the call sets up a frame pointer).
const CALL_CLOBBERED_REGS: [(i32, Reg); 7] = [
    (0, Reg::R8),
    (1, Reg::Rdi),
    (2, Reg::Rsi),
    (3, Reg::R9),
    (4, Reg::R10),
    (5, Reg::R11),
    (10, Reg::Rbp),
];

/// Ask the host about the input or stack access at `rax` with span `rcx`.
///
/// Expects a 16-byte aligned `rsp`, `frame` bytes below the saved `rbp`. Leaves `eax != 0` with the
/// flags of `test eax, eax` if the access is refused, and all guest registers as they were.
pub(crate) fn input_miss_call(is_store: bool, frame: i32) -> [X64Insn; 23] {
    let save = |i: usize| {
        let (r, x) = CALL_CLOBBERED_REGS[i];
        X64Insn::Store64(Reg::R15, x, CTX_REGS_OFF + r * 8)
    };
    let load = |i: usize| {
        let (r, x) = CALL_CLOBBERED_REGS[i];
        X64Insn::Load64(x, Reg::R15, CTX_REGS_OFF + r * 8)
    };
    let kind = if is_store { INPUT_MISS_STORE } else { INPUT_MISS_LOAD };
    [
        X64Insn::Store64(Reg::R15, Reg::Rax, CTX_MISS_ADDR_OFF),
        X64Insn::Store64(Reg::R15, Reg::Rcx, CTX_MISS_SPAN_OFF),
        X64Insn::StoreMemImm64(Reg::R15, CTX_SYSCALL_OFF, kind as i32),
        save(0),
        save(1),
        save(2),
        save(3),
        save(4),
        save(5),
        save(6),
        X64Insn::LeaDisp64(Reg::Rbp, Reg::Rsp, frame),
        X64Insn::MovRR64(Reg::Rdi, Reg::R15),
        X64Insn::Load64(Reg::Rax, Reg::R15, CTX_TRAMPOLINE_OFF),
        X64Insn::CallReg(Reg::Rax),
        load(0),
        load(1),
        load(2),
        load(3),
        load(4),
        load(5),
        load(6),
        // The answer; of no use if the access is refused.
        X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_MISS_HOST_OFF),
        X64Insn::TestRR32(Reg::Rax, Reg::Rax),
    ]
}

fn emit_checked_mem_access_list(e: &mut Emitter, is_store: bool, w: MemWidth, body: &[X64Insn]) {
    let done_lbl = e.fresh_label();
    let width_i32 = w.bytes() as i32;
    let region_indices: &[usize] = if is_store { &[0, 1, 2] } else { &[0, 1, 2, 3] };
    for &r_idx in region_indices {
        let next_lbl = e.fresh_label();
        let r_off = CTX_REGIONS_OFF + (r_idx as i32) * REGION_STRIDE;
        e.emit_all(&[
            X64Insn::Load64(Reg::Rcx, Reg::R15, r_off),
            X64Insn::MovRR64(Reg::Rdx, Reg::Rax),
            X64Insn::SubRR64(Reg::Rdx, Reg::Rcx),
        ]);
        e.jcc(Cond::B, next_lbl);
        e.emit_all(&[
            X64Insn::Load64(Reg::Rcx, Reg::R15, r_off + 8),
            X64Insn::CmpImm64(Reg::Rcx, width_i32),
        ]);
        e.jcc(Cond::B, next_lbl);
        e.emit_all(&[
            X64Insn::SubImm64(Reg::Rcx, width_i32),
            X64Insn::CmpRR64(Reg::Rdx, Reg::Rcx),
        ]);
        e.jcc(Cond::A, next_lbl);
        if is_store {
            e.emit_all(&[
                X64Insn::Load64(Reg::Rcx, Reg::R15, r_off + 24),
                X64Insn::TestRR64(Reg::Rcx, Reg::Rcx),
            ]);
            e.jcc(Cond::E, next_lbl);
        }
        e.emit_all(&[
            X64Insn::Load64(Reg::Rcx, Reg::R15, r_off + 16),
            X64Insn::AddRR64(Reg::Rcx, Reg::Rdx),
        ]);
        e.emit_all(body);
        e.jmp(done_lbl);
        e.label(next_lbl);
    }
    e.jmp(LBL_TRAP_ACCESS);
    e.label(done_lbl);
}

fn emit_udiv64(e: &mut Emitter, dst: Reg, is_mod: bool) {
    e.emit(X64Insn::TestRR64(Reg::Rcx, Reg::Rcx));
    e.jcc(Cond::E, LBL_TRAP_DIV);
    e.emit_all(&[
        X64Insn::MovRR64(Reg::Rax, dst),
        X64Insn::XorRR32(Reg::Rdx, Reg::Rdx),
        X64Insn::Div64(Reg::Rcx),
        X64Insn::MovRR64(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_udiv32(e: &mut Emitter, dst: Reg, is_mod: bool) {
    e.emit(X64Insn::TestRR32(Reg::Rcx, Reg::Rcx));
    e.jcc(Cond::E, LBL_TRAP_DIV);
    e.emit_all(&[
        X64Insn::MovRR32(Reg::Rax, dst),
        X64Insn::XorRR32(Reg::Rdx, Reg::Rdx),
        X64Insn::Div32(Reg::Rcx),
        X64Insn::MovRR32(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_sdiv64(e: &mut Emitter, dst: Reg, is_mod: bool) {
    let do_div = e.fresh_label();
    e.emit(X64Insn::TestRR64(Reg::Rcx, Reg::Rcx));
    e.jcc(Cond::E, LBL_TRAP_DIV);
    e.emit(X64Insn::CmpImm64(Reg::Rcx, -1));
    e.jcc(Cond::Ne, do_div);
    e.emit_all(&[
        X64Insn::MovImm64(Reg::Rdx, 0x8000_0000_0000_0000),
        X64Insn::CmpRR64(dst, Reg::Rdx),
    ]);
    e.jcc(Cond::E, LBL_TRAP_DIV);
    e.label(do_div);
    e.emit_all(&[
        X64Insn::MovRR64(Reg::Rax, dst),
        X64Insn::Cqo,
        X64Insn::Idiv64(Reg::Rcx),
        X64Insn::MovRR64(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
}

fn emit_sdiv32(e: &mut Emitter, dst: Reg, is_mod: bool) {
    let do_div = e.fresh_label();
    e.emit(X64Insn::TestRR32(Reg::Rcx, Reg::Rcx));
    e.jcc(Cond::E, LBL_TRAP_DIV);
    e.emit(X64Insn::CmpImm32(Reg::Rcx, -1));
    e.jcc(Cond::Ne, do_div);
    e.emit(X64Insn::CmpImm32(dst, i32::MIN));
    e.jcc(Cond::E, LBL_TRAP_DIV);
    e.label(do_div);
    e.emit_all(&[
        X64Insn::MovRR32(Reg::Rax, dst),
        X64Insn::Cdq,
        X64Insn::Idiv32(Reg::Rcx),
        X64Insn::MovRR32(dst, if is_mod { Reg::Rdx } else { Reg::Rax }),
    ]);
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

fn emit_transfer_to_pc(mode: JitMode, e: &mut Emitter, tgt_pc: usize) {
    match mode {
        JitMode::Eager => e.jmp(LBL_BLOCK_BASE + tgt_pc),
        JitMode::OnTheFly => {
            if tgt_pc == e.blk_start_pc {
                e.jmp(LBL_BLOCK_BASE + tgt_pc);
            } else {
                let miss_lbl = e.fresh_label();
                e.emit_all(&[
                    X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
                    X64Insn::TestRR64(Reg::Rcx, Reg::Rcx),
                ]);
                e.jcc(Cond::E, miss_lbl);
                if tgt_pc.saturating_mul(8) <= 0x7FFF_FFFF {
                    e.emit(X64Insn::Load64(Reg::Rax, Reg::Rcx, (tgt_pc * 8) as i32));
                } else {
                    e.emit_all(&[
                        X64Insn::MovImm64(Reg::Rax, (tgt_pc as u64).wrapping_mul(8)),
                        X64Insn::AddRR64(Reg::Rcx, Reg::Rax),
                        X64Insn::Load64(Reg::Rax, Reg::Rcx, 0),
                    ]);
                }
                e.emit(X64Insn::TestRR64(Reg::Rax, Reg::Rax));
                e.jcc(Cond::E, miss_lbl);
                e.emit(X64Insn::JmpReg(Reg::Rax));
                e.label(miss_lbl);
                e.emit_all(&[
                    X64Insn::MovImm64(Reg::Rax, tgt_pc as u64),
                    X64Insn::Store64(Reg::R15, Reg::Rax, CTX_NEXT_PC_OFF),
                    X64Insn::StoreMemImm32(Reg::R15, CTX_EXIT_CODE_OFF, EXIT_CODE_CONTINUE),
                ]);
                e.jmp(LBL_EPILOGUE);
            }
        }
    }
}

fn emit_push_call_frame(ver: Version, e: &mut Emitter, ret_pc: usize) {
    let bump: i32 = if ver.manual_stack_frame_bump() {
        0
    } else {
        crate::memory::STACK_FRAME_SIZE as i32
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
        X64Insn::MovImm32(Reg::Rdx, 48),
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

fn compile_insn(ver: Version, mode: JitMode, text_vaddr: u64, pc: usize, insn: SbpfInsn, e: &mut Emitter) {
    let next_pc = pc + insn.slots();
    match insn {
        SbpfInsn::Alu64Imm { op, dst, imm } => {
            let xd = map_reg(dst);
            match op {
                AluOp::Add => e.emit(X64Insn::AddImm64(xd, imm)),
                AluOp::Sub => {
                    if ver.swap_sub_imm() {
                        e.emit_all(&[
                            X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm)),
                            X64Insn::SubRR64(Reg::Rax, xd),
                            X64Insn::MovRR64(xd, Reg::Rax),
                        ]);
                    } else {
                        e.emit(X64Insn::SubImm64(xd, imm));
                    }
                }
                AluOp::Mul => e.emit_all(&[
                    X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm)),
                    X64Insn::ImulRR64(xd, Reg::Rax),
                ]),
                AluOp::Div => {
                    let d = if ver.enable_pqr() { zext32(sext32_to_64(imm)) } else { sext32_to_64(imm) };
                    e.emit(X64Insn::MovImm64(Reg::Rcx, d));
                    emit_udiv64(e, xd, false);
                }
                AluOp::Mod => {
                    let d = if ver.enable_pqr() { zext32(sext32_to_64(imm)) } else { sext32_to_64(imm) };
                    e.emit(X64Insn::MovImm64(Reg::Rcx, d));
                    emit_udiv64(e, xd, true);
                }
                AluOp::Sdiv => {
                    e.emit(X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)));
                    emit_sdiv64(e, xd, false);
                }
                AluOp::Smod => {
                    e.emit(X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)));
                    emit_sdiv64(e, xd, true);
                }
                AluOp::Or => e.emit(X64Insn::OrImm64(xd, imm)),
                AluOp::And => e.emit(X64Insn::AndImm64(xd, imm)),
                AluOp::Xor => e.emit(X64Insn::XorImm64(xd, imm)),
                AluOp::Mov => e.emit(X64Insn::MovImm64(xd, sext32_to_64(imm))),
                AluOp::Neg => e.emit(X64Insn::Neg64(xd)),
                AluOp::Lsh => e.emit(X64Insn::ShlImm64(xd, ((imm as u32) & 63) as u8)),
                AluOp::Rsh => e.emit(X64Insn::ShrImm64(xd, ((imm as u32) & 63) as u8)),
                AluOp::Arsh => e.emit(X64Insn::SarImm64(xd, ((imm as u32) & 63) as u8)),
                AluOp::Uhmul => e.emit_all(&[
                    X64Insn::MovRR64(Reg::Rax, xd),
                    X64Insn::MovImm32(Reg::Rcx, imm as u32),
                    X64Insn::Mul64(Reg::Rcx),
                    X64Insn::MovRR64(xd, Reg::Rdx),
                ]),
                AluOp::Shmul => e.emit_all(&[
                    X64Insn::MovRR64(Reg::Rax, xd),
                    X64Insn::MovImm64(Reg::Rcx, sext32_to_64(imm)),
                    X64Insn::Imul64(Reg::Rcx),
                    X64Insn::MovRR64(xd, Reg::Rdx),
                ]),
                AluOp::Hor64 => {
                    let hi = ((imm as u32) as u64) << 32;
                    e.emit_all(&[
                        X64Insn::MovImm64(Reg::Rax, hi),
                        X64Insn::OrRR64(xd, Reg::Rax),
                    ]);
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
                    emit_udiv64(e, xd, false);
                }
                AluOp::Mod => {
                    e.emit(X64Insn::MovRR64(Reg::Rcx, xs));
                    emit_udiv64(e, xd, true);
                }
                AluOp::Sdiv => {
                    e.emit(X64Insn::MovRR64(Reg::Rcx, xs));
                    emit_sdiv64(e, xd, false);
                }
                AluOp::Smod => {
                    e.emit(X64Insn::MovRR64(Reg::Rcx, xs));
                    emit_sdiv64(e, xd, true);
                }
                AluOp::Or => e.emit(X64Insn::OrRR64(xd, xs)),
                AluOp::And => e.emit(X64Insn::AndRR64(xd, xs)),
                AluOp::Xor => e.emit(X64Insn::XorRR64(xd, xs)),
                AluOp::Mov => e.emit(X64Insn::MovRR64(xd, xs)),
                AluOp::Neg => e.emit(X64Insn::Neg64(xd)),
                AluOp::Lsh => e.emit_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::ShlCl64(xd)]),
                AluOp::Rsh => e.emit_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::ShrCl64(xd)]),
                AluOp::Arsh => e.emit_all(&[X64Insn::MovRR64(Reg::Rcx, xs), X64Insn::SarCl64(xd)]),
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
            let maybe_sext = |e: &mut Emitter| {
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
                    e.emit(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_udiv32(e, xd, false);
                }
                AluOp::Mod => {
                    e.emit(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_udiv32(e, xd, true);
                }
                AluOp::Sdiv => {
                    e.emit(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_sdiv32(e, xd, false);
                }
                AluOp::Smod => {
                    e.emit(X64Insn::MovImm32(Reg::Rcx, imm as u32));
                    emit_sdiv32(e, xd, true);
                }
                AluOp::Or => e.emit(X64Insn::OrImm32(xd, imm)),
                AluOp::And => e.emit(X64Insn::AndImm32(xd, imm)),
                AluOp::Xor => e.emit(X64Insn::XorImm32(xd, imm)),
                AluOp::Mov => e.emit(X64Insn::MovImm32(xd, imm as u32)),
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
            let maybe_sext = |e: &mut Emitter| {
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
                    emit_udiv32(e, xd, false);
                }
                AluOp::Mod => {
                    e.emit(X64Insn::MovRR32(Reg::Rcx, xs));
                    emit_udiv32(e, xd, true);
                }
                AluOp::Sdiv => {
                    e.emit(X64Insn::MovRR32(Reg::Rcx, xs));
                    emit_sdiv32(e, xd, false);
                }
                AluOp::Smod => {
                    e.emit(X64Insn::MovRR32(Reg::Rcx, xs));
                    emit_sdiv32(e, xd, true);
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
                AluOp::Lsh => e.emit_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::ShlCl32(xd)]),
                AluOp::Rsh => e.emit_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::ShrCl32(xd)]),
                AluOp::Arsh => e.emit_all(&[X64Insn::MovRR32(Reg::Rcx, xs), X64Insn::SarCl32(xd)]),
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
        SbpfInsn::Lddw { dst, imm } => e.emit(X64Insn::MovImm64(map_reg(dst), imm)),
        SbpfInsn::Ldx { w, dst, src, off } => {
            let xd = map_reg(dst);
            let xs = map_reg(src);
            e.emit(X64Insn::MovRR64(Reg::Rax, xs));
            if off != 0 {
                e.emit(X64Insn::AddImm64(Reg::Rax, off as i32));
            }
            let load = match w {
                MemWidth::B1 => X64Insn::Load8z(xd, Reg::Rcx, 0),
                MemWidth::B2 => X64Insn::Load16z(xd, Reg::Rcx, 0),
                MemWidth::B4 => X64Insn::Load32(xd, Reg::Rcx, 0),
                MemWidth::B8 => X64Insn::Load64(xd, Reg::Rcx, 0),
            };
            emit_checked_mem_access_list(e, false, w, &[load]);
        }
        SbpfInsn::Stx { w, dst, src, off } => {
            let xd = map_reg(dst);
            let xs = map_reg(src);
            e.emit(X64Insn::MovRR64(Reg::Rax, xd));
            if off != 0 {
                e.emit(X64Insn::AddImm64(Reg::Rax, off as i32));
            }
            let store = match w {
                MemWidth::B1 => X64Insn::Store8(Reg::Rcx, xs, 0),
                MemWidth::B2 => X64Insn::Store16(Reg::Rcx, xs, 0),
                MemWidth::B4 => X64Insn::Store32(Reg::Rcx, xs, 0),
                MemWidth::B8 => X64Insn::Store64(Reg::Rcx, xs, 0),
            };
            emit_checked_mem_access_list(e, true, w, &[store]);
        }
        SbpfInsn::StImm { w, dst, off, imm } => {
            let xd = map_reg(dst);
            e.emit(X64Insn::MovRR64(Reg::Rax, xd));
            if off != 0 {
                e.emit(X64Insn::AddImm64(Reg::Rax, off as i32));
            }
            let body: [X64Insn; 2] = match w {
                MemWidth::B1 => [X64Insn::MovImm32(Reg::Rax, imm as u32), X64Insn::Store8(Reg::Rcx, Reg::Rax, 0)],
                MemWidth::B2 => [X64Insn::MovImm32(Reg::Rax, imm as u32), X64Insn::Store16(Reg::Rcx, Reg::Rax, 0)],
                MemWidth::B4 => [X64Insn::MovImm32(Reg::Rax, imm as u32), X64Insn::Store32(Reg::Rcx, Reg::Rax, 0)],
                MemWidth::B8 => [X64Insn::MovImm64(Reg::Rax, sext32_to_64(imm)), X64Insn::Store64(Reg::Rcx, Reg::Rax, 0)],
            };
            emit_checked_mem_access_list(e, true, w, &body);
        }
        SbpfInsn::Ja { off } => emit_transfer_to_pc(mode, e, jump_target_pc(pc, off)),
        SbpfInsn::Jcc64Imm { cond, dst, off, imm } => {
            let xd = map_reg(dst);
            let tgt = jump_target_pc(pc, off);
            match cond {
                JmpCond::Set => e.emit(X64Insn::TestImm64(xd, imm)),
                _ => e.emit(X64Insn::CmpImm64(xd, imm)),
            }
            match mode {
                JitMode::Eager => e.jcc(map_jmp_cond(cond), LBL_BLOCK_BASE + tgt),
                JitMode::OnTheFly => {
                    if tgt == e.blk_start_pc {
                        e.jcc(map_jmp_cond(cond), LBL_BLOCK_BASE + tgt);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, next_pc);
                    } else {
                        let taken = e.fresh_label();
                        e.jcc(map_jmp_cond(cond), taken);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, next_pc);
                        e.label(taken);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, tgt);
                    }
                }
            }
        }
        SbpfInsn::Jcc64Reg { cond, dst, src, off } => {
            let xd = map_reg(dst);
            let xs = map_reg(src);
            let tgt = jump_target_pc(pc, off);
            match cond {
                JmpCond::Set => e.emit(X64Insn::TestRR64(xd, xs)),
                _ => e.emit(X64Insn::CmpRR64(xd, xs)),
            }
            match mode {
                JitMode::Eager => e.jcc(map_jmp_cond(cond), LBL_BLOCK_BASE + tgt),
                JitMode::OnTheFly => {
                    if tgt == e.blk_start_pc {
                        e.jcc(map_jmp_cond(cond), LBL_BLOCK_BASE + tgt);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, next_pc);
                    } else {
                        let taken = e.fresh_label();
                        e.jcc(map_jmp_cond(cond), taken);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, next_pc);
                        e.label(taken);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, tgt);
                    }
                }
            }
        }
        SbpfInsn::Jcc32Imm { cond, dst, off, imm } => {
            let xd = map_reg(dst);
            let tgt = jump_target_pc(pc, off);
            match cond {
                JmpCond::Set => e.emit(X64Insn::TestImm32(xd, imm)),
                _ => e.emit(X64Insn::CmpImm32(xd, imm)),
            }
            match mode {
                JitMode::Eager => e.jcc(map_jmp_cond(cond), LBL_BLOCK_BASE + tgt),
                JitMode::OnTheFly => {
                    if tgt == e.blk_start_pc {
                        e.jcc(map_jmp_cond(cond), LBL_BLOCK_BASE + tgt);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, next_pc);
                    } else {
                        let taken = e.fresh_label();
                        e.jcc(map_jmp_cond(cond), taken);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, next_pc);
                        e.label(taken);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, tgt);
                    }
                }
            }
        }
        SbpfInsn::Jcc32Reg { cond, dst, src, off } => {
            let xd = map_reg(dst);
            let xs = map_reg(src);
            let tgt = jump_target_pc(pc, off);
            match cond {
                JmpCond::Set => e.emit(X64Insn::TestRR32(xd, xs)),
                _ => e.emit(X64Insn::CmpRR32(xd, xs)),
            }
            match mode {
                JitMode::Eager => e.jcc(map_jmp_cond(cond), LBL_BLOCK_BASE + tgt),
                JitMode::OnTheFly => {
                    if tgt == e.blk_start_pc {
                        e.jcc(map_jmp_cond(cond), LBL_BLOCK_BASE + tgt);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, next_pc);
                    } else {
                        let taken = e.fresh_label();
                        e.jcc(map_jmp_cond(cond), taken);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, next_pc);
                        e.label(taken);
                        emit_transfer_to_pc(JitMode::OnTheFly, e, tgt);
                    }
                }
            }
        }
        SbpfInsn::CallImm { target_pc } => {
            emit_push_call_frame(ver, e, next_pc);
            emit_transfer_to_pc(mode, e, target_pc);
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
            if mode == JitMode::OnTheFly {
                emit_transfer_to_pc(JitMode::OnTheFly, e, next_pc);
            }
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
            match mode {
                JitMode::Eager => {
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
                }
                JitMode::OnTheFly => {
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
                X64Insn::MovImm32(Reg::Rdx, 48),
                X64Insn::ImulRR64(Reg::Rcx, Reg::Rdx),
                X64Insn::AddRR64(Reg::Rcx, Reg::R15),
                X64Insn::Load64(Reg::Rbx, Reg::Rcx, CTX_FRAMES_OFF),
                X64Insn::Load64(Reg::R12, Reg::Rcx, CTX_FRAMES_OFF + 8),
                X64Insn::Load64(Reg::R13, Reg::Rcx, CTX_FRAMES_OFF + 16),
                X64Insn::Load64(Reg::R14, Reg::Rcx, CTX_FRAMES_OFF + 24),
                X64Insn::Load64(Reg::Rbp, Reg::Rcx, CTX_FRAMES_OFF + 32),
                X64Insn::Load64(Reg::Rax, Reg::Rcx, CTX_FRAMES_OFF + 40),
            ]);
            match mode {
                JitMode::Eager => {
                    e.emit_all(&[
                        X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_NUM_SLOTS_OFF),
                        X64Insn::CmpRR64(Reg::Rax, Reg::Rcx),
                    ]);
                    e.jcc(Cond::Ae, LBL_TRAP_OVERRUN);
                    e.emit_all(&[
                        X64Insn::ShlImm64(Reg::Rax, 3),
                        X64Insn::Load64(Reg::Rcx, Reg::R15, CTX_CALLX_TBL_OFF),
                        X64Insn::AddRR64(Reg::Rcx, Reg::Rax),
                        X64Insn::Load64(Reg::Rax, Reg::Rcx, 0),
                        X64Insn::TestRR64(Reg::Rax, Reg::Rax),
                    ]);
                    e.jcc(Cond::E, LBL_TRAP_OVERRUN);
                    e.emit(X64Insn::JmpReg(Reg::Rax));
                }
                JitMode::OnTheFly => {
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
            }
        }
    }
}

fn compile_block_body(prog: &VerifiedProgram, mode: JitMode, blk: BasicBlock, e: &mut Emitter) {
    e.blk_start_pc = blk.start_pc;
    e.label(LBL_BLOCK_BASE + blk.start_pc);
    e.emit(X64Insn::SubMemImm64(Reg::R15, CTX_CU_OFF, blk.insn_count as i32));
    e.jcc(Cond::L, LBL_TRAP_OOC);
    let mut pc = blk.start_pc;
    let mut terminated = false;
    while pc < blk.end_pc {
        if let Some(insn) = prog.insns[pc] {
            compile_insn(prog.version, mode, prog.text_vaddr, pc, insn, e);
            terminated = insn.is_block_terminator();
            pc += insn.slots();
        } else {
            pc += 1;
        }
    }
    if !terminated {
        if blk.end_pc >= prog.num_slots {
            e.jmp(LBL_TRAP_OVERRUN);
        } else if mode == JitMode::OnTheFly {
            emit_transfer_to_pc(JitMode::OnTheFly, e, blk.end_pc);
        }
    } else if blk.end_pc >= prog.num_slots {
        match prog.insns[blk.end_pc - 1] {
            Some(SbpfInsn::Ja { .. })
            | Some(SbpfInsn::Exit)
            | Some(SbpfInsn::CallImm { .. })
            | Some(SbpfInsn::CallReg { .. }) => {}
            _ => {
                if mode == JitMode::Eager {
                    e.jmp(LBL_TRAP_OVERRUN);
                }
            }
        }
    }
}

/// Assembled x86-64 machine code + basic-block entry offsets.
pub struct AssembledCode {
    pub bytes: Vec<u8>,
    pub pc_offsets: Vec<Option<usize>>,
}

fn assemble(num_slots: usize, items: &[JitItem], max_local_lbl: usize) -> AssembledCode {
    let local_count = max_local_lbl.saturating_sub(LBL_LOCAL_BASE);
    let mut global_offs = [0usize; 8];
    let mut pc_offsets = vec![None; num_slots];
    let mut local_offs = vec![0usize; local_count];
    let mut pos = 0usize;
    for &item in items {
        match item {
            JitItem::Label(id) => {
                if id < 8 {
                    global_offs[id] = pos;
                } else if id >= LBL_LOCAL_BASE {
                    local_offs[id - LBL_LOCAL_BASE] = pos;
                } else if id >= LBL_BLOCK_BASE {
                    let pc = id - LBL_BLOCK_BASE;
                    if pc < num_slots {
                        pc_offsets[pc] = Some(pos);
                    }
                }
            }
            _ => pos += item.byte_len(),
        }
    }
    let resolve = |id: usize| -> usize {
        if id < 8 {
            global_offs[id]
        } else if id >= LBL_LOCAL_BASE {
            local_offs[id - LBL_LOCAL_BASE]
        } else if id >= LBL_BLOCK_BASE {
            let pc = id - LBL_BLOCK_BASE;
            pc_offsets.get(pc).and_then(|&o| o).unwrap_or(0)
        } else {
            0
        }
    };
    let mut bytes = Vec::with_capacity(pos);
    let mut cur = 0usize;
    for &item in items {
        match item {
            JitItem::Label(_) => {}
            JitItem::Insn(i) => {
                let start = bytes.len();
                x64::encode_insn(i, &mut bytes);
                cur += bytes.len() - start;
            }
            JitItem::JmpLbl(id) => {
                let tgt = resolve(id);
                let next_pos = cur + 5;
                let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                x64::encode_insn(X64Insn::JmpRel32(rel), &mut bytes);
                cur = next_pos;
            }
            JitItem::JccLbl(cc, id) => {
                let tgt = resolve(id);
                let next_pos = cur + 6;
                let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                x64::encode_insn(X64Insn::JccRel32(cc, rel), &mut bytes);
                cur = next_pos;
            }
        }
    }
    AssembledCode { bytes, pc_offsets }
}

/// Fast O(blk.insn_count) single-block assembler for `OnTheFly` lazy JIT:
/// ZERO `HashMap`, ZERO `vec![None; num_slots]` allocation! Returns `(bytes, body_offset)`.
#[cfg(all(target_arch = "x86_64", unix))]
#[allow(dead_code)]
fn assemble_single_block(blk_start_pc: usize, items: &[JitItem], max_local_lbl: usize) -> (Vec<u8>, usize) {
    let local_count = max_local_lbl.saturating_sub(LBL_LOCAL_BASE);
    let mut global_offs = [0usize; 8];
    let mut body_off = 0usize;
    let blk_lbl = LBL_BLOCK_BASE + blk_start_pc;
    let mut local_offs = vec![0usize; local_count];
    let mut pos = 0usize;
    for &item in items {
        match item {
            JitItem::Label(id) => {
                if id < 8 {
                    global_offs[id] = pos;
                } else if id >= LBL_LOCAL_BASE {
                    local_offs[id - LBL_LOCAL_BASE] = pos;
                } else if id == blk_lbl {
                    body_off = pos;
                }
            }
            _ => pos += item.byte_len(),
        }
    }
    let resolve = |id: usize| -> usize {
        if id < 8 {
            global_offs[id]
        } else if id >= LBL_LOCAL_BASE {
            local_offs[id - LBL_LOCAL_BASE]
        } else if id == blk_lbl {
            body_off
        } else {
            0
        }
    };
    let mut bytes = Vec::with_capacity(pos);
    let mut cur = 0usize;
    for &item in items {
        match item {
            JitItem::Label(_) => {}
            JitItem::Insn(i) => {
                let start = bytes.len();
                x64::encode_insn(i, &mut bytes);
                cur += bytes.len() - start;
            }
            JitItem::JmpLbl(id) => {
                let tgt = resolve(id);
                let next_pos = cur + 5;
                let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                x64::encode_insn(X64Insn::JmpRel32(rel), &mut bytes);
                cur = next_pos;
            }
            JitItem::JccLbl(cc, id) => {
                let tgt = resolve(id);
                let next_pos = cur + 6;
                let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                x64::encode_insn(X64Insn::JccRel32(cc, rel), &mut bytes);
                cur = next_pos;
            }
        }
    }
    (bytes, body_off)
}

/// **Eager single-pass O(N) JIT compiler**: mirrors `LeanSvmJit.Jit.compileProgram` bit-for-bit.
pub fn compile_program(prog: &VerifiedProgram) -> AssembledCode {
    let mut e = Emitter::new(prog.num_slots * 6 + 64);
    emit_prologue(&mut e);
    e.jmp(LBL_BLOCK_BASE + prog.entry_pc);
    for &blk in &prog.blocks {
        compile_block_body(prog, JitMode::Eager, blk, &mut e);
    }
    emit_epilogue_and_traps(&mut e);
    assemble(prog.num_slots, &e.items, e.next_lbl)
}

/// **On-the-Fly lazy basic-block JIT compiler**: mirrors `LeanSvmJit.Jit.compileBasicBlock` bit-for-bit.
/// Compiles ONLY a single basic block on first execution so cold code is never compiled.
pub fn compile_basic_block(prog: &VerifiedProgram, blk: BasicBlock) -> AssembledCode {
    let mut e = Emitter::new(blk.insn_count * 8 + 64);
    emit_prologue(&mut e);
    compile_block_body(prog, JitMode::OnTheFly, blk, &mut e);
    emit_epilogue_and_traps(&mut e);
    assemble(prog.num_slots, &e.items, e.next_lbl)
}

#[cfg(all(target_arch = "x86_64", unix))]
#[allow(dead_code)]
fn compile_basic_block_fast(prog: &VerifiedProgram, blk: BasicBlock) -> (Vec<u8>, usize) {
    let mut e = Emitter::new(blk.insn_count * 8 + 64);
    emit_prologue(&mut e);
    compile_block_body(prog, JitMode::OnTheFly, blk, &mut e);
    emit_epilogue_and_traps(&mut e);
    assemble_single_block(blk.start_pc, &e.items, e.next_lbl)
}

/// Executable compiled unit (holds raw x86-64 bytes + optional W^X `mmap` native buffer on `x86_64`).
pub struct CompiledUnit {
    pub bytes: Vec<u8>,
    pub pc_offsets: Vec<Option<usize>>,
    #[cfg(all(target_arch = "x86_64", unix))]
    pub native: x64::NativeCodeBuffer,
    pub callx_table: Vec<u64>,
}

impl CompiledUnit {
    pub fn from_assembled(asm: AssembledCode) -> Result<Self, &'static str> {
        #[cfg(all(target_arch = "x86_64", unix))]
        let native = x64::NativeCodeBuffer::from_bytes(&asm.bytes)?;
        #[cfg(all(target_arch = "x86_64", unix))]
        let base_addr = native.base_addr();
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        let base_addr = asm.bytes.as_ptr() as u64;

        let mut callx_table = vec![0u64; asm.pc_offsets.len() + 2];
        for (pc, off) in asm.pc_offsets.iter().enumerate() {
            if let Some(o) = off {
                callx_table[pc] = base_addr + (*o as u64);
            }
        }
        Ok(Self {
            bytes: asm.bytes,
            pc_offsets: asm.pc_offsets,
            #[cfg(all(target_arch = "x86_64", unix))]
            native,
            callx_table,
        })
    }

    /// Execute this compiled x86-64 machine-code unit against `ctx`.
    /// On `x86_64` Unix: runs directly on native CPU via W^X `mmap`.
    /// On other architectures (e.g. `aarch64`): executes the exact emitted x86-64 bytes
    /// through our verified x86-64 machine-code executor with `#UD/#DE/#GP/#SS` checking.
    ///
    /// # Safety
    /// `ctx` must have valid mapped region pointers & `trampoline_ptr`.
    pub unsafe fn execute(
        &self,
        ctx: &mut JitContext,
        trampoline: unsafe extern "C" fn(u64) -> u32,
    ) -> Result<(), x64::HardwareTrap> {
        ctx.trampoline_ptr = trampoline as usize as u64;
        ctx.stack_bias = ctx.regions[0].host_ptr.wrapping_sub(ctx.regions[0].vaddr);
        ctx.callx_table = self.callx_table.as_ptr() as u64;
        ctx.num_slots = self.pc_offsets.len() as u64;

        #[cfg(all(target_arch = "x86_64", unix))]
        {
            let _ = trampoline;
            self.native.call(ctx as *mut JitContext as *mut u8);
            Ok(())
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            // Keep `callx_table` synced to `self.bytes.as_ptr()` (in case `Vec` moved).
            let base = self.bytes.as_ptr() as u64;
            let mut local_tbl = vec![0u64; self.pc_offsets.len() + 2];
            for (pc, off) in self.pc_offsets.iter().enumerate() {
                if let Some(o) = off {
                    local_tbl[pc] = base + (*o as u64);
                }
            }
            ctx.callx_table = local_tbl.as_ptr() as u64;
            x64::exec_x64_bytes(&self.bytes, ctx as *mut JitContext as u64, trampoline)
        }
    }
}

struct LazyJitState {
    #[cfg(all(target_arch = "x86_64", unix))]
    engine: crate::opt_jit::LazyProgramEngine,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    lazy_traces: HashMap<usize, std::sync::Arc<CompiledUnit>>,
}

/// Complete JIT-backed program engine supporting BOTH `JitMode::Eager` and `JitMode::OnTheFly`
/// (trace-batched direct-backpatching lazy JIT backed by a strict-W^X arena, safely re-entrant
/// across nested self-CPIs!).
pub struct JitProgram {
    pub verified: VerifiedProgram,
    pub rodata: Vec<u8>,
    pub rodata_vaddr: u64,
    pub mode: JitMode,
    eager_unit: Option<CompiledUnit>,
    lazy: std::sync::Mutex<LazyJitState>,
    blocks_compiled: std::sync::atomic::AtomicUsize,
}

impl JitProgram {
    pub fn new(
        verified: VerifiedProgram,
        rodata: Vec<u8>,
        rodata_vaddr: u64,
        mode: JitMode,
    ) -> Result<Self, &'static str> {
        let num_slots = verified.num_slots;
        let (eager_unit, blocks_compiled) = match mode {
            JitMode::Eager => {
                let asm = crate::opt_jit::compile_program_opt(&verified);
                let n = verified.blocks.len();
                (Some(CompiledUnit::from_assembled(asm)?), n)
            }
            JitMode::OnTheFly => (None, 0),
        };
        let _ = num_slots;
        Ok(Self {
            verified,
            rodata,
            rodata_vaddr,
            mode,
            eager_unit,
            lazy: std::sync::Mutex::new(LazyJitState {
                #[cfg(all(target_arch = "x86_64", unix))]
                engine: crate::opt_jit::LazyProgramEngine::new(match mode {
                    JitMode::Eager => 0,
                    JitMode::OnTheFly => num_slots,
                }),
                #[cfg(not(all(target_arch = "x86_64", unix)))]
                lazy_traces: HashMap::new(),
            }),
            blocks_compiled: std::sync::atomic::AtomicUsize::new(blocks_compiled),
        })
    }

    pub fn blocks_compiled(&self) -> usize {
        self.blocks_compiled.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Discard all lazily compiled native blocks in O(blocks_compiled) while retaining the
    /// reusable W^X arena backing pages (models a cacheless validator that keeps zero compiled
    /// machine code across transactions).
    pub fn clear_lazy_cache(&self) {
        let mut st = self.lazy.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            st.engine.clear();
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            st.lazy_traces.clear();
        }
        self.blocks_compiled.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    /// Execute the program from `entry_pc` using either Eager native execution or
    /// On-the-Fly trace-batched direct-backpatching lazy JIT compilation (re-entrant safe!).
    ///
    /// # Safety
    /// `ctx` must have valid stack, input, heap, and rodata host region pointers.
    pub unsafe fn run(
        &self,
        ctx: &mut JitContext,
        trampoline: unsafe extern "C" fn(u64) -> u32,
    ) -> Result<ExitCode, x64::HardwareTrap> {
        match self.mode {
            JitMode::Eager => {
                let unit = self.eager_unit.as_ref().expect("eager unit present");
                unit.execute(ctx, trampoline)?;
                Ok(ExitCode::from_u32(ctx.exit_code))
            }
            JitMode::OnTheFly => {
                #[cfg(all(target_arch = "x86_64", unix))]
                {
                    ctx.trampoline_ptr = trampoline as usize as u64;
                    ctx.stack_bias = ctx.regions[0].host_ptr.wrapping_sub(ctx.regions[0].vaddr);
                    ctx.num_slots = self.verified.num_slots as u64;

                    let mut cur_pc = self.verified.entry_pc;
                    loop {
                        if cur_pc >= self.verified.num_slots {
                            ctx.exit_code = ExitCode::ExecutionOverrun as u32;
                            return Ok(ExitCode::ExecutionOverrun);
                        }
                        let (tramp_addr, body_addr, callx_ptr) = {
                            let mut st = self.lazy.lock().unwrap_or_else(|e| e.into_inner());
                            match st.engine.get_or_compile(&self.verified, cur_pc) {
                                Ok((ta, ba, cp, n_new)) => {
                                    if n_new > 0 {
                                        self.blocks_compiled
                                            .fetch_add(n_new, std::sync::atomic::Ordering::Relaxed);
                                    }
                                    st.engine.enter_frame();
                                    (ta, ba, cp)
                                }
                                Err(code) => {
                                    ctx.exit_code = code as u32;
                                    return Ok(code);
                                }
                            }
                        };
                        struct LazyFrameGuard<'a>(&'a std::sync::Mutex<LazyJitState>);
                        impl Drop for LazyFrameGuard<'_> {
                            fn drop(&mut self) {
                                let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
                                st.engine.exit_frame();
                            }
                        }

                        ctx.callx_table = callx_ptr;
                        {
                            let _frame_guard = LazyFrameGuard(&self.lazy);
                            x64::DualMappedLazyArena::call_trampoline(
                                tramp_addr,
                                ctx as *mut JitContext as *mut u8,
                                body_addr,
                            );
                        }
                        if ctx.exit_code as i32 == EXIT_CODE_CONTINUE {
                            cur_pc = ctx.next_pc as usize;
                            continue;
                        }
                        return Ok(ExitCode::from_u32(ctx.exit_code));
                    }
                }
                #[cfg(not(all(target_arch = "x86_64", unix)))]
                {
                    let mut cur_pc = self.verified.entry_pc;
                    loop {
                        if cur_pc >= self.verified.num_slots {
                            ctx.exit_code = ExitCode::ExecutionOverrun as u32;
                            return Ok(ExitCode::ExecutionOverrun);
                        }
                        let unit = {
                            let mut st = self.lazy.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(u) = st.lazy_traces.get(&cur_pc) {
                                std::sync::Arc::clone(u)
                            } else {
                                let trace = crate::opt_jit::compile_trace_at(&self.verified, cur_pc);
                                let Some((bytes, blocks)) = trace else {
                                    ctx.exit_code = ExitCode::InvalidCallTarget as u32;
                                    return Ok(ExitCode::InvalidCallTarget);
                                };
                                // Every other trace is entered from this loop.
                                let asm = AssembledCode { bytes, pc_offsets: vec![None; self.verified.num_slots] };
                                let u = std::sync::Arc::new(
                                    CompiledUnit::from_assembled(asm).expect("lazy unit creation"),
                                );
                                st.lazy_traces.insert(cur_pc, std::sync::Arc::clone(&u));
                                self.blocks_compiled
                                    .fetch_add(blocks, std::sync::atomic::Ordering::Relaxed);
                                u
                            }
                        };
                        unit.execute(ctx, trampoline)?;
                        if ctx.exit_code as i32 == EXIT_CODE_CONTINUE {
                            cur_pc = ctx.next_pc as usize;
                            continue;
                        }
                        return Ok(ExitCode::from_u32(ctx.exit_code));
                    }
                }
            }
        }
    }
}

/// Pre-allocated emitter & assembler scratch buffers reused across lazy block compilations
/// so compiling basic blocks performs **ZERO heap allocations**.
struct ReusableEmitterScratch {
    items: Vec<JitItem>,
    local_offs: Vec<usize>,
    bytes: Vec<u8>,
}

impl ReusableEmitterScratch {
    fn with_capacity(max_items: usize, max_locals: usize, max_bytes: usize) -> Self {
        Self {
            items: Vec::with_capacity(max_items),
            local_offs: Vec::with_capacity(max_locals),
            bytes: Vec::with_capacity(max_bytes),
        }
    }

    /// Compile a single basic block directly into `self.bytes` with ZERO heap allocations
    /// (provided `self`'s upfront capacities suffice for the block).
    /// Returns `body_offset` (byte offset of `LBL_BLOCK_BASE + blk.start_pc`).
    fn compile_block_in_place(&mut self, prog: &VerifiedProgram, blk: BasicBlock) -> usize {
        let mut e = Emitter {
            items: std::mem::take(&mut self.items),
            next_lbl: LBL_LOCAL_BASE,
            blk_start_pc: 0,
        };
        e.items.clear();
        emit_prologue(&mut e);
        compile_block_body(prog, JitMode::OnTheFly, blk, &mut e);
        emit_epilogue_and_traps(&mut e);

        let local_count = e.next_lbl.saturating_sub(LBL_LOCAL_BASE);
        self.local_offs.clear();
        self.local_offs.resize(local_count, 0);

        let mut global_offs = [0usize; 8];
        let mut body_off = 0usize;
        let blk_lbl = LBL_BLOCK_BASE + blk.start_pc;
        let mut pos = 0usize;
        for &item in &e.items {
            match item {
                JitItem::Label(id) => {
                    if id < 8 {
                        global_offs[id] = pos;
                    } else if id >= LBL_LOCAL_BASE {
                        self.local_offs[id - LBL_LOCAL_BASE] = pos;
                    } else if id == blk_lbl {
                        body_off = pos;
                    }
                }
                _ => pos += item.byte_len(),
            }
        }

        self.bytes.clear();
        let mut cur = 0usize;
        for &item in &e.items {
            match item {
                JitItem::Label(_) => {}
                JitItem::Insn(i) => {
                    let start = self.bytes.len();
                    x64::encode_insn(i, &mut self.bytes);
                    cur += self.bytes.len() - start;
                }
                JitItem::JmpLbl(id) => {
                    let tgt = if id < 8 {
                        global_offs[id]
                    } else if id >= LBL_LOCAL_BASE {
                        self.local_offs[id - LBL_LOCAL_BASE]
                    } else if id == blk_lbl {
                        body_off
                    } else {
                        0
                    };
                    let next_pos = cur + 5;
                    let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                    x64::encode_insn(X64Insn::JmpRel32(rel), &mut self.bytes);
                    cur = next_pos;
                }
                JitItem::JccLbl(cc, id) => {
                    let tgt = if id < 8 {
                        global_offs[id]
                    } else if id >= LBL_LOCAL_BASE {
                        self.local_offs[id - LBL_LOCAL_BASE]
                    } else if id == blk_lbl {
                        body_off
                    } else {
                        0
                    };
                    let next_pos = cur + 6;
                    let rel = ((tgt as isize) - (next_pos as isize)) as i32;
                    x64::encode_insn(X64Insn::JccRel32(cc, rel), &mut self.bytes);
                    cur = next_pos;
                }
            }
        }
        self.items = e.items;
        body_off
    }
}

/// Configuration for a single-upfront-allocation constant-memory `TxWorkspace`
/// (mirrors `LeanSvmJit.BountyProofs.TxWorkspaceSpec`).
#[derive(Debug, Clone, Copy)]
pub struct TxWorkspaceConfig {
    pub stack_bytes: usize,
    pub heap_bytes: usize,
    pub input_bytes: usize,
    pub code_arena_bytes: usize,
    pub max_program_slots: usize,
    pub scratch_items: usize,
    pub scratch_locals: usize,
    pub scratch_code_bytes: usize,
}

impl Default for TxWorkspaceConfig {
    fn default() -> Self {
        Self {
            stack_bytes: 64 * 4096,         // 256 KiB
            heap_bytes: 32 * 1024,          // 32 KiB default Solana heap
            input_bytes: 64 * 1024,         // 64 KiB serialized input slab
            code_arena_bytes: 2 * 1024 * 1024, // 2 MiB single upfront W^X mmap
            max_program_slots: 32_768,      // up to 256 KiB `.text`
            scratch_items: 16_384,          // fits any basic block without realloc
            scratch_locals: 4_096,
            scratch_code_bytes: 128 * 1024,
        }
    }
}

/// **Single-Upfront-Allocation Constant-Memory Transaction Workspace** (`O(1)` memory per tx!).
///
/// Allocates ALL memory once in `TxWorkspace::new(cfg)` — including guest stack, guest heap,
/// input buffer, `JitContext`, block-chaining tables, emitter scratch, and the single fixed W^X
/// `FixedNativeArena` (`1` upfront `mmap`, `0` per tx!).
///
/// Executing ANY sequence of transactions via `run_verified_lazy` performs **ZERO heap allocations**
/// (`allocs == 0`) and **ZERO `mmap` syscalls** (`mmaps == 0`), matching the formal Lean 4 theorem
/// `LeanSvmJit.BountyProofs.tx_constant_memory_upfront_alloc`.
pub struct TxWorkspace {
    pub ctx: JitContext,
    pub stack_buf: Vec<u8>,
    pub heap_buf: Vec<u8>,
    pub input_buf: Vec<u8>,
    #[cfg(all(target_arch = "x86_64", unix))]
    arena: x64::FixedNativeArena,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_code_slab: Vec<u8>,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_slab_used: usize,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_wrap_count: usize,
    #[cfg(not(all(target_arch = "x86_64", unix)))]
    emu_block_ranges: Vec<(usize, usize)>,
    entry_addrs: Vec<u64>,
    body_addrs: Vec<u64>,
    dirty_pcs: Vec<usize>,
    scratch: ReusableEmitterScratch,
    pub blocks_compiled: usize,
    pub txs_executed: usize,
}

impl TxWorkspace {
    /// Allocate the ENTIRE transaction workspace once upfront.
    pub fn new(cfg: TxWorkspaceConfig) -> Result<Self, &'static str> {
        #[cfg(all(target_arch = "x86_64", unix))]
        let arena = x64::FixedNativeArena::new(cfg.code_arena_bytes)?;
        Ok(Self {
            ctx: JitContext::default(),
            stack_buf: vec![0u8; cfg.stack_bytes],
            heap_buf: vec![0u8; cfg.heap_bytes],
            input_buf: vec![0u8; cfg.input_bytes],
            #[cfg(all(target_arch = "x86_64", unix))]
            arena,
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_code_slab: vec![0u8; cfg.code_arena_bytes],
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_slab_used: 0,
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_wrap_count: 0,
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            emu_block_ranges: vec![(0, 0); cfg.max_program_slots],
            entry_addrs: vec![0u64; cfg.max_program_slots],
            body_addrs: vec![0u64; cfg.max_program_slots + 2],
            dirty_pcs: Vec::with_capacity(cfg.max_program_slots),
            scratch: ReusableEmitterScratch::with_capacity(
                cfg.scratch_items,
                cfg.scratch_locals,
                cfg.scratch_code_bytes,
            ),
            blocks_compiled: 0,
            txs_executed: 0,
        })
    }

    #[inline]
    pub fn mmap_count(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.arena.mmap_count()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            1
        }
    }

    #[inline]
    pub fn arena_wrap_count(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.arena.wrap_count()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            self.emu_wrap_count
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
            self.emu_slab_used
        }
    }

    #[inline]
    pub fn arena_capacity(&self) -> usize {
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            self.arena.capacity()
        }
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            self.emu_code_slab.len()
        }
    }

    /// Clear ONLY the lazily compiled PC entries touched so far and reset the arena bump pointer
    /// in O(blocks_compiled) with ZERO heap allocations and ZERO `mmap`/`munmap` calls.
    pub fn clear_code_cache(&mut self) {
        for &pc in &self.dirty_pcs {
            self.entry_addrs[pc] = 0;
            self.body_addrs[pc] = 0;
            #[cfg(not(all(target_arch = "x86_64", unix)))]
            {
                self.emu_block_ranges[pc] = (0, 0);
            }
        }
        self.dirty_pcs.clear();
        #[cfg(all(target_arch = "x86_64", unix))]
        self.arena.reset();
        #[cfg(not(all(target_arch = "x86_64", unix)))]
        {
            self.emu_slab_used = 0;
        }
    }

    /// Execute a verified sBPF program using On-the-Fly block-chaining JIT inside this
    /// single-upfront-allocation workspace (**ZERO heap allocations, ZERO `mmap`s**!).
    ///
    /// - Caller populates `self.input_buf[..input_len]` before calling.
    /// - When `reset_code_cache == true`, discards compiled blocks before running (models a
    ///   stateless zero-program-cache validator).
    /// - On return, guest outputs are in `self.input_buf[..input_len]` and `self.ctx.regs[0]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_verified_lazy(
        &mut self,
        prog: &VerifiedProgram,
        rodata: &[u8],
        rodata_vaddr: u64,
        cu_limit: i64,
        input_len: usize,
        trampoline: unsafe extern "C" fn(u64) -> u32,
        reset_code_cache: bool,
    ) -> Result<ExitCode, x64::HardwareTrap> {
        use crate::memory::{MM_HEAP_START, MM_INPUT_START, MM_STACK_START, STACK_FRAME_SIZE};

        if prog.num_slots > self.entry_addrs.len() || input_len > self.input_buf.len() {
            return Err(x64::HardwareTrap::GeneralProtection(0, 0));
        }

        if reset_code_cache {
            self.clear_code_cache();
        }

        self.stack_buf.fill(0);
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
            MM_STACK_START + self.stack_buf.len() as u64
        } else {
            MM_STACK_START + STACK_FRAME_SIZE as u64
        };
        self.ctx.regions = [
            JitRegion {
                vaddr: MM_STACK_START,
                len: self.stack_buf.len() as u64,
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
        self.ctx.stack_bias = self.ctx.regions[0].host_ptr.wrapping_sub(self.ctx.regions[0].vaddr);

        let mut cur_pc = prog.entry_pc;
        let res = loop {
            if cur_pc >= prog.num_slots {
                self.ctx.exit_code = ExitCode::ExecutionOverrun as u32;
                break Ok(ExitCode::ExecutionOverrun);
            }

            #[cfg(all(target_arch = "x86_64", unix))]
            {
                self.ctx.callx_table = self.body_addrs.as_ptr() as u64;
                let mut entry_addr = self.entry_addrs[cur_pc];
                if entry_addr == 0 {
                    let blk = match prog.pc_to_block[cur_pc] {
                        Some(blk_idx) => prog.blocks[blk_idx],
                        None => {
                            if prog.insns[cur_pc].is_none() {
                                self.ctx.exit_code = ExitCode::InvalidCallTarget as u32;
                                break Ok(ExitCode::InvalidCallTarget);
                            }
                            build_adhoc_block_for(prog, cur_pc)
                        }
                    };
                    let body_off = self.scratch.compile_block_in_place(prog, blk);
                    let (addr, wrapped) = self
                        .arena
                        .append_or_wrap(&self.scratch.bytes)
                        .expect("block fits in fixed upfront arena");
                    if wrapped {
                        for &pc in &self.dirty_pcs {
                            self.entry_addrs[pc] = 0;
                            self.body_addrs[pc] = 0;
                        }
                        self.dirty_pcs.clear();
                    }
                    entry_addr = addr;
                    self.entry_addrs[cur_pc] = entry_addr;
                    self.body_addrs[cur_pc] = entry_addr + (body_off as u64);
                    self.dirty_pcs.push(cur_pc);
                    self.blocks_compiled += 1;
                }
                x64::FixedNativeArena::call_addr(entry_addr, &mut self.ctx as *mut JitContext as *mut u8);
            }

            #[cfg(not(all(target_arch = "x86_64", unix)))]
            {
                // On non-x86_64, execute directly out of the pre-allocated fixed `emu_code_slab`
                // with `callx_table = 0` (forces clean per-block dispatch without heap allocs!).
                self.ctx.callx_table = 0;
                let mut range = self.emu_block_ranges[cur_pc];
                if range.1 == 0 {
                    let blk = match prog.pc_to_block[cur_pc] {
                        Some(blk_idx) => prog.blocks[blk_idx],
                        None => {
                            if prog.insns[cur_pc].is_none() {
                                self.ctx.exit_code = ExitCode::InvalidCallTarget as u32;
                                break Ok(ExitCode::InvalidCallTarget);
                            }
                            build_adhoc_block_for(prog, cur_pc)
                        }
                    };
                    let _body_off = self.scratch.compile_block_in_place(prog, blk);
                    let len = self.scratch.bytes.len();
                    let aligned = (self.emu_slab_used + 15) & !15;
                    let off = if aligned + len <= self.emu_code_slab.len() {
                        aligned
                    } else {
                        self.emu_wrap_count += 1;
                        for &pc in &self.dirty_pcs {
                            self.emu_block_ranges[pc] = (0, 0);
                        }
                        self.dirty_pcs.clear();
                        0
                    };
                    self.emu_code_slab[off..off + len].copy_from_slice(&self.scratch.bytes);
                    self.emu_slab_used = off + len;
                    range = (off, len);
                    self.emu_block_ranges[cur_pc] = range;
                    self.dirty_pcs.push(cur_pc);
                    self.blocks_compiled += 1;
                }
                let code_slice = &self.emu_code_slab[range.0..range.0 + range.1];
                x64::exec_x64_bytes(code_slice, &mut self.ctx as *mut JitContext as u64, trampoline)?;
            }

            if self.ctx.exit_code as i32 == EXIT_CODE_CONTINUE {
                cur_pc = self.ctx.next_pc as usize;
                continue;
            }
            break Ok(ExitCode::from_u32(self.ctx.exit_code));
        };

        self.txs_executed += 1;
        res
    }
}

fn build_adhoc_block_for(prog: &VerifiedProgram, start_pc: usize) -> BasicBlock {
    let mut cur = start_pc;
    let mut count = 0usize;
    while cur < prog.num_slots {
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
    BasicBlock {
        start_pc,
        end_pc: cur,
        insn_count: count,
    }
}
