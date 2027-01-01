//! Solana sBPF v0..v3 ISA, strict ELF64 `.so` loader, static bytecode verifier,
//! and basic-block partitioner.
//!
//! Mirrors `LeanSvmJit/Sbpf.lean` 1:1 (zero external dependencies).

/// Solana sBPF ISA version (`e_flags` in ELF64 header).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    V0,
    V1,
    V2,
    V3,
    V4,
}

impl Version {
    pub const fn of_flags(f: u32) -> Option<Self> {
        match f {
            0 => Some(Self::V0),
            1 => Some(Self::V1),
            2 => Some(Self::V2),
            3 => Some(Self::V3),
            4 => Some(Self::V4),
            _ => None,
        }
    }

    pub const fn manual_stack_frame_bump(self) -> bool {
        matches!(self, Self::V1 | Self::V2)
    }
    pub const fn enable_pqr(self) -> bool {
        matches!(self, Self::V2)
    }
    pub const fn explicit_sign_ext(self) -> bool {
        matches!(self, Self::V2)
    }
    pub const fn swap_sub_imm(self) -> bool {
        matches!(self, Self::V2)
    }
    pub const fn disable_neg(self) -> bool {
        matches!(self, Self::V2)
    }
    pub const fn disable_lddw(self) -> bool {
        matches!(self, Self::V2)
    }
    pub const fn disable_le(self) -> bool {
        matches!(self, Self::V2)
    }
    pub const fn move_mem_classes(self) -> bool {
        matches!(self, Self::V2)
    }
    pub const fn static_syscalls(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }
    pub const fn enable_jmp32(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }
    pub const fn callx_uses_src(self) -> bool {
        matches!(self, Self::V2)
    }
    pub const fn callx_uses_dst(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }
    pub const fn lower_rodata_vaddr(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }
    pub const fn enable_stricter_elf_headers(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemWidth {
    B1,
    B2,
    B4,
    B8,
}

impl MemWidth {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::B1 => 1,
            Self::B2 => 2,
            Self::B4 => 4,
            Self::B8 => 8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AluOp {
    Add,
    Sub,
    Mul,
    Div,
    Or,
    And,
    Lsh,
    Rsh,
    Neg,
    Mod,
    Xor,
    Mov,
    Arsh,
    Sdiv,
    Smod,
    Uhmul,
    Shmul,
    Hor64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndianKind {
    Le16,
    Le32,
    Le64,
    Be16,
    Be32,
    Be64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JmpCond {
    Eq,
    Gt,
    Ge,
    Set,
    Ne,
    Sgt,
    Sge,
    Lt,
    Le,
    Slt,
    Sle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Insn {
    Alu64Imm { op: AluOp, dst: u8, imm: i32 },
    Alu64Reg { op: AluOp, dst: u8, src: u8 },
    Alu32Imm { op: AluOp, dst: u8, imm: i32 },
    Alu32Reg { op: AluOp, dst: u8, src: u8 },
    Endian { kind: EndianKind, dst: u8 },
    Lddw { dst: u8, imm: u64 },
    Ldx { w: MemWidth, dst: u8, src: u8, off: i16 },
    Stx { w: MemWidth, dst: u8, src: u8, off: i16 },
    StImm { w: MemWidth, dst: u8, off: i16, imm: i32 },
    Ja { off: i16 },
    Jcc64Imm { cond: JmpCond, dst: u8, off: i16, imm: i32 },
    Jcc64Reg { cond: JmpCond, dst: u8, src: u8, off: i16 },
    Jcc32Imm { cond: JmpCond, dst: u8, off: i16, imm: i32 },
    Jcc32Reg { cond: JmpCond, dst: u8, src: u8, off: i16 },
    CallImm { target_pc: usize },
    CallSyscall { hash: u32 },
    CallReg { reg: u8 },
    Exit,
}

impl Insn {
    pub const fn slots(self) -> usize {
        match self {
            Self::Lddw { .. } => 2,
            _ => 1,
        }
    }

    pub const fn is_block_terminator(self) -> bool {
        matches!(
            self,
            Self::Ja { .. }
                | Self::Jcc64Imm { .. }
                | Self::Jcc64Reg { .. }
                | Self::Jcc32Imm { .. }
                | Self::Jcc32Reg { .. }
                | Self::CallImm { .. }
                | Self::CallSyscall { .. }
                | Self::CallReg { .. }
                | Self::Exit
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyError {
    EmptyProgram,
    UnalignedText,
    InvalidOpcode(usize, u8),
    InvalidRegister(usize, u8),
    WriteToR10(usize),
    UnalignedStackBump(usize, i32),
    TruncatedLddw(usize),
    InvalidLddwSecondSlot(usize),
    DivByZeroImm(usize),
    ShiftOverflowImm(usize, i32),
    JumpOutOfBounds(usize, isize),
    JumpIntoLddwMiddle(usize, usize),
    CallOutOfBounds(usize, isize),
    InvalidEndianImm(usize, u32),
    InvalidElf(String),
}

#[derive(Debug, Clone, Copy)]
struct RawWord {
    opc: u8,
    dst: u8,
    src: u8,
    off: i16,
    imm: u32,
}

#[inline]
fn read_raw_word(text: &[u8], pc: usize) -> Option<RawWord> {
    let off = pc.checked_mul(8)?;
    if off + 8 > text.len() {
        return None;
    }
    let opc = text[off];
    let regs = text[off + 1];
    let dst = regs & 0x0F;
    let src = (regs >> 4) & 0x0F;
    let o16 = i16::from_le_bytes([text[off + 2], text[off + 3]]);
    let imm = u32::from_le_bytes([text[off + 4], text[off + 5], text[off + 6], text[off + 7]]);
    Some(RawWord {
        opc,
        dst,
        src,
        off: o16,
        imm,
    })
}

pub fn jump_target_pc(pc: usize, off: i16) -> usize {
    ((pc as isize) + 1 + (off as isize)) as usize
}

pub fn decode_at(ver: Version, text: &[u8], pc: usize) -> Result<Insn, VerifyError> {
    let w = read_raw_word(text, pc).ok_or(VerifyError::InvalidOpcode(pc, 0))?;
    let opc = w.opc;
    let imm_s = w.imm as i32;
    let num_insns = text.len() / 8;
    let bad = || Err(VerifyError::InvalidOpcode(pc, opc));
    match opc {
        0x18 => {
            if ver.disable_lddw() {
                return bad();
            }
            let w2 = read_raw_word(text, pc + 1).ok_or(VerifyError::TruncatedLddw(pc))?;
            // Solana reads only the opcode and the immediate of the second slot
            if w2.opc != 0 {
                return Err(VerifyError::InvalidLddwSecondSlot(pc));
            }
            let full = (w.imm as u64) | ((w2.imm as u64) << 32);
            Ok(Insn::Lddw { dst: w.dst, imm: full })
        }
        // Classic memory loads
        0x71 => if ver.move_mem_classes() { bad() } else { Ok(Insn::Ldx { w: MemWidth::B1, dst: w.dst, src: w.src, off: w.off }) },
        0x69 => if ver.move_mem_classes() { bad() } else { Ok(Insn::Ldx { w: MemWidth::B2, dst: w.dst, src: w.src, off: w.off }) },
        0x61 => if ver.move_mem_classes() { bad() } else { Ok(Insn::Ldx { w: MemWidth::B4, dst: w.dst, src: w.src, off: w.off }) },
        0x79 => if ver.move_mem_classes() { bad() } else { Ok(Insn::Ldx { w: MemWidth::B8, dst: w.dst, src: w.src, off: w.off }) },
        // Classic memory stores (STX)
        0x73 => if ver.move_mem_classes() { bad() } else { Ok(Insn::Stx { w: MemWidth::B1, dst: w.dst, src: w.src, off: w.off }) },
        0x6b => if ver.move_mem_classes() { bad() } else { Ok(Insn::Stx { w: MemWidth::B2, dst: w.dst, src: w.src, off: w.off }) },
        0x63 => if ver.move_mem_classes() { bad() } else { Ok(Insn::Stx { w: MemWidth::B4, dst: w.dst, src: w.src, off: w.off }) },
        0x7b => if ver.move_mem_classes() { bad() } else { Ok(Insn::Stx { w: MemWidth::B8, dst: w.dst, src: w.src, off: w.off }) },
        // Classic memory immediate stores (ST)
        0x72 => if ver.move_mem_classes() { bad() } else { Ok(Insn::StImm { w: MemWidth::B1, dst: w.dst, off: w.off, imm: imm_s }) },
        0x6a => if ver.move_mem_classes() { bad() } else { Ok(Insn::StImm { w: MemWidth::B2, dst: w.dst, off: w.off, imm: imm_s }) },
        0x62 => if ver.move_mem_classes() { bad() } else { Ok(Insn::StImm { w: MemWidth::B4, dst: w.dst, off: w.off, imm: imm_s }) },
        0x7a => if ver.move_mem_classes() { bad() } else { Ok(Insn::StImm { w: MemWidth::B8, dst: w.dst, off: w.off, imm: imm_s }) },
        // ALU32 immediate
        0x04 => Ok(Insn::Alu32Imm { op: AluOp::Add, dst: w.dst, imm: imm_s }),
        0x14 => Ok(Insn::Alu32Imm { op: AluOp::Sub, dst: w.dst, imm: imm_s }),
        0x24 => if ver.enable_pqr() { bad() } else { Ok(Insn::Alu32Imm { op: AluOp::Mul, dst: w.dst, imm: imm_s }) },
        0x34 => if ver.enable_pqr() { bad() } else { Ok(Insn::Alu32Imm { op: AluOp::Div, dst: w.dst, imm: imm_s }) },
        0x44 => Ok(Insn::Alu32Imm { op: AluOp::Or, dst: w.dst, imm: imm_s }),
        0x54 => Ok(Insn::Alu32Imm { op: AluOp::And, dst: w.dst, imm: imm_s }),
        0x64 => Ok(Insn::Alu32Imm { op: AluOp::Lsh, dst: w.dst, imm: imm_s }),
        0x74 => Ok(Insn::Alu32Imm { op: AluOp::Rsh, dst: w.dst, imm: imm_s }),
        0x84 => if ver.disable_neg() { bad() } else { Ok(Insn::Alu32Imm { op: AluOp::Neg, dst: w.dst, imm: 0 }) },
        0x94 => if ver.enable_pqr() { bad() } else { Ok(Insn::Alu32Imm { op: AluOp::Mod, dst: w.dst, imm: imm_s }) },
        0xa4 => Ok(Insn::Alu32Imm { op: AluOp::Xor, dst: w.dst, imm: imm_s }),
        0xb4 => Ok(Insn::Alu32Imm { op: AluOp::Mov, dst: w.dst, imm: imm_s }),
        0xc4 => Ok(Insn::Alu32Imm { op: AluOp::Arsh, dst: w.dst, imm: imm_s }),
        // ALU32 register / V2 moved LDX
        0x0c => Ok(Insn::Alu32Reg { op: AluOp::Add, dst: w.dst, src: w.src }),
        0x1c => Ok(Insn::Alu32Reg { op: AluOp::Sub, dst: w.dst, src: w.src }),
        0x2c => if ver.move_mem_classes() { Ok(Insn::Ldx { w: MemWidth::B1, dst: w.dst, src: w.src, off: w.off }) } else { Ok(Insn::Alu32Reg { op: AluOp::Mul, dst: w.dst, src: w.src }) },
        0x3c => if ver.move_mem_classes() { Ok(Insn::Ldx { w: MemWidth::B2, dst: w.dst, src: w.src, off: w.off }) } else { Ok(Insn::Alu32Reg { op: AluOp::Div, dst: w.dst, src: w.src }) },
        0x4c => Ok(Insn::Alu32Reg { op: AluOp::Or, dst: w.dst, src: w.src }),
        0x5c => Ok(Insn::Alu32Reg { op: AluOp::And, dst: w.dst, src: w.src }),
        0x6c => Ok(Insn::Alu32Reg { op: AluOp::Lsh, dst: w.dst, src: w.src }),
        0x7c => Ok(Insn::Alu32Reg { op: AluOp::Rsh, dst: w.dst, src: w.src }),
        0x8c => if ver.move_mem_classes() { Ok(Insn::Ldx { w: MemWidth::B4, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0x9c => if ver.move_mem_classes() { Ok(Insn::Ldx { w: MemWidth::B8, dst: w.dst, src: w.src, off: w.off }) } else { Ok(Insn::Alu32Reg { op: AluOp::Mod, dst: w.dst, src: w.src }) },
        0xac => Ok(Insn::Alu32Reg { op: AluOp::Xor, dst: w.dst, src: w.src }),
        0xbc => Ok(Insn::Alu32Reg { op: AluOp::Mov, dst: w.dst, src: w.src }),
        0xcc => Ok(Insn::Alu32Reg { op: AluOp::Arsh, dst: w.dst, src: w.src }),
        // ALU64 immediate / V2 moved ST_IMM
        0x07 => Ok(Insn::Alu64Imm { op: AluOp::Add, dst: w.dst, imm: imm_s }),
        0x17 => Ok(Insn::Alu64Imm { op: AluOp::Sub, dst: w.dst, imm: imm_s }),
        0x27 => if ver.move_mem_classes() { Ok(Insn::StImm { w: MemWidth::B1, dst: w.dst, off: w.off, imm: imm_s }) } else { Ok(Insn::Alu64Imm { op: AluOp::Mul, dst: w.dst, imm: imm_s }) },
        0x37 => if ver.move_mem_classes() { Ok(Insn::StImm { w: MemWidth::B2, dst: w.dst, off: w.off, imm: imm_s }) } else { Ok(Insn::Alu64Imm { op: AluOp::Div, dst: w.dst, imm: imm_s }) },
        0x47 => Ok(Insn::Alu64Imm { op: AluOp::Or, dst: w.dst, imm: imm_s }),
        0x57 => Ok(Insn::Alu64Imm { op: AluOp::And, dst: w.dst, imm: imm_s }),
        0x67 => Ok(Insn::Alu64Imm { op: AluOp::Lsh, dst: w.dst, imm: imm_s }),
        0x77 => Ok(Insn::Alu64Imm { op: AluOp::Rsh, dst: w.dst, imm: imm_s }),
        0x87 => if ver.move_mem_classes() { Ok(Insn::StImm { w: MemWidth::B4, dst: w.dst, off: w.off, imm: imm_s }) } else { Ok(Insn::Alu64Imm { op: AluOp::Neg, dst: w.dst, imm: 0 }) },
        0x97 => if ver.move_mem_classes() { Ok(Insn::StImm { w: MemWidth::B8, dst: w.dst, off: w.off, imm: imm_s }) } else { Ok(Insn::Alu64Imm { op: AluOp::Mod, dst: w.dst, imm: imm_s }) },
        0xa7 => Ok(Insn::Alu64Imm { op: AluOp::Xor, dst: w.dst, imm: imm_s }),
        0xb7 => Ok(Insn::Alu64Imm { op: AluOp::Mov, dst: w.dst, imm: imm_s }),
        0xc7 => Ok(Insn::Alu64Imm { op: AluOp::Arsh, dst: w.dst, imm: imm_s }),
        0xf7 => if ver.disable_lddw() { Ok(Insn::Alu64Imm { op: AluOp::Hor64, dst: w.dst, imm: imm_s }) } else { bad() },
        // ALU64 register / V2 moved ST_REG
        0x0f => Ok(Insn::Alu64Reg { op: AluOp::Add, dst: w.dst, src: w.src }),
        0x1f => Ok(Insn::Alu64Reg { op: AluOp::Sub, dst: w.dst, src: w.src }),
        0x2f => if ver.move_mem_classes() { Ok(Insn::Stx { w: MemWidth::B1, dst: w.dst, src: w.src, off: w.off }) } else { Ok(Insn::Alu64Reg { op: AluOp::Mul, dst: w.dst, src: w.src }) },
        0x3f => if ver.move_mem_classes() { Ok(Insn::Stx { w: MemWidth::B2, dst: w.dst, src: w.src, off: w.off }) } else { Ok(Insn::Alu64Reg { op: AluOp::Div, dst: w.dst, src: w.src }) },
        0x4f => Ok(Insn::Alu64Reg { op: AluOp::Or, dst: w.dst, src: w.src }),
        0x5f => Ok(Insn::Alu64Reg { op: AluOp::And, dst: w.dst, src: w.src }),
        0x6f => Ok(Insn::Alu64Reg { op: AluOp::Lsh, dst: w.dst, src: w.src }),
        0x7f => Ok(Insn::Alu64Reg { op: AluOp::Rsh, dst: w.dst, src: w.src }),
        0x8f => if ver.move_mem_classes() { Ok(Insn::Stx { w: MemWidth::B4, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0x9f => if ver.move_mem_classes() { Ok(Insn::Stx { w: MemWidth::B8, dst: w.dst, src: w.src, off: w.off }) } else { Ok(Insn::Alu64Reg { op: AluOp::Mod, dst: w.dst, src: w.src }) },
        0xaf => Ok(Insn::Alu64Reg { op: AluOp::Xor, dst: w.dst, src: w.src }),
        0xbf => Ok(Insn::Alu64Reg { op: AluOp::Mov, dst: w.dst, src: w.src }),
        0xcf => Ok(Insn::Alu64Reg { op: AluOp::Arsh, dst: w.dst, src: w.src }),
        // Class 0x06: V2 PQR vs V3 JMP32 (mutually exclusive)
        0x16 => if ver.enable_jmp32() { Ok(Insn::Jcc32Imm { cond: JmpCond::Eq, dst: w.dst, off: w.off, imm: imm_s }) } else { bad() },
        0x1e => if ver.enable_jmp32() { Ok(Insn::Jcc32Reg { cond: JmpCond::Eq, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0x26 => if ver.enable_jmp32() { Ok(Insn::Jcc32Imm { cond: JmpCond::Gt, dst: w.dst, off: w.off, imm: imm_s }) } else { bad() },
        0x2e => if ver.enable_jmp32() { Ok(Insn::Jcc32Reg { cond: JmpCond::Gt, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0x36 => if ver.enable_pqr() { Ok(Insn::Alu64Imm { op: AluOp::Uhmul, dst: w.dst, imm: imm_s }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Imm { cond: JmpCond::Ge, dst: w.dst, off: w.off, imm: imm_s }) } else { bad() },
        0x3e => if ver.enable_pqr() { Ok(Insn::Alu64Reg { op: AluOp::Uhmul, dst: w.dst, src: w.src }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Reg { cond: JmpCond::Ge, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0x46 => if ver.enable_pqr() { Ok(Insn::Alu32Imm { op: AluOp::Div, dst: w.dst, imm: imm_s }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Imm { cond: JmpCond::Set, dst: w.dst, off: w.off, imm: imm_s }) } else { bad() },
        0x4e => if ver.enable_pqr() { Ok(Insn::Alu32Reg { op: AluOp::Div, dst: w.dst, src: w.src }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Reg { cond: JmpCond::Set, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0x56 => if ver.enable_pqr() { Ok(Insn::Alu64Imm { op: AluOp::Div, dst: w.dst, imm: imm_s }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Imm { cond: JmpCond::Ne, dst: w.dst, off: w.off, imm: imm_s }) } else { bad() },
        0x5e => if ver.enable_pqr() { Ok(Insn::Alu64Reg { op: AluOp::Div, dst: w.dst, src: w.src }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Reg { cond: JmpCond::Ne, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0x66 => if ver.enable_pqr() { Ok(Insn::Alu32Imm { op: AluOp::Mod, dst: w.dst, imm: imm_s }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Imm { cond: JmpCond::Sgt, dst: w.dst, off: w.off, imm: imm_s }) } else { bad() },
        0x6e => if ver.enable_pqr() { Ok(Insn::Alu32Reg { op: AluOp::Mod, dst: w.dst, src: w.src }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Reg { cond: JmpCond::Sgt, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0x76 => if ver.enable_pqr() { Ok(Insn::Alu64Imm { op: AluOp::Mod, dst: w.dst, imm: imm_s }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Imm { cond: JmpCond::Sge, dst: w.dst, off: w.off, imm: imm_s }) } else { bad() },
        0x7e => if ver.enable_pqr() { Ok(Insn::Alu64Reg { op: AluOp::Mod, dst: w.dst, src: w.src }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Reg { cond: JmpCond::Sge, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0x86 => if ver.enable_pqr() { Ok(Insn::Alu32Imm { op: AluOp::Mul, dst: w.dst, imm: imm_s }) } else { bad() },
        0x8e => if ver.enable_pqr() { Ok(Insn::Alu32Reg { op: AluOp::Mul, dst: w.dst, src: w.src }) } else { bad() },
        0x96 => if ver.enable_pqr() { Ok(Insn::Alu64Imm { op: AluOp::Mul, dst: w.dst, imm: imm_s }) } else { bad() },
        0x9e => if ver.enable_pqr() { Ok(Insn::Alu64Reg { op: AluOp::Mul, dst: w.dst, src: w.src }) } else { bad() },
        0xa6 => if ver.enable_jmp32() { Ok(Insn::Jcc32Imm { cond: JmpCond::Lt, dst: w.dst, off: w.off, imm: imm_s }) } else { bad() },
        0xae => if ver.enable_jmp32() { Ok(Insn::Jcc32Reg { cond: JmpCond::Lt, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0xb6 => if ver.enable_pqr() { Ok(Insn::Alu64Imm { op: AluOp::Shmul, dst: w.dst, imm: imm_s }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Imm { cond: JmpCond::Le, dst: w.dst, off: w.off, imm: imm_s }) } else { bad() },
        0xbe => if ver.enable_pqr() { Ok(Insn::Alu64Reg { op: AluOp::Shmul, dst: w.dst, src: w.src }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Reg { cond: JmpCond::Le, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0xc6 => if ver.enable_pqr() { Ok(Insn::Alu32Imm { op: AluOp::Sdiv, dst: w.dst, imm: imm_s }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Imm { cond: JmpCond::Slt, dst: w.dst, off: w.off, imm: imm_s }) } else { bad() },
        0xce => if ver.enable_pqr() { Ok(Insn::Alu32Reg { op: AluOp::Sdiv, dst: w.dst, src: w.src }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Reg { cond: JmpCond::Slt, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0xd6 => if ver.enable_pqr() { Ok(Insn::Alu64Imm { op: AluOp::Sdiv, dst: w.dst, imm: imm_s }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Imm { cond: JmpCond::Sle, dst: w.dst, off: w.off, imm: imm_s }) } else { bad() },
        0xde => if ver.enable_pqr() { Ok(Insn::Alu64Reg { op: AluOp::Sdiv, dst: w.dst, src: w.src }) } else if ver.enable_jmp32() { Ok(Insn::Jcc32Reg { cond: JmpCond::Sle, dst: w.dst, src: w.src, off: w.off }) } else { bad() },
        0xe6 => if ver.enable_pqr() { Ok(Insn::Alu32Imm { op: AluOp::Smod, dst: w.dst, imm: imm_s }) } else { bad() },
        0xee => if ver.enable_pqr() { Ok(Insn::Alu32Reg { op: AluOp::Smod, dst: w.dst, src: w.src }) } else { bad() },
        0xf6 => if ver.enable_pqr() { Ok(Insn::Alu64Imm { op: AluOp::Smod, dst: w.dst, imm: imm_s }) } else { bad() },
        0xfe => if ver.enable_pqr() { Ok(Insn::Alu64Reg { op: AluOp::Smod, dst: w.dst, src: w.src }) } else { bad() },
        // Endianness
        0xd4 => {
            if ver.disable_le() {
                return bad();
            }
            match w.imm {
                16 => Ok(Insn::Endian { kind: EndianKind::Le16, dst: w.dst }),
                32 => Ok(Insn::Endian { kind: EndianKind::Le32, dst: w.dst }),
                64 => Ok(Insn::Endian { kind: EndianKind::Le64, dst: w.dst }),
                _ => Err(VerifyError::InvalidEndianImm(pc, w.imm)),
            }
        }
        0xdc => match w.imm {
            16 => Ok(Insn::Endian { kind: EndianKind::Be16, dst: w.dst }),
            32 => Ok(Insn::Endian { kind: EndianKind::Be32, dst: w.dst }),
            64 => Ok(Insn::Endian { kind: EndianKind::Be64, dst: w.dst }),
            _ => Err(VerifyError::InvalidEndianImm(pc, w.imm)),
        },
        // 64-bit branches
        0x05 => Ok(Insn::Ja { off: w.off }),
        0x15 => Ok(Insn::Jcc64Imm { cond: JmpCond::Eq, dst: w.dst, off: w.off, imm: imm_s }),
        0x25 => Ok(Insn::Jcc64Imm { cond: JmpCond::Gt, dst: w.dst, off: w.off, imm: imm_s }),
        0x35 => Ok(Insn::Jcc64Imm { cond: JmpCond::Ge, dst: w.dst, off: w.off, imm: imm_s }),
        0x45 => Ok(Insn::Jcc64Imm { cond: JmpCond::Set, dst: w.dst, off: w.off, imm: imm_s }),
        0x55 => Ok(Insn::Jcc64Imm { cond: JmpCond::Ne, dst: w.dst, off: w.off, imm: imm_s }),
        0x65 => Ok(Insn::Jcc64Imm { cond: JmpCond::Sgt, dst: w.dst, off: w.off, imm: imm_s }),
        0x75 => Ok(Insn::Jcc64Imm { cond: JmpCond::Sge, dst: w.dst, off: w.off, imm: imm_s }),
        0xa5 => Ok(Insn::Jcc64Imm { cond: JmpCond::Lt, dst: w.dst, off: w.off, imm: imm_s }),
        0xb5 => Ok(Insn::Jcc64Imm { cond: JmpCond::Le, dst: w.dst, off: w.off, imm: imm_s }),
        0xc5 => Ok(Insn::Jcc64Imm { cond: JmpCond::Slt, dst: w.dst, off: w.off, imm: imm_s }),
        0xd5 => Ok(Insn::Jcc64Imm { cond: JmpCond::Sle, dst: w.dst, off: w.off, imm: imm_s }),
        0x1d => Ok(Insn::Jcc64Reg { cond: JmpCond::Eq, dst: w.dst, src: w.src, off: w.off }),
        0x2d => Ok(Insn::Jcc64Reg { cond: JmpCond::Gt, dst: w.dst, src: w.src, off: w.off }),
        0x3d => Ok(Insn::Jcc64Reg { cond: JmpCond::Ge, dst: w.dst, src: w.src, off: w.off }),
        0x4d => Ok(Insn::Jcc64Reg { cond: JmpCond::Set, dst: w.dst, src: w.src, off: w.off }),
        0x5d => Ok(Insn::Jcc64Reg { cond: JmpCond::Ne, dst: w.dst, src: w.src, off: w.off }),
        0x6d => Ok(Insn::Jcc64Reg { cond: JmpCond::Sgt, dst: w.dst, src: w.src, off: w.off }),
        0x7d => Ok(Insn::Jcc64Reg { cond: JmpCond::Sge, dst: w.dst, src: w.src, off: w.off }),
        0xad => Ok(Insn::Jcc64Reg { cond: JmpCond::Lt, dst: w.dst, src: w.src, off: w.off }),
        0xbd => Ok(Insn::Jcc64Reg { cond: JmpCond::Le, dst: w.dst, src: w.src, off: w.off }),
        0xcd => Ok(Insn::Jcc64Reg { cond: JmpCond::Slt, dst: w.dst, src: w.src, off: w.off }),
        0xdd => Ok(Insn::Jcc64Reg { cond: JmpCond::Sle, dst: w.dst, src: w.src, off: w.off }),
        // Calls & Exit
        0x85 => {
            if w.src == 1 {
                let tgt = (pc as isize) + 1 + (imm_s as isize);
                if tgt < 0 || (tgt as usize) >= num_insns {
                    return Err(VerifyError::CallOutOfBounds(pc, tgt));
                }
                Ok(Insn::CallImm { target_pc: tgt as usize })
            } else if w.src == 0 {
                Ok(Insn::CallSyscall { hash: w.imm })
            } else if ver.static_syscalls() {
                bad()
            } else {
                Ok(Insn::CallSyscall { hash: w.imm })
            }
        }
        0x8d => {
            let r = if ver.callx_uses_dst() {
                w.dst
            } else if ver.callx_uses_src() {
                w.src
            } else {
                (w.imm & 0xFF) as u8
            };
            Ok(Insn::CallReg { reg: r })
        }
        0x95 | 0x9d => Ok(Insn::Exit),
        _ => bad(),
    }
}

fn check_insn_static(
    ver: Version,
    pc: usize,
    num_insns: usize,
    insn: Insn,
) -> Result<(), VerifyError> {
    let check_src = |r: u8| {
        if r > 10 {
            Err(VerifyError::InvalidRegister(pc, r))
        } else {
            Ok(())
        }
    };
    let check_dst_write = |r: u8| {
        if r > 10 {
            Err(VerifyError::InvalidRegister(pc, r))
        } else if r == 10 {
            Err(VerifyError::WriteToR10(pc))
        } else {
            Ok(())
        }
    };
    let check_shift = |imm: i32, bits: i32| {
        if imm < 0 || imm >= bits {
            Err(VerifyError::ShiftOverflowImm(pc, imm))
        } else {
            Ok(())
        }
    };
    let check_div_imm = |imm: i32| {
        if imm == 0 {
            Err(VerifyError::DivByZeroImm(pc))
        } else {
            Ok(())
        }
    };
    let check_jmp = |off: i16| {
        let tgt = (pc as isize) + 1 + (off as isize);
        if tgt < 0 || (tgt as usize) >= num_insns {
            Err(VerifyError::JumpOutOfBounds(pc, tgt))
        } else {
            Ok(())
        }
    };
    match insn {
        Insn::Alu64Imm { op, dst, imm } => {
            if dst == 10 && op == AluOp::Add && ver.manual_stack_frame_bump() {
                if imm % 64 != 0 {
                    return Err(VerifyError::UnalignedStackBump(pc, imm));
                }
            } else {
                check_dst_write(dst)?;
            }
            match op {
                AluOp::Div | AluOp::Mod | AluOp::Sdiv | AluOp::Smod => check_div_imm(imm)?,
                AluOp::Lsh | AluOp::Rsh | AluOp::Arsh => check_shift(imm, 64)?,
                _ => {}
            }
        }
        Insn::Alu64Reg { dst, src, .. } | Insn::Alu32Reg { dst, src, .. } => {
            check_dst_write(dst)?;
            check_src(src)?;
        }
        Insn::Alu32Imm { op, dst, imm } => {
            check_dst_write(dst)?;
            match op {
                AluOp::Div | AluOp::Mod | AluOp::Sdiv | AluOp::Smod => check_div_imm(imm)?,
                AluOp::Lsh | AluOp::Rsh | AluOp::Arsh => check_shift(imm, 32)?,
                _ => {}
            }
        }
        Insn::Endian { dst, .. } | Insn::Lddw { dst, .. } => check_dst_write(dst)?,
        Insn::Ldx { dst, src, .. } => {
            check_dst_write(dst)?;
            check_src(src)?;
        }
        Insn::Stx { dst, src, .. } => {
            check_src(dst)?;
            check_src(src)?;
        }
        Insn::StImm { dst, .. } => check_src(dst)?,
        Insn::Ja { off } => check_jmp(off)?,
        Insn::Jcc64Imm { dst, off, .. } | Insn::Jcc32Imm { dst, off, .. } => {
            check_src(dst)?;
            check_jmp(off)?;
        }
        Insn::Jcc64Reg { dst, src, off, .. } | Insn::Jcc32Reg { dst, src, off, .. } => {
            check_src(dst)?;
            check_src(src)?;
            check_jmp(off)?;
        }
        Insn::CallImm { target_pc } => {
            if target_pc >= num_insns {
                return Err(VerifyError::CallOutOfBounds(pc, target_pc as isize));
            }
        }
        Insn::CallSyscall { .. } | Insn::Exit => {}
        Insn::CallReg { reg } => {
            if reg >= 10 {
                return Err(VerifyError::InvalidRegister(pc, reg));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BasicBlock {
    pub start_pc: usize,
    pub end_pc: usize,
    pub insn_count: usize,
}

#[derive(Debug, Clone)]
pub struct VerifiedProgram {
    pub version: Version,
    pub entry_pc: usize,
    pub text_vaddr: u64,
    pub num_slots: usize,
    pub insns: Vec<Option<Insn>>,
    pub is_leader: Vec<bool>,
    pub blocks: Vec<BasicBlock>,
    pub pc_to_block: Vec<Option<usize>>,
}

pub fn verify_program(
    ver: Version,
    text: &[u8],
    entry_pc: usize,
) -> Result<VerifiedProgram, VerifyError> {
    if text.is_empty() {
        return Err(VerifyError::EmptyProgram);
    }
    if text.len() % 8 != 0 {
        return Err(VerifyError::UnalignedText);
    }
    let num_slots = text.len() / 8;
    if entry_pc >= num_slots {
        return Err(VerifyError::CallOutOfBounds(0, entry_pc as isize));
    }
    let mut insns = vec![None; num_slots];
    let mut pc = 0usize;
    while pc < num_slots {
        let insn = decode_at(ver, text, pc)?;
        check_insn_static(ver, pc, num_slots, insn)?;
        insns[pc] = Some(insn);
        pc += insn.slots();
    }
    if insns[entry_pc].is_none() {
        return Err(VerifyError::JumpIntoLddwMiddle(0, entry_pc));
    }
    let mut is_leader = vec![false; num_slots];
    is_leader[0] = true;
    is_leader[entry_pc] = true;
    for i in 0..num_slots {
        let Some(insn) = insns[i] else { continue };
        let check_tgt = |tgt: usize| -> Result<(), VerifyError> {
            if tgt >= num_slots {
                Err(VerifyError::JumpOutOfBounds(i, tgt as isize))
            } else if insns[tgt].is_none() {
                Err(VerifyError::JumpIntoLddwMiddle(i, tgt))
            } else {
                Ok(())
            }
        };
        match insn {
            Insn::Ja { off }
            | Insn::Jcc64Imm { off, .. }
            | Insn::Jcc64Reg { off, .. }
            | Insn::Jcc32Imm { off, .. }
            | Insn::Jcc32Reg { off, .. } => {
                let tgt = jump_target_pc(i, off);
                check_tgt(tgt)?;
                is_leader[tgt] = true;
                if i + 1 < num_slots {
                    is_leader[i + 1] = true;
                }
            }
            Insn::CallImm { target_pc } => {
                check_tgt(target_pc)?;
                is_leader[target_pc] = true;
                if i + 1 < num_slots {
                    is_leader[i + 1] = true;
                }
            }
            Insn::CallSyscall { .. } | Insn::CallReg { .. } | Insn::Exit => {
                if i + 1 < num_slots {
                    is_leader[i + 1] = true;
                }
            }
            _ => {}
        }
    }
    let mut blocks = Vec::new();
    let mut pc_to_block = vec![None; num_slots];
    let mut cur = 0usize;
    while cur < num_slots {
        if insns[cur].is_none() {
            cur += 1;
            continue;
        }
        let start_pc = cur;
        let mut count = 0usize;
        let mut stop = false;
        while cur < num_slots && !stop {
            if let Some(insn) = insns[cur] {
                count += 1;
                cur += insn.slots();
                if insn.is_block_terminator() || (cur < num_slots && is_leader[cur]) {
                    stop = true;
                }
            } else {
                cur += 1;
            }
        }
        let blk_idx = blocks.len();
        pc_to_block[start_pc] = Some(blk_idx);
        blocks.push(BasicBlock {
            start_pc,
            end_pc: cur,
            insn_count: count,
        });
    }
    Ok(VerifiedProgram {
        version: ver,
        entry_pc,
        text_vaddr: 0x1_0000_0000,
        num_slots,
        insns,
        is_leader,
        blocks,
        pc_to_block,
    })
}

/// Verify an already-loaded `LoadedElf`, preserving its exact `text_vaddr` (needed for v0..v2
/// function pointers in `.data.rel.ro` resolved via `callx`).
pub fn verify_loaded_elf(elf: &LoadedElf) -> Result<VerifiedProgram, VerifyError> {
    let mut prog = verify_program(elf.version, &elf.text, elf.entry_pc)?;
    prog.text_vaddr = elf.text_vaddr;
    Ok(prog)
}

/// Parsed sBPF ELF64 `.so` image.
#[derive(Debug, Clone)]
pub struct LoadedElf {
    pub version: Version,
    pub rodata: Vec<u8>,
    pub rodata_vaddr: u64,
    pub text: Vec<u8>,
    pub text_vaddr: u64,
    pub entry_pc: usize,
}

/// Pass 45B: Zero-duplicate-copy parsed sBPF ELF64 `.so` image.
/// For v0..v2 ELFs where `.text` lives inside the contiguous `rodata` image, `text_range` points
/// directly into `rodata` (`0` second `.text` allocation/memcpy!). For v3 strict `PT_LOAD` ELFs
/// with separate executable segments, `separate_text` holds `.text` and `text_range` is `None`.
#[derive(Debug, Clone)]
pub struct LoadedElfShared {
    pub version: Version,
    pub rodata: Vec<u8>,
    pub rodata_vaddr: u64,
    pub text_range: Option<(usize, usize)>,
    pub separate_text: Vec<u8>,
    pub text_vaddr: u64,
    pub entry_pc: usize,
}

impl LoadedElfShared {
    /// Borrow the relocated `.text` bytecode slice (zero-copy for both v0..v2 and v3 ELFs).
    #[inline]
    pub fn text(&self) -> &[u8] {
        match self.text_range {
            Some((s, e)) => &self.rodata[s..e],
            None => &self.separate_text,
        }
    }
}

#[inline]
fn read_u16_le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
#[inline]
fn read_u32_le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}
#[inline]
fn read_u64_le(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes([
        b[i],
        b[i + 1],
        b[i + 2],
        b[i + 3],
        b[i + 4],
        b[i + 5],
        b[i + 6],
        b[i + 7],
    ])
}

fn read_cstr(buf: &[u8], off: usize) -> Option<&[u8]> {
    if off >= buf.len() {
        return None;
    }
    let rest = &buf[off..];
    let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
    Some(&rest[..end])
}

/// Full sBPF v0..v3 ELF64 little-endian `.so` parser & dynamic relocator:
/// - Strict SIMD-0189 sBPF v3 ELFs (`e_flags == 3` / no section headers): pure `PT_LOAD` loader
///   matching `LeanSvmJit.Sbpf.parseElf` 1:1.
/// - Legacy sBPF v0..v2 ELFs (`e_flags < 3`, compiled by `cargo-build-sbf` — e.g. SPL Token,
///   Token-2022, Pinocchio Token, ATA, Stake, ALT, Memo, Jupiter, Raydium, Anchor):
///   parses section headers (`.text`, `.rodata`, `.data.rel.ro`, `.eh_frame`, `.dynsym`,
///   `.dynstr`, `.rel.dyn`), applies `R_BPF_64_64`, `R_BPF_64_RELATIVE`, and `R_BPF_64_32`
///   relocations, resolves v0 PC-relative internal `call`s, and maps the contiguous read-only
///   section image at `0x1_0000_0000 + lowest_ro_addr` (matching `solana-sbpf 0.26.0` 1:1).
pub fn parse_elf(elf: &[u8]) -> Result<LoadedElf, VerifyError> {
    let shared = parse_elf_shared_text(elf)?;
    let text = match shared.text_range {
        Some((s, e)) => shared.rodata[s..e].to_vec(),
        None => shared.separate_text,
    };
    Ok(LoadedElf {
        version: shared.version,
        rodata: shared.rodata,
        rodata_vaddr: shared.rodata_vaddr,
        text,
        text_vaddr: shared.text_vaddr,
        entry_pc: shared.entry_pc,
    })
}

/// Pass 45B: Zero-duplicate-copy sBPF v0..v3 ELF64 parser & dynamic relocator.
/// Identical semantics to [`parse_elf`], but keeps v0..v2 `.text` in-place inside `rodata`
/// (`text_range = Some((text_ro_off, text_ro_off + text_len))`) instead of allocating a duplicate
/// `Vec<u8>` copy of `.text`.
pub fn parse_elf_shared_text(elf: &[u8]) -> Result<LoadedElfShared, VerifyError> {
    if elf.len() < 64 {
        return Err(VerifyError::InvalidElf("ELF header < 64 bytes".into()));
    }
    if &elf[0..4] != b"\x7fELF" {
        return Err(VerifyError::InvalidElf("bad ELF magic".into()));
    }
    if elf[4] != 2 || elf[5] != 1 {
        return Err(VerifyError::InvalidElf("expected ELF64 little-endian".into()));
    }
    let e_machine = read_u16_le(elf, 18);
    if e_machine != 247 && e_machine != 263 {
        return Err(VerifyError::InvalidElf(format!(
            "unsupported e_machine {e_machine}"
        )));
    }
    let e_entry = read_u64_le(elf, 24);
    let e_phoff = read_u64_le(elf, 32) as usize;
    let e_shoff = read_u64_le(elf, 40) as usize;
    let e_flags = read_u32_le(elf, 48);
    let e_phentsize = read_u16_le(elf, 54) as usize;
    let e_phnum = read_u16_le(elf, 56) as usize;
    let e_shentsize = read_u16_le(elf, 58) as usize;
    let e_shnum = read_u16_le(elf, 60) as usize;
    let e_shstrndx = read_u16_le(elf, 62) as usize;
    let ver = Version::of_flags(e_flags)
        .ok_or_else(|| VerifyError::InvalidElf(format!("unsupported sBPF e_flags {e_flags}")))?;

    // Section-based sBPF v0..v2 loader with full `.rel.dyn` relocation support
    if !ver.enable_stricter_elf_headers() && e_shnum > 0 && e_shoff > 0 {
        if e_shentsize < 64
            || e_shoff.saturating_add(e_shnum.saturating_mul(e_shentsize)) > elf.len()
            || e_shstrndx >= e_shnum
        {
            return Err(VerifyError::InvalidElf("invalid section header table".into()));
        }
        #[derive(Clone, Copy)]
        struct Shdr {
            sh_addr: u64,
            sh_offset: usize,
            sh_size: usize,
        }
        // Pass 46B: Zero-heap-alloc section header scan — read `.shstrtab` directly first,
        // then scan `e_shnum` headers in a single pass with inline `ro_sections` buffer.
        let shstr_hdr_off = e_shoff + e_shstrndx * e_shentsize;
        let shstr_type = read_u32_le(elf, shstr_hdr_off + 4);
        let shstr_off = read_u64_le(elf, shstr_hdr_off + 24) as usize;
        let shstr_size = read_u64_le(elf, shstr_hdr_off + 32) as usize;
        if shstr_type != 8 && shstr_off.saturating_add(shstr_size) > elf.len() {
            return Err(VerifyError::InvalidElf("section out of file bounds".into()));
        }
        let shstr_bytes = if shstr_type != 8 {
            &elf[shstr_off..shstr_off + shstr_size]
        } else {
            &[]
        };

        let mut text_sh: Option<Shdr> = None;
        let mut dynsym_sh: Option<Shdr> = None;
        let mut dynstr_sh: Option<Shdr> = None;
        let mut reldyn_sh: Option<Shdr> = None;
        let mut ro_buf = [Shdr { sh_addr: 0, sh_offset: 0, sh_size: 0 }; 8];
        let mut ro_count = 0usize;
        let mut ro_overflow: Vec<Shdr> = Vec::new();

        for i in 0..e_shnum {
            let off = e_shoff + i * e_shentsize;
            let sh_type = read_u32_le(elf, off + 4);
            let sh_offset = read_u64_le(elf, off + 24) as usize;
            let sh_size = read_u64_le(elf, off + 32) as usize;
            if sh_type != 8 && sh_offset.saturating_add(sh_size) > elf.len() {
                return Err(VerifyError::InvalidElf("section out of file bounds".into()));
            }
            let sh = Shdr {
                sh_addr: read_u64_le(elf, off + 16),
                sh_offset,
                sh_size,
            };
            let name_off = read_u32_le(elf, off) as usize;
            let name = read_cstr(shstr_bytes, name_off).unwrap_or(b"");
            match name {
                b".text" => {
                    text_sh = Some(sh);
                    if ro_count < ro_buf.len() {
                        ro_buf[ro_count] = sh;
                        ro_count += 1;
                    } else {
                        if ro_overflow.is_empty() {
                            ro_overflow.extend_from_slice(&ro_buf);
                        }
                        ro_overflow.push(sh);
                    }
                }
                b".rodata" | b".data.rel.ro" | b".eh_frame" => {
                    if ro_count < ro_buf.len() {
                        ro_buf[ro_count] = sh;
                        ro_count += 1;
                    } else {
                        if ro_overflow.is_empty() {
                            ro_overflow.extend_from_slice(&ro_buf);
                        }
                        ro_overflow.push(sh);
                    }
                }
                b".dynsym" => dynsym_sh = Some(sh),
                b".dynstr" => dynstr_sh = Some(sh),
                b".rel.dyn" => reldyn_sh = Some(sh),
                _ => {
                    if sh_type == 11 && dynsym_sh.is_none() {
                        dynsym_sh = Some(sh);
                    } else if sh_type == 9 && reldyn_sh.is_none() {
                        reldyn_sh = Some(sh);
                    }
                }
            }
        }
        let text_sh = text_sh.ok_or_else(|| VerifyError::InvalidElf("missing .text section".into()))?;
        if text_sh.sh_size == 0 || text_sh.sh_size % 8 != 0 {
            return Err(VerifyError::InvalidElf("invalid .text section size".into()));
        }

        let ro_sections: &mut [Shdr] = if ro_overflow.is_empty() {
            &mut ro_buf[..ro_count]
        } else {
            &mut ro_overflow[..]
        };
        ro_sections.sort_unstable_by_key(|sh| sh.sh_addr);
        let mut lowest_addr = usize::MAX;
        let mut highest_addr = 0usize;
        for sh in ro_sections.iter() {
            let a = sh.sh_addr as usize;
            lowest_addr = lowest_addr.min(a);
            highest_addr = highest_addr.max(a.saturating_add(sh.sh_size));
        }
        let ro_len = highest_addr.saturating_sub(lowest_addr);
        let text_off = text_sh.sh_offset;
        let text_end = text_off + text_sh.sh_size;
        let text_ro_off = (text_sh.sh_addr as usize) - lowest_addr;
        let num_slots = text_sh.sh_size / 8;

        // Collect `.text` offsets patched by R_BPF_64_32 BEFORE copying `.text` so Pass 46B can
        // fuse v0..v2 `0x85` PC-relative call tagging directly into the L1-hot `.text` copy!
        let mut rel32_offsets: Vec<usize> = Vec::new();
        if !ver.static_syscalls() {
            if let Some(rel) = reldyn_sh {
                let n_rel = rel.sh_size / 16;
                for i in 0..n_rel {
                    let p = rel.sh_offset + i * 16;
                    let r_info = read_u64_le(elf, p + 8);
                    if (r_info as u32) == 10 {
                        let r_offset = read_u64_le(elf, p) as usize;
                        if r_offset >= text_off && r_offset < text_end {
                            rel32_offsets.push(r_offset - text_off);
                        }
                    }
                }
            }
            if !rel32_offsets.is_sorted() {
                rel32_offsets.sort_unstable();
            }
        }

        // Helper: tag v0..v2 PC-relative internal calls (`opc == 0x85, src == 0, imm != -1`,
        // not an R_BPF_64_32 syscall reloc) in a `.text` slice starting at `base_pc`.
        let tag_text_chunk = |chunk_mut: &mut [u8], base_pc: usize, rel_idx: &mut usize| -> Result<(), VerifyError> {
            let rel_len = rel32_offsets.len();
            for (i, slot) in chunk_mut.chunks_exact_mut(8).enumerate() {
                let w = u64::from_le_bytes([
                    slot[0], slot[1], slot[2], slot[3], slot[4], slot[5], slot[6], slot[7],
                ]);
                if (w & 0xF0FF) != 0x0085 {
                    continue;
                }
                let imm = (w >> 32) as i32;
                if imm == -1 {
                    continue;
                }
                let pc = base_pc + i;
                let rel_off = pc * 8;
                while *rel_idx < rel_len && rel32_offsets[*rel_idx] < rel_off {
                    *rel_idx += 1;
                }
                if *rel_idx < rel_len && rel32_offsets[*rel_idx] == rel_off {
                    continue;
                }
                let tgt = (pc as isize) + 1 + (imm as isize);
                if tgt < 0 || (tgt as usize) >= num_slots {
                    return Err(VerifyError::CallOutOfBounds(pc, tgt));
                }
                slot[1] |= 0x10; // tag as resolved internal PC-relative CallImm (`src = 1`)
            }
            Ok(())
        };

        // Pass 43A + 46B: Build contiguous `rodata` directly from `elf`, fusing v0..v2 `0x85`
        // call tagging into L1-resident 8 KiB chunks of `.text` (0 full-`.text` RAM re-read!).
        let mut rodata = Vec::with_capacity(ro_len);
        let mut tagged_text = ver.static_syscalls();
        for sh in ro_sections.iter() {
            if sh.sh_size == 0 {
                continue;
            }
            let dst = (sh.sh_addr as usize) - lowest_addr;
            if dst > rodata.len() {
                rodata.resize(dst, 0);
            }
            let is_text = !tagged_text
                && sh.sh_offset == text_off
                && sh.sh_size == text_sh.sh_size
                && dst == text_ro_off;
            if is_text && dst == rodata.len() {
                let c_start = rodata.len();
                rodata.extend_from_slice(&elf[text_off..text_end]);
                let mut rel_idx = 0usize;
                tag_text_chunk(&mut rodata[c_start..c_start + text_sh.sh_size], 0, &mut rel_idx)?;
                tagged_text = true;
            } else if dst == rodata.len() {
                rodata.extend_from_slice(&elf[sh.sh_offset..sh.sh_offset + sh.sh_size]);
            } else {
                let end = dst + sh.sh_size;
                if end > rodata.len() {
                    rodata.resize(end, 0);
                }
                rodata[dst..end]
                    .copy_from_slice(&elf[sh.sh_offset..sh.sh_offset + sh.sh_size]);
            }
        }
        if rodata.len() < ro_len {
            rodata.resize(ro_len, 0);
        }
        if !tagged_text {
            let mut rel_idx = 0usize;
            tag_text_chunk(&mut rodata[text_ro_off..text_ro_off + text_sh.sh_size], 0, &mut rel_idx)?;
        }

        let map_file_off_to_ro = |r_offset: usize, len: usize| -> Option<usize> {
            if r_offset >= text_off && r_offset.saturating_add(len) <= text_end {
                return Some(text_ro_off + (r_offset - text_off));
            }
            for sh in ro_sections.iter() {
                if r_offset >= sh.sh_offset
                    && r_offset.saturating_add(len) <= sh.sh_offset.saturating_add(sh.sh_size)
                {
                    return Some((sh.sh_addr as usize - lowest_addr) + (r_offset - sh.sh_offset));
                }
            }
            None
        };

        // 2. Apply all `.rel.dyn` dynamic relocations directly in-place on `rodata`
        //    (exact `solana-sbpf 0.26.0` semantics + 64-entry direct-mapped `r_sym` cache!).
        if let Some(rel) = reldyn_sh {
            let n_rel = rel.sh_size / 16;
            let mut sym_cache = [(u32::MAX, 0u32, false); 64];
            let dynstr_bytes = dynstr_sh.map(|dstr| &elf[dstr.sh_offset..dstr.sh_offset + dstr.sh_size]);
            for i in 0..n_rel {
                let p = rel.sh_offset + i * 16;
                let r_offset = read_u64_le(elf, p) as usize;
                let r_info = read_u64_le(elf, p + 8);
                let r_sym = (r_info >> 32) as usize;
                let r_type = (r_info & 0xFFFF_FFFF) as u32;

                match r_type {
                    0 => {} // R_BPF_NONE
                    1 => {
                        // R_BPF_64_64: LDDW symbol + implicit addend
                        let Some(ds) = dynsym_sh else {
                            return Err(VerifyError::InvalidElf("R_BPF_64_64 without .dynsym".into()));
                        };
                        let sym_off = ds.sh_offset + r_sym * 24;
                        if sym_off + 24 > elf.len() || r_offset.saturating_add(16) > elf.len() {
                            return Err(VerifyError::InvalidElf("R_BPF_64_64 out of bounds".into()));
                        }
                        if let Some(ro_off) = map_file_off_to_ro(r_offset, 16) {
                            let st_value = read_u64_le(elf, sym_off + 8);
                            let refd_addr = read_u32_le(&rodata, ro_off + 4) as u64;
                            let mut addr = st_value.saturating_add(refd_addr);
                            if addr < 0x1_0000_0000 {
                                addr = addr.saturating_add(0x1_0000_0000);
                            }
                            rodata[ro_off + 4..ro_off + 8]
                                .copy_from_slice(&((addr & 0xFFFF_FFFF) as u32).to_le_bytes());
                            rodata[ro_off + 12..ro_off + 16]
                                .copy_from_slice(&((addr >> 32) as u32).to_le_bytes());
                        }
                    }
                    8 => {
                        // R_BPF_64_RELATIVE: inside `.text` (split LDDW) or `.rodata`/`.data.rel.ro` (64-bit ptr)
                        if r_offset >= text_off && r_offset < text_end {
                            if r_offset.saturating_add(16) > elf.len() {
                                return Err(VerifyError::InvalidElf("R_BPF_64_RELATIVE text OOB".into()));
                            }
                            if let Some(ro_off) = map_file_off_to_ro(r_offset, 16) {
                                let va_low = read_u32_le(&rodata, ro_off + 4) as u64;
                                let va_high = read_u32_le(&rodata, ro_off + 12) as u64;
                                let mut refd = (va_high << 32) | va_low;
                                if refd < 0x1_0000_0000 {
                                    refd = refd.saturating_add(0x1_0000_0000);
                                }
                                rodata[ro_off + 4..ro_off + 8]
                                    .copy_from_slice(&((refd & 0xFFFF_FFFF) as u32).to_le_bytes());
                                rodata[ro_off + 12..ro_off + 16]
                                    .copy_from_slice(&((refd >> 32) as u32).to_le_bytes());
                            }
                        } else {
                            if r_offset.saturating_add(8) > elf.len() {
                                return Err(VerifyError::InvalidElf("R_BPF_64_RELATIVE data OOB".into()));
                            }
                            if let Some(ro_off) = map_file_off_to_ro(r_offset, 8) {
                                let refd_lo = read_u32_le(&rodata, ro_off + 4) as u64;
                                let addr = 0x1_0000_0000u64.saturating_add(refd_lo);
                                rodata[ro_off..ro_off + 8].copy_from_slice(&addr.to_le_bytes());
                            }
                        }
                    }
                    10 => {
                        // R_BPF_64_32: call target (defined function in `.text` OR external syscall hash)
                        let (Some(ds), Some(dstr_bytes)) = (dynsym_sh, dynstr_bytes) else {
                            return Err(VerifyError::InvalidElf("R_BPF_64_32 without .dynsym/.dynstr".into()));
                        };
                        let sym_off = ds.sh_offset + r_sym * 24;
                        if sym_off + 24 > elf.len() || r_offset.saturating_add(8) > elf.len() {
                            return Err(VerifyError::InvalidElf("R_BPF_64_32 out of bounds".into()));
                        }
                        let slot = r_sym & 63;
                        let (val, is_internal) = if r_sym < u32::MAX as usize && sym_cache[slot].0 == r_sym as u32 {
                            (sym_cache[slot].1, sym_cache[slot].2)
                        } else {
                            let st_name = read_u32_le(elf, sym_off) as usize;
                            let st_info = elf[sym_off + 4];
                            let st_value = read_u64_le(elf, sym_off + 8);
                            let is_func = (st_info & 0x0F) == 2;
                            let res = if is_func
                                && st_value != 0
                                && st_value >= text_sh.sh_addr
                                && st_value < text_sh.sh_addr + text_sh.sh_size as u64
                            {
                                let target_pc = ((st_value - text_sh.sh_addr) as usize) / 8;
                                (target_pc as u32, true)
                            } else {
                                let name = read_cstr(dstr_bytes, st_name).unwrap_or(b"");
                                (crate::crypto::murmur3_32(name), false)
                            };
                            if r_sym < u32::MAX as usize {
                                sym_cache[slot] = (r_sym as u32, res.0, res.1);
                            }
                            res
                        };
                        if let Some(ro_off) = map_file_off_to_ro(r_offset, 8) {
                            if is_internal {
                                let pc = (r_offset - text_off) / 8;
                                let rel_imm = (val as isize - pc as isize - 1) as i32;
                                rodata[ro_off + 1] = (rodata[ro_off + 1] & 0x0F) | 0x10; // src = 1 -> CallImm
                                rodata[ro_off + 4..ro_off + 8].copy_from_slice(&rel_imm.to_le_bytes());
                            } else {
                                rodata[ro_off + 1] &= 0x0F; // src = 0 -> CallSyscall
                                rodata[ro_off + 4..ro_off + 8].copy_from_slice(&val.to_le_bytes());
                            }
                        }
                    }
                    other => {
                        return Err(VerifyError::InvalidElf(format!(
                            "unsupported BPF relocation type {other}"
                        )));
                    }
                }
            }
        }

        // 3. Reference relocated `.text` directly in-place inside `rodata` (0 duplicate copy!).
        let rodata_vaddr = if (lowest_addr as u64) >= 0x1_0000_0000 {
            lowest_addr as u64
        } else {
            0x1_0000_0000u64.saturating_add(lowest_addr as u64)
        };
        let text_len = text_sh.sh_size;
        let text_vaddr = if text_sh.sh_addr >= 0x1_0000_0000 {
            text_sh.sh_addr
        } else {
            0x1_0000_0000u64.saturating_add(text_sh.sh_addr)
        };
        let entry_off = if e_entry >= text_vaddr {
            e_entry - text_vaddr
        } else if e_entry.saturating_add(0x1_0000_0000) >= text_vaddr {
            e_entry.saturating_add(0x1_0000_0000) - text_vaddr
        } else {
            return Err(VerifyError::InvalidElf("entry point below .text".into()));
        };
        if (entry_off as usize) % 8 != 0 || (entry_off as usize) >= text_len {
            return Err(VerifyError::InvalidElf("entry point out of .text bounds".into()));
        }
        return Ok(LoadedElfShared {
            version: ver,
            rodata,
            rodata_vaddr,
            text_range: Some((text_ro_off, text_ro_off + text_len)),
            separate_text: Vec::new(),
            text_vaddr,
            entry_pc: (entry_off as usize) / 8,
        });
    }

    // Strict SIMD-0189 sBPF v3 (or sectionless) PT_LOAD loader
    if e_phentsize < 56 || e_phoff.saturating_add(e_phnum.saturating_mul(e_phentsize)) > elf.len() {
        return Err(VerifyError::InvalidElf("invalid program header table".into()));
    }
    let mut text = Vec::new();
    let mut text_vaddr = 0x1_0000_0000u64;
    let mut rodata = Vec::new();
    let mut rodata_vaddr = if ver.lower_rodata_vaddr() {
        0u64
    } else {
        0x1_0000_0000u64
    };
    let mut found_text = false;
    for i in 0..e_phnum {
        let off = e_phoff + i * e_phentsize;
        let p_type = read_u32_le(elf, off);
        let p_flags = read_u32_le(elf, off + 4);
        let p_offset = read_u64_le(elf, off + 8) as usize;
        let p_vaddr = read_u64_le(elf, off + 16);
        let p_filesz = read_u64_le(elf, off + 32) as usize;
        if p_type == 1 {
            // PT_LOAD
            if p_offset.saturating_add(p_filesz) > elf.len() {
                return Err(VerifyError::InvalidElf("PT_LOAD out of bounds".into()));
            }
            let slice = elf[p_offset..p_offset + p_filesz].to_vec();
            if (p_flags & 1) != 0 {
                text = slice;
                text_vaddr = if p_vaddr < 0x1_0000_0000 {
                    p_vaddr + 0x1_0000_0000
                } else {
                    p_vaddr
                };
                found_text = true;
            } else if (p_flags & 4) != 0 {
                rodata = slice;
                rodata_vaddr = p_vaddr;
            }
        }
    }
    if !found_text {
        return Err(VerifyError::InvalidElf("no executable PT_LOAD segment".into()));
    }
    let entry_off = if e_entry >= text_vaddr {
        e_entry - text_vaddr
    } else if e_entry + 0x1_0000_0000 >= text_vaddr {
        (e_entry + 0x1_0000_0000) - text_vaddr
    } else {
        0
    };
    if (entry_off as usize) % 8 != 0 || (entry_off as usize) >= text.len() {
        return Err(VerifyError::InvalidElf("entry point out of .text bounds".into()));
    }
    Ok(LoadedElfShared {
        version: ver,
        rodata,
        rodata_vaddr,
        text_range: None,
        separate_text: text,
        text_vaddr,
        entry_pc: (entry_off as usize) / 8,
    })
}
/// Memory accesses in a row through one base register, all loads or all stores, that generated code
/// checks together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AccessRun {
    /// Lowest offset from the base register.
    pub min_off: i32,
    /// End of the highest access, as an offset from the base register.
    pub max_end: i32,
    pub count: usize,
}

impl AccessRun {
    const MAX_SPAN: i32 = 65536;
    const PC_BITS: u32 = 21;
    const MAX_COUNT: usize = (1 << (32 - Self::PC_BITS)) - 1;

    /// Offset, width and base register of a memory access.
    fn access(insn: Insn) -> Option<(i32, i32, u8, bool)> {
        match insn {
            Insn::Ldx { w, src, off, .. } => Some((off as i32, w.bytes() as i32, src, false)),
            Insn::Stx { w, dst, off, .. } | Insn::StImm { w, dst, off, .. } => {
                Some((off as i32, w.bytes() as i32, dst, true))
            }
            _ => None,
        }
    }

    /// The run that starts with the memory access at `pc` and ends before `end_pc`.
    pub fn at(insns: &[Option<Insn>], pc: usize, end_pc: usize) -> Self {
        let mut run = Self { min_off: 0, max_end: 0, count: 0 };
        let mut first = None;
        while pc + run.count < end_pc && run.count < Self::MAX_COUNT {
            let Some(insn) = insns[pc + run.count] else { break };
            let Some((off, width, base, store)) = Self::access(insn) else { break };
            let (min_off, max_end) = match first {
                None => (off, off + width),
                Some(kind) if kind == (base, store) => {
                    (run.min_off.min(off), run.max_end.max(off + width))
                }
                Some(_) => break,
            };
            if max_end - min_off > Self::MAX_SPAN {
                break;
            }
            first = Some((base, store));
            run = Self { min_off, max_end, count: run.count + 1 };
            // The rest would go through another address, or through a run that cannot be named.
            if matches!(insn, Insn::Ldx { dst, .. } if dst == base) || pc >> Self::PC_BITS != 0 {
                break;
            }
        }
        run
    }

    pub fn span(self) -> usize {
        (self.max_end - self.min_off) as usize
    }

    /// Names the run at `pc` for [`Self::accesses`]; 0 for a single access.
    pub fn tag(self, pc: usize) -> u32 {
        if self.count == 1 {
            0
        } else {
            (self.count as u32) << Self::PC_BITS | pc as u32
        }
    }

    /// Distance from the lowest address of the run, and width, of each access of the run `tag`.
    pub fn accesses(insns: &[Option<Insn>], tag: u32) -> impl Iterator<Item = (u64, u64)> + '_ {
        let pc = (tag & ((1 << Self::PC_BITS) - 1)) as usize;
        let count = (tag >> Self::PC_BITS) as usize;
        let run = insns[pc..pc + count].iter().filter_map(|i| Self::access((*i)?));
        let min_off = run.clone().map(|(off, ..)| off).min().unwrap_or(0);
        run.map(move |(off, width, ..)| ((off - min_off) as u64, width as u64))
    }
}

