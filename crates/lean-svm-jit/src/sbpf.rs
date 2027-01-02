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
                u8::try_from(w.imm).map_err(|_| VerifyError::InvalidRegister(pc, u8::MAX))?
            };
            Ok(Insn::CallReg { reg: r })
        }
        0x95 => Ok(Insn::Exit),
        _ => bad(),
    }
}

/// Solana's `check_registers`: both register fields of every instruction count, whether it uses them or not.
/// `r10` may be `dst` only where a store takes its address from it, or where v1 and v2 move the stack frame.
fn check_registers(ver: Version, pc: usize, w: RawWord, insn: Insn) -> Result<(), VerifyError> {
    if w.src > 10 {
        return Err(VerifyError::InvalidRegister(pc, w.src));
    }
    match w.dst {
        0..=9 => Ok(()),
        10 => match insn {
            Insn::Stx { .. } | Insn::StImm { .. } => Ok(()),
            Insn::Alu64Imm { op: AluOp::Add, .. } if ver.manual_stack_frame_bump() => Ok(()),
            _ => Err(VerifyError::WriteToR10(pc)),
        },
        r => Err(VerifyError::InvalidRegister(pc, r)),
    }
}

/// What an instruction asks for besides its registers (`check_registers`).
fn check_insn_static(
    ver: Version,
    pc: usize,
    num_insns: usize,
    insn: Insn,
) -> Result<(), VerifyError> {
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
            if dst == 10 && op == AluOp::Add && ver.manual_stack_frame_bump() && imm % 64 != 0 {
                return Err(VerifyError::UnalignedStackBump(pc, imm));
            }
            match op {
                AluOp::Div | AluOp::Mod | AluOp::Sdiv | AluOp::Smod => check_div_imm(imm)?,
                AluOp::Lsh | AluOp::Rsh | AluOp::Arsh => check_shift(imm, 64)?,
                _ => {}
            }
        }
        Insn::Alu32Imm { op, imm, .. } => {
            match op {
                AluOp::Div | AluOp::Mod | AluOp::Sdiv | AluOp::Smod => check_div_imm(imm)?,
                AluOp::Lsh | AluOp::Rsh | AluOp::Arsh => check_shift(imm, 32)?,
                _ => {}
            }
        }
        Insn::Ja { off }
        | Insn::Jcc64Imm { off, .. }
        | Insn::Jcc64Reg { off, .. }
        | Insn::Jcc32Imm { off, .. }
        | Insn::Jcc32Reg { off, .. } => check_jmp(off)?,
        Insn::CallImm { target_pc } => {
            if target_pc >= num_insns {
                return Err(VerifyError::CallOutOfBounds(pc, target_pc as isize));
            }
        }
        Insn::CallReg { reg } => {
            if reg >= 10 {
                return Err(VerifyError::InvalidRegister(pc, reg));
            }
        }
        _ => {}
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
        let word = read_raw_word(text, pc).ok_or(VerifyError::InvalidOpcode(pc, 0))?;
        check_registers(ver, pc, word, insn)?;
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

/// Reads a program file, see [`parse_elf_shared_text`]. Calls in the code are resolved: those with source register 1 go
/// to an instruction of the program, those with 0 to a system call.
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

/// Reads a program file as Solana's loader does, see [`crate::program_file`]. As [`parse_elf`], but the code of sBPF v0
/// to v2 stays in place in `rodata` (`text_range`) instead of being copied.
pub fn parse_elf_shared_text(elf: &[u8]) -> Result<LoadedElfShared, VerifyError> {
    crate::program_file::load(elf)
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

