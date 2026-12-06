//! Canonical x86-64 instruction encoder, exact decoder, and dual execution backend:
//! - On `x86_64` hosts: real native W^X `mmap` hardware execution (`NativeCodeBuffer`).
//! - On non-`x86_64` hosts (and for instruction-level safety auditing on any arch):
//!   exact x86-64 machine-code decoder & executor (`exec_x64_bytes`) executing the
//!   **exact emitted x86-64 bytes** with explicit hardware trap checking (`#UD`/`#DE`/`#GP`/`#SS`).
//!
//! Mirrors `LeanSvmJit/X64.lean` bit-for-bit (zero external dependencies).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    #[inline]
    pub const fn code(self) -> u8 {
        self as u8
    }
    #[inline]
    pub const fn lo3(self) -> u8 {
        (self as u8) & 7
    }
    #[inline]
    pub const fn hi1(self) -> u8 {
        ((self as u8) >> 3) & 1
    }
    #[inline]
    pub const fn of_code(c: u8) -> Option<Self> {
        match c {
            0 => Some(Self::Rax),
            1 => Some(Self::Rcx),
            2 => Some(Self::Rdx),
            3 => Some(Self::Rbx),
            4 => Some(Self::Rsp),
            5 => Some(Self::Rbp),
            6 => Some(Self::Rsi),
            7 => Some(Self::Rdi),
            8 => Some(Self::R8),
            9 => Some(Self::R9),
            10 => Some(Self::R10),
            11 => Some(Self::R11),
            12 => Some(Self::R12),
            13 => Some(Self::R13),
            14 => Some(Self::R14),
            15 => Some(Self::R15),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cond {
    E,
    Ne,
    B,
    Be,
    A,
    Ae,
    L,
    Le,
    G,
    Ge,
    S,
    Ns,
}

impl Cond {
    #[inline]
    pub const fn opcode(self) -> u8 {
        match self {
            Self::E => 0x84,
            Self::Ne => 0x85,
            Self::B => 0x82,
            Self::Ae => 0x83,
            Self::Be => 0x86,
            Self::A => 0x87,
            Self::S => 0x88,
            Self::Ns => 0x89,
            Self::L => 0x8C,
            Self::Ge => 0x8D,
            Self::Le => 0x8E,
            Self::G => 0x8F,
        }
    }

    #[inline]
    pub const fn invert(self) -> Self {
        match self {
            Self::E => Self::Ne,
            Self::Ne => Self::E,
            Self::B => Self::Ae,
            Self::Ae => Self::B,
            Self::Be => Self::A,
            Self::A => Self::Be,
            Self::S => Self::Ns,
            Self::Ns => Self::S,
            Self::L => Self::Ge,
            Self::Ge => Self::L,
            Self::Le => Self::G,
            Self::G => Self::Le,
        }
    }

    #[inline]
    pub const fn of_opcode(b: u8) -> Option<Self> {
        match b {
            0x84 => Some(Self::E),
            0x85 => Some(Self::Ne),
            0x82 => Some(Self::B),
            0x83 => Some(Self::Ae),
            0x86 => Some(Self::Be),
            0x87 => Some(Self::A),
            0x88 => Some(Self::S),
            0x89 => Some(Self::Ns),
            0x8C => Some(Self::L),
            0x8D => Some(Self::Ge),
            0x8E => Some(Self::Le),
            0x8F => Some(Self::G),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Insn {
    MovRR64(Reg, Reg),
    MovRR32(Reg, Reg),
    MovImm64(Reg, u64),
    MovImm32(Reg, u32),
    Movsx64_32(Reg, Reg),
    AddRR64(Reg, Reg),
    AddRR32(Reg, Reg),
    AddImm64(Reg, i32),
    AddImm32(Reg, i32),
    SubRR64(Reg, Reg),
    SubRR32(Reg, Reg),
    SubImm64(Reg, i32),
    SubImm32(Reg, i32),
    AndRR64(Reg, Reg),
    AndRR32(Reg, Reg),
    AndImm64(Reg, i32),
    AndImm32(Reg, i32),
    OrRR64(Reg, Reg),
    OrRR32(Reg, Reg),
    OrImm64(Reg, i32),
    OrImm32(Reg, i32),
    XorRR64(Reg, Reg),
    XorRR32(Reg, Reg),
    XorImm64(Reg, i32),
    XorImm32(Reg, i32),
    Neg64(Reg),
    Neg32(Reg),
    ImulRR64(Reg, Reg),
    ImulRR32(Reg, Reg),
    Bsr64(Reg, Reg),
    Cmove64(Reg, Reg),
    ImulImm64(Reg, Reg, i32),
    ImulImm32(Reg, Reg, i32),
    Mul64(Reg),
    Imul64(Reg),
    Div64(Reg),
    Idiv64(Reg),
    Div32(Reg),
    Idiv32(Reg),
    Cqo,
    Cdq,
    ShlImm64(Reg, u8),
    ShrImm64(Reg, u8),
    SarImm64(Reg, u8),
    ShlCl64(Reg),
    ShrCl64(Reg),
    SarCl64(Reg),
    ShlImm32(Reg, u8),
    ShrImm32(Reg, u8),
    SarImm32(Reg, u8),
    ShlCl32(Reg),
    ShrCl32(Reg),
    SarCl32(Reg),
    Rol64Imm(Reg, u8),
    Ror64Imm(Reg, u8),
    Rol32Imm(Reg, u8),
    Ror32Imm(Reg, u8),
    Rol16Imm(Reg, u8),
    Bswap32(Reg),
    Bswap64(Reg),
    CmpRR64(Reg, Reg),
    CmpRR32(Reg, Reg),
    CmpImm64(Reg, i32),
    CmpImm32(Reg, i32),
    TestRR64(Reg, Reg),
    TestRR32(Reg, Reg),
    TestImm64(Reg, i32),
    TestImm32(Reg, i32),
    Load64(Reg, Reg, i32),
    Load32(Reg, Reg, i32),
    Load32s(Reg, Reg, i32),
    Load16z(Reg, Reg, i32),
    Load8z(Reg, Reg, i32),
    Store64(Reg, Reg, i32),
    Store32(Reg, Reg, i32),
    Store16(Reg, Reg, i32),
    Store8(Reg, Reg, i32),
    LoadSib64(Reg, Reg, Reg, i32),
    LoadSib32(Reg, Reg, Reg, i32),
    LoadSib16z(Reg, Reg, Reg, i32),
    LoadSib8z(Reg, Reg, Reg, i32),
    StoreSib64(Reg, Reg, i32, Reg),
    StoreSib32(Reg, Reg, i32, Reg),
    StoreSib16(Reg, Reg, i32, Reg),
    StoreSib8(Reg, Reg, i32, Reg),
    LeaDisp64(Reg, Reg, i32),
    LeaSib64(Reg, Reg, Reg, u8, i32),
    AddMemImm64(Reg, i32, i32),
    SubMemImm64(Reg, i32, i32),
    SubMemImm32(Reg, i32, i32),
    AddMemRR64(Reg, i32, Reg),
    SubMemRR64(Reg, i32, Reg),
    CmpMemRR64(Reg, i32, Reg),
    CmpMemImm64(Reg, i32, i32),
    CmpMemSibRR64(Reg, Reg, i32, Reg),
    /// `cmp qword [base + idx*8 + disp], src` (Pass 30A SIB*8 flat fixed-region fast check).
    CmpMemSib8RR64(Reg, Reg, i32, Reg),
    AddRegMem64(Reg, Reg, i32),
    AddRegMemSib64(Reg, Reg, Reg, i32),
    /// `add dst, qword [base + idx*8 + disp]` (Pass 30A SIB*8 flat fixed-region host_ptr add).
    AddRegMemSib864(Reg, Reg, Reg, i32),
    SubRegMem64(Reg, Reg, i32),
    SubRegMemSib64(Reg, Reg, Reg, i32),
    StoreMemImm64(Reg, i32, i32),
    StoreMemImm32(Reg, i32, i32),
    StoreMemImm16(Reg, i32, u16),
    StoreMemImm8(Reg, i32, u8),
    JmpRel32(i32),
    JccRel32(Cond, i32),
    CallRel32(i32),
    LeaRip(Reg, i32),
    Syscall,
    JmpReg(Reg),
    CallReg(Reg),
    CallMem64(Reg, i32),
    Ret,
    PushReg(Reg),
    PopReg(Reg),
}

#[inline]
const fn rex(w: u8, r: u8, x: u8, b: u8) -> u8 {
    0x40 | ((w & 1) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1)
}

#[inline]
const fn modrm(mod_val: u8, reg: u8, rm: u8) -> u8 {
    ((mod_val & 3) << 6) | ((reg & 7) << 3) | (rm & 7)
}

#[inline]
const fn sib_byte(scale: u8, idx: Reg, base: Reg) -> u8 {
    ((scale & 3) << 6) | ((idx.lo3() & 7) << 3) | (base.lo3() & 7)
}

#[inline]
fn push_mem_disp32(out: &mut Vec<u8>, reg_field: u8, base: Reg, disp: i32) {
    out.push(modrm(2, reg_field, base.lo3()));
    if base.lo3() == 4 {
        out.push(0x24);
    }
    out.extend_from_slice(&disp.to_le_bytes());
}

#[inline]
fn push_mem_sib_disp32(out: &mut Vec<u8>, reg_field: u8, base: Reg, idx: Reg, scale: u8, disp: i32) {
    debug_assert_ne!(idx, Reg::Rsp, "RSP cannot be encoded as SIB index");
    out.push(modrm(2, reg_field, 4));
    out.push(sib_byte(scale, idx, base));
    out.extend_from_slice(&disp.to_le_bytes());
}

#[inline]
const fn mem_disp32_len(base: Reg) -> usize {
    if base.lo3() == 4 { 6 } else { 5 }
}

#[inline]
pub const fn encoded_len(i: Insn) -> usize {
    match i {
        Insn::Ret | Insn::Cdq => 1,
        Insn::Cqo | Insn::PushReg(_) | Insn::PopReg(_) => 2,
        Insn::MovRR64(..)
        | Insn::MovRR32(..)
        | Insn::Movsx64_32(..)
        | Insn::AddRR64(..)
        | Insn::AddRR32(..)
        | Insn::SubRR64(..)
        | Insn::SubRR32(..)
        | Insn::AndRR64(..)
        | Insn::AndRR32(..)
        | Insn::OrRR64(..)
        | Insn::OrRR32(..)
        | Insn::XorRR64(..)
        | Insn::XorRR32(..)
        | Insn::Neg64(_)
        | Insn::Neg32(_)
        | Insn::Mul64(_)
        | Insn::Imul64(_)
        | Insn::Div64(_)
        | Insn::Idiv64(_)
        | Insn::Div32(_)
        | Insn::Idiv32(_)
        | Insn::ShlCl64(_)
        | Insn::ShrCl64(_)
        | Insn::SarCl64(_)
        | Insn::ShlCl32(_)
        | Insn::ShrCl32(_)
        | Insn::SarCl32(_)
        | Insn::Bswap32(_)
        | Insn::Bswap64(_)
        | Insn::CmpRR64(..)
        | Insn::CmpRR32(..)
        | Insn::TestRR64(..)
        | Insn::TestRR32(..)
        | Insn::JmpReg(_)
        | Insn::CallReg(_) => 3,
        Insn::ImulRR64(..)
        | Insn::ImulRR32(..)
        | Insn::Bsr64(..)
        | Insn::Cmove64(..)
        | Insn::ShlImm64(..)
        | Insn::ShrImm64(..)
        | Insn::SarImm64(..)
        | Insn::ShlImm32(..)
        | Insn::ShrImm32(..)
        | Insn::SarImm32(..)
        | Insn::Rol64Imm(..)
        | Insn::Ror64Imm(..)
        | Insn::Rol32Imm(..)
        | Insn::Ror32Imm(..) => 4,
        Insn::Rol16Imm(..) | Insn::JmpRel32(_) | Insn::CallRel32(_) => 5,
        Insn::MovImm32(..) | Insn::JccRel32(..) => 6,
        Insn::Syscall => 2,
        Insn::LeaRip(..) => 7,
        Insn::ImulImm64(..)
        | Insn::ImulImm32(..)
        | Insn::AddImm64(..)
        | Insn::AddImm32(..)
        | Insn::SubImm64(..)
        | Insn::SubImm32(..)
        | Insn::AndImm64(..)
        | Insn::AndImm32(..)
        | Insn::OrImm64(..)
        | Insn::OrImm32(..)
        | Insn::XorImm64(..)
        | Insn::XorImm32(..)
        | Insn::CmpImm64(..)
        | Insn::CmpImm32(..)
        | Insn::TestImm64(..)
        | Insn::TestImm32(..) => 7,
        Insn::MovImm64(..) => 10,
        Insn::Load64(_, base, _)
        | Insn::Load32(_, base, _)
        | Insn::Load32s(_, base, _)
        | Insn::CallMem64(base, _)
        | Insn::Store64(base, _, _)
        | Insn::Store32(base, _, _)
        | Insn::Store8(base, _, _)
        | Insn::LeaDisp64(_, base, _)
        | Insn::AddMemRR64(base, _, _)
        | Insn::SubMemRR64(base, _, _)
        | Insn::CmpMemRR64(base, _, _)
        | Insn::AddRegMem64(_, base, _)
        | Insn::SubRegMem64(_, base, _) => 2 + mem_disp32_len(base),
        Insn::Load16z(_, base, _) | Insn::Load8z(_, base, _) | Insn::Store16(base, _, _) => {
            3 + mem_disp32_len(base)
        }
        Insn::LoadSib64(..)
        | Insn::LoadSib32(..)
        | Insn::StoreSib64(..)
        | Insn::StoreSib32(..)
        | Insn::StoreSib8(..)
        | Insn::LeaSib64(..)
        | Insn::CmpMemSibRR64(..)
        | Insn::CmpMemSib8RR64(..)
        | Insn::AddRegMemSib64(..)
        | Insn::AddRegMemSib864(..)
        | Insn::SubRegMemSib64(..) => 8,
        Insn::LoadSib16z(..) | Insn::LoadSib8z(..) | Insn::StoreSib16(..) => 9,
        Insn::CmpMemImm64(base, _, imm) => {
            2 + mem_disp32_len(base) + if imm >= -128 && imm <= 127 { 1 } else { 4 }
        }
        Insn::AddMemImm64(base, _, _)
        | Insn::SubMemImm64(base, _, _)
        | Insn::SubMemImm32(base, _, _)
        | Insn::StoreMemImm64(base, _, _)
        | Insn::StoreMemImm32(base, _, _)
        | Insn::StoreMemImm16(base, _, _)
        | Insn::StoreMemImm8(base, _, _) => {
            2 + mem_disp32_len(base) + 4
        }
    }
}

/// Canonical x86-64 machine-code encoder matching `LeanSvmJit.X64.encodeInsn` bit-for-bit.
#[inline]
pub fn encode_insn(i: Insn, out: &mut Vec<u8>) {
    match i {
        Insn::MovRR64(d, s) => out.extend_from_slice(&[rex(1, s.hi1(), 0, d.hi1()), 0x89, modrm(3, s.lo3(), d.lo3())]),
        Insn::MovRR32(d, s) => out.extend_from_slice(&[rex(0, s.hi1(), 0, d.hi1()), 0x89, modrm(3, s.lo3(), d.lo3())]),
        Insn::MovImm64(d, imm) => {
            out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0xB8 + d.lo3()]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::MovImm32(d, imm) => {
            out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0xB8 + d.lo3()]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::Movsx64_32(d, s) => out.extend_from_slice(&[rex(1, d.hi1(), 0, s.hi1()), 0x63, modrm(3, d.lo3(), s.lo3())]),
        Insn::AddRR64(d, s) => out.extend_from_slice(&[rex(1, s.hi1(), 0, d.hi1()), 0x01, modrm(3, s.lo3(), d.lo3())]),
        Insn::AddRR32(d, s) => out.extend_from_slice(&[rex(0, s.hi1(), 0, d.hi1()), 0x01, modrm(3, s.lo3(), d.lo3())]),
        Insn::AddImm64(d, imm) => {
            out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0x81, modrm(3, 0, d.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::AddImm32(d, imm) => {
            out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0x81, modrm(3, 0, d.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::SubRR64(d, s) => out.extend_from_slice(&[rex(1, s.hi1(), 0, d.hi1()), 0x29, modrm(3, s.lo3(), d.lo3())]),
        Insn::SubRR32(d, s) => out.extend_from_slice(&[rex(0, s.hi1(), 0, d.hi1()), 0x29, modrm(3, s.lo3(), d.lo3())]),
        Insn::SubImm64(d, imm) => {
            out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0x81, modrm(3, 5, d.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::SubImm32(d, imm) => {
            out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0x81, modrm(3, 5, d.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::AndRR64(d, s) => out.extend_from_slice(&[rex(1, s.hi1(), 0, d.hi1()), 0x21, modrm(3, s.lo3(), d.lo3())]),
        Insn::AndRR32(d, s) => out.extend_from_slice(&[rex(0, s.hi1(), 0, d.hi1()), 0x21, modrm(3, s.lo3(), d.lo3())]),
        Insn::AndImm64(d, imm) => {
            out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0x81, modrm(3, 4, d.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::AndImm32(d, imm) => {
            out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0x81, modrm(3, 4, d.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::OrRR64(d, s) => out.extend_from_slice(&[rex(1, s.hi1(), 0, d.hi1()), 0x09, modrm(3, s.lo3(), d.lo3())]),
        Insn::OrRR32(d, s) => out.extend_from_slice(&[rex(0, s.hi1(), 0, d.hi1()), 0x09, modrm(3, s.lo3(), d.lo3())]),
        Insn::OrImm64(d, imm) => {
            out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0x81, modrm(3, 1, d.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::OrImm32(d, imm) => {
            out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0x81, modrm(3, 1, d.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::XorRR64(d, s) => out.extend_from_slice(&[rex(1, s.hi1(), 0, d.hi1()), 0x31, modrm(3, s.lo3(), d.lo3())]),
        Insn::XorRR32(d, s) => out.extend_from_slice(&[rex(0, s.hi1(), 0, d.hi1()), 0x31, modrm(3, s.lo3(), d.lo3())]),
        Insn::XorImm64(d, imm) => {
            out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0x81, modrm(3, 6, d.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::XorImm32(d, imm) => {
            out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0x81, modrm(3, 6, d.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::Neg64(d) => out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0xF7, modrm(3, 3, d.lo3())]),
        Insn::Neg32(d) => out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0xF7, modrm(3, 3, d.lo3())]),
        Insn::ImulRR64(d, s) => out.extend_from_slice(&[rex(1, d.hi1(), 0, s.hi1()), 0x0F, 0xAF, modrm(3, d.lo3(), s.lo3())]),
        Insn::ImulRR32(d, s) => out.extend_from_slice(&[rex(0, d.hi1(), 0, s.hi1()), 0x0F, 0xAF, modrm(3, d.lo3(), s.lo3())]),
        Insn::Bsr64(d, s) => out.extend_from_slice(&[rex(1, d.hi1(), 0, s.hi1()), 0x0F, 0xBD, modrm(3, d.lo3(), s.lo3())]),
        Insn::Cmove64(d, s) => out.extend_from_slice(&[rex(1, d.hi1(), 0, s.hi1()), 0x0F, 0x44, modrm(3, d.lo3(), s.lo3())]),
        Insn::ImulImm64(d, s, imm) => {
            out.extend_from_slice(&[rex(1, d.hi1(), 0, s.hi1()), 0x69, modrm(3, d.lo3(), s.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::ImulImm32(d, s, imm) => {
            out.extend_from_slice(&[rex(0, d.hi1(), 0, s.hi1()), 0x69, modrm(3, d.lo3(), s.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::Mul64(s) => out.extend_from_slice(&[rex(1, 0, 0, s.hi1()), 0xF7, modrm(3, 4, s.lo3())]),
        Insn::Imul64(s) => out.extend_from_slice(&[rex(1, 0, 0, s.hi1()), 0xF7, modrm(3, 5, s.lo3())]),
        Insn::Div64(s) => out.extend_from_slice(&[rex(1, 0, 0, s.hi1()), 0xF7, modrm(3, 6, s.lo3())]),
        Insn::Idiv64(s) => out.extend_from_slice(&[rex(1, 0, 0, s.hi1()), 0xF7, modrm(3, 7, s.lo3())]),
        Insn::Div32(s) => out.extend_from_slice(&[rex(0, 0, 0, s.hi1()), 0xF7, modrm(3, 6, s.lo3())]),
        Insn::Idiv32(s) => out.extend_from_slice(&[rex(0, 0, 0, s.hi1()), 0xF7, modrm(3, 7, s.lo3())]),
        Insn::Cqo => out.extend_from_slice(&[0x48, 0x99]),
        Insn::Cdq => out.push(0x99),
        Insn::ShlImm64(d, imm) => out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0xC1, modrm(3, 4, d.lo3()), imm]),
        Insn::ShrImm64(d, imm) => out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0xC1, modrm(3, 5, d.lo3()), imm]),
        Insn::SarImm64(d, imm) => out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0xC1, modrm(3, 7, d.lo3()), imm]),
        Insn::ShlCl64(d) => out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0xD3, modrm(3, 4, d.lo3())]),
        Insn::ShrCl64(d) => out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0xD3, modrm(3, 5, d.lo3())]),
        Insn::SarCl64(d) => out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0xD3, modrm(3, 7, d.lo3())]),
        Insn::ShlImm32(d, imm) => out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0xC1, modrm(3, 4, d.lo3()), imm]),
        Insn::ShrImm32(d, imm) => out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0xC1, modrm(3, 5, d.lo3()), imm]),
        Insn::SarImm32(d, imm) => out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0xC1, modrm(3, 7, d.lo3()), imm]),
        Insn::ShlCl32(d) => out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0xD3, modrm(3, 4, d.lo3())]),
        Insn::ShrCl32(d) => out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0xD3, modrm(3, 5, d.lo3())]),
        Insn::SarCl32(d) => out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0xD3, modrm(3, 7, d.lo3())]),
        Insn::Rol64Imm(d, imm) => out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0xC1, modrm(3, 0, d.lo3()), imm]),
        Insn::Ror64Imm(d, imm) => out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0xC1, modrm(3, 1, d.lo3()), imm]),
        Insn::Rol32Imm(d, imm) => out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0xC1, modrm(3, 0, d.lo3()), imm]),
        Insn::Ror32Imm(d, imm) => out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0xC1, modrm(3, 1, d.lo3()), imm]),
        Insn::Rol16Imm(d, imm) => out.extend_from_slice(&[0x66, rex(0, 0, 0, d.hi1()), 0xC1, modrm(3, 0, d.lo3()), imm]),
        Insn::Bswap32(d) => out.extend_from_slice(&[rex(0, 0, 0, d.hi1()), 0x0F, 0xC8 + d.lo3()]),
        Insn::Bswap64(d) => out.extend_from_slice(&[rex(1, 0, 0, d.hi1()), 0x0F, 0xC8 + d.lo3()]),
        Insn::CmpRR64(a, b) => out.extend_from_slice(&[rex(1, b.hi1(), 0, a.hi1()), 0x39, modrm(3, b.lo3(), a.lo3())]),
        Insn::CmpRR32(a, b) => out.extend_from_slice(&[rex(0, b.hi1(), 0, a.hi1()), 0x39, modrm(3, b.lo3(), a.lo3())]),
        Insn::CmpImm64(a, imm) => {
            out.extend_from_slice(&[rex(1, 0, 0, a.hi1()), 0x81, modrm(3, 7, a.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::CmpImm32(a, imm) => {
            out.extend_from_slice(&[rex(0, 0, 0, a.hi1()), 0x81, modrm(3, 7, a.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::TestRR64(a, b) => out.extend_from_slice(&[rex(1, b.hi1(), 0, a.hi1()), 0x85, modrm(3, b.lo3(), a.lo3())]),
        Insn::TestRR32(a, b) => out.extend_from_slice(&[rex(0, b.hi1(), 0, a.hi1()), 0x85, modrm(3, b.lo3(), a.lo3())]),
        Insn::TestImm64(a, imm) => {
            out.extend_from_slice(&[rex(1, 0, 0, a.hi1()), 0xF7, modrm(3, 0, a.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::TestImm32(a, imm) => {
            out.extend_from_slice(&[rex(0, 0, 0, a.hi1()), 0xF7, modrm(3, 0, a.lo3())]);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::Load64(d, base, disp) => {
            out.extend_from_slice(&[rex(1, d.hi1(), 0, base.hi1()), 0x8B]);
            push_mem_disp32(out, d.lo3(), base, disp);
        }
        Insn::Load32(d, base, disp) => {
            out.extend_from_slice(&[rex(0, d.hi1(), 0, base.hi1()), 0x8B]);
            push_mem_disp32(out, d.lo3(), base, disp);
        }
        Insn::Load32s(d, base, disp) => {
            out.extend_from_slice(&[rex(1, d.hi1(), 0, base.hi1()), 0x63]);
            push_mem_disp32(out, d.lo3(), base, disp);
        }
        Insn::Load16z(d, base, disp) => {
            out.extend_from_slice(&[rex(0, d.hi1(), 0, base.hi1()), 0x0F, 0xB7]);
            push_mem_disp32(out, d.lo3(), base, disp);
        }
        Insn::Load8z(d, base, disp) => {
            out.extend_from_slice(&[rex(0, d.hi1(), 0, base.hi1()), 0x0F, 0xB6]);
            push_mem_disp32(out, d.lo3(), base, disp);
        }
        Insn::Store64(base, s, disp) => {
            out.extend_from_slice(&[rex(1, s.hi1(), 0, base.hi1()), 0x89]);
            push_mem_disp32(out, s.lo3(), base, disp);
        }
        Insn::Store32(base, s, disp) => {
            out.extend_from_slice(&[rex(0, s.hi1(), 0, base.hi1()), 0x89]);
            push_mem_disp32(out, s.lo3(), base, disp);
        }
        Insn::Store16(base, s, disp) => {
            out.extend_from_slice(&[0x66, rex(0, s.hi1(), 0, base.hi1()), 0x89]);
            push_mem_disp32(out, s.lo3(), base, disp);
        }
        Insn::Store8(base, s, disp) => {
            out.extend_from_slice(&[rex(0, s.hi1(), 0, base.hi1()), 0x88]);
            push_mem_disp32(out, s.lo3(), base, disp);
        }
        Insn::LoadSib64(d, base, idx, disp) => {
            out.extend_from_slice(&[rex(1, d.hi1(), idx.hi1(), base.hi1()), 0x8B]);
            push_mem_sib_disp32(out, d.lo3(), base, idx, 0, disp);
        }
        Insn::LoadSib32(d, base, idx, disp) => {
            out.extend_from_slice(&[rex(0, d.hi1(), idx.hi1(), base.hi1()), 0x8B]);
            push_mem_sib_disp32(out, d.lo3(), base, idx, 0, disp);
        }
        Insn::LoadSib16z(d, base, idx, disp) => {
            out.extend_from_slice(&[rex(0, d.hi1(), idx.hi1(), base.hi1()), 0x0F, 0xB7]);
            push_mem_sib_disp32(out, d.lo3(), base, idx, 0, disp);
        }
        Insn::LoadSib8z(d, base, idx, disp) => {
            out.extend_from_slice(&[rex(0, d.hi1(), idx.hi1(), base.hi1()), 0x0F, 0xB6]);
            push_mem_sib_disp32(out, d.lo3(), base, idx, 0, disp);
        }
        Insn::StoreSib64(base, idx, disp, s) => {
            out.extend_from_slice(&[rex(1, s.hi1(), idx.hi1(), base.hi1()), 0x89]);
            push_mem_sib_disp32(out, s.lo3(), base, idx, 0, disp);
        }
        Insn::StoreSib32(base, idx, disp, s) => {
            out.extend_from_slice(&[rex(0, s.hi1(), idx.hi1(), base.hi1()), 0x89]);
            push_mem_sib_disp32(out, s.lo3(), base, idx, 0, disp);
        }
        Insn::StoreSib16(base, idx, disp, s) => {
            out.extend_from_slice(&[0x66, rex(0, s.hi1(), idx.hi1(), base.hi1()), 0x89]);
            push_mem_sib_disp32(out, s.lo3(), base, idx, 0, disp);
        }
        Insn::StoreSib8(base, idx, disp, s) => {
            out.extend_from_slice(&[rex(0, s.hi1(), idx.hi1(), base.hi1()), 0x88]);
            push_mem_sib_disp32(out, s.lo3(), base, idx, 0, disp);
        }
        Insn::LeaDisp64(d, base, disp) => {
            out.extend_from_slice(&[rex(1, d.hi1(), 0, base.hi1()), 0x8D]);
            push_mem_disp32(out, d.lo3(), base, disp);
        }
        Insn::LeaSib64(d, base, idx, scale, disp) => {
            out.extend_from_slice(&[rex(1, d.hi1(), idx.hi1(), base.hi1()), 0x8D]);
            push_mem_sib_disp32(out, d.lo3(), base, idx, scale, disp);
        }
        Insn::AddMemImm64(base, disp, imm) => {
            out.extend_from_slice(&[rex(1, 0, 0, base.hi1()), 0x81]);
            push_mem_disp32(out, 0, base, disp);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::SubMemImm64(base, disp, imm) => {
            out.extend_from_slice(&[rex(1, 0, 0, base.hi1()), 0x81]);
            push_mem_disp32(out, 5, base, disp);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::SubMemImm32(base, disp, imm) => {
            if (-128..=127).contains(&imm) {
                out.extend_from_slice(&[rex(0, 0, 0, base.hi1()), 0x83]);
                push_mem_disp32(out, 5, base, disp);
                out.push(imm as i8 as u8);
            } else {
                out.extend_from_slice(&[rex(0, 0, 0, base.hi1()), 0x81]);
                push_mem_disp32(out, 5, base, disp);
                out.extend_from_slice(&imm.to_le_bytes());
            }
        }
        Insn::AddMemRR64(base, disp, s) => {
            out.extend_from_slice(&[rex(1, s.hi1(), 0, base.hi1()), 0x01]);
            push_mem_disp32(out, s.lo3(), base, disp);
        }
        Insn::SubMemRR64(base, disp, s) => {
            out.extend_from_slice(&[rex(1, s.hi1(), 0, base.hi1()), 0x29]);
            push_mem_disp32(out, s.lo3(), base, disp);
        }
        Insn::CmpMemRR64(base, disp, s) => {
            out.extend_from_slice(&[rex(1, s.hi1(), 0, base.hi1()), 0x39]);
            push_mem_disp32(out, s.lo3(), base, disp);
        }
        Insn::CmpMemImm64(base, disp, imm) => {
            if (-128..=127).contains(&imm) {
                out.extend_from_slice(&[rex(1, 0, 0, base.hi1()), 0x83]);
                push_mem_disp32(out, 7, base, disp);
                out.push(imm as i8 as u8);
            } else {
                out.extend_from_slice(&[rex(1, 0, 0, base.hi1()), 0x81]);
                push_mem_disp32(out, 7, base, disp);
                out.extend_from_slice(&imm.to_le_bytes());
            }
        }
        Insn::CmpMemSibRR64(base, idx, disp, s) => {
            out.extend_from_slice(&[rex(1, s.hi1(), idx.hi1(), base.hi1()), 0x39]);
            push_mem_sib_disp32(out, s.lo3(), base, idx, 0, disp);
        }
        Insn::CmpMemSib8RR64(base, idx, disp, s) => {
            out.extend_from_slice(&[rex(1, s.hi1(), idx.hi1(), base.hi1()), 0x39]);
            push_mem_sib_disp32(out, s.lo3(), base, idx, 3, disp);
        }
        Insn::AddRegMem64(d, base, disp) => {
            out.extend_from_slice(&[rex(1, d.hi1(), 0, base.hi1()), 0x03]);
            push_mem_disp32(out, d.lo3(), base, disp);
        }
        Insn::AddRegMemSib64(d, base, idx, disp) => {
            out.extend_from_slice(&[rex(1, d.hi1(), idx.hi1(), base.hi1()), 0x03]);
            push_mem_sib_disp32(out, d.lo3(), base, idx, 0, disp);
        }
        Insn::AddRegMemSib864(d, base, idx, disp) => {
            out.extend_from_slice(&[rex(1, d.hi1(), idx.hi1(), base.hi1()), 0x03]);
            push_mem_sib_disp32(out, d.lo3(), base, idx, 3, disp);
        }
        Insn::SubRegMem64(d, base, disp) => {
            out.extend_from_slice(&[rex(1, d.hi1(), 0, base.hi1()), 0x2B]);
            push_mem_disp32(out, d.lo3(), base, disp);
        }
        Insn::SubRegMemSib64(d, base, idx, disp) => {
            out.extend_from_slice(&[rex(1, d.hi1(), idx.hi1(), base.hi1()), 0x2B]);
            push_mem_sib_disp32(out, d.lo3(), base, idx, 0, disp);
        }
        Insn::StoreMemImm64(base, disp, imm) => {
            out.extend_from_slice(&[rex(1, 0, 0, base.hi1()), 0xC7]);
            push_mem_disp32(out, 0, base, disp);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::StoreMemImm32(base, disp, imm) => {
            out.extend_from_slice(&[rex(0, 0, 0, base.hi1()), 0xC7]);
            push_mem_disp32(out, 0, base, disp);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::StoreMemImm16(base, disp, imm) => {
            out.extend_from_slice(&[0x66, rex(0, 0, 0, base.hi1()), 0xC7]);
            push_mem_disp32(out, 0, base, disp);
            out.extend_from_slice(&imm.to_le_bytes());
        }
        Insn::StoreMemImm8(base, disp, imm) => {
            out.extend_from_slice(&[rex(0, 0, 0, base.hi1()), 0xC6]);
            push_mem_disp32(out, 0, base, disp);
            out.push(imm);
        }
        Insn::JmpRel32(rel) => {
            out.push(0xE9);
            out.extend_from_slice(&rel.to_le_bytes());
        }
        Insn::JccRel32(cc, rel) => {
            out.extend_from_slice(&[0x0F, cc.opcode()]);
            out.extend_from_slice(&rel.to_le_bytes());
        }
        Insn::CallRel32(rel) => {
            out.push(0xE8);
            out.extend_from_slice(&rel.to_le_bytes());
        }
        Insn::LeaRip(dst, rel) => {
            out.extend_from_slice(&[rex(1, dst.hi1(), 0, 0), 0x8D, modrm(0, dst.lo3(), 5)]);
            out.extend_from_slice(&rel.to_le_bytes());
        }
        Insn::Syscall => out.extend_from_slice(&[0x0F, 0x05]),
        Insn::JmpReg(r) => out.extend_from_slice(&[rex(0, 0, 0, r.hi1()), 0xFF, modrm(3, 4, r.lo3())]),
        Insn::CallReg(r) => out.extend_from_slice(&[rex(0, 0, 0, r.hi1()), 0xFF, modrm(3, 2, r.lo3())]),
        Insn::CallMem64(base, disp) => {
            out.extend_from_slice(&[rex(0, 0, 0, base.hi1()), 0xFF]);
            push_mem_disp32(out, 2, base, disp);
        }
        Insn::Ret => out.push(0xC3),
        Insn::PushReg(r) => out.extend_from_slice(&[rex(0, 0, 0, r.hi1()), 0x50 + r.lo3()]),
        Insn::PopReg(r) => out.extend_from_slice(&[rex(0, 0, 0, r.hi1()), 0x58 + r.lo3()]),
    }
}

#[inline]
fn dec_reg(hi: u8, lo: u8) -> Option<Reg> {
    Reg::of_code(((hi & 1) << 3) | (lo & 7))
}

#[inline]
fn dec_i32(bs: &[u8]) -> Option<(i32, usize)> {
    if bs.len() < 4 {
        return None;
    }
    Some((i32::from_le_bytes([bs[0], bs[1], bs[2], bs[3]]), 4))
}

#[inline]
fn dec_u32(bs: &[u8]) -> Option<(u32, usize)> {
    if bs.len() < 4 {
        return None;
    }
    Some((u32::from_le_bytes([bs[0], bs[1], bs[2], bs[3]]), 4))
}

#[inline]
fn dec_u64(bs: &[u8]) -> Option<(u64, usize)> {
    if bs.len() < 8 {
        return None;
    }
    Some((
        u64::from_le_bytes([bs[0], bs[1], bs[2], bs[3], bs[4], bs[5], bs[6], bs[7]]),
        8,
    ))
}

enum DecMem {
    BaseDisp(Reg, i32),
    Sib(Reg, Reg, u8, i32),
}

#[inline]
fn dec_mem_operand(rx_x: u8, rx_b: u8, bs: &[u8]) -> Option<(u8, DecMem, usize)> {
    let m = *bs.first()?;
    let md = (m >> 6) & 3;
    if md == 3 {
        return None;
    }
    let reg_f = (m >> 3) & 7;
    let rm_f = m & 7;
    if rm_f == 4 {
        let sib = *bs.get(1)?;
        let scale = (sib >> 6) & 3;
        let idx_f = (sib >> 3) & 7;
        let base_f = sib & 7;
        if rx_x == 0 && idx_f == 4 {
            // No-index SIB (`[rsp/r12 + disp]`): canonical scale=0, base_f=4
            if sib != 0x24 {
                return None;
            }
            let base = dec_reg(rx_b, 4)?;
            match md {
                0 => Some((reg_f, DecMem::BaseDisp(base, 0), 2)),
                1 => {
                    let d = (*bs.get(2)? as i8) as i32;
                    Some((reg_f, DecMem::BaseDisp(base, d), 3))
                }
                2 => {
                    let (disp, _) = dec_i32(&bs[2..])?;
                    Some((reg_f, DecMem::BaseDisp(base, disp), 6))
                }
                _ => None,
            }
        } else {
            if md == 0 && base_f == 5 {
                return None;
            }
            let base = dec_reg(rx_b, base_f)?;
            let idx = dec_reg(rx_x, idx_f)?;
            match md {
                0 => Some((reg_f, DecMem::Sib(base, idx, scale, 0), 2)),
                1 => {
                    let d = (*bs.get(2)? as i8) as i32;
                    Some((reg_f, DecMem::Sib(base, idx, scale, d), 3))
                }
                2 => {
                    let (disp, _) = dec_i32(&bs[2..])?;
                    Some((reg_f, DecMem::Sib(base, idx, scale, disp), 6))
                }
                _ => None,
            }
        }
    } else {
        if rx_x != 0 {
            return None;
        }
        let base = dec_reg(rx_b, rm_f)?;
        match md {
            0 if rm_f != 5 => Some((reg_f, DecMem::BaseDisp(base, 0), 1)),
            1 => {
                let d = (*bs.get(1)? as i8) as i32;
                Some((reg_f, DecMem::BaseDisp(base, d), 2))
            }
            2 => {
                let (disp, _) = dec_i32(&bs[1..])?;
                Some((reg_f, DecMem::BaseDisp(base, disp), 5))
            }
            _ => None,
        }
    }
}

#[inline]
fn dec_mem_disp32(rx_b: u8, bs: &[u8]) -> Option<(u8, Reg, i32, usize)> {
    let (reg_f, mem, n) = dec_mem_operand(0, rx_b, bs)?;
    match mem {
        DecMem::BaseDisp(base, disp) => Some((reg_f, base, disp, n)),
        DecMem::Sib(..) => None,
    }
}

/// Exact inverse decoder matching `LeanSvmJit.X64.decodeInsn`. Returns `(insn, byte_len)`.
pub fn decode_insn(bs: &[u8]) -> Option<(Insn, usize)> {
    let b0 = *bs.first()?;
    match b0 {
        0xC3 => return Some((Insn::Ret, 1)),
        0x99 => return Some((Insn::Cdq, 1)),
        0xE8 => {
            let (rel, n) = dec_i32(&bs[1..])?;
            return Some((Insn::CallRel32(rel), 1 + n));
        }
        0xE9 => {
            let (rel, n) = dec_i32(&bs[1..])?;
            return Some((Insn::JmpRel32(rel), 1 + n));
        }
        0xEB => {
            let rel = (*bs.get(1)? as i8) as i32;
            return Some((Insn::JmpRel32(rel), 2));
        }
        0x50..=0x57 => {
            return Some((Insn::PushReg(dec_reg(0, b0 - 0x50)?), 1));
        }
        0x58..=0x5F => {
            return Some((Insn::PopReg(dec_reg(0, b0 - 0x58)?), 1));
        }
        0xB8..=0xBF => {
            let (imm, n) = dec_u32(&bs[1..])?;
            return Some((Insn::MovImm32(dec_reg(0, b0 - 0xB8)?, imm), 1 + n));
        }
        0x31 => {
            let m = *bs.get(1)?;
            if ((m >> 6) & 3) != 3 {
                return None;
            }
            let d = dec_reg(0, m & 7)?;
            let s = dec_reg(0, (m >> 3) & 7)?;
            return Some((Insn::XorRR32(d, s), 2));
        }
        0x85 => {
            let m = *bs.get(1)?;
            if ((m >> 6) & 3) != 3 {
                return None;
            }
            let d = dec_reg(0, m & 7)?;
            let s = dec_reg(0, (m >> 3) & 7)?;
            return Some((Insn::TestRR32(d, s), 2));
        }
        0xC6 => {
            let (rf, base, disp, n) = dec_mem_disp32(0, &bs[1..])?;
            if rf != 0 {
                return None;
            }
            let imm = *bs.get(1 + n)?;
            return Some((Insn::StoreMemImm8(base, disp, imm), 2 + n));
        }
        0xC7 => {
            let (rf, base, disp, n) = dec_mem_disp32(0, &bs[1..])?;
            if rf != 0 {
                return None;
            }
            let (imm, n2) = dec_i32(&bs[1 + n..])?;
            return Some((Insn::StoreMemImm32(base, disp, imm), 1 + n + n2));
        }
        0x70..=0x7F => {
            let cc = Cond::of_opcode(0x80 | (b0 & 0x0F))?;
            let rel = (*bs.get(1)? as i8) as i32;
            return Some((Insn::JccRel32(cc, rel), 2));
        }
        0x0F => {
            let b1 = *bs.get(1)?;
            if b1 == 0x05 {
                return Some((Insn::Syscall, 2));
            }
            if b1 == 0xB6 {
                let (rf, mem, n) = dec_mem_operand(0, 0, &bs[2..])?;
                let d = dec_reg(0, rf)?;
                return match mem {
                    DecMem::BaseDisp(base, disp) => Some((Insn::Load8z(d, base, disp), 2 + n)),
                    DecMem::Sib(base, idx, 0, disp) => Some((Insn::LoadSib8z(d, base, idx, disp), 2 + n)),
                    _ => None,
                };
            }
            if b1 == 0xB7 {
                let (rf, mem, n) = dec_mem_operand(0, 0, &bs[2..])?;
                let d = dec_reg(0, rf)?;
                return match mem {
                    DecMem::BaseDisp(base, disp) => Some((Insn::Load16z(d, base, disp), 2 + n)),
                    DecMem::Sib(base, idx, 0, disp) => Some((Insn::LoadSib16z(d, base, idx, disp), 2 + n)),
                    _ => None,
                };
            }
            let cc = Cond::of_opcode(b1)?;
            let (rel, n) = dec_i32(&bs[2..])?;
            return Some((Insn::JccRel32(cc, rel), 2 + n));
        }
        0x66 => {
            let b1 = *bs.get(1)?;
            if b1 == 0x89 {
                let (reg_f, mem, n) = dec_mem_operand(0, 0, &bs[2..])?;
                let src = dec_reg(0, reg_f)?;
                let insn = match mem {
                    DecMem::BaseDisp(base, disp) => Insn::Store16(base, src, disp),
                    DecMem::Sib(base, idx, 0, disp) => Insn::StoreSib16(base, idx, disp, src),
                    _ => return None,
                };
                return Some((insn, 2 + n));
            }
            if b1 == 0xC7 {
                let (rf, base, disp, n) = dec_mem_disp32(0, &bs[2..])?;
                if rf != 0 {
                    return None;
                }
                let lo = *bs.get(2 + n)?;
                let hi = *bs.get(3 + n)?;
                let imm = u16::from_le_bytes([lo, hi]);
                return Some((Insn::StoreMemImm16(base, disp, imm), 4 + n));
            }
            let rx = b1;
            let opc = *bs.get(2)?;
            if (rx & 0xF0) != 0x40 {
                return None;
            }
            let (rx_w, rx_r, rx_x, rx_b) = ((rx >> 3) & 1, (rx >> 2) & 1, (rx >> 1) & 1, rx & 1);
            if rx_w != 0 {
                return None;
            }
            if opc == 0xC1 {
                if rx_x != 0 {
                    return None;
                }
                let m = *bs.get(3)?;
                let imm = *bs.get(4)?;
                if rx_r != 0 || ((m >> 6) & 3) != 3 || ((m >> 3) & 7) != 0 {
                    return None;
                }
                return Some((Insn::Rol16Imm(dec_reg(rx_b, m & 7)?, imm), 5));
            } else if opc == 0x89 {
                let (reg_f, mem, n) = dec_mem_operand(rx_x, rx_b, &bs[3..])?;
                let src = dec_reg(rx_r, reg_f)?;
                let insn = match mem {
                    DecMem::BaseDisp(base, disp) => Insn::Store16(base, src, disp),
                    DecMem::Sib(base, idx, 0, disp) => Insn::StoreSib16(base, idx, disp, src),
                    _ => return None,
                };
                return Some((insn, 3 + n));
            } else if opc == 0xC7 && rx_r == 0 && rx_x == 0 {
                let (rf, base, disp, n) = dec_mem_disp32(rx_b, &bs[3..])?;
                if rf != 0 {
                    return None;
                }
                let lo = *bs.get(3 + n)?;
                let hi = *bs.get(4 + n)?;
                let imm = u16::from_le_bytes([lo, hi]);
                return Some((Insn::StoreMemImm16(base, disp, imm), 5 + n));
            }
            return None;
        }
        _ => {}
    }
    // Pass 40A: Support REX-elided 32-bit/8-bit/indirect-call encodings (`rx = 0x40`, `p = 0`)
    // alongside REX-prefixed encodings (`0x40..=0x4F`, `p = 1`).
    let has_rex = (b0 & 0xF0) == 0x40;
    let (rx, p, opc) = if has_rex {
        (b0, 1usize, *bs.get(1)?)
    } else if matches!(
        b0,
        0x01 | 0x09 | 0x21 | 0x29 | 0x39 | 0x69 | 0x6B | 0x81 | 0x83 | 0x88 | 0x89 | 0x8B | 0xC1 | 0xD1 | 0xD3 | 0xF7 | 0xFF
    ) {
        (0x40u8, 0usize, b0)
    } else {
        return None;
    };
    let rest = &bs[p + 1..];
    let (rx_w, rx_r, rx_x, rx_b) = ((rx >> 3) & 1, (rx >> 2) & 1, (rx >> 1) & 1, rx & 1);
    if rx_x != 0 && !matches!(opc, 0x03 | 0x0F | 0x2B | 0x39 | 0x88 | 0x89 | 0x8B | 0x8D) {
        return None;
    }
    if has_rex && opc == 0x99 {
        return if rx == 0x48 { Some((Insn::Cqo, 2)) } else { None };
    }
    if has_rex && (0x50..=0x57).contains(&opc) {
        if rx_w != 0 || rx_r != 0 {
            return None;
        }
        return Some((Insn::PushReg(dec_reg(rx_b, opc - 0x50)?), 2));
    }
    if has_rex && (0x58..=0x5F).contains(&opc) {
        if rx_w != 0 || rx_r != 0 {
            return None;
        }
        return Some((Insn::PopReg(dec_reg(rx_b, opc - 0x58)?), 2));
    }
    if has_rex && (0xB8..=0xBF).contains(&opc) {
        if rx_r != 0 {
            return None;
        }
        let dst = dec_reg(rx_b, opc - 0xB8)?;
        return if rx_w == 1 {
            let (imm, n) = dec_u64(rest)?;
            Some((Insn::MovImm64(dst, imm), 2 + n))
        } else {
            let (imm, n) = dec_u32(rest)?;
            Some((Insn::MovImm32(dst, imm), 2 + n))
        };
    }
    match opc {
        0x0F if has_rex => {
            let b2 = *rest.first()?;
            match b2 {
                0x44 if rx_w == 1 && rx_x == 0 => {
                    let m = *rest.get(1)?;
                    if ((m >> 6) & 3) != 3 {
                        return None;
                    }
                    let d = dec_reg(rx_r, (m >> 3) & 7)?;
                    let s = dec_reg(rx_b, m & 7)?;
                    Some((Insn::Cmove64(d, s), 4))
                }
                0xAF if rx_x == 0 => {
                    let m = *rest.get(1)?;
                    if ((m >> 6) & 3) != 3 {
                        return None;
                    }
                    let d = dec_reg(rx_r, (m >> 3) & 7)?;
                    let s = dec_reg(rx_b, m & 7)?;
                    Some((if rx_w == 1 { Insn::ImulRR64(d, s) } else { Insn::ImulRR32(d, s) }, 4))
                }
                0xBD if rx_w == 1 && rx_x == 0 => {
                    let m = *rest.get(1)?;
                    if ((m >> 6) & 3) != 3 {
                        return None;
                    }
                    let d = dec_reg(rx_r, (m >> 3) & 7)?;
                    let s = dec_reg(rx_b, m & 7)?;
                    Some((Insn::Bsr64(d, s), 4))
                }
                0xB6 if rx_w == 0 => {
                    let (rf, mem, n) = dec_mem_operand(rx_x, rx_b, &rest[1..])?;
                    let d = dec_reg(rx_r, rf)?;
                    match mem {
                        DecMem::BaseDisp(base, disp) => Some((Insn::Load8z(d, base, disp), 3 + n)),
                        DecMem::Sib(base, idx, 0, disp) => Some((Insn::LoadSib8z(d, base, idx, disp), 3 + n)),
                        _ => None,
                    }
                }
                0xB7 if rx_w == 0 => {
                    let (rf, mem, n) = dec_mem_operand(rx_x, rx_b, &rest[1..])?;
                    let d = dec_reg(rx_r, rf)?;
                    match mem {
                        DecMem::BaseDisp(base, disp) => Some((Insn::Load16z(d, base, disp), 3 + n)),
                        DecMem::Sib(base, idx, 0, disp) => Some((Insn::LoadSib16z(d, base, idx, disp), 3 + n)),
                        _ => None,
                    }
                }
                0xC8..=0xCF if rx_r == 0 && rx_x == 0 => {
                    let d = dec_reg(rx_b, b2 - 0xC8)?;
                    Some((if rx_w == 1 { Insn::Bswap64(d) } else { Insn::Bswap32(d) }, 3))
                }
                _ => None,
            }
        }
        0x69 => {
            let m = *rest.first()?;
            if ((m >> 6) & 3) != 3 {
                return None;
            }
            let d = dec_reg(rx_r, (m >> 3) & 7)?;
            let s = dec_reg(rx_b, m & 7)?;
            let (imm, n) = dec_i32(&rest[1..])?;
            Some((if rx_w == 1 { Insn::ImulImm64(d, s, imm) } else { Insn::ImulImm32(d, s, imm) }, p + 2 + n))
        }
        0x6B => {
            let m = *rest.first()?;
            if ((m >> 6) & 3) != 3 {
                return None;
            }
            let d = dec_reg(rx_r, (m >> 3) & 7)?;
            let s = dec_reg(rx_b, m & 7)?;
            let imm = (*rest.get(1)? as i8) as i32;
            Some((if rx_w == 1 { Insn::ImulImm64(d, s, imm) } else { Insn::ImulImm32(d, s, imm) }, p + 3))
        }
        0x8B => {
            let (rf, mem, n) = dec_mem_operand(rx_x, rx_b, rest)?;
            let d = dec_reg(rx_r, rf)?;
            match mem {
                DecMem::BaseDisp(base, disp) => {
                    Some((if rx_w == 1 { Insn::Load64(d, base, disp) } else { Insn::Load32(d, base, disp) }, p + 1 + n))
                }
                DecMem::Sib(base, idx, 0, disp) => {
                    Some((if rx_w == 1 { Insn::LoadSib64(d, base, idx, disp) } else { Insn::LoadSib32(d, base, idx, disp) }, p + 1 + n))
                }
                _ => None,
            }
        }
        0x8D if has_rex && rx_w == 1 => {
            let m = *rest.first()?;
            if rx_x == 0 && rx_b == 0 && ((m >> 6) & 3) == 0 && (m & 7) == 5 {
                let d = dec_reg(rx_r, (m >> 3) & 7)?;
                let (rel, n) = dec_i32(&rest[1..])?;
                return Some((Insn::LeaRip(d, rel), 3 + n));
            }
            let (rf, mem, n) = dec_mem_operand(rx_x, rx_b, rest)?;
            let d = dec_reg(rx_r, rf)?;
            match mem {
                DecMem::BaseDisp(base, disp) => Some((Insn::LeaDisp64(d, base, disp), 2 + n)),
                DecMem::Sib(base, idx, scale, disp) => Some((Insn::LeaSib64(d, base, idx, scale, disp), 2 + n)),
            }
        }
        0x88 if rx_w == 0 => {
            let (rf, mem, n) = dec_mem_operand(rx_x, rx_b, rest)?;
            // Without REX, `reg=4..7` means AH/CH/DH/BH (not SPL/BPL/SIL/DIL)!
            if !has_rex && rf >= 4 {
                return None;
            }
            let s = dec_reg(rx_r, rf)?;
            match mem {
                DecMem::BaseDisp(base, disp) => Some((Insn::Store8(base, s, disp), p + 1 + n)),
                DecMem::Sib(base, idx, 0, disp) => Some((Insn::StoreSib8(base, idx, disp, s), p + 1 + n)),
                _ => None,
            }
        }
        0xC6 if has_rex && rx_w == 0 && rx_r == 0 => {
            let (rf, base, disp, n) = dec_mem_disp32(rx_b, rest)?;
            if rf != 0 {
                return None;
            }
            let imm = *rest.get(n)?;
            Some((Insn::StoreMemImm8(base, disp, imm), 3 + n))
        }
        0xC7 if has_rex && rx_r == 0 => {
            let m = *rest.first()?;
            if rx_w == 1 && rx_x == 0 && ((m >> 6) & 3) == 3 && ((m >> 3) & 7) == 0 {
                let d = dec_reg(rx_b, m & 7)?;
                let (imm, n2) = dec_i32(&rest[1..])?;
                return Some((Insn::MovImm64(d, imm as i64 as u64), 3 + n2));
            }
            let (rf, base, disp, n) = dec_mem_disp32(rx_b, rest)?;
            if rf != 0 {
                return None;
            }
            let (imm, n2) = dec_i32(&rest[n..])?;
            Some((
                if rx_w == 1 {
                    Insn::StoreMemImm64(base, disp, imm)
                } else {
                    Insn::StoreMemImm32(base, disp, imm)
                },
                2 + n + n2,
            ))
        }
        0x89 => {
            let m = *rest.first()?;
            if ((m >> 6) & 3) == 3 {
                if rx_x != 0 {
                    return None;
                }
                let d = dec_reg(rx_b, m & 7)?;
                let s = dec_reg(rx_r, (m >> 3) & 7)?;
                Some((if rx_w == 1 { Insn::MovRR64(d, s) } else { Insn::MovRR32(d, s) }, p + 2))
            } else {
                let (rf, mem, n) = dec_mem_operand(rx_x, rx_b, rest)?;
                let s = dec_reg(rx_r, rf)?;
                match mem {
                    DecMem::BaseDisp(base, disp) => {
                        Some((if rx_w == 1 { Insn::Store64(base, s, disp) } else { Insn::Store32(base, s, disp) }, p + 1 + n))
                    }
                    DecMem::Sib(base, idx, 0, disp) => {
                        Some((if rx_w == 1 { Insn::StoreSib64(base, idx, disp, s) } else { Insn::StoreSib32(base, idx, disp, s) }, p + 1 + n))
                    }
                    _ => None,
                }
            }
        }
        0x81 => {
            if rx_r != 0 {
                return None;
            }
            let m = *rest.first()?;
            if ((m >> 6) & 3) < 3 {
                let (rf, base, disp, n) = dec_mem_disp32(rx_b, rest)?;
                let (imm, n2) = dec_i32(&rest[n..])?;
                let insn = match (rf, rx_w == 1) {
                    (0, true) => Insn::AddMemImm64(base, disp, imm),
                    (5, true) => Insn::SubMemImm64(base, disp, imm),
                    (5, false) => Insn::SubMemImm32(base, disp, imm),
                    (7, true) => Insn::CmpMemImm64(base, disp, imm),
                    _ => return None,
                };
                Some((insn, p + 1 + n + n2))
            } else {
                let d = dec_reg(rx_b, m & 7)?;
                let (imm, n) = dec_i32(&rest[1..])?;
                let insn = match ((m >> 3) & 7, rx_w == 1) {
                    (0, true) => Insn::AddImm64(d, imm),
                    (0, false) => Insn::AddImm32(d, imm),
                    (1, true) => Insn::OrImm64(d, imm),
                    (1, false) => Insn::OrImm32(d, imm),
                    (4, true) => Insn::AndImm64(d, imm),
                    (4, false) => Insn::AndImm32(d, imm),
                    (5, true) => Insn::SubImm64(d, imm),
                    (5, false) => Insn::SubImm32(d, imm),
                    (6, true) => Insn::XorImm64(d, imm),
                    (6, false) => Insn::XorImm32(d, imm),
                    (7, true) => Insn::CmpImm64(d, imm),
                    (7, false) => Insn::CmpImm32(d, imm),
                    _ => return None,
                };
                Some((insn, p + 2 + n))
            }
        }
        0x83 => {
            if rx_r != 0 {
                return None;
            }
            let m = *rest.first()?;
            if ((m >> 6) & 3) < 3 {
                let (rf, base, disp, n) = dec_mem_disp32(rx_b, rest)?;
                let imm = (*rest.get(n)? as i8) as i32;
                let insn = match (rf, rx_w == 1) {
                    (0, true) => Insn::AddMemImm64(base, disp, imm),
                    (5, true) => Insn::SubMemImm64(base, disp, imm),
                    (5, false) => Insn::SubMemImm32(base, disp, imm),
                    (7, true) => Insn::CmpMemImm64(base, disp, imm),
                    _ => return None,
                };
                Some((insn, p + 2 + n))
            } else {
                let d = dec_reg(rx_b, m & 7)?;
                let imm = (*rest.get(1)? as i8) as i32;
                let insn = match ((m >> 3) & 7, rx_w == 1) {
                    (0, true) => Insn::AddImm64(d, imm),
                    (0, false) => Insn::AddImm32(d, imm),
                    (1, true) => Insn::OrImm64(d, imm),
                    (1, false) => Insn::OrImm32(d, imm),
                    (4, true) => Insn::AndImm64(d, imm),
                    (4, false) => Insn::AndImm32(d, imm),
                    (5, true) => Insn::SubImm64(d, imm),
                    (5, false) => Insn::SubImm32(d, imm),
                    (6, true) => Insn::XorImm64(d, imm),
                    (6, false) => Insn::XorImm32(d, imm),
                    (7, true) => Insn::CmpImm64(d, imm),
                    (7, false) => Insn::CmpImm32(d, imm),
                    _ => return None,
                };
                Some((insn, p + 3))
            }
        }
        0xF7 => {
            let m = *rest.first()?;
            if rx_r != 0 || ((m >> 6) & 3) != 3 {
                return None;
            }
            let r = dec_reg(rx_b, m & 7)?;
            match ((m >> 3) & 7, rx_w == 1) {
                (0, true) => {
                    let (imm, n) = dec_i32(&rest[1..])?;
                    Some((Insn::TestImm64(r, imm), p + 2 + n))
                }
                (0, false) => {
                    let (imm, n) = dec_i32(&rest[1..])?;
                    Some((Insn::TestImm32(r, imm), p + 2 + n))
                }
                (3, true) => Some((Insn::Neg64(r), p + 2)),
                (3, false) => Some((Insn::Neg32(r), p + 2)),
                (4, true) => Some((Insn::Mul64(r), p + 2)),
                (5, true) => Some((Insn::Imul64(r), p + 2)),
                (6, true) => Some((Insn::Div64(r), p + 2)),
                (6, false) => Some((Insn::Div32(r), p + 2)),
                (7, true) => Some((Insn::Idiv64(r), p + 2)),
                (7, false) => Some((Insn::Idiv32(r), p + 2)),
                _ => None,
            }
        }
        0xC1 => {
            let m = *rest.first()?;
            let imm = *rest.get(1)?;
            if rx_r != 0 || ((m >> 6) & 3) != 3 {
                return None;
            }
            let d = dec_reg(rx_b, m & 7)?;
            let insn = match ((m >> 3) & 7, rx_w == 1) {
                (0, true) => Insn::Rol64Imm(d, imm),
                (0, false) => Insn::Rol32Imm(d, imm),
                (1, true) => Insn::Ror64Imm(d, imm),
                (1, false) => Insn::Ror32Imm(d, imm),
                (4, true) => Insn::ShlImm64(d, imm),
                (4, false) => Insn::ShlImm32(d, imm),
                (5, true) => Insn::ShrImm64(d, imm),
                (5, false) => Insn::ShrImm32(d, imm),
                (7, true) => Insn::SarImm64(d, imm),
                (7, false) => Insn::SarImm32(d, imm),
                _ => return None,
            };
            Some((insn, p + 3))
        }
        0xD1 => {
            let m = *rest.first()?;
            if rx_r != 0 || ((m >> 6) & 3) != 3 {
                return None;
            }
            let d = dec_reg(rx_b, m & 7)?;
            let insn = match ((m >> 3) & 7, rx_w == 1) {
                (0, true) => Insn::Rol64Imm(d, 1),
                (0, false) => Insn::Rol32Imm(d, 1),
                (1, true) => Insn::Ror64Imm(d, 1),
                (1, false) => Insn::Ror32Imm(d, 1),
                (4, true) => Insn::ShlImm64(d, 1),
                (4, false) => Insn::ShlImm32(d, 1),
                (5, true) => Insn::ShrImm64(d, 1),
                (5, false) => Insn::ShrImm32(d, 1),
                (7, true) => Insn::SarImm64(d, 1),
                (7, false) => Insn::SarImm32(d, 1),
                _ => return None,
            };
            Some((insn, p + 2))
        }
        0xD3 => {
            let m = *rest.first()?;
            if rx_r != 0 || ((m >> 6) & 3) != 3 {
                return None;
            }
            let d = dec_reg(rx_b, m & 7)?;
            let insn = match ((m >> 3) & 7, rx_w == 1) {
                (4, true) => Insn::ShlCl64(d),
                (4, false) => Insn::ShlCl32(d),
                (5, true) => Insn::ShrCl64(d),
                (5, false) => Insn::ShrCl32(d),
                (7, true) => Insn::SarCl64(d),
                (7, false) => Insn::SarCl32(d),
                _ => return None,
            };
            Some((insn, p + 2))
        }
        0xFF => {
            let m = *rest.first()?;
            if rx_w != 0 || rx_r != 0 {
                return None;
            }
            if ((m >> 6) & 3) == 3 {
                let r = dec_reg(rx_b, m & 7)?;
                match (m >> 3) & 7 {
                    2 => Some((Insn::CallReg(r), p + 2)),
                    4 => Some((Insn::JmpReg(r), p + 2)),
                    _ => None,
                }
            } else {
                let (rf, mem, n) = dec_mem_operand(rx_x, rx_b, rest)?;
                match (rf, mem) {
                    (2, DecMem::BaseDisp(base, disp)) => Some((Insn::CallMem64(base, disp), p + 1 + n)),
                    _ => None,
                }
            }
        }
        0x63 if has_rex => {
            let m = *rest.first()?;
            if rx_w != 1 {
                return None;
            }
            if ((m >> 6) & 3) == 3 {
                Some((Insn::Movsx64_32(dec_reg(rx_r, (m >> 3) & 7)?, dec_reg(rx_b, m & 7)?), 3))
            } else {
                let (rf, mem, n) = dec_mem_operand(rx_x, rx_b, rest)?;
                let d = dec_reg(rx_r, rf)?;
                match mem {
                    DecMem::BaseDisp(base, disp) => Some((Insn::Load32s(d, base, disp), 2 + n)),
                    _ => None,
                }
            }
        }
        0x03 | 0x2B if has_rex => {
            if rx_w != 1 {
                return None;
            }
            let (rf, mem, n) = dec_mem_operand(rx_x, rx_b, rest)?;
            let d = dec_reg(rx_r, rf)?;
            let insn = match mem {
                DecMem::BaseDisp(base, disp) => {
                    if opc == 0x03 {
                        Insn::AddRegMem64(d, base, disp)
                    } else {
                        Insn::SubRegMem64(d, base, disp)
                    }
                }
                DecMem::Sib(base, idx, 0, disp) => {
                    if opc == 0x03 {
                        Insn::AddRegMemSib64(d, base, idx, disp)
                    } else {
                        Insn::SubRegMemSib64(d, base, idx, disp)
                    }
                }
                DecMem::Sib(base, idx, 3, disp) if opc == 0x03 => {
                    Insn::AddRegMemSib864(d, base, idx, disp)
                }
                _ => return None,
            };
            Some((insn, 2 + n))
        }
        0x01 | 0x09 | 0x21 | 0x29 | 0x31 | 0x39 | 0x85 => {
            let m = *rest.first()?;
            if ((m >> 6) & 3) != 3 {
                if has_rex && rx_w == 1 && (opc == 0x01 || opc == 0x29 || opc == 0x39) {
                    let (rf, mem, n) = dec_mem_operand(rx_x, rx_b, rest)?;
                    let s = dec_reg(rx_r, rf)?;
                    let insn = match (opc, mem) {
                        (0x01, DecMem::BaseDisp(base, disp)) => Insn::AddMemRR64(base, disp, s),
                        (0x29, DecMem::BaseDisp(base, disp)) => Insn::SubMemRR64(base, disp, s),
                        (0x39, DecMem::BaseDisp(base, disp)) => Insn::CmpMemRR64(base, disp, s),
                        (0x39, DecMem::Sib(base, idx, 0, disp)) => {
                            Insn::CmpMemSibRR64(base, idx, disp, s)
                        }
                        (0x39, DecMem::Sib(base, idx, 3, disp)) => {
                            Insn::CmpMemSib8RR64(base, idx, disp, s)
                        }
                        _ => return None,
                    };
                    return Some((insn, 2 + n));
                }
                return None;
            }
            if rx_x != 0 {
                return None;
            }
            let d = dec_reg(rx_b, m & 7)?;
            let s = dec_reg(rx_r, (m >> 3) & 7)?;
            let insn = match (opc, rx_w == 1) {
                (0x01, true) => Insn::AddRR64(d, s),
                (0x01, false) => Insn::AddRR32(d, s),
                (0x09, true) => Insn::OrRR64(d, s),
                (0x09, false) => Insn::OrRR32(d, s),
                (0x21, true) => Insn::AndRR64(d, s),
                (0x21, false) => Insn::AndRR32(d, s),
                (0x29, true) => Insn::SubRR64(d, s),
                (0x29, false) => Insn::SubRR32(d, s),
                (0x31, true) => Insn::XorRR64(d, s),
                (0x31, false) => Insn::XorRR32(d, s),
                (0x39, true) => Insn::CmpRR64(d, s),
                (0x39, false) => Insn::CmpRR32(d, s),
                (0x85, true) => Insn::TestRR64(d, s),
                (0x85, false) => Insn::TestRR32(d, s),
                _ => return None,
            };
            Some((insn, p + 2))
        }
        _ => None,
    }
}

/// Hardware exception error reported by the verified x86-64 machine-code executor.
/// Any trap here would indicate a violation of the formal Lean 4 safety theorems!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareTrap {
    UndefinedOpcode(usize),
    DivideError(usize),
    GeneralProtection(usize, u64),
    StackFault(usize),
    StepLimitExceeded,
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Flags {
    zf: bool,
    sf: bool,
    cf: bool,
    of: bool,
}

impl Flags {
    #[inline]
    pub(crate) fn add64(a: u64, b: u64) -> Self {
        let (r, cf) = a.overflowing_add(b);
        let sa = (a >> 63) != 0;
        let sb = (b >> 63) != 0;
        let sr = (r >> 63) != 0;
        Self {
            zf: r == 0,
            sf: sr,
            cf,
            of: (sa == sb) && (sr != sa),
        }
    }

    #[inline]
    pub(crate) fn add32(a: u32, b: u32) -> Self {
        let (r, cf) = a.overflowing_add(b);
        let sa = (a >> 31) != 0;
        let sb = (b >> 31) != 0;
        let sr = (r >> 31) != 0;
        Self {
            zf: r == 0,
            sf: sr,
            cf,
            of: (sa == sb) && (sr != sa),
        }
    }

    #[inline]
    pub(crate) fn sub64(a: u64, b: u64) -> Self {
        let r = a.wrapping_sub(b);
        let sa = (a >> 63) != 0;
        let sb = (b >> 63) != 0;
        let sr = (r >> 63) != 0;
        Self {
            zf: r == 0,
            sf: sr,
            cf: a < b,
            of: (sa != sb) && (sr != sa),
        }
    }

    #[inline]
    pub(crate) fn sub32(a: u32, b: u32) -> Self {
        let r = a.wrapping_sub(b);
        let sa = (a >> 31) != 0;
        let sb = (b >> 31) != 0;
        let sr = (r >> 31) != 0;
        Self {
            zf: r == 0,
            sf: sr,
            cf: a < b,
            of: (sa != sb) && (sr != sa),
        }
    }

    #[inline]
    pub(crate) fn logic64(r: u64) -> Self {
        Self {
            zf: r == 0,
            sf: (r >> 63) != 0,
            cf: false,
            of: false,
        }
    }

    #[inline]
    pub(crate) fn logic32(r: u32) -> Self {
        Self {
            zf: r == 0,
            sf: (r >> 31) != 0,
            cf: false,
            of: false,
        }
    }

    #[inline]
    pub(crate) fn eval(self, cc: Cond) -> bool {
        match cc {
            Cond::E => self.zf,
            Cond::Ne => !self.zf,
            Cond::B => self.cf,
            Cond::Ae => !self.cf,
            Cond::Be => self.cf || self.zf,
            Cond::A => !self.cf && !self.zf,
            Cond::S => self.sf,
            Cond::Ns => !self.sf,
            Cond::L => self.sf != self.of,
            Cond::Ge => self.sf == self.of,
            Cond::Le => self.zf || (self.sf != self.of),
            Cond::G => !self.zf && (self.sf == self.of),
        }
    }
}

/// Verified x86-64 machine-code executor (executes the **exact emitted x86-64 bytes** directly
/// against live host memory pointers & `JitContext` with explicit `#UD`/`#DE`/`#GP`/`#SS` checks).
///
/// Used automatically on non-`x86_64` hosts (e.g. `aarch64`) and available on `x86_64` for
/// instruction-level audit verification against real hardware execution.
///
/// # Safety
/// `ctx_ptr` must point to a valid, aligned `JitContext` whose region `host_ptr`/`len` slices
/// and `trampoline_ptr` are valid for the duration of the call.
pub unsafe fn exec_x64_bytes(
    code: &[u8],
    ctx_ptr: u64,
    trampoline: unsafe extern "C" fn(u64) -> u32,
) -> Result<(), HardwareTrap> {
    exec_x64_bytes_counted(code, ctx_ptr, trampoline).map(|_| ())
}

/// Exact verified x86-64 machine-code executor returning total dynamic x86-64 instructions executed.
///
/// # Safety
/// Same safety invariants as [`exec_x64_bytes`].
pub unsafe fn exec_x64_bytes_counted(
    code: &[u8],
    ctx_ptr: u64,
    trampoline: unsafe extern "C" fn(u64) -> u32,
) -> Result<u64, HardwareTrap> {
    exec_x64_bytes_profiled(code, ctx_ptr, trampoline, |_, _| {})
}

/// Exact verified x86-64 machine-code executor invoking `on_insn(rip_offset, insn)` for every
/// dynamically executed x86-64 instruction and returning total dynamic instruction count.
///
/// # Safety
/// Same safety invariants as [`exec_x64_bytes`].
pub unsafe fn exec_x64_bytes_profiled<F: FnMut(usize, Insn)>(
    code: &[u8],
    ctx_ptr: u64,
    trampoline: unsafe extern "C" fn(u64) -> u32,
    on_insn: F,
) -> Result<u64, HardwareTrap> {
    exec_x64_raw_inner(code.as_ptr(), code.len(), ctx_ptr, 0, trampoline, None, on_insn)
}

/// Verified x86-64 machine-code executor for simulated `DualMappedLazyArena` execution on
/// non-`x86_64` hosts: passes `(ctx_ptr, body_addr)` in `(rdi, rsi)` and dispatches `CallReg`
/// to either `compile_cb(rdi, rsi)` or `trampoline(rdi)` without aliasing the mutable arena tail.
///
/// # Safety
/// `code_ptr..code_ptr+code_len` must remain a live allocation for the entire call, and
/// `ctx_ptr`/`trampoline`/`compile_cb` must obey the same invariants as [`exec_x64_bytes`].
pub unsafe fn exec_x64_lazy_arena(
    code_ptr: *const u8,
    code_len: usize,
    ctx_ptr: u64,
    body_addr: u64,
    trampoline: unsafe extern "C" fn(u64) -> u32,
    compile_cb: Option<unsafe extern "C" fn(u64, u64) -> u64>,
) -> Result<u64, HardwareTrap> {
    exec_x64_raw_inner(code_ptr, code_len, ctx_ptr, body_addr, trampoline, compile_cb, |_, _| {})
}

/// Profiled variant of [`exec_x64_lazy_arena`] invoking `on_insn(offset, insn)` on every
/// executed x86-64 instruction inside a `LazySbpfArena`.
pub unsafe fn exec_x64_lazy_arena_profiled<F: FnMut(usize, Insn)>(
    code_ptr: *const u8,
    code_len: usize,
    ctx_ptr: u64,
    body_addr: u64,
    trampoline: unsafe extern "C" fn(u64) -> u32,
    compile_cb: Option<unsafe extern "C" fn(u64, u64) -> u64>,
    on_insn: F,
) -> Result<u64, HardwareTrap> {
    exec_x64_raw_inner(code_ptr, code_len, ctx_ptr, body_addr, trampoline, compile_cb, on_insn)
}

unsafe fn exec_x64_raw_inner<F: FnMut(usize, Insn)>(
    code_ptr: *const u8,
    code_len: usize,
    ctx_ptr: u64,
    init_rsi: u64,
    trampoline: unsafe extern "C" fn(u64) -> u32,
    compile_cb: Option<unsafe extern "C" fn(u64, u64) -> u64>,
    mut on_insn: F,
) -> Result<u64, HardwareTrap> {
    const SENTINEL_RET: u64 = 0xDEAD_BEEF_CAFE_0000;
    let code_base = code_ptr as u64;
    let code_end = code_base + code_len as u64;

    #[repr(align(16))]
    struct AlignedHostStack([u64; 1024]);
    let mut host_stack_buf = AlignedHostStack([0u64; 1024]);
    let host_stack = &mut host_stack_buf.0;
    let init_sp_idx: usize = 1023;
    host_stack[init_sp_idx] = SENTINEL_RET;
    let stack_base = host_stack.as_ptr() as u64;
    let stack_end = stack_base + (host_stack.len() * 8) as u64;

    let mut regs = [0u64; 16];
    regs[Reg::Rdi as usize] = ctx_ptr;
    regs[Reg::Rsi as usize] = init_rsi;
    regs[Reg::Rsp as usize] = stack_base + (init_sp_idx * 8) as u64;
    let mut flags = Flags::default();
    let mut rip: usize = 0;
    let mut steps: u64 = 0;

    // Helper: read/write live host memory with exact width.
    let read_host = |addr: u64, w: usize, pc: usize| -> Result<u64, HardwareTrap> {
        if addr == 0 {
            return Err(HardwareTrap::GeneralProtection(pc, addr));
        }
        let ptr = addr as *const u8;
        let val = match w {
            1 => *ptr as u64,
            2 => u16::from_le_bytes([*ptr, *ptr.add(1)]) as u64,
            4 => u32::from_le_bytes([*ptr, *ptr.add(1), *ptr.add(2), *ptr.add(3)]) as u64,
            8 => u64::from_le_bytes([
                *ptr, *ptr.add(1), *ptr.add(2), *ptr.add(3),
                *ptr.add(4), *ptr.add(5), *ptr.add(6), *ptr.add(7),
            ]),
            _ => unreachable!(),
        };
        Ok(val)
    };
    let write_host = |addr: u64, val: u64, w: usize, pc: usize| -> Result<(), HardwareTrap> {
        if addr == 0 {
            return Err(HardwareTrap::GeneralProtection(pc, addr));
        }
        let ptr = addr as *mut u8;
        match w {
            1 => *ptr = val as u8,
            2 => {
                let b = (val as u16).to_le_bytes();
                ptr.copy_from_nonoverlapping(b.as_ptr(), 2);
            }
            4 => {
                let b = (val as u32).to_le_bytes();
                ptr.copy_from_nonoverlapping(b.as_ptr(), 4);
            }
            8 => {
                let b = val.to_le_bytes();
                ptr.copy_from_nonoverlapping(b.as_ptr(), 8);
            }
            _ => unreachable!(),
        }
        Ok(())
    };

    loop {
        if rip >= code_len {
            return Err(HardwareTrap::UndefinedOpcode(rip));
        }
        let avail = (code_len - rip).min(16);
        let mut insn_buf = [0u8; 16];
        std::ptr::copy_nonoverlapping(code_ptr.add(rip), insn_buf.as_mut_ptr(), avail);
        let (insn, ilen) = decode_insn(&insn_buf[..avail]).ok_or(HardwareTrap::UndefinedOpcode(rip))?;
        on_insn(rip, insn);
        steps = steps.wrapping_add(1);
        let next_rip = rip + ilen;
        let pc = rip;
        rip = next_rip;

        match insn {
            Insn::MovRR64(d, s) => regs[d as usize] = regs[s as usize],
            Insn::MovRR32(d, s) => regs[d as usize] = (regs[s as usize] as u32) as u64,
            Insn::MovImm64(d, imm) => regs[d as usize] = imm,
            Insn::MovImm32(d, imm) => regs[d as usize] = imm as u64,
            Insn::Movsx64_32(d, s) => regs[d as usize] = (regs[s as usize] as i32 as i64) as u64,
            Insn::AddRR64(d, s) => {
                let (a, b) = (regs[d as usize], regs[s as usize]);
                flags = Flags::add64(a, b);
                regs[d as usize] = a.wrapping_add(b);
            }
            Insn::AddRR32(d, s) => {
                let (a, b) = (regs[d as usize] as u32, regs[s as usize] as u32);
                flags = Flags::add32(a, b);
                regs[d as usize] = a.wrapping_add(b) as u64;
            }
            Insn::AddImm64(d, imm) => {
                let (a, b) = (regs[d as usize], imm as i64 as u64);
                flags = Flags::add64(a, b);
                regs[d as usize] = a.wrapping_add(b);
            }
            Insn::AddImm32(d, imm) => {
                let (a, b) = (regs[d as usize] as u32, imm as u32);
                flags = Flags::add32(a, b);
                regs[d as usize] = a.wrapping_add(b) as u64;
            }
            Insn::SubRR64(d, s) => {
                let (a, b) = (regs[d as usize], regs[s as usize]);
                flags = Flags::sub64(a, b);
                regs[d as usize] = a.wrapping_sub(b);
            }
            Insn::SubRR32(d, s) => {
                let (a, b) = (regs[d as usize] as u32, regs[s as usize] as u32);
                flags = Flags::sub32(a, b);
                regs[d as usize] = a.wrapping_sub(b) as u64;
            }
            Insn::SubImm64(d, imm) => {
                let (a, b) = (regs[d as usize], imm as i64 as u64);
                flags = Flags::sub64(a, b);
                regs[d as usize] = a.wrapping_sub(b);
            }
            Insn::SubImm32(d, imm) => {
                let (a, b) = (regs[d as usize] as u32, imm as u32);
                flags = Flags::sub32(a, b);
                regs[d as usize] = a.wrapping_sub(b) as u64;
            }
            Insn::AndRR64(d, s) => {
                let r = regs[d as usize] & regs[s as usize];
                flags = Flags::logic64(r);
                regs[d as usize] = r;
            }
            Insn::AndRR32(d, s) => {
                let r = (regs[d as usize] as u32) & (regs[s as usize] as u32);
                flags = Flags::logic32(r);
                regs[d as usize] = r as u64;
            }
            Insn::AndImm64(d, imm) => {
                let r = regs[d as usize] & (imm as i64 as u64);
                flags = Flags::logic64(r);
                regs[d as usize] = r;
            }
            Insn::AndImm32(d, imm) => {
                let r = (regs[d as usize] as u32) & (imm as u32);
                flags = Flags::logic32(r);
                regs[d as usize] = r as u64;
            }
            Insn::OrRR64(d, s) => {
                let r = regs[d as usize] | regs[s as usize];
                flags = Flags::logic64(r);
                regs[d as usize] = r;
            }
            Insn::OrRR32(d, s) => {
                let r = (regs[d as usize] as u32) | (regs[s as usize] as u32);
                flags = Flags::logic32(r);
                regs[d as usize] = r as u64;
            }
            Insn::OrImm64(d, imm) => {
                let r = regs[d as usize] | (imm as i64 as u64);
                flags = Flags::logic64(r);
                regs[d as usize] = r;
            }
            Insn::OrImm32(d, imm) => {
                let r = (regs[d as usize] as u32) | (imm as u32);
                flags = Flags::logic32(r);
                regs[d as usize] = r as u64;
            }
            Insn::XorRR64(d, s) => {
                let r = regs[d as usize] ^ regs[s as usize];
                flags = Flags::logic64(r);
                regs[d as usize] = r;
            }
            Insn::XorRR32(d, s) => {
                let r = (regs[d as usize] as u32) ^ (regs[s as usize] as u32);
                flags = Flags::logic32(r);
                regs[d as usize] = r as u64;
            }
            Insn::XorImm64(d, imm) => {
                let r = regs[d as usize] ^ (imm as i64 as u64);
                flags = Flags::logic64(r);
                regs[d as usize] = r;
            }
            Insn::XorImm32(d, imm) => {
                let r = (regs[d as usize] as u32) ^ (imm as u32);
                flags = Flags::logic32(r);
                regs[d as usize] = r as u64;
            }
            Insn::Neg64(d) => {
                let a = regs[d as usize];
                flags = Flags::sub64(0, a);
                regs[d as usize] = 0u64.wrapping_sub(a);
            }
            Insn::Neg32(d) => {
                let a = regs[d as usize] as u32;
                flags = Flags::sub32(0, a);
                regs[d as usize] = 0u32.wrapping_sub(a) as u64;
            }
            Insn::ImulRR64(d, s) => regs[d as usize] = regs[d as usize].wrapping_mul(regs[s as usize]),
            Insn::ImulRR32(d, s) => regs[d as usize] = (regs[d as usize] as u32).wrapping_mul(regs[s as usize] as u32) as u64,
            Insn::Bsr64(d, s) => {
                let v = regs[s as usize];
                if v == 0 {
                    flags.zf = true;
                } else {
                    flags.zf = false;
                    regs[d as usize] = (63 - v.leading_zeros()) as u64;
                }
            }
            Insn::Cmove64(d, s) => {
                if flags.zf {
                    regs[d as usize] = regs[s as usize];
                }
            }
            Insn::ImulImm64(d, s, imm) => regs[d as usize] = regs[s as usize].wrapping_mul(imm as i64 as u64),
            Insn::ImulImm32(d, s, imm) => regs[d as usize] = (regs[s as usize] as u32).wrapping_mul(imm as u32) as u64,
            Insn::Mul64(s) => {
                let prod = (regs[Reg::Rax as usize] as u128) * (regs[s as usize] as u128);
                regs[Reg::Rax as usize] = prod as u64;
                regs[Reg::Rdx as usize] = (prod >> 64) as u64;
            }
            Insn::Imul64(s) => {
                let prod = (regs[Reg::Rax as usize] as i64 as i128) * (regs[s as usize] as i64 as i128);
                regs[Reg::Rax as usize] = prod as u64;
                regs[Reg::Rdx as usize] = (prod >> 64) as u64;
            }
            Insn::Div64(s) => {
                let d = regs[s as usize];
                if d == 0 {
                    return Err(HardwareTrap::DivideError(pc));
                }
                let num = ((regs[Reg::Rdx as usize] as u128) << 64) | (regs[Reg::Rax as usize] as u128);
                let q = num / (d as u128);
                if q > u64::MAX as u128 {
                    return Err(HardwareTrap::DivideError(pc));
                }
                regs[Reg::Rax as usize] = q as u64;
                regs[Reg::Rdx as usize] = (num % (d as u128)) as u64;
            }
            Insn::Idiv64(s) => {
                let d = regs[s as usize] as i64 as i128;
                if d == 0 {
                    return Err(HardwareTrap::DivideError(pc));
                }
                let num = ((regs[Reg::Rdx as usize] as i64 as i128) << 64) | (regs[Reg::Rax as usize] as u128 as i128);
                let q = num / d;
                if q < i64::MIN as i128 || q > i64::MAX as i128 {
                    return Err(HardwareTrap::DivideError(pc));
                }
                regs[Reg::Rax as usize] = (q as i64) as u64;
                regs[Reg::Rdx as usize] = ((num % d) as i64) as u64;
            }
            Insn::Div32(s) => {
                let d = regs[s as usize] as u32;
                if d == 0 {
                    return Err(HardwareTrap::DivideError(pc));
                }
                let num = (((regs[Reg::Rdx as usize] as u32) as u64) << 32) | ((regs[Reg::Rax as usize] as u32) as u64);
                let q = num / (d as u64);
                if q > u32::MAX as u64 {
                    return Err(HardwareTrap::DivideError(pc));
                }
                regs[Reg::Rax as usize] = q;
                regs[Reg::Rdx as usize] = num % (d as u64);
            }
            Insn::Idiv32(s) => {
                let d = regs[s as usize] as i32 as i64;
                if d == 0 {
                    return Err(HardwareTrap::DivideError(pc));
                }
                let num = (((regs[Reg::Rdx as usize] as i32) as i64) << 32) | ((regs[Reg::Rax as usize] as u32) as i64);
                let q = num / d;
                if q < i32::MIN as i64 || q > i32::MAX as i64 {
                    return Err(HardwareTrap::DivideError(pc));
                }
                regs[Reg::Rax as usize] = (q as i32 as u32) as u64;
                regs[Reg::Rdx as usize] = ((num % d) as i32 as u32) as u64;
            }
            Insn::Cqo => {
                regs[Reg::Rdx as usize] = if (regs[Reg::Rax as usize] as i64) < 0 { u64::MAX } else { 0 };
            }
            Insn::Cdq => {
                regs[Reg::Rdx as usize] = if (regs[Reg::Rax as usize] as i32) < 0 { u32::MAX as u64 } else { 0 };
            }
            Insn::ShlImm64(d, imm) => {
                let c = (imm & 63) as u32;
                let r = regs[d as usize].wrapping_shl(c);
                regs[d as usize] = r;
                if c != 0 { flags = Flags::logic64(r); }
            }
            Insn::ShrImm64(d, imm) => {
                let c = (imm & 63) as u32;
                let r = regs[d as usize].wrapping_shr(c);
                regs[d as usize] = r;
                if c != 0 { flags = Flags::logic64(r); }
            }
            Insn::SarImm64(d, imm) => {
                let c = (imm & 63) as u32;
                let r = (regs[d as usize] as i64).wrapping_shr(c) as u64;
                regs[d as usize] = r;
                if c != 0 { flags = Flags::logic64(r); }
            }
            Insn::ShlCl64(d) => regs[d as usize] = regs[d as usize].wrapping_shl(regs[Reg::Rcx as usize] as u32),
            Insn::ShrCl64(d) => regs[d as usize] = regs[d as usize].wrapping_shr(regs[Reg::Rcx as usize] as u32),
            Insn::SarCl64(d) => regs[d as usize] = (regs[d as usize] as i64).wrapping_shr(regs[Reg::Rcx as usize] as u32) as u64,
            Insn::ShlImm32(d, imm) => {
                let c = (imm & 31) as u32;
                let r = (regs[d as usize] as u32).wrapping_shl(c);
                regs[d as usize] = r as u64;
                if c != 0 { flags = Flags::logic32(r); }
            }
            Insn::ShrImm32(d, imm) => {
                let c = (imm & 31) as u32;
                let r = (regs[d as usize] as u32).wrapping_shr(c);
                regs[d as usize] = r as u64;
                if c != 0 { flags = Flags::logic32(r); }
            }
            Insn::SarImm32(d, imm) => {
                let c = (imm & 31) as u32;
                let r = (regs[d as usize] as i32).wrapping_shr(c) as u32;
                regs[d as usize] = r as u64;
                if c != 0 { flags = Flags::logic32(r); }
            }
            Insn::ShlCl32(d) => regs[d as usize] = (regs[d as usize] as u32).wrapping_shl(regs[Reg::Rcx as usize] as u32) as u64,
            Insn::ShrCl32(d) => regs[d as usize] = (regs[d as usize] as u32).wrapping_shr(regs[Reg::Rcx as usize] as u32) as u64,
            Insn::SarCl32(d) => regs[d as usize] = (regs[d as usize] as i32).wrapping_shr(regs[Reg::Rcx as usize] as u32) as u32 as u64,
            Insn::Rol64Imm(d, imm) => {
                regs[d as usize] = regs[d as usize].rotate_left((imm & 63) as u32);
            }
            Insn::Ror64Imm(d, imm) => {
                regs[d as usize] = regs[d as usize].rotate_right((imm & 63) as u32);
            }
            Insn::Rol32Imm(d, imm) => {
                regs[d as usize] = (regs[d as usize] as u32).rotate_left((imm & 31) as u32) as u64;
            }
            Insn::Ror32Imm(d, imm) => {
                regs[d as usize] = (regs[d as usize] as u32).rotate_right((imm & 31) as u32) as u64;
            }
            Insn::Rol16Imm(d, imm) => {
                let lo = (regs[d as usize] as u16).rotate_left(imm as u32);
                regs[d as usize] = (regs[d as usize] & !0xFFFF) | (lo as u64);
            }
            Insn::Bswap32(d) => regs[d as usize] = (regs[d as usize] as u32).swap_bytes() as u64,
            Insn::Bswap64(d) => regs[d as usize] = regs[d as usize].swap_bytes(),
            Insn::CmpRR64(a, b) => flags = Flags::sub64(regs[a as usize], regs[b as usize]),
            Insn::CmpRR32(a, b) => flags = Flags::sub32(regs[a as usize] as u32, regs[b as usize] as u32),
            Insn::CmpImm64(a, imm) => flags = Flags::sub64(regs[a as usize], imm as i64 as u64),
            Insn::CmpImm32(a, imm) => flags = Flags::sub32(regs[a as usize] as u32, imm as u32),
            Insn::TestRR64(a, b) => flags = Flags::logic64(regs[a as usize] & regs[b as usize]),
            Insn::TestRR32(a, b) => flags = Flags::logic32((regs[a as usize] as u32) & (regs[b as usize] as u32)),
            Insn::TestImm64(a, imm) => flags = Flags::logic64(regs[a as usize] & (imm as i64 as u64)),
            Insn::TestImm32(a, imm) => flags = Flags::logic32((regs[a as usize] as u32) & (imm as u32)),
            Insn::Load64(d, b, disp) => regs[d as usize] = read_host(regs[b as usize].wrapping_add(disp as i64 as u64), 8, pc)?,
            Insn::Load32(d, b, disp) => regs[d as usize] = read_host(regs[b as usize].wrapping_add(disp as i64 as u64), 4, pc)?,
            Insn::Load32s(d, b, disp) => {
                let v = read_host(regs[b as usize].wrapping_add(disp as i64 as u64), 4, pc)?;
                regs[d as usize] = (v as u32 as i32 as i64) as u64;
            }
            Insn::Load16z(d, b, disp) => regs[d as usize] = read_host(regs[b as usize].wrapping_add(disp as i64 as u64), 2, pc)?,
            Insn::Load8z(d, b, disp) => regs[d as usize] = read_host(regs[b as usize].wrapping_add(disp as i64 as u64), 1, pc)?,
            Insn::Store64(b, s, disp) => write_host(regs[b as usize].wrapping_add(disp as i64 as u64), regs[s as usize], 8, pc)?,
            Insn::Store32(b, s, disp) => write_host(regs[b as usize].wrapping_add(disp as i64 as u64), regs[s as usize], 4, pc)?,
            Insn::Store16(b, s, disp) => write_host(regs[b as usize].wrapping_add(disp as i64 as u64), regs[s as usize], 2, pc)?,
            Insn::Store8(b, s, disp) => write_host(regs[b as usize].wrapping_add(disp as i64 as u64), regs[s as usize], 1, pc)?,
            Insn::LoadSib64(d, b, idx, disp) => {
                let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                regs[d as usize] = read_host(addr, 8, pc)?;
            }
            Insn::LoadSib32(d, b, idx, disp) => {
                let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                regs[d as usize] = read_host(addr, 4, pc)?;
            }
            Insn::LoadSib16z(d, b, idx, disp) => {
                let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                regs[d as usize] = read_host(addr, 2, pc)?;
            }
            Insn::LoadSib8z(d, b, idx, disp) => {
                let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                regs[d as usize] = read_host(addr, 1, pc)?;
            }
            Insn::StoreSib64(b, idx, disp, s) => {
                let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                write_host(addr, regs[s as usize], 8, pc)?;
            }
            Insn::StoreSib32(b, idx, disp, s) => {
                let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                write_host(addr, regs[s as usize], 4, pc)?;
            }
            Insn::StoreSib16(b, idx, disp, s) => {
                let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                write_host(addr, regs[s as usize], 2, pc)?;
            }
            Insn::StoreSib8(b, idx, disp, s) => {
                let addr = regs[b as usize].wrapping_add(regs[idx as usize]).wrapping_add(disp as i64 as u64);
                write_host(addr, regs[s as usize], 1, pc)?;
            }
            Insn::LeaDisp64(d, b, disp) => {
                regs[d as usize] = regs[b as usize].wrapping_add(disp as i64 as u64);
            }
            Insn::LeaSib64(d, b, idx, scale, disp) => {
                let scaled = regs[idx as usize].wrapping_shl((scale & 3) as u32);
                regs[d as usize] = regs[b as usize].wrapping_add(scaled).wrapping_add(disp as i64 as u64);
            }
            Insn::AddMemImm64(b, disp, imm) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                let old = read_host(addr, 8, pc)?;
                let rhs = imm as i64 as u64;
                flags = Flags::add64(old, rhs);
                write_host(addr, old.wrapping_add(rhs), 8, pc)?;
            }
            Insn::SubMemImm64(b, disp, imm) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                let old = read_host(addr, 8, pc)?;
                let rhs = imm as i64 as u64;
                flags = Flags::sub64(old, rhs);
                write_host(addr, old.wrapping_sub(rhs), 8, pc)?;
            }
            Insn::SubMemImm32(b, disp, imm) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                let old = read_host(addr, 4, pc)? as u32;
                let rhs = imm as u32;
                flags = Flags::sub32(old, rhs);
                write_host(addr, old.wrapping_sub(rhs) as u64, 4, pc)?;
            }
            Insn::AddMemRR64(b, disp, s) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                let old = read_host(addr, 8, pc)?;
                let rhs = regs[s as usize];
                flags = Flags::add64(old, rhs);
                write_host(addr, old.wrapping_add(rhs), 8, pc)?;
            }
            Insn::SubMemRR64(b, disp, s) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                let old = read_host(addr, 8, pc)?;
                let rhs = regs[s as usize];
                flags = Flags::sub64(old, rhs);
                write_host(addr, old.wrapping_sub(rhs), 8, pc)?;
            }
            Insn::CmpMemRR64(b, disp, s) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                let old = read_host(addr, 8, pc)?;
                let rhs = regs[s as usize];
                flags = Flags::sub64(old, rhs);
            }
            Insn::CmpMemImm64(b, disp, imm) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                let old = read_host(addr, 8, pc)?;
                let rhs = imm as i64 as u64;
                flags = Flags::sub64(old, rhs);
            }
            Insn::CmpMemSibRR64(b, idx, disp, s) => {
                let addr = regs[b as usize]
                    .wrapping_add(regs[idx as usize])
                    .wrapping_add(disp as i64 as u64);
                let old = read_host(addr, 8, pc)?;
                let rhs = regs[s as usize];
                flags = Flags::sub64(old, rhs);
            }
            Insn::CmpMemSib8RR64(b, idx, disp, s) => {
                let addr = regs[b as usize]
                    .wrapping_add(regs[idx as usize].wrapping_shl(3))
                    .wrapping_add(disp as i64 as u64);
                let old = read_host(addr, 8, pc)?;
                let rhs = regs[s as usize];
                flags = Flags::sub64(old, rhs);
            }
            Insn::AddRegMem64(d, b, disp) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                let a = regs[d as usize];
                let rhs = read_host(addr, 8, pc)?;
                flags = Flags::add64(a, rhs);
                regs[d as usize] = a.wrapping_add(rhs);
            }
            Insn::AddRegMemSib64(d, b, idx, disp) => {
                let addr = regs[b as usize]
                    .wrapping_add(regs[idx as usize])
                    .wrapping_add(disp as i64 as u64);
                let a = regs[d as usize];
                let rhs = read_host(addr, 8, pc)?;
                flags = Flags::add64(a, rhs);
                regs[d as usize] = a.wrapping_add(rhs);
            }
            Insn::AddRegMemSib864(d, b, idx, disp) => {
                let addr = regs[b as usize]
                    .wrapping_add(regs[idx as usize].wrapping_shl(3))
                    .wrapping_add(disp as i64 as u64);
                let a = regs[d as usize];
                let rhs = read_host(addr, 8, pc)?;
                flags = Flags::add64(a, rhs);
                regs[d as usize] = a.wrapping_add(rhs);
            }
            Insn::SubRegMem64(d, b, disp) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                let a = regs[d as usize];
                let rhs = read_host(addr, 8, pc)?;
                flags = Flags::sub64(a, rhs);
                regs[d as usize] = a.wrapping_sub(rhs);
            }
            Insn::SubRegMemSib64(d, b, idx, disp) => {
                let addr = regs[b as usize]
                    .wrapping_add(regs[idx as usize])
                    .wrapping_add(disp as i64 as u64);
                let a = regs[d as usize];
                let rhs = read_host(addr, 8, pc)?;
                flags = Flags::sub64(a, rhs);
                regs[d as usize] = a.wrapping_sub(rhs);
            }
            Insn::StoreMemImm64(b, disp, imm) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                write_host(addr, imm as i64 as u64, 8, pc)?;
            }
            Insn::StoreMemImm32(b, disp, imm) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                write_host(addr, imm as u32 as u64, 4, pc)?;
            }
            Insn::StoreMemImm16(b, disp, imm) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                write_host(addr, imm as u64, 2, pc)?;
            }
            Insn::StoreMemImm8(b, disp, imm) => {
                let addr = regs[b as usize].wrapping_add(disp as i64 as u64);
                write_host(addr, imm as u64, 1, pc)?;
            }
            Insn::JmpRel32(rel) => {
                rip = ((next_rip as isize) + (rel as isize)) as usize;
            }
            Insn::JccRel32(cc, rel) => {
                if flags.eval(cc) {
                    rip = ((next_rip as isize) + (rel as isize)) as usize;
                }
            }
            Insn::CallRel32(rel) => {
                let new_sp = regs[Reg::Rsp as usize].wrapping_sub(8);
                if new_sp < stack_base || new_sp.wrapping_add(8) > stack_end {
                    return Err(HardwareTrap::StackFault(pc));
                }
                write_host(new_sp, code_base + next_rip as u64, 8, pc)?;
                regs[Reg::Rsp as usize] = new_sp;
                rip = ((next_rip as isize) + (rel as isize)) as usize;
            }
            Insn::LeaRip(dst, rel) => {
                regs[dst as usize] = (code_base + next_rip as u64).wrapping_add(rel as i64 as u64);
            }
            Insn::Syscall => {
                return Err(HardwareTrap::GeneralProtection(pc, regs[Reg::Rax as usize]));
            }
            Insn::JmpReg(r) => {
                let target = regs[r as usize];
                if target < code_base || target >= code_end {
                    return Err(HardwareTrap::GeneralProtection(pc, target));
                }
                rip = (target - code_base) as usize;
            }
            Insn::CallReg(r) => {
                // Verify 16-byte System V stack alignment before calling host trampoline!
                if regs[Reg::Rsp as usize] % 16 != 0 {
                    return Err(HardwareTrap::StackFault(pc));
                }
                if let Some(cb) = compile_cb {
                    if regs[r as usize] == cb as usize as u64 {
                        regs[Reg::Rax as usize] = cb(regs[Reg::Rdi as usize], regs[Reg::Rsi as usize]);
                        continue;
                    }
                }
                let res = trampoline(regs[Reg::Rdi as usize]);
                regs[Reg::Rax as usize] = res as u64;
            }
            Insn::CallMem64(b, disp) => {
                if regs[Reg::Rsp as usize] % 16 != 0 {
                    return Err(HardwareTrap::StackFault(pc));
                }
                let target = read_host(regs[b as usize].wrapping_add(disp as i64 as u64), 8, pc)?;
                if let Some(cb) = compile_cb {
                    if target == cb as usize as u64 {
                        regs[Reg::Rax as usize] = cb(regs[Reg::Rdi as usize], regs[Reg::Rsi as usize]);
                        continue;
                    }
                }
                let res = trampoline(regs[Reg::Rdi as usize]);
                regs[Reg::Rax as usize] = res as u64;
            }
            Insn::Ret => {
                let sp = regs[Reg::Rsp as usize];
                if sp < stack_base || sp.wrapping_add(8) > stack_end {
                    return Err(HardwareTrap::StackFault(pc));
                }
                let ret_addr = read_host(sp, 8, pc)?;
                regs[Reg::Rsp as usize] = sp.wrapping_add(8);
                if ret_addr == SENTINEL_RET {
                    return Ok(steps);
                }
                if ret_addr < code_base || ret_addr >= code_end {
                    return Err(HardwareTrap::GeneralProtection(pc, ret_addr));
                }
                rip = (ret_addr - code_base) as usize;
            }
            Insn::PushReg(r) => {
                let new_sp = regs[Reg::Rsp as usize].wrapping_sub(8);
                if new_sp < stack_base || new_sp.wrapping_add(8) > stack_end {
                    return Err(HardwareTrap::StackFault(pc));
                }
                write_host(new_sp, regs[r as usize], 8, pc)?;
                regs[Reg::Rsp as usize] = new_sp;
            }
            Insn::PopReg(r) => {
                let sp = regs[Reg::Rsp as usize];
                if sp < stack_base || sp.wrapping_add(8) > stack_end {
                    return Err(HardwareTrap::StackFault(pc));
                }
                let val = read_host(sp, 8, pc)?;
                regs[Reg::Rsp as usize] = sp.wrapping_add(8);
                regs[r as usize] = val;
            }
        }
    }
}

/// W^X executable memory page allocator for real native `x86_64` JIT execution (zero `libc` crate!).
/// Allocates `PROT_READ | PROT_WRITE`, copies verified machine code, then flips to `PROT_READ | PROT_EXEC`.
#[cfg(all(target_arch = "x86_64", unix))]
pub struct NativeCodeBuffer {
    ptr: *mut u8,
    len: usize,
    cap: usize,
}

// SAFETY: `NativeCodeBuffer` exclusively owns its `mmap` slab, seals the active pages
// `PROT_READ | PROT_EXEC` before construction returns, never mutates the mapping through `&self`,
// and only demotes/releases the mapping in `Drop::drop(&mut self)` once no references remain.
#[cfg(all(target_arch = "x86_64", unix))]
unsafe impl Send for NativeCodeBuffer {}
#[cfg(all(target_arch = "x86_64", unix))]
unsafe impl Sync for NativeCodeBuffer {}

#[cfg(all(target_arch = "x86_64", unix))]
mod raw_mmap {
    use std::ffi::c_void;
    pub const PROT_READ: i32 = 1;
    pub const PROT_WRITE: i32 = 2;
    pub const PROT_EXEC: i32 = 4;
    pub const MAP_PRIVATE: i32 = 0x02;
    #[cfg(target_os = "linux")]
    pub const MAP_ANONYMOUS: i32 = 0x20;
    #[cfg(target_os = "macos")]
    pub const MAP_ANONYMOUS: i32 = 0x1000;
    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        pub fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        pub fn munmap(addr: *mut c_void, length: usize) -> i32;
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
mod code_pool {
    use std::sync::Mutex;
    use super::raw_mmap;

    const MIN_SHIFT: u32 = 12; // 4 KiB
    const MAX_SHIFT: u32 = 27; // 128 MiB
    const NUM_CLASSES: usize = (MAX_SHIFT - MIN_SHIFT + 1) as usize;
    const SLOTS_PER_CLASS: usize = 8;

    #[derive(Clone, Copy)]
    struct Slab {
        ptr: usize,
        cap: usize,
    }

    static POOL: Mutex<[[Option<Slab>; SLOTS_PER_CLASS]; NUM_CLASSES]> =
        Mutex::new([[None; SLOTS_PER_CLASS]; NUM_CLASSES]);

    #[inline]
    fn size_class(min_bytes: usize) -> Option<(usize, usize)> {
        let cap = min_bytes.max(1 << MIN_SHIFT).next_power_of_two();
        let shift = cap.trailing_zeros();
        if shift < MIN_SHIFT || shift > MAX_SHIFT {
            return None;
        }
        Some(((shift - MIN_SHIFT) as usize, cap))
    }

    /// Acquire a `PROT_READ | PROT_WRITE` (strictly non-executable) anonymous mapping of at least
    /// `min_bytes`. Reuses a pooled slab when available to avoid repeated kernel `mmap`/`munmap`
    /// TLB shootdowns and page-fault storms while maintaining strict `W^X`.
    pub unsafe fn acquire_rw(min_bytes: usize) -> Result<(*mut u8, usize), &'static str> {
        if let Some((idx, cap)) = size_class(min_bytes) {
            if let Ok(mut guard) = POOL.lock() {
                for slot in &mut guard[idx] {
                    if let Some(slab) = slot.take() {
                        return Ok((slab.ptr as *mut u8, slab.cap));
                    }
                }
            }
            let ptr = raw_mmap::mmap(
                std::ptr::null_mut(),
                cap,
                raw_mmap::PROT_READ | raw_mmap::PROT_WRITE,
                raw_mmap::MAP_PRIVATE | raw_mmap::MAP_ANONYMOUS,
                -1,
                0,
            );
            if ptr == raw_mmap::MAP_FAILED {
                return Err("mmap failed");
            }
            Ok((ptr as *mut u8, cap))
        } else {
            let page_size = 4096usize;
            let cap = ((min_bytes.max(page_size) + page_size - 1) / page_size) * page_size;
            let ptr = raw_mmap::mmap(
                std::ptr::null_mut(),
                cap,
                raw_mmap::PROT_READ | raw_mmap::PROT_WRITE,
                raw_mmap::MAP_PRIVATE | raw_mmap::MAP_ANONYMOUS,
                -1,
                0,
            );
            if ptr == raw_mmap::MAP_FAILED {
                return Err("mmap failed");
            }
            Ok((ptr as *mut u8, cap))
        }
    }

    /// Return a slab to the pool (demoting `exec_bytes` from RX back to RW first so idle slabs are
    /// NEVER executable), or `munmap` if all slots for this size class are occupied.
    pub unsafe fn release(ptr: *mut u8, cap: usize, exec_bytes: usize) {
        if let Some((idx, expected_cap)) = size_class(cap) {
            if cap == expected_cap {
                let can_pool = POOL
                    .lock()
                    .map(|g| g[idx].iter().any(Option::is_none))
                    .unwrap_or(false);
                if can_pool {
                    let demote = exec_bytes.min(cap);
                    if demote == 0
                        || raw_mmap::mprotect(
                            ptr as *mut std::ffi::c_void,
                            demote,
                            raw_mmap::PROT_READ | raw_mmap::PROT_WRITE,
                        ) == 0
                    {
                        if let Ok(mut guard) = POOL.lock() {
                            for slot in &mut guard[idx] {
                                if slot.is_none() {
                                    *slot = Some(Slab {
                                        ptr: ptr as usize,
                                        cap,
                                    });
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        }
        raw_mmap::munmap(ptr as *mut std::ffi::c_void, cap);
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
impl NativeCodeBuffer {
    pub fn from_bytes(code: &[u8]) -> Result<Self, &'static str> {
        Self::from_two_slices(code, &[])
    }

    /// Copy `part1` followed by `part2` directly into a strict-W^X executable mapping without
    /// intermediate concatenation. Fills the trailing bytes of the final active page with `0xCC`
    /// (`INT3`) and marks ONLY the active pages `PROT_READ | PROT_EXEC`.
    pub fn from_two_slices(part1: &[u8], part2: &[u8]) -> Result<Self, &'static str> {
        let total_len = part1.len().saturating_add(part2.len());
        let page_size = 4096usize;
        let exec_len = ((total_len.max(1) + page_size - 1) / page_size) * page_size;
        unsafe {
            let (ptr, cap) = code_pool::acquire_rw(exec_len)?;
            if !part1.is_empty() {
                std::ptr::copy_nonoverlapping(part1.as_ptr(), ptr, part1.len());
            }
            if !part2.is_empty() {
                std::ptr::copy_nonoverlapping(part2.as_ptr(), ptr.add(part1.len()), part2.len());
            }
            // Poison any trailing bytes in the final active page with INT3 (`0xCC`) so recycled
            // slabs can never expose stale tail gadgets.
            let tail = exec_len - total_len;
            if tail > 0 {
                std::ptr::write_bytes(ptr.add(total_len), 0xCC, tail);
            }
            if raw_mmap::mprotect(
                ptr as *mut std::ffi::c_void,
                exec_len,
                raw_mmap::PROT_READ | raw_mmap::PROT_EXEC,
            ) != 0
            {
                raw_mmap::munmap(ptr as *mut std::ffi::c_void, cap);
                return Err("mprotect W^X RX failed");
            }
            Ok(Self {
                ptr,
                len: total_len,
                cap,
            })
        }
    }

    #[inline]
    pub fn base_addr(&self) -> u64 {
        self.ptr as u64
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Read-only view of the sealed `PROT_READ | PROT_EXEC` machine code bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    /// Execute the verified native x86-64 code directly on hardware (`extern "C" fn(*mut JitContext)`).
    ///
    /// # Safety
    /// `ctx_ptr` must be a valid `*mut JitContext` satisfying the JIT invariants.
    #[inline]
    pub unsafe fn call(&self, ctx_ptr: *mut u8) {
        let f: unsafe extern "C" fn(*mut u8) = std::mem::transmute(self.ptr);
        f(ctx_ptr);
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
impl Drop for NativeCodeBuffer {
    fn drop(&mut self) {
        let page_size = 4096usize;
        let exec_len = ((self.len.max(1) + page_size - 1) / page_size) * page_size;
        unsafe {
            code_pool::release(self.ptr, self.cap, exec_len);
        }
    }
}

/// Reusable strict-W^X executable bump arena for zero-`mmap`-per-block On-the-Fly lazy JIT.
///
/// Allocates 256 KiB anonymous chunks on demand; when appending a newly compiled basic block,
/// flips ONLY the touched 4 KiB page(s) RW → copies verified machine code → flips back RX.
/// Never maps any page simultaneously writable and executable (`W^X` invariant), and never
/// moves previously emitted blocks so `lazy_body_addrs` pointers remain valid for the arena's
/// lifetime.
#[cfg(all(target_arch = "x86_64", unix))]
struct ArenaChunk {
    ptr: *mut u8,
    used: usize,
    cap: usize,
}

#[cfg(all(target_arch = "x86_64", unix))]
impl Drop for ArenaChunk {
    fn drop(&mut self) {
        unsafe {
            raw_mmap::munmap(self.ptr as *mut std::ffi::c_void, self.cap);
        }
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
pub struct NativeArena {
    chunks: Vec<ArenaChunk>,
}

// SAFETY: `NativeArena` exclusively owns its `mmap` chunks and only mutates them via `&mut self`.
#[cfg(all(target_arch = "x86_64", unix))]
unsafe impl Send for NativeArena {}

#[cfg(all(target_arch = "x86_64", unix))]
impl Default for NativeArena {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
impl NativeArena {
    pub const fn new() -> Self {
        Self { chunks: Vec::new() }
    }

    /// Append verified machine code bytes into the arena (16-byte aligned), preserving strict
    /// `W^X` page protections at all times. Returns the executable entry address.
    pub fn append(&mut self, code: &[u8]) -> Result<u64, &'static str> {
        let page_size = 4096usize;
        let default_chunk = 256 * 1024usize;
        let len = code.len().max(1);

        let need_new = match self.chunks.last() {
            Some(c) => {
                let aligned = (c.used + 15) & !15;
                aligned + len > c.cap
            }
            None => true,
        };
        if need_new {
            let cap = ((len.max(default_chunk) + page_size - 1) / page_size) * page_size;
            unsafe {
                let ptr = raw_mmap::mmap(
                    std::ptr::null_mut(),
                    cap,
                    raw_mmap::PROT_READ | raw_mmap::PROT_EXEC,
                    raw_mmap::MAP_PRIVATE | raw_mmap::MAP_ANONYMOUS,
                    -1,
                    0,
                );
                if ptr == raw_mmap::MAP_FAILED {
                    return Err("mmap arena failed");
                }
                self.chunks.push(ArenaChunk {
                    ptr: ptr as *mut u8,
                    used: 0,
                    cap,
                });
            }
        }

        let chunk = self.chunks.last_mut().unwrap();
        let off = (chunk.used + 15) & !15;
        let page_start = off & !(page_size - 1);
        let page_end = ((off + len) + page_size - 1) & !(page_size - 1);
        let page_span = page_end - page_start;
        unsafe {
            let p_page = chunk.ptr.add(page_start) as *mut std::ffi::c_void;
            if raw_mmap::mprotect(p_page, page_span, raw_mmap::PROT_READ | raw_mmap::PROT_WRITE) != 0 {
                return Err("mprotect arena RW failed");
            }
            let dst = chunk.ptr.add(off);
            std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            if raw_mmap::mprotect(p_page, page_span, raw_mmap::PROT_READ | raw_mmap::PROT_EXEC) != 0 {
                return Err("mprotect arena RX failed");
            }
            chunk.used = off + code.len();
            Ok(dst as u64)
        }
    }

    /// Reset the arena bump pointer to reuse its mapped pages with zero `mmap`/`munmap` syscalls
    /// (used for zero-code-cache stateless lazy JIT benchmarking and per-tx arena reuse).
    pub fn reset(&mut self) {
        if self.chunks.len() > 1 {
            self.chunks.truncate(1);
        }
        if let Some(c) = self.chunks.first_mut() {
            c.used = 0;
        }
    }

    /// Invoke a compiled native entry address in this arena (`extern "C" fn(*mut JitContext)`).
    ///
    /// # Safety
    /// `entry_addr` must have been returned by `Self::append`, and `ctx_ptr` must be valid.
    #[inline]
    pub unsafe fn call_addr(entry_addr: u64, ctx_ptr: *mut u8) {
        let f: unsafe extern "C" fn(*mut u8) = std::mem::transmute(entry_addr as usize);
        f(ctx_ptr);
    }
}

/// Strictly fixed-capacity single-upfront-`mmap` W^X executable arena (mirrors
/// `LeanSvmJit.BountyProofs.FixedArenaState` 1-to-1).
///
/// Allocates ONE anonymous OS mapping upfront (`mmap_count == 1`) and NEVER calls `mmap` again.
/// If an appended block would exceed `cap`, it deterministically wraps (`used = 0`) and returns
/// `(addr, true)` so the caller clears its `dirty_pcs` table in O(blocks_compiled).
#[cfg(all(target_arch = "x86_64", unix))]
pub struct FixedNativeArena {
    ptr: *mut u8,
    used: usize,
    cap: usize,
    mmap_count: usize,
    wrap_count: usize,
    mprotect_count: usize,
    epoch: u64,
}

// SAFETY: `FixedNativeArena` exclusively owns its single `mmap` slab and only mutates it via
// `&mut self`. Intentionally NOT `Sync`: `append_and_patch` flips live pages `RW -> RX`, so it
// must never be mutated while another thread concurrently executes from the same arena.
#[cfg(all(target_arch = "x86_64", unix))]
unsafe impl Send for FixedNativeArena {}

#[cfg(all(target_arch = "x86_64", unix))]
impl FixedNativeArena {
    pub fn new(cap_bytes: usize) -> Result<Self, &'static str> {
        let page_size = 4096usize;
        let cap = ((cap_bytes.max(page_size) + page_size - 1) / page_size) * page_size;
        unsafe {
            let ptr = raw_mmap::mmap(
                std::ptr::null_mut(),
                cap,
                raw_mmap::PROT_READ | raw_mmap::PROT_EXEC,
                raw_mmap::MAP_PRIVATE | raw_mmap::MAP_ANONYMOUS,
                -1,
                0,
            );
            if ptr == raw_mmap::MAP_FAILED {
                return Err("FixedNativeArena mmap failed");
            }
            Ok(Self {
                ptr: ptr as *mut u8,
                used: 0,
                cap,
                mmap_count: 1,
                wrap_count: 0,
                mprotect_count: 0,
                epoch: 1,
            })
        }
    }

    #[inline]
    pub fn base_addr(&self) -> u64 {
        self.ptr as u64
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn used(&self) -> usize {
        self.used
    }

    #[inline]
    pub fn mmap_count(&self) -> usize {
        self.mmap_count
    }

    #[inline]
    pub fn wrap_count(&self) -> usize {
        self.wrap_count
    }

    #[inline]
    pub fn mprotect_count(&self) -> usize {
        self.mprotect_count
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn reset(&mut self) {
        self.used = 0;
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Append verified machine code bytes with strict `W^X` transitions (`RW -> copy -> RX`).
    /// Never allocates a new OS mapping; wraps to offset 0 if full (returning `wrapped = true`).
    pub fn append_or_wrap(&mut self, code: &[u8]) -> Result<(u64, bool), &'static str> {
        self.append_and_patch(code, &[], &[])
    }

    /// Append a compiled trace AND optionally fix up:
    /// - `self_patches`: `(rel32_offset_inside_code, target_abs_addr)` resolved once `dst` is known
    /// - `incoming_patches`: `(rel32_offset_inside_arena, target_offset_inside_code)` backpatched
    ///   in existing arena blocks to directly chain (`jmp rel32` / `jcc rel32`) into this trace!
    ///
    /// Preserves strict `W^X` at all times: pages are writable ONLY during the copy/patch window
    /// and immediately restored to `PROT_READ | PROT_EXEC` before returning.
    pub fn append_and_patch(
        &mut self,
        code: &[u8],
        self_patches: &[(usize, u64)],
        incoming_patches: &[(usize, usize)],
    ) -> Result<(u64, bool), &'static str> {
        let len = code.len().max(1);
        if len > self.cap {
            return Err("block exceeds fixed arena capacity");
        }
        let aligned = (self.used + 15) & !15;
        let (off, wrapped) = if aligned + len <= self.cap {
            (aligned, false)
        } else {
            self.wrap_count += 1;
            self.epoch = self.epoch.wrapping_add(1);
            (0, true)
        };
        let page_size = 4096usize;
        let page_start = off & !(page_size - 1);
        let page_end = ((off + len) + page_size - 1) & !(page_size - 1);
        let page_span = page_end - page_start;
        unsafe {
            let p_page = self.ptr.add(page_start) as *mut std::ffi::c_void;
            if raw_mmap::mprotect(p_page, page_span, raw_mmap::PROT_READ | raw_mmap::PROT_WRITE) != 0 {
                return Err("FixedNativeArena mprotect RW failed");
            }
            self.mprotect_count += 1;
            let dst = self.ptr.add(off);
            let dst_addr = dst as u64;
            std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            // Patch outgoing direct `jmp rel32` / `jcc rel32` targets inside the freshly copied trace
            for &(rel_off, tgt_addr) in self_patches {
                debug_assert!(rel_off + 4 <= code.len());
                let next_ip = dst_addr + (rel_off as u64) + 4;
                let disp = ((tgt_addr as i64) - (next_ip as i64)) as i32;
                std::ptr::copy_nonoverlapping(
                    disp.to_le_bytes().as_ptr(),
                    dst.add(rel_off),
                    4,
                );
            }
            if raw_mmap::mprotect(p_page, page_span, raw_mmap::PROT_READ | raw_mmap::PROT_EXEC) != 0 {
                return Err("FixedNativeArena mprotect RX failed");
            }
            self.mprotect_count += 1;
            self.used = off + code.len();

            // Backpatch any existing arena `jmp rel32` sites targeting blocks in this new trace,
            // coalescing contiguous/same-page sites into minimal strict-W^X `mprotect` windows!
            // (Skip if arena just wrapped, since all prior blocks were invalidated.)
            if !wrapped && !incoming_patches.is_empty() {
                if incoming_patches.len() == 1 {
                    let (arena_rel_off, target_code_off) = incoming_patches[0];
                    if arena_rel_off + 4 <= off {
                        let ps = arena_rel_off & !(page_size - 1);
                        let pe = ((arena_rel_off + 4) + page_size - 1) & !(page_size - 1);
                        let pp = self.ptr.add(ps) as *mut std::ffi::c_void;
                        if raw_mmap::mprotect(pp, pe - ps, raw_mmap::PROT_READ | raw_mmap::PROT_WRITE) != 0 {
                            return Err("FixedNativeArena backpatch mprotect RW failed");
                        }
                        self.mprotect_count += 1;
                        let site_addr = (self.ptr as u64) + (arena_rel_off as u64);
                        let tgt_addr = dst_addr + (target_code_off as u64);
                        let disp = ((tgt_addr as i64) - ((site_addr + 4) as i64)) as i32;
                        std::ptr::copy_nonoverlapping(
                            disp.to_le_bytes().as_ptr(),
                            self.ptr.add(arena_rel_off),
                            4,
                        );
                        if raw_mmap::mprotect(pp, pe - ps, raw_mmap::PROT_READ | raw_mmap::PROT_EXEC) != 0 {
                            return Err("FixedNativeArena backpatch mprotect RX failed");
                        }
                        self.mprotect_count += 1;
                    }
                } else {
                    let mut sorted: Vec<(usize, usize)> = incoming_patches
                        .iter()
                        .copied()
                        .filter(|&(a, _)| a + 4 <= off)
                        .collect();
                    sorted.sort_unstable_by_key(|&(a, _)| a);
                    let mut i = 0usize;
                    while i < sorted.len() {
                        let ps = sorted[i].0 & !(page_size - 1);
                        let mut pe = ((sorted[i].0 + 4) + page_size - 1) & !(page_size - 1);
                        let mut j = i + 1;
                        while j < sorted.len() {
                            let next_ps = sorted[j].0 & !(page_size - 1);
                            let next_pe = ((sorted[j].0 + 4) + page_size - 1) & !(page_size - 1);
                            if next_ps <= pe {
                                pe = pe.max(next_pe);
                                j += 1;
                            } else {
                                break;
                            }
                        }
                        let pp = self.ptr.add(ps) as *mut std::ffi::c_void;
                        if raw_mmap::mprotect(pp, pe - ps, raw_mmap::PROT_READ | raw_mmap::PROT_WRITE) != 0 {
                            return Err("FixedNativeArena backpatch mprotect RW failed");
                        }
                        self.mprotect_count += 1;
                        for &(arena_rel_off, target_code_off) in &sorted[i..j] {
                            let site_addr = (self.ptr as u64) + (arena_rel_off as u64);
                            let tgt_addr = dst_addr + (target_code_off as u64);
                            let disp = ((tgt_addr as i64) - ((site_addr + 4) as i64)) as i32;
                            std::ptr::copy_nonoverlapping(
                                disp.to_le_bytes().as_ptr(),
                                self.ptr.add(arena_rel_off),
                                4,
                            );
                        }
                        if raw_mmap::mprotect(pp, pe - ps, raw_mmap::PROT_READ | raw_mmap::PROT_EXEC) != 0 {
                            return Err("FixedNativeArena backpatch mprotect RX failed");
                        }
                        self.mprotect_count += 1;
                        i = j;
                    }
                }
            }
            Ok((dst_addr, wrapped))
        }
    }

    /// # Safety
    /// `entry_addr` must have been returned by `Self::append_or_wrap`, and `ctx_ptr` must be valid.
    #[inline]
    pub unsafe fn call_addr(entry_addr: u64, ctx_ptr: *mut u8) {
        let f: unsafe extern "C" fn(*mut u8) = std::mem::transmute(entry_addr as usize);
        f(ctx_ptr);
    }

    /// Invoke a shared entry trampoline (`extern "C" fn(ctx_ptr, body_addr)`) to enter ANY
    /// compiled block body inside this arena without duplicating per-trace prologues.
    ///
    /// # Safety
    /// `trampoline_addr` and `body_addr` must be valid executable code addresses in this arena.
    #[inline(always)]
    pub unsafe fn call_trampoline(trampoline_addr: u64, ctx_ptr: *mut u8, body_addr: u64) {
        let f: unsafe extern "C" fn(*mut u8, u64) = std::mem::transmute(trampoline_addr as usize);
        f(ctx_ptr, body_addr);
    }
}

/// Monotonic page-sealing strict-W^X lazy code arena backed by `code_pool`.
///
/// Invariant at all times:
/// - `[0 .. sealed_end)` is `PROT_READ | PROT_EXEC` (immutable once sealed; NEVER downgraded to RW
///   while live, enabling lock-free concurrent execution & re-entrant self-CPI).
/// - `[sealed_end .. cap)` is `PROT_READ | PROT_WRITE` (never executable until sealed).
///
/// Appending a batch requires **zero `mmap`** (pooled slab), **zero `RX -> RW` downgrade**,
/// **zero VMA fragmentation**, and **strictly 1 `mprotect(RW -> RX)` syscall** per batch!
#[cfg(all(target_arch = "x86_64", unix))]
pub struct MonotonicLazyArena {
    ptr: *mut u8,
    sealed_end: usize,
    code_bytes: usize,
    cap: usize,
}

#[cfg(all(target_arch = "x86_64", unix))]
unsafe impl Send for MonotonicLazyArena {}

#[cfg(all(target_arch = "x86_64", unix))]
impl MonotonicLazyArena {
    pub fn new_pooled(cap_bytes: usize) -> Result<Self, &'static str> {
        unsafe {
            let (ptr, cap) = code_pool::acquire_rw(cap_bytes)?;
            Ok(Self {
                ptr,
                sealed_end: 0,
                code_bytes: 0,
                cap,
            })
        }
    }

    #[inline]
    pub fn base_addr(&self) -> u64 {
        self.ptr as u64
    }

    #[inline]
    pub fn code_bytes(&self) -> usize {
        self.code_bytes
    }

    #[inline]
    pub fn sealed_end(&self) -> usize {
        self.sealed_end
    }

    #[inline]
    pub fn next_rx_addr(&self) -> u64 {
        (self.ptr as u64) + (self.sealed_end as u64)
    }

    /// Copy `hot` followed by `cold` into the fresh RW tail `[sealed_end .. sealed_end + page_span)`
    /// (zero extra buffer concatenation!), poison trailing bytes with `0xCC` (`INT3`), and perform
    /// a single monotonic `mprotect(RW -> RX)`.
    pub fn seal_two_page_aligned(
        &mut self,
        hot: &[u8],
        cold: &[u8],
    ) -> Result<(u64, bool), &'static str> {
        let total_len = hot.len() + cold.len();
        let len = total_len.max(1);
        let page_span = (len + 4095) & !4095;
        let off = self.sealed_end;
        if off + page_span > self.cap {
            return Ok((0, true));
        }
        unsafe {
            let dst = self.ptr.add(off);
            let dst_addr = dst as u64;
            if !hot.is_empty() {
                std::ptr::copy_nonoverlapping(hot.as_ptr(), dst, hot.len());
            }
            if !cold.is_empty() {
                std::ptr::copy_nonoverlapping(cold.as_ptr(), dst.add(hot.len()), cold.len());
            }
            let tail = page_span - total_len;
            if tail > 0 {
                std::ptr::write_bytes(dst.add(total_len), 0xCC, tail);
            }
            if raw_mmap::mprotect(
                dst as *mut std::ffi::c_void,
                page_span,
                raw_mmap::PROT_READ | raw_mmap::PROT_EXEC,
            ) != 0
            {
                return Err("MonotonicLazyArena mprotect RX failed");
            }
            self.sealed_end = off + page_span;
            self.code_bytes += total_len;
            Ok((dst_addr, false))
        }
    }

    /// Copy `code` into the fresh RW tail `[sealed_end .. sealed_end + page_span)`, apply
    /// `self_patches`, poison trailing bytes with `0xCC` (`INT3`), and perform a single
    /// monotonic `mprotect(RW -> RX)`. Returns `(dst_addr, false)` on success or `(0, true)`
    /// if the arena is full.
    pub fn seal_page_aligned(
        &mut self,
        code: &[u8],
        self_patches: &[(usize, u64)],
    ) -> Result<(u64, bool), &'static str> {
        let len = code.len().max(1);
        let page_span = (len + 4095) & !4095;
        let off = self.sealed_end;
        if off + page_span > self.cap {
            return Ok((0, true));
        }
        unsafe {
            let dst = self.ptr.add(off);
            let dst_addr = dst as u64;
            if !code.is_empty() {
                std::ptr::copy_nonoverlapping(code.as_ptr(), dst, code.len());
            }
            for &(rel_off, tgt_addr) in self_patches {
                debug_assert!(rel_off + 4 <= code.len());
                let next_ip = dst_addr + (rel_off as u64) + 4;
                let disp = ((tgt_addr as i64) - (next_ip as i64)) as i32;
                std::ptr::write_unaligned(dst.add(rel_off) as *mut u32, (disp as u32).to_le());
            }
            let tail = page_span - code.len();
            if tail > 0 {
                std::ptr::write_bytes(dst.add(code.len()), 0xCC, tail);
            }
            if raw_mmap::mprotect(
                dst as *mut std::ffi::c_void,
                page_span,
                raw_mmap::PROT_READ | raw_mmap::PROT_EXEC,
            ) != 0
            {
                return Err("MonotonicLazyArena mprotect RX failed");
            }
            self.sealed_end = off + page_span;
            self.code_bytes += code.len();
            Ok((dst_addr, false))
        }
    }

    /// Demote all sealed pages back to RW and reset cursor to 0 (caller MUST ensure `active_depth == 0`).
    pub fn reset_to_rw(&mut self) -> Result<(), &'static str> {
        if self.sealed_end > 0 {
            unsafe {
                if raw_mmap::mprotect(
                    self.ptr as *mut std::ffi::c_void,
                    self.sealed_end,
                    raw_mmap::PROT_READ | raw_mmap::PROT_WRITE,
                ) != 0
                {
                    return Err("MonotonicLazyArena reset mprotect RW failed");
                }
            }
            self.sealed_end = 0;
            self.code_bytes = 0;
        }
        Ok(())
    }

    #[inline(always)]
    pub unsafe fn call_trampoline(trampoline_addr: u64, ctx_ptr: *mut u8, body_addr: u64) {
        let f: unsafe extern "C" fn(*mut u8, u64) = std::mem::transmute(trampoline_addr as usize);
        f(ctx_ptr, body_addr);
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
impl Drop for MonotonicLazyArena {
    fn drop(&mut self) {
        unsafe {
            code_pool::release(self.ptr, self.cap, self.sealed_end);
        }
    }
}

/// Pooled dual-mapped strict-W^X slab allocator (`memfd_create` RW + RX aliases of identical
/// physical pages — standard SpiderMonkey / JSC / V8 / HotSpot W^X technique).
///
/// Guarantees:
/// - **Strict W^X**: `rw_ptr` is strictly `PROT_READ | PROT_WRITE`, `rx_ptr` is strictly
///   `PROT_READ | PROT_EXEC`; no page is ever simultaneously writable and executable.
/// - **Zero `mprotect()` syscalls & zero TLB shootdowns** during trace emission, direct
///   inline-cache branch/call backpatching, reset, and drop!
/// - **Zero page-rounding waste**: traces pack tightly at 16-byte alignment for maximum L1i density.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod dual_code_pool {
    use std::sync::Mutex;
    use super::raw_mmap;

    const SLOTS: usize = 8;
    const SLAB_CAP: usize = 4 * 1024 * 1024;
    const MAP_SHARED: i32 = 0x01;
    const SYS_MEMFD_CREATE: std::ffi::c_long = 319; // x86_64 Linux
    const MFD_CLOEXEC: u32 = 1;

    extern "C" {
        fn syscall(num: std::ffi::c_long, ...) -> std::ffi::c_long;
        fn ftruncate(fd: i32, length: i64) -> i32;
        fn close(fd: i32) -> i32;
    }

    #[derive(Clone, Copy)]
    struct DualSlab {
        rw_ptr: usize,
        rx_ptr: usize,
        cap: usize,
    }

    static POOL: Mutex<[Option<DualSlab>; SLOTS]> = Mutex::new([None; SLOTS]);

    pub unsafe fn acquire(min_bytes: usize) -> Option<(*mut u8, *mut u8, usize)> {
        let cap = min_bytes.max(SLAB_CAP);
        if cap == SLAB_CAP {
            if let Ok(mut guard) = POOL.lock() {
                for slot in guard.iter_mut() {
                    if let Some(s) = slot.take() {
                        return Some((s.rw_ptr as *mut u8, s.rx_ptr as *mut u8, s.cap));
                    }
                }
            }
        }
        let name = b"lean_svm_jit\0";
        let fd = syscall(SYS_MEMFD_CREATE, name.as_ptr(), MFD_CLOEXEC) as i32;
        if fd < 0 {
            return None;
        }
        if ftruncate(fd, cap as i64) != 0 {
            close(fd);
            return None;
        }
        let rw = raw_mmap::mmap(
            std::ptr::null_mut(),
            cap,
            raw_mmap::PROT_READ | raw_mmap::PROT_WRITE,
            MAP_SHARED,
            fd,
            0,
        );
        if rw == raw_mmap::MAP_FAILED {
            close(fd);
            return None;
        }
        let rx = raw_mmap::mmap(
            std::ptr::null_mut(),
            cap,
            raw_mmap::PROT_READ | raw_mmap::PROT_EXEC,
            MAP_SHARED,
            fd,
            0,
        );
        close(fd);
        if rx == raw_mmap::MAP_FAILED {
            raw_mmap::munmap(rw, cap);
            return None;
        }
        Some((rw as *mut u8, rx as *mut u8, cap))
    }

    pub unsafe fn release(rw_ptr: *mut u8, rx_ptr: *mut u8, cap: usize) {
        if cap == SLAB_CAP {
            if let Ok(mut guard) = POOL.lock() {
                for slot in guard.iter_mut() {
                    if slot.is_none() {
                        *slot = Some(DualSlab {
                            rw_ptr: rw_ptr as usize,
                            rx_ptr: rx_ptr as usize,
                            cap,
                        });
                        return;
                    }
                }
            }
        }
        raw_mmap::munmap(rx_ptr as *mut std::ffi::c_void, cap);
        raw_mmap::munmap(rw_ptr as *mut std::ffi::c_void, cap);
    }
}

/// Dual-mapped strict-W^X lazy trace arena (`memfd_create` RW+RX with automatic fallback to
/// `MonotonicLazyArena` on non-Linux / restricted seccomp hosts).
#[cfg(all(target_arch = "x86_64", unix))]
pub struct DualMappedLazyArena {
    backing: LazyArenaBacking,
}

#[cfg(all(target_arch = "x86_64", unix))]
enum LazyArenaBacking {
    #[cfg(target_os = "linux")]
    Dual {
        rw_ptr: *mut u8,
        rx_ptr: *mut u8,
        used: usize,
        code_bytes: usize,
        cap: usize,
    },
    Monotonic(MonotonicLazyArena),
}

#[cfg(all(target_arch = "x86_64", unix))]
unsafe impl Send for DualMappedLazyArena {}

#[cfg(all(target_arch = "x86_64", unix))]
impl DualMappedLazyArena {
    pub fn new_pooled(cap_bytes: usize) -> Result<Self, &'static str> {
        #[cfg(target_os = "linux")]
        {
            if let Some((rw_ptr, rx_ptr, cap)) = unsafe { dual_code_pool::acquire(cap_bytes) } {
                return Ok(Self {
                    backing: LazyArenaBacking::Dual {
                        rw_ptr,
                        rx_ptr,
                        used: 0,
                        code_bytes: 0,
                        cap,
                    },
                });
            }
        }
        Ok(Self {
            backing: LazyArenaBacking::Monotonic(MonotonicLazyArena::new_pooled(cap_bytes)?),
        })
    }

    #[inline]
    pub fn is_dual_mapped(&self) -> bool {
        match &self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual { .. } => true,
            LazyArenaBacking::Monotonic(_) => false,
        }
    }

    #[inline]
    pub fn base_addr(&self) -> u64 {
        match &self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual { rx_ptr, .. } => *rx_ptr as u64,
            LazyArenaBacking::Monotonic(m) => m.base_addr(),
        }
    }

    #[inline]
    pub fn code_bytes(&self) -> usize {
        match &self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual { code_bytes, .. } => *code_bytes,
            LazyArenaBacking::Monotonic(m) => m.code_bytes(),
        }
    }

    /// Actual padded byte cursor of emitted executable code (`>= code_bytes()`).
    /// Always use this (not `code_bytes()`) when bounds-checking arena-relative offsets!
    #[inline]
    pub fn used_bytes(&self) -> usize {
        match &self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual { used, .. } => *used,
            LazyArenaBacking::Monotonic(m) => m.sealed_end(),
        }
    }

    #[inline]
    pub fn cap_bytes(&self) -> usize {
        match &self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual { cap, .. } => *cap,
            LazyArenaBacking::Monotonic(m) => m.cap,
        }
    }

    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        match &self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual { used, .. } => (*used + 4095) & !4095,
            LazyArenaBacking::Monotonic(m) => m.sealed_end(),
        }
    }

    #[inline]
    pub fn next_rx_addr(&self) -> u64 {
        match &self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual { rx_ptr, used, .. } => {
                let off = (*used + 15) & !15;
                (*rx_ptr as u64) + (off as u64)
            }
            LazyArenaBacking::Monotonic(m) => m.next_rx_addr(),
        }
    }

    /// Returns `true` iff a block/trace of `code_len` bytes fits without wrapping,
    /// accounting for 16-byte packing in `Dual` mode and 4 KiB page sealing in `Monotonic` mode.
    #[inline]
    pub fn fits_next(&self, code_len: usize) -> bool {
        let len = code_len.max(1);
        match &self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual { used, cap, .. } => {
                let off = (*used + 15) & !15;
                off.saturating_add(len) <= *cap
            }
            LazyArenaBacking::Monotonic(m) => {
                let page_span = (len + 4095) & !4095;
                m.sealed_end.saturating_add(page_span) <= m.cap
            }
        }
    }

    /// Append pre-resolved `hot` + `cold` slices directly into the RW alias (zero `hot.extend(cold)`,
    /// zero `self_patches`) and apply `incoming_patches` `(caller_arena_rel_off, local_target_off)`
    /// with **0 `mprotect` syscalls**. Returns `(dst_rx_addr, wrapped)`.
    pub fn append_two_and_patch(
        &mut self,
        hot: &[u8],
        cold: &[u8],
        incoming_patches: &[(usize, usize)],
    ) -> Result<(u64, bool), &'static str> {
        match &mut self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual {
                rw_ptr,
                rx_ptr,
                used,
                code_bytes,
                cap,
            } => {
                let off = (*used + 15) & !15;
                let total_len = hot.len() + cold.len();
                let len = total_len.max(1);
                if off + len > *cap {
                    return Ok((0, true));
                }
                unsafe {
                    let dst_rw = rw_ptr.add(off);
                    let rx_base = *rx_ptr as u64;
                    let dst_rx = rx_base + (off as u64);
                    if !hot.is_empty() {
                        std::ptr::copy_nonoverlapping(hot.as_ptr(), dst_rw, hot.len());
                    }
                    if !cold.is_empty() {
                        std::ptr::copy_nonoverlapping(
                            cold.as_ptr(),
                            dst_rw.add(hot.len()),
                            cold.len(),
                        );
                    }
                    for &(caller_rel_off, local_tgt_off) in incoming_patches {
                        debug_assert!(caller_rel_off + 4 <= off);
                        let tgt_rx = dst_rx + (local_tgt_off as u64);
                        let caller_next_ip = rx_base + (caller_rel_off as u64) + 4;
                        let disp = ((tgt_rx as i64) - (caller_next_ip as i64)) as i32;
                        std::ptr::write_unaligned(
                            rw_ptr.add(caller_rel_off) as *mut u32,
                            (disp as u32).to_le(),
                        );
                    }
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    if !incoming_patches.is_empty() {
                        // Intel SDM Vol. 3A §9.1.3: serialize instruction fetch after modifying
                        // code through a distinct virtual alias (`rw_ptr` vs `rx_ptr`).
                        let _ = core::arch::x86_64::__cpuid(0);
                    }
                    *used = off + len;
                    *code_bytes += total_len;
                    Ok((dst_rx, false))
                }
            }
            LazyArenaBacking::Monotonic(m) => m.seal_two_page_aligned(hot, cold),
        }
    }

    /// Pass 27C: Apply deferred `(caller_rel_off, target_arena_off)` direct `rel32` patches
    /// once exclusive Dekker `allow_patch` is acquired (so multi-threaded cold compiles never
    /// permanently orphan cross-batch inline-cache edges!).
    pub fn patch_abs_rel32(&mut self, patches: &[(u32, u32)]) {
        if patches.is_empty() {
            return;
        }
        #[cfg(target_os = "linux")]
        if let LazyArenaBacking::Dual { rw_ptr, used, .. } = &mut self.backing {
            unsafe {
                for &(caller_rel_off, target_arena_off) in patches {
                    let c = caller_rel_off as usize;
                    let t = target_arena_off as usize;
                    if c + 4 <= *used && t < *used {
                        let disp = ((t as i64) - ((c as i64) + 4)) as i32;
                        std::ptr::write_unaligned(rw_ptr.add(c) as *mut u32, (disp as u32).to_le());
                    }
                }
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                let _ = core::arch::x86_64::__cpuid(0);
            }
        }
    }

    /// Reset cursor back to `prefix_len` on `Dual` backing so a pooled arena can reuse its
    /// already-emitted shared preamble `[0..prefix_len)` across ELFs with identical config!
    pub fn reset_keeping_prefix(&mut self, prefix_len: usize) -> Result<bool, &'static str> {
        match &mut self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual {
                used,
                code_bytes,
                cap,
                ..
            } => {
                if prefix_len > 0 && prefix_len <= *cap {
                    *used = prefix_len;
                    *code_bytes = prefix_len;
                    Ok(true)
                } else {
                    *used = 0;
                    *code_bytes = 0;
                    Ok(false)
                }
            }
            LazyArenaBacking::Monotonic(m) => {
                m.reset_to_rw()?;
                Ok(false)
            }
        }
    }

    /// Append `code`, apply `self_patches` `(local_rel_off, target_rx_addr)`, and (in `Dual`
    /// mode) apply `incoming_patches` `(caller_arena_rel_off, local_target_off)` directly via
    /// the RW alias with **0 `mprotect` syscalls**. Returns `(dst_rx_addr, wrapped)`.
    pub fn append_and_patch(
        &mut self,
        code: &[u8],
        self_patches: &[(usize, u64)],
        incoming_patches: &[(usize, usize)],
    ) -> Result<(u64, bool), &'static str> {
        match &mut self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual {
                rw_ptr,
                rx_ptr,
                used,
                code_bytes,
                cap,
            } => {
                let off = (*used + 15) & !15;
                let len = code.len().max(1);
                if off + len > *cap {
                    return Ok((0, true));
                }
                unsafe {
                    let dst_rw = rw_ptr.add(off);
                    let rx_base = *rx_ptr as u64;
                    let dst_rx = rx_base + (off as u64);
                    if !code.is_empty() {
                        std::ptr::copy_nonoverlapping(code.as_ptr(), dst_rw, code.len());
                    }
                    for &(rel_off, tgt_addr) in self_patches {
                        debug_assert!(rel_off + 4 <= code.len());
                        let next_ip = dst_rx + (rel_off as u64) + 4;
                        let disp = ((tgt_addr as i64) - (next_ip as i64)) as i32;
                        std::ptr::write_unaligned(
                            dst_rw.add(rel_off) as *mut u32,
                            (disp as u32).to_le(),
                        );
                    }
                    for &(caller_rel_off, local_tgt_off) in incoming_patches {
                        debug_assert!(caller_rel_off + 4 <= off);
                        let tgt_rx = dst_rx + (local_tgt_off as u64);
                        let caller_next_ip = rx_base + (caller_rel_off as u64) + 4;
                        let disp = ((tgt_rx as i64) - (caller_next_ip as i64)) as i32;
                        std::ptr::write_unaligned(
                            rw_ptr.add(caller_rel_off) as *mut u32,
                            (disp as u32).to_le(),
                        );
                    }
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    // Intel SDM Vol. 3A §9.1.3: serialize instruction fetch after emitting or
                    // patching code through a distinct virtual alias (`rw_ptr` vs `rx_ptr`),
                    // including after `reset()` reuses virtual addresses.
                    let _ = core::arch::x86_64::__cpuid(0);
                    *used = off + len;
                    *code_bytes += code.len();
                    Ok((dst_rx, false))
                }
            }
            LazyArenaBacking::Monotonic(m) => m.seal_page_aligned(code, self_patches),
        }
    }

    pub fn reset(&mut self) -> Result<(), &'static str> {
        match &mut self.backing {
            #[cfg(target_os = "linux")]
            LazyArenaBacking::Dual {
                used, code_bytes, ..
            } => {
                *used = 0;
                *code_bytes = 0;
                Ok(())
            }
            LazyArenaBacking::Monotonic(m) => m.reset_to_rw(),
        }
    }

    #[inline(always)]
    pub unsafe fn call_trampoline(trampoline_addr: u64, ctx_ptr: *mut u8, body_addr: u64) {
        let f: unsafe extern "C" fn(*mut u8, u64) = std::mem::transmute(trampoline_addr as usize);
        f(ctx_ptr, body_addr);
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
impl Drop for DualMappedLazyArena {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let LazyArenaBacking::Dual {
            rw_ptr,
            rx_ptr,
            cap,
            ..
        } = self.backing
        {
            unsafe {
                dual_code_pool::release(rw_ptr, rx_ptr, cap);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", unix))]
impl Drop for FixedNativeArena {
    fn drop(&mut self) {
        unsafe {
            raw_mmap::munmap(self.ptr as *mut std::ffi::c_void, self.cap);
        }
    }
}

/// Pinned heap-backed simulated `DualMappedLazyArena` for non-`x86_64` hosts so the exact
/// production `LazySbpfArena` (`compile_region_batch`, `lazy_compile_cb`, backpatching,
/// `detect_header_mode`, multithreaded concurrency) is compiled & verified via `exec_x64_lazy_arena`
/// on every architecture!
#[cfg(not(all(target_arch = "x86_64", unix)))]
pub struct DualMappedLazyArena {
    ptr: *mut u8,
    used: usize,
    code_bytes: usize,
    cap: usize,
}

#[cfg(not(all(target_arch = "x86_64", unix)))]
unsafe impl Send for DualMappedLazyArena {}

#[cfg(not(all(target_arch = "x86_64", unix)))]
impl DualMappedLazyArena {
    pub fn new_pooled(cap_bytes: usize) -> Result<Self, &'static str> {
        let cap = cap_bytes.max(4096);
        let layout = std::alloc::Layout::from_size_align(cap, 16)
            .map_err(|_| "DualMappedLazyArena layout failed")?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err("DualMappedLazyArena alloc failed");
        }
        Ok(Self {
            ptr,
            used: 0,
            code_bytes: 0,
            cap,
        })
    }

    #[inline]
    pub fn is_dual_mapped(&self) -> bool {
        true
    }

    #[inline]
    pub fn base_addr(&self) -> u64 {
        self.ptr as u64
    }

    #[inline]
    pub fn code_bytes(&self) -> usize {
        self.code_bytes
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.used
    }

    #[inline]
    pub fn cap_bytes(&self) -> usize {
        self.cap
    }

    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        (self.used + 4095) & !4095
    }

    #[inline]
    pub fn next_rx_addr(&self) -> u64 {
        let off = (self.used + 15) & !15;
        (self.ptr as u64) + (off as u64)
    }

    pub fn append_two_and_patch(
        &mut self,
        hot: &[u8],
        cold: &[u8],
        incoming_patches: &[(usize, usize)],
    ) -> Result<(u64, bool), &'static str> {
        let off = (self.used + 15) & !15;
        let total_len = hot.len() + cold.len();
        let len = total_len.max(1);
        if off + len > self.cap {
            return Ok((0, true));
        }
        unsafe {
            let dst = self.ptr.add(off);
            let rx_base = self.ptr as u64;
            let dst_rx = rx_base + (off as u64);
            if !hot.is_empty() {
                std::ptr::copy_nonoverlapping(hot.as_ptr(), dst, hot.len());
            }
            if !cold.is_empty() {
                std::ptr::copy_nonoverlapping(cold.as_ptr(), dst.add(hot.len()), cold.len());
            }
            for &(caller_rel_off, local_tgt_off) in incoming_patches {
                debug_assert!(caller_rel_off + 4 <= off);
                let tgt_rx = dst_rx + (local_tgt_off as u64);
                let caller_next_ip = rx_base + (caller_rel_off as u64) + 4;
                let disp = ((tgt_rx as i64) - (caller_next_ip as i64)) as i32;
                std::ptr::write_unaligned(
                    self.ptr.add(caller_rel_off) as *mut u32,
                    (disp as u32).to_le(),
                );
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            self.used = off + len;
            self.code_bytes += total_len;
            Ok((dst_rx, false))
        }
    }

    /// Pass 27C: Apply deferred `(caller_rel_off, target_arena_off)` direct `rel32` patches.
    pub fn patch_abs_rel32(&mut self, patches: &[(u32, u32)]) {
        if patches.is_empty() {
            return;
        }
        unsafe {
            for &(caller_rel_off, target_arena_off) in patches {
                let c = caller_rel_off as usize;
                let t = target_arena_off as usize;
                if c + 4 <= self.used && t < self.used {
                    let disp = ((t as i64) - ((c as i64) + 4)) as i32;
                    std::ptr::write_unaligned(self.ptr.add(c) as *mut u32, (disp as u32).to_le());
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
    }

    pub fn reset_keeping_prefix(&mut self, prefix_len: usize) -> Result<bool, &'static str> {
        if prefix_len > 0 && prefix_len <= self.cap {
            self.used = prefix_len;
            self.code_bytes = prefix_len;
            Ok(true)
        } else {
            self.used = 0;
            self.code_bytes = 0;
            Ok(false)
        }
    }

    pub fn reset(&mut self) -> Result<(), &'static str> {
        self.used = 0;
        self.code_bytes = 0;
        Ok(())
    }
}

#[cfg(not(all(target_arch = "x86_64", unix)))]
impl Drop for DualMappedLazyArena {
    fn drop(&mut self) {
        if let Ok(layout) = std::alloc::Layout::from_size_align(self.cap, 16) {
            unsafe {
                std::alloc::dealloc(self.ptr, layout);
            }
        }
    }
}
