/-
  LeanSvmJit.Sbpf
  Complete Solana sBPF v0..v3 Instruction Set Architecture, strict ELF64 `.so` loader,
  static bytecode verifier, and basic-block partitioner (zero external dependencies).

  Matches Agave 4.x / `solana-sbpf` 0.26.0 version flags exactly:
  - V0: Legacy sBPF (stack frame gaps, classic LDX/ST/STX, MUL/DIV/MOD, LDDW, LE, NEG, CALLX imm)
  - V1: SIMD-0166 (dynamic stack frames `add64 r10, imm`)
  - V2: SIMD-0174 + SIMD-0173 (PQR opcodes, moved memory classes, explicit sign-ext, reversed sub imm,
        no LDDW/LE/NEG, CALLX src)
  - V3: SIMD-0178 + SIMD-0189 + SIMD-0377 (static syscalls, stricter ELF, lower rodata vaddr,
        JMP32, CALLX dst, fixed stack frames without gaps)
-/

namespace LeanSvmJit.Sbpf

/-- Solana sBPF ISA version (`e_flags` in ELF64 header). -/
inductive Version where
  | v0 | v1 | v2 | v3
  deriving Repr, BEq, DecidableEq, Inhabited

def Version.ofFlags (f : UInt32) : Option Version :=
  match f with
  | 0 => some .v0
  | 1 => some .v1
  | 2 => some .v2
  | 3 => some .v3
  | _ => none

def Version.manualStackFrameBump : Version → Bool
  | .v1 | .v2 => true
  | _         => false

def Version.enablePqr : Version → Bool
  | .v2 => true
  | _   => false

def Version.explicitSignExt : Version → Bool
  | .v2 => true
  | _   => false

def Version.swapSubImm : Version → Bool
  | .v2 => true
  | _   => false

def Version.disableNeg : Version → Bool
  | .v2 => true
  | _   => false

def Version.disableLddw : Version → Bool
  | .v2 => true
  | _   => false

def Version.disableLe : Version → Bool
  | .v2 => true
  | _   => false

def Version.moveMemClasses : Version → Bool
  | .v2 => true
  | _   => false

def Version.staticSyscalls : Version → Bool
  | .v3 => true
  | _   => false

def Version.enableJmp32 : Version → Bool
  | .v3 => true
  | _   => false

def Version.callxUsesSrc : Version → Bool
  | .v2 => true
  | _   => false

def Version.callxUsesDst : Version → Bool
  | .v3 => true
  | _   => false

def Version.lowerRodataVaddr : Version → Bool
  | .v3 => true
  | _   => false

/-- Register index `0..10` (`r10` = frame pointer). -/
abbrev Reg := UInt8

/-- Memory access width in bytes. -/
inductive MemWidth where
  | b1 | b2 | b4 | b8
  deriving Repr, BEq, DecidableEq, Inhabited

def MemWidth.bytes : MemWidth → UInt64
  | .b1 => 1
  | .b2 => 2
  | .b4 => 4
  | .b8 => 8

/-- ALU binary/unary operations (64-bit & 32-bit, including V2 PQR ops). -/
inductive AluOp where
  | add | sub | mul | div | or | and | lsh | rsh | neg | mod | xor | mov | arsh
  | sdiv | smod | uhmul | shmul | hor64
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Endianness conversion width (`LE` = `0xd4`, `BE` = `0xdc`). -/
inductive EndianKind where
  | le16 | le32 | le64 | be16 | be32 | be64
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Conditional branch predicates (`BPF_JMP64` and `BPF_JMP32`). -/
inductive JmpCond where
  | eq | gt | ge | set | ne | sgt | sge | lt | le | slt | sle
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Decoded sBPF instruction (canonical normalized IR across sBPF v0..v3). -/
inductive Insn where
  | alu64Imm    (op : AluOp) (dst : Reg) (imm : Int32)
  | alu64Reg    (op : AluOp) (dst src : Reg)
  | alu32Imm    (op : AluOp) (dst : Reg) (imm : Int32)
  | alu32Reg    (op : AluOp) (dst src : Reg)
  | endian      (kind : EndianKind) (dst : Reg)
  | lddw        (dst : Reg) (imm : UInt64)
  | ldx         (w : MemWidth) (dst src : Reg) (off : Int16)
  | stx         (w : MemWidth) (dst src : Reg) (off : Int16)
  | stImm       (w : MemWidth) (dst : Reg) (off : Int16) (imm : Int32)
  | ja          (off : Int16)
  | jcc64Imm    (cond : JmpCond) (dst : Reg) (off : Int16) (imm : Int32)
  | jcc64Reg    (cond : JmpCond) (dst src : Reg) (off : Int16)
  | jcc32Imm    (cond : JmpCond) (dst : Reg) (off : Int16) (imm : Int32)
  | jcc32Reg    (cond : JmpCond) (dst src : Reg) (off : Int16)
  | callImm     (targetPc : Nat)
  | callSyscall (hash : UInt32)
  | callReg     (reg : Reg)
  | exit
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Number of 8-byte sBPF slots consumed by an instruction. -/
def Insn.slots : Insn → Nat
  | .lddw _ _ => 2
  | _         => 1

/-- Whether an instruction terminates a basic block. -/
def Insn.isBlockTerminator : Insn → Bool
  | .ja _ | .jcc64Imm _ _ _ _ | .jcc64Reg _ _ _ _
  | .jcc32Imm _ _ _ _ | .jcc32Reg _ _ _ _
  | .callImm _ | .callSyscall _ | .callReg _ | .exit => true
  | _ => false

/-- Raw 8-byte little-endian sBPF instruction word. -/
structure RawWord where
  opc : UInt8
  dst : UInt8
  src : UInt8
  off : Int16
  imm : UInt32
  deriving Repr, BEq, DecidableEq, Inhabited

/-! ### Little-Endian ByteArray Readers -/

def readU16LE (b : ByteArray) (i : Nat) : UInt16 :=
  (b.get! i).toUInt16 ||| ((b.get! (i + 1)).toUInt16 <<< 8)

def readU32LE (b : ByteArray) (i : Nat) : UInt32 :=
  (b.get! i).toUInt32 |||
  ((b.get! (i + 1)).toUInt32 <<< 8) |||
  ((b.get! (i + 2)).toUInt32 <<< 16) |||
  ((b.get! (i + 3)).toUInt32 <<< 24)

def readU64LE (b : ByteArray) (i : Nat) : UInt64 :=
  (readU32LE b i).toUInt64 ||| ((readU32LE b (i + 4)).toUInt64 <<< 32)

def readRawWord (text : ByteArray) (pc : Nat) : Option RawWord :=
  let off := pc * 8
  if off + 8 ≤ text.size then
    let opc  := text.get! off
    let regs := text.get! (off + 1)
    let dst  := regs &&& 0x0F
    let src  := (regs >>> 4) &&& 0x0F
    let o16  := Int16.ofUInt16 (readU16LE text (off + 2))
    let imm  := readU32LE text (off + 4)
    some { opc, dst, src, off := o16, imm }
  else
    none

/-- Static verification error codes. -/
inductive VerifyError where
  | emptyProgram
  | unalignedText
  | invalidOpcode (pc : Nat) (opc : UInt8)
  | invalidRegister (pc : Nat) (reg : UInt8)
  | writeToR10 (pc : Nat)
  | unalignedStackBump (pc : Nat) (imm : Int32)
  | truncatedLddw (pc : Nat)
  | invalidLddwSecondSlot (pc : Nat)
  | divByZeroImm (pc : Nat)
  | shiftOverflowImm (pc : Nat) (imm : Int32)
  | jumpOutOfBounds (pc : Nat) (target : Int)
  | jumpIntoLddwMiddle (pc : Nat) (target : Nat)
  | callOutOfBounds (pc : Nat) (target : Int)
  | invalidEndianImm (pc : Nat) (imm : UInt32)
  | invalidElf (msg : String)
  deriving Repr, BEq, DecidableEq

/-- Decode a single sBPF instruction at `pc` (consuming 1 or 2 raw 8-byte slots),
    enforcing all Agave 4.x / `solana-sbpf` 0.26.0 version gating rules. -/
def decodeAt (ver : Version) (text : ByteArray) (pc : Nat) : Except VerifyError Insn := do
  let some w := readRawWord text pc | throw (.invalidOpcode pc 0)
  let opc  := w.opc
  let immS : Int32 := Int32.ofUInt32 w.imm
  let numInsns := text.size / 8
  match opc with
  -- 16-byte LDDW (0x18), disabled in V2
  | 0x18 =>
    if ver.disableLddw then throw (.invalidOpcode pc opc)
    let some w2 := readRawWord text (pc + 1) | throw (.truncatedLddw pc)
    -- Solana reads only the opcode and the immediate of the second slot
    if w2.opc != 0x00 then
      throw (.invalidLddwSecondSlot pc)
    let full : UInt64 := w.imm.toUInt64 ||| (w2.imm.toUInt64 <<< 32)
    return .lddw w.dst full
  -- Classic memory loads (LDX: V0, V1, V3)
  | 0x71 => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .ldx .b1 w.dst w.src w.off
  | 0x69 => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .ldx .b2 w.dst w.src w.off
  | 0x61 => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .ldx .b4 w.dst w.src w.off
  | 0x79 => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .ldx .b8 w.dst w.src w.off
  -- Classic memory stores (STX: V0, V1, V3)
  | 0x73 => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .stx .b1 w.dst w.src w.off
  | 0x6b => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .stx .b2 w.dst w.src w.off
  | 0x63 => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .stx .b4 w.dst w.src w.off
  | 0x7b => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .stx .b8 w.dst w.src w.off
  -- Classic immediate memory stores (ST: V0, V1, V3)
  | 0x72 => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .stImm .b1 w.dst w.off immS
  | 0x6a => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .stImm .b2 w.dst w.off immS
  | 0x62 => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .stImm .b4 w.dst w.off immS
  | 0x7a => if ver.moveMemClasses then throw (.invalidOpcode pc opc) else return .stImm .b8 w.dst w.off immS
  -- ALU32 immediate (always enabled)
  | 0x04 => return .alu32Imm .add  w.dst immS
  | 0x14 => return .alu32Imm .sub  w.dst immS
  | 0x24 => if ver.enablePqr then throw (.invalidOpcode pc opc) else return .alu32Imm .mul w.dst immS
  | 0x34 => if ver.enablePqr then throw (.invalidOpcode pc opc) else return .alu32Imm .div w.dst immS
  | 0x44 => return .alu32Imm .or   w.dst immS
  | 0x54 => return .alu32Imm .and  w.dst immS
  | 0x64 => return .alu32Imm .lsh  w.dst immS
  | 0x74 => return .alu32Imm .rsh  w.dst immS
  | 0x84 => if ver.disableNeg then throw (.invalidOpcode pc opc) else return .alu32Imm .neg w.dst 0
  | 0x94 => if ver.enablePqr then throw (.invalidOpcode pc opc) else return .alu32Imm .mod w.dst immS
  | 0xa4 => return .alu32Imm .xor  w.dst immS
  | 0xb4 => return .alu32Imm .mov  w.dst immS
  | 0xc4 => return .alu32Imm .arsh w.dst immS
  -- ALU32 register / V2 moved LDX
  | 0x0c => return .alu32Reg .add  w.dst w.src
  | 0x1c => return .alu32Reg .sub  w.dst w.src
  | 0x2c => if ver.moveMemClasses then return .ldx .b1 w.dst w.src w.off else return .alu32Reg .mul w.dst w.src
  | 0x3c => if ver.moveMemClasses then return .ldx .b2 w.dst w.src w.off else return .alu32Reg .div w.dst w.src
  | 0x4c => return .alu32Reg .or   w.dst w.src
  | 0x5c => return .alu32Reg .and  w.dst w.src
  | 0x6c => return .alu32Reg .lsh  w.dst w.src
  | 0x7c => return .alu32Reg .rsh  w.dst w.src
  | 0x8c => if ver.moveMemClasses then return .ldx .b4 w.dst w.src w.off else throw (.invalidOpcode pc opc)
  | 0x9c => if ver.moveMemClasses then return .ldx .b8 w.dst w.src w.off else return .alu32Reg .mod w.dst w.src
  | 0xac => return .alu32Reg .xor  w.dst w.src
  | 0xbc => return .alu32Reg .mov  w.dst w.src
  | 0xcc => return .alu32Reg .arsh w.dst w.src
  -- ALU64 immediate / V2 moved ST_IMM
  | 0x07 => return .alu64Imm .add  w.dst immS
  | 0x17 => return .alu64Imm .sub  w.dst immS
  | 0x27 => if ver.moveMemClasses then return .stImm .b1 w.dst w.off immS else return .alu64Imm .mul w.dst immS
  | 0x37 => if ver.moveMemClasses then return .stImm .b2 w.dst w.off immS else return .alu64Imm .div w.dst immS
  | 0x47 => return .alu64Imm .or   w.dst immS
  | 0x57 => return .alu64Imm .and  w.dst immS
  | 0x67 => return .alu64Imm .lsh  w.dst immS
  | 0x77 => return .alu64Imm .rsh  w.dst immS
  | 0x87 => if ver.moveMemClasses then return .stImm .b4 w.dst w.off immS else return .alu64Imm .neg w.dst 0
  | 0x97 => if ver.moveMemClasses then return .stImm .b8 w.dst w.off immS else return .alu64Imm .mod w.dst immS
  | 0xa7 => return .alu64Imm .xor  w.dst immS
  | 0xb7 => return .alu64Imm .mov  w.dst immS
  | 0xc7 => return .alu64Imm .arsh w.dst immS
  | 0xf7 => if ver.disableLddw then return .alu64Imm .hor64 w.dst immS else throw (.invalidOpcode pc opc)
  -- ALU64 register / V2 moved ST_REG
  | 0x0f => return .alu64Reg .add  w.dst w.src
  | 0x1f => return .alu64Reg .sub  w.dst w.src
  | 0x2f => if ver.moveMemClasses then return .stx .b1 w.dst w.src w.off else return .alu64Reg .mul w.dst w.src
  | 0x3f => if ver.moveMemClasses then return .stx .b2 w.dst w.src w.off else return .alu64Reg .div w.dst w.src
  | 0x4f => return .alu64Reg .or   w.dst w.src
  | 0x5f => return .alu64Reg .and  w.dst w.src
  | 0x6f => return .alu64Reg .lsh  w.dst w.src
  | 0x7f => return .alu64Reg .rsh  w.dst w.src
  | 0x8f => if ver.moveMemClasses then return .stx .b4 w.dst w.src w.off else throw (.invalidOpcode pc opc)
  | 0x9f => if ver.moveMemClasses then return .stx .b8 w.dst w.src w.off else return .alu64Reg .mod w.dst w.src
  | 0xaf => return .alu64Reg .xor  w.dst w.src
  | 0xbf => return .alu64Reg .mov  w.dst w.src
  | 0xcf => return .alu64Reg .arsh w.dst w.src
  -- Class 0x06: PQR in V2 vs JMP32 in V3 (mutually exclusive!)
  | 0x16 => if ver.enableJmp32 then return .jcc32Imm .eq  w.dst w.off immS else throw (.invalidOpcode pc opc)
  | 0x1e => if ver.enableJmp32 then return .jcc32Reg .eq  w.dst w.src w.off else throw (.invalidOpcode pc opc)
  | 0x26 => if ver.enableJmp32 then return .jcc32Imm .gt  w.dst w.off immS else throw (.invalidOpcode pc opc)
  | 0x2e => if ver.enableJmp32 then return .jcc32Reg .gt  w.dst w.src w.off else throw (.invalidOpcode pc opc)
  | 0x36 =>
    if ver.enablePqr then return .alu64Imm .uhmul w.dst immS
    else if ver.enableJmp32 then return .jcc32Imm .ge w.dst w.off immS
    else throw (.invalidOpcode pc opc)
  | 0x3e =>
    if ver.enablePqr then return .alu64Reg .uhmul w.dst w.src
    else if ver.enableJmp32 then return .jcc32Reg .ge w.dst w.src w.off
    else throw (.invalidOpcode pc opc)
  | 0x46 =>
    if ver.enablePqr then return .alu32Imm .div w.dst immS
    else if ver.enableJmp32 then return .jcc32Imm .set w.dst w.off immS
    else throw (.invalidOpcode pc opc)
  | 0x4e =>
    if ver.enablePqr then return .alu32Reg .div w.dst w.src
    else if ver.enableJmp32 then return .jcc32Reg .set w.dst w.src w.off
    else throw (.invalidOpcode pc opc)
  | 0x56 =>
    if ver.enablePqr then return .alu64Imm .div w.dst immS
    else if ver.enableJmp32 then return .jcc32Imm .ne w.dst w.off immS
    else throw (.invalidOpcode pc opc)
  | 0x5e =>
    if ver.enablePqr then return .alu64Reg .div w.dst w.src
    else if ver.enableJmp32 then return .jcc32Reg .ne w.dst w.src w.off
    else throw (.invalidOpcode pc opc)
  | 0x66 =>
    if ver.enablePqr then return .alu32Imm .mod w.dst immS
    else if ver.enableJmp32 then return .jcc32Imm .sgt w.dst w.off immS
    else throw (.invalidOpcode pc opc)
  | 0x6e =>
    if ver.enablePqr then return .alu32Reg .mod w.dst w.src
    else if ver.enableJmp32 then return .jcc32Reg .sgt w.dst w.src w.off
    else throw (.invalidOpcode pc opc)
  | 0x76 =>
    if ver.enablePqr then return .alu64Imm .mod w.dst immS
    else if ver.enableJmp32 then return .jcc32Imm .sge w.dst w.off immS
    else throw (.invalidOpcode pc opc)
  | 0x7e =>
    if ver.enablePqr then return .alu64Reg .mod w.dst w.src
    else if ver.enableJmp32 then return .jcc32Reg .sge w.dst w.src w.off
    else throw (.invalidOpcode pc opc)
  | 0x86 => if ver.enablePqr then return .alu32Imm .mul w.dst immS else throw (.invalidOpcode pc opc)
  | 0x8e => if ver.enablePqr then return .alu32Reg .mul w.dst w.src else throw (.invalidOpcode pc opc)
  | 0x96 => if ver.enablePqr then return .alu64Imm .mul w.dst immS else throw (.invalidOpcode pc opc)
  | 0x9e => if ver.enablePqr then return .alu64Reg .mul w.dst w.src else throw (.invalidOpcode pc opc)
  | 0xa6 => if ver.enableJmp32 then return .jcc32Imm .lt w.dst w.off immS else throw (.invalidOpcode pc opc)
  | 0xae => if ver.enableJmp32 then return .jcc32Reg .lt w.dst w.src w.off else throw (.invalidOpcode pc opc)
  | 0xb6 =>
    if ver.enablePqr then return .alu64Imm .shmul w.dst immS
    else if ver.enableJmp32 then return .jcc32Imm .le w.dst w.off immS
    else throw (.invalidOpcode pc opc)
  | 0xbe =>
    if ver.enablePqr then return .alu64Reg .shmul w.dst w.src
    else if ver.enableJmp32 then return .jcc32Reg .le w.dst w.src w.off
    else throw (.invalidOpcode pc opc)
  | 0xc6 =>
    if ver.enablePqr then return .alu32Imm .sdiv w.dst immS
    else if ver.enableJmp32 then return .jcc32Imm .slt w.dst w.off immS
    else throw (.invalidOpcode pc opc)
  | 0xce =>
    if ver.enablePqr then return .alu32Reg .sdiv w.dst w.src
    else if ver.enableJmp32 then return .jcc32Reg .slt w.dst w.src w.off
    else throw (.invalidOpcode pc opc)
  | 0xd6 =>
    if ver.enablePqr then return .alu64Imm .sdiv w.dst immS
    else if ver.enableJmp32 then return .jcc32Imm .sle w.dst w.off immS
    else throw (.invalidOpcode pc opc)
  | 0xde =>
    if ver.enablePqr then return .alu64Reg .sdiv w.dst w.src
    else if ver.enableJmp32 then return .jcc32Reg .sle w.dst w.src w.off
    else throw (.invalidOpcode pc opc)
  | 0xe6 => if ver.enablePqr then return .alu32Imm .smod w.dst immS else throw (.invalidOpcode pc opc)
  | 0xee => if ver.enablePqr then return .alu32Reg .smod w.dst w.src else throw (.invalidOpcode pc opc)
  | 0xf6 => if ver.enablePqr then return .alu64Imm .smod w.dst immS else throw (.invalidOpcode pc opc)
  | 0xfe => if ver.enablePqr then return .alu64Reg .smod w.dst w.src else throw (.invalidOpcode pc opc)
  -- Endianness (`LE` = 0xd4 disabled in V2, `BE` = 0xdc always enabled)
  | 0xd4 =>
    if ver.disableLe then throw (.invalidOpcode pc opc)
    match w.imm with
    | 16 => return .endian .le16 w.dst
    | 32 => return .endian .le32 w.dst
    | 64 => return .endian .le64 w.dst
    | _  => throw (.invalidEndianImm pc w.imm)
  | 0xdc =>
    match w.imm with
    | 16 => return .endian .be16 w.dst
    | 32 => return .endian .be32 w.dst
    | 64 => return .endian .be64 w.dst
    | _  => throw (.invalidEndianImm pc w.imm)
  -- 64-bit branches (`BPF_JMP64`)
  | 0x05 => return .ja w.off
  | 0x15 => return .jcc64Imm .eq  w.dst w.off immS
  | 0x25 => return .jcc64Imm .gt  w.dst w.off immS
  | 0x35 => return .jcc64Imm .ge  w.dst w.off immS
  | 0x45 => return .jcc64Imm .set w.dst w.off immS
  | 0x55 => return .jcc64Imm .ne  w.dst w.off immS
  | 0x65 => return .jcc64Imm .sgt w.dst w.off immS
  | 0x75 => return .jcc64Imm .sge w.dst w.off immS
  | 0xa5 => return .jcc64Imm .lt  w.dst w.off immS
  | 0xb5 => return .jcc64Imm .le  w.dst w.off immS
  | 0xc5 => return .jcc64Imm .slt w.dst w.off immS
  | 0xd5 => return .jcc64Imm .sle w.dst w.off immS
  | 0x1d => return .jcc64Reg .eq  w.dst w.src w.off
  | 0x2d => return .jcc64Reg .gt  w.dst w.src w.off
  | 0x3d => return .jcc64Reg .ge  w.dst w.src w.off
  | 0x4d => return .jcc64Reg .set w.dst w.src w.off
  | 0x5d => return .jcc64Reg .ne  w.dst w.src w.off
  | 0x6d => return .jcc64Reg .sgt w.dst w.src w.off
  | 0x7d => return .jcc64Reg .sge w.dst w.src w.off
  | 0xad => return .jcc64Reg .lt  w.dst w.src w.off
  | 0xbd => return .jcc64Reg .le  w.dst w.src w.off
  | 0xcd => return .jcc64Reg .slt w.dst w.src w.off
  | 0xdd => return .jcc64Reg .sle w.dst w.src w.off
  -- Calls & exit
  | 0x85 =>
    if ver.staticSyscalls then
      if w.src == 1 then
        let tgt : Int := (pc : Int) + 1 + immS.toInt
        if tgt < 0 || tgt ≥ numInsns then throw (.callOutOfBounds pc tgt)
        return .callImm tgt.toNat
      else if w.src == 0 then
        return .callSyscall w.imm
      else
        throw (.invalidOpcode pc opc)
    else
      -- V0..V2: `src = 0` is syscall hash (or relocated internal call handled at ELF load).
      if w.src == 1 then
        let tgt : Int := (pc : Int) + 1 + immS.toInt
        if tgt < 0 || tgt ≥ numInsns then throw (.callOutOfBounds pc tgt)
        return .callImm tgt.toNat
      else
        return .callSyscall w.imm
  | 0x8d =>
    let r : Reg :=
      if ver.callxUsesDst then w.dst
      else if ver.callxUsesSrc then w.src
      else (w.imm &&& 0xFF).toUInt8
    return .callReg r
  | 0x95 | 0x9d => return .exit
  | _ => throw (.invalidOpcode pc opc)

/-! ### Static Verifier & Basic Block Partitioner -/

/-- Check register validity and `r10` immutability for a decoded instruction. -/
def checkInsnStatic (ver : Version) (pc numInsns : Nat) (insn : Insn) : Except VerifyError Unit := do
  let checkSrc (r : Reg) : Except VerifyError Unit :=
    if r > 10 then throw (.invalidRegister pc r) else pure ()
  let checkDstWrite (r : Reg) : Except VerifyError Unit :=
    if r > 10 then throw (.invalidRegister pc r)
    else if r == 10 then throw (.writeToR10 pc)
    else pure ()
  let checkShift (imm : Int32) (bits : Int) : Except VerifyError Unit :=
    if imm.toInt < 0 || imm.toInt ≥ bits then throw (.shiftOverflowImm pc imm) else pure ()
  let checkDivImm (imm : Int32) : Except VerifyError Unit :=
    if imm == 0 then throw (.divByZeroImm pc) else pure ()
  let checkJmpOff (off : Int16) : Except VerifyError Unit :=
    let tgt : Int := (pc : Int) + 1 + off.toInt
    if tgt < 0 || tgt ≥ numInsns then throw (.jumpOutOfBounds pc tgt) else pure ()
  match insn with
  | .alu64Imm op dst imm =>
    if dst == 10 && op == .add && ver.manualStackFrameBump then
      if imm.toInt % 64 != 0 then throw (.unalignedStackBump pc imm)
    else
      checkDstWrite dst
    match op with
    | .div | .mod | .sdiv | .smod => checkDivImm imm
    | .lsh | .rsh | .arsh => checkShift imm 64
    | _ => pure ()
  | .alu64Reg _ dst src =>
    checkDstWrite dst; checkSrc src
  | .alu32Imm op dst imm =>
    checkDstWrite dst
    match op with
    | .div | .mod | .sdiv | .smod => checkDivImm imm
    | .lsh | .rsh | .arsh => checkShift imm 32
    | _ => pure ()
  | .alu32Reg _ dst src =>
    checkDstWrite dst; checkSrc src
  | .endian _ dst =>
    checkDstWrite dst
  | .lddw dst _ =>
    checkDstWrite dst
  | .ldx _ dst src _ =>
    checkDstWrite dst; checkSrc src
  | .stx _ dst src _ =>
    checkSrc dst; checkSrc src
  | .stImm _ dst _ _ =>
    checkSrc dst
  | .ja off =>
    checkJmpOff off
  | .jcc64Imm _ dst off _ =>
    checkSrc dst; checkJmpOff off
  | .jcc64Reg _ dst src off =>
    checkSrc dst; checkSrc src; checkJmpOff off
  | .jcc32Imm _ dst off _ =>
    checkSrc dst; checkJmpOff off
  | .jcc32Reg _ dst src off =>
    checkSrc dst; checkSrc src; checkJmpOff off
  | .callImm tgt =>
    if tgt ≥ numInsns then throw (.callOutOfBounds pc tgt)
  | .callSyscall _ => pure ()
  | .callReg r =>
    if r ≥ 10 then throw (.invalidRegister pc r)
  | .exit => pure ()

/-- A decoded basic block starting at sBPF PC `startPc` with `insnCount` instructions (CU cost). -/
structure BasicBlock where
  startPc   : Nat
  endPc     : Nat   -- exclusive sBPF PC
  insnCount : Nat   -- exact number of sBPF instructions (1 CU each, including LDDW = 1)
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Fully verified sBPF program ready for Eager or On-the-Fly JIT compilation. -/
structure VerifiedProgram where
  version    : Version
  entryPc    : Nat
  numSlots   : Nat
  /-- Slot array indexed by sBPF PC: `some insn` for instruction start, `none` for LDDW slot 2. -/
  insns      : Array (Option Insn)
  /-- `isLeader[pc] = true` iff `pc` begins a basic block. -/
  isLeader   : Array Bool
  /-- Ordered list of basic blocks covering all valid instruction PCs. -/
  blocks     : Array BasicBlock
  /-- Map from `pc` to `blockIndex` (`none` if `pc` is not a block leader). -/
  pcToBlock  : Array (Option Nat)
  deriving Repr, Inhabited

/-- Compute jump target PC (when verified in bounds). -/
def jumpTargetPc (pc : Nat) (off : Int16) : Nat :=
  ((pc : Int) + 1 + off.toInt).toNat

/-- Verify raw `.text` bytes and partition into basic blocks. -/
def verifyProgram (ver : Version) (text : ByteArray) (entryPc : Nat := 0) :
    Except VerifyError VerifiedProgram := do
  if text.size == 0 then throw .emptyProgram
  if text.size % 8 != 0 then throw .unalignedText
  let numSlots := text.size / 8
  if entryPc ≥ numSlots then throw (.callOutOfBounds 0 entryPc)
  let mut insns : Array (Option Insn) := Array.replicate numSlots none
  let mut pc : Nat := 0
  while pc < numSlots do
    let insn ← decodeAt ver text pc
    checkInsnStatic ver pc numSlots insn
    insns := insns.set! pc (some insn)
    pc := pc + insn.slots
  -- Second pass: ensure no branch/call/entry lands on LDDW slot 2, and mark basic-block leaders.
  if insns[entryPc]!.isNone then throw (.jumpIntoLddwMiddle 0 entryPc)
  let mut isLeader : Array Bool := Array.replicate numSlots false
  isLeader := isLeader.set! 0 true
  isLeader := isLeader.set! entryPc true
  for i in [0:numSlots] do
    match insns[i]! with
    | none => pure ()
    | some insn =>
      let checkTgt (tgt : Nat) : Except VerifyError Unit :=
        if tgt ≥ numSlots then throw (.jumpOutOfBounds i tgt)
        else if insns[tgt]!.isNone then throw (.jumpIntoLddwMiddle i tgt)
        else pure ()
      match insn with
      | .ja off =>
        let tgt := jumpTargetPc i off
        checkTgt tgt
        isLeader := isLeader.set! tgt true
        if i + 1 < numSlots then isLeader := isLeader.set! (i + 1) true
      | .jcc64Imm _ _ off _ | .jcc64Reg _ _ _ off
      | .jcc32Imm _ _ off _ | .jcc32Reg _ _ _ off =>
        let tgt := jumpTargetPc i off
        checkTgt tgt
        isLeader := isLeader.set! tgt true
        if i + 1 < numSlots then isLeader := isLeader.set! (i + 1) true
      | .callImm tgt =>
        checkTgt tgt
        isLeader := isLeader.set! tgt true
        if i + 1 < numSlots then isLeader := isLeader.set! (i + 1) true
      | .callSyscall _ | .callReg _ | .exit =>
        if i + 1 < numSlots then isLeader := isLeader.set! (i + 1) true
      | _ => pure ()
  -- Third pass: build contiguous BasicBlocks.
  let mut blocks : Array BasicBlock := #[]
  let mut pcToBlock : Array (Option Nat) := Array.replicate numSlots none
  let mut cur : Nat := 0
  while cur < numSlots do
    match insns[cur]! with
    | none => cur := cur + 1
    | some _ =>
      let startPc := cur
      let mut count : Nat := 0
      let mut stop := false
      while cur < numSlots && !stop do
        match insns[cur]! with
        | none => cur := cur + 1
        | some insn =>
          count := count + 1
          let nextPc := cur + insn.slots
          cur := nextPc
          if insn.isBlockTerminator then
            stop := true
          else if cur < numSlots && isLeader[cur]! then
            stop := true
      let blkIdx := blocks.size
      pcToBlock := pcToBlock.set! startPc (some blkIdx)
      blocks := blocks.push { startPc, endPc := cur, insnCount := count }
  return { version := ver, entryPc, numSlots, insns, isLeader, blocks, pcToBlock }

/-! ### Minimal Strict ELF64 `.so` Loader (sBPF v0..v3) -/

structure LoadedElf where
  version     : Version
  rodata      : ByteArray
  rodataVaddr : UInt64
  text        : ByteArray
  textVaddr   : UInt64
  entryPc     : Nat
  deriving Inhabited

/-- Parse an sBPF ELF64 little-endian shared object (`.so`) supporting V0..V3. -/
def parseElf (elf : ByteArray) : Except VerifyError LoadedElf := do
  if elf.size < 64 then throw (.invalidElf "ELF header < 64 bytes")
  -- Magic `\x7fELF`, ELFCLASS64 (2), ELFDATA2LSB (1), EV_CURRENT (1)
  if elf.get! 0 != 0x7f || elf.get! 1 != 0x45 || elf.get! 2 != 0x4c || elf.get! 3 != 0x46 then
    throw (.invalidElf "bad ELF magic")
  if elf.get! 4 != 2 || elf.get! 5 != 1 then
    throw (.invalidElf "expected ELF64 little-endian")
  let eMachine := readU16LE elf 18
  if eMachine != 247 && eMachine != 263 then -- EM_BPF (247) or EM_SBPF (263)
    throw (.invalidElf s!"unsupported e_machine {eMachine}")
  let eEntry := readU64LE elf 24
  let ePhoff := (readU64LE elf 32).toNat
  let eFlags := readU32LE elf 48
  let ePhentsize := (readU16LE elf 54).toNat
  let ePhnum := (readU16LE elf 56).toNat
  let some ver := Version.ofFlags eFlags | throw (.invalidElf s!"unsupported sBPF e_flags {eFlags}")
  if ePhentsize < 56 || ePhoff + ePhnum * ePhentsize > elf.size then
    throw (.invalidElf "invalid program header table")
  let mut text : ByteArray := ByteArray.empty
  let mut textVaddr : UInt64 := 0x100000000
  let mut rodata : ByteArray := ByteArray.empty
  let mut rodataVaddr : UInt64 := if ver.lowerRodataVaddr then 0 else 0x100000000
  let mut foundText := false
  for i in [0:ePhnum] do
    let off := ePhoff + i * ePhentsize
    let pType := readU32LE elf off
    let pFlags := readU32LE elf (off + 4)
    let pOffset := (readU64LE elf (off + 8)).toNat
    let pVaddr := readU64LE elf (off + 16)
    let pFilesz := (readU64LE elf (off + 32)).toNat
    if pType == 1 then -- PT_LOAD
      if pOffset + pFilesz > elf.size then
        throw (.invalidElf "PT_LOAD out of bounds")
      let slice := elf.extract pOffset (pOffset + pFilesz)
      if (pFlags &&& 1) != 0 then -- PF_X (executable text)
        text := slice
        textVaddr := if pVaddr < 0x100000000 then pVaddr + 0x100000000 else pVaddr
        foundText := true
      else if (pFlags &&& 4) != 0 then -- PF_R (rodata)
        rodata := slice
        rodataVaddr := pVaddr
  if !foundText then
    throw (.invalidElf "no executable PT_LOAD segment")
  let entryOff : UInt64 :=
    if eEntry ≥ textVaddr then eEntry - textVaddr
    else if eEntry + 0x100000000 ≥ textVaddr then (eEntry + 0x100000000) - textVaddr
    else 0
  if entryOff.toNat % 8 != 0 || entryOff.toNat ≥ text.size then
    throw (.invalidElf "entry point out of .text bounds")
  return {
    version := ver
    rodata
    rodataVaddr
    text
    textVaddr
    entryPc := entryOff.toNat / 8
  }

end LeanSvmJit.Sbpf
