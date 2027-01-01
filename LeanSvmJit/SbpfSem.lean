/-
  LeanSvmJit.SbpfSem
  Formal executable operational semantics of Solana sBPF v0..v3 (zero external dependencies).

  Defines:
  - 4-region Solana VM guest memory (`0x0`/`0x1_0000_0000` rodata RO, `0x2_0000_0000` stack RW,
    `0x3_0000_0000` heap RW, `0x4_0000_0000` input RW) with exact bounds & RO checks.
  - 11 guest registers (`r0..r10`), PC, call-frame stack (depth `< 64`), and CU meter.
  - Exact deterministic single-step semantics `stepInsn` matching Agave 4.x / `solana-sbpf` 0.26.0.
  - Exact exit status codes shared 1:1 with the x86-64 JIT runtime (`ExitCode`).
-/

import LeanSvmJit.Sbpf

namespace LeanSvmJit.Sbpf

/-- Shared exit status codes between formal sBPF semantics, Lean x86-64 JIT, and Rust runtime. -/
inductive ExitCode where
  | ok                  -- 0: clean top-level `exit` (`r0` holds return value)
  | outOfCompute        -- 1: CU budget exhausted
  | divByZeroOrOverflow -- 2: divide/modulo by 0 or signed `INT_MIN / -1`
  | accessViolation     -- 3: out-of-bounds memory read/write or write to RO segment
  | callDepthExceeded   -- 4: internal call depth >= 64
  | invalidCallTarget   -- 5: `callx` to non-executable / unaligned / LDDW-mid target
  | executionOverrun    -- 6: fell off end of `.text`
  | syscallAbort        -- 7: syscall returned error / `abort` / `sol_panic_`
  deriving Repr, BEq, DecidableEq, Inhabited

def ExitCode.toUInt32 : ExitCode → UInt32
  | .ok                  => 0
  | .outOfCompute        => 1
  | .divByZeroOrOverflow => 2
  | .accessViolation     => 3
  | .callDepthExceeded   => 4
  | .invalidCallTarget   => 5
  | .executionOverrun    => 6
  | .syscallAbort        => 7

/-- Virtual memory region descriptor (4 regions: rodata, stack, heap, input). -/
structure MemRegion where
  vaddr    : UInt64
  data     : ByteArray
  writable : Bool
  deriving Inhabited

/-- 4-region Solana VM memory space. -/
structure GuestMem where
  rodata : MemRegion
  stack  : MemRegion
  heap   : MemRegion
  input  : MemRegion
  deriving Inhabited

/-- Translate `[vaddr, vaddr + len)` within a single region (overflow-safe). -/
def MemRegion.offsetOf (r : MemRegion) (vaddr len : UInt64) : Option Nat :=
  if vaddr ≥ r.vaddr then
    let off := vaddr - r.vaddr
    if off.toNat + len.toNat ≤ r.data.size then
      some off.toNat
    else none
  else none

/-- Read `w` little-endian bytes from guest memory, returning `none` on access violation. -/
def GuestMem.load (m : GuestMem) (w : MemWidth) (vaddr : UInt64) : Option UInt64 :=
  let len := w.bytes
  let readFrom (r : MemRegion) : Option UInt64 :=
    match r.offsetOf vaddr len with
    | none => none
    | some off =>
      match w with
      | .b1 => some (r.data.get! off).toUInt64
      | .b2 => some (readU16LE r.data off).toUInt64
      | .b4 => some (readU32LE r.data off).toUInt64
      | .b8 => some (readU64LE r.data off)
  match readFrom m.stack with
  | some v => some v
  | none =>
    match readFrom m.input with
    | some v => some v
    | none =>
      match readFrom m.heap with
      | some v => some v
      | none => readFrom m.rodata

def writeBytesLE (b : ByteArray) (off : Nat) (w : MemWidth) (val : UInt64) : ByteArray :=
  match w with
  | .b1 => b.set! off (val &&& 0xFF).toUInt8
  | .b2 =>
    let b := b.set! off (val &&& 0xFF).toUInt8
    b.set! (off + 1) ((val >>> 8) &&& 0xFF).toUInt8
  | .b4 =>
    let b := b.set! off (val &&& 0xFF).toUInt8
    let b := b.set! (off + 1) ((val >>> 8) &&& 0xFF).toUInt8
    let b := b.set! (off + 2) ((val >>> 16) &&& 0xFF).toUInt8
    b.set! (off + 3) ((val >>> 24) &&& 0xFF).toUInt8
  | .b8 =>
    let b := b.set! off (val &&& 0xFF).toUInt8
    let b := b.set! (off + 1) ((val >>> 8) &&& 0xFF).toUInt8
    let b := b.set! (off + 2) ((val >>> 16) &&& 0xFF).toUInt8
    let b := b.set! (off + 3) ((val >>> 24) &&& 0xFF).toUInt8
    let b := b.set! (off + 4) ((val >>> 32) &&& 0xFF).toUInt8
    let b := b.set! (off + 5) ((val >>> 40) &&& 0xFF).toUInt8
    let b := b.set! (off + 6) ((val >>> 48) &&& 0xFF).toUInt8
    b.set! (off + 7) ((val >>> 56) &&& 0xFF).toUInt8

/-- Write `w` little-endian bytes to a writable guest memory region; RO writes fail with `none`. -/
def GuestMem.store (m : GuestMem) (w : MemWidth) (vaddr val : UInt64) : Option GuestMem :=
  let len := w.bytes
  match m.stack.offsetOf vaddr len with
  | some off =>
    if m.stack.writable then
      some { m with stack := { m.stack with data := writeBytesLE m.stack.data off w val } }
    else none
  | none =>
    match m.input.offsetOf vaddr len with
    | some off =>
      if m.input.writable then
        some { m with input := { m.input with data := writeBytesLE m.input.data off w val } }
      else none
    | none =>
      match m.heap.offsetOf vaddr len with
      | some off =>
        if m.heap.writable then
          some { m with heap := { m.heap with data := writeBytesLE m.heap.data off w val } }
        else none
      | none => none -- rodata is never writable

/-- Saved sBPF call frame (mirrors `solana-sbpf` CallFrame). -/
structure CallFrame where
  savedR6  : UInt64
  savedR7  : UInt64
  savedR8  : UInt64
  savedR9  : UInt64
  savedR10 : UInt64
  returnPc : Nat
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Complete sBPF architectural VM state. -/
structure VmState where
  regs   : Array UInt64       -- length 11 (`r0..r10`)
  pc     : Nat                -- current sBPF instruction index
  cu     : Int64              -- remaining compute units
  frames : Array CallFrame    -- active call stack (`size < 64`)
  mem    : GuestMem
  deriving Inhabited

def VmState.getReg (s : VmState) (r : Reg) : UInt64 :=
  s.regs[r.toNat]!

def VmState.setReg (s : VmState) (r : Reg) (v : UInt64) : VmState :=
  { s with regs := s.regs.set! r.toNat v }

/-! ### Exact 64-bit / 32-bit Arithmetic Helpers -/

/-- Sign-extend a 32-bit signed immediate to `UInt64` (standard BPF immediate widening). -/
def sext32To64 (x : Int32) : UInt64 :=
  Int64.toUInt64 (Int64.ofInt x.toInt)

/-- Zero-extend low 32 bits of `UInt64`. -/
def zext32 (x : UInt64) : UInt64 :=
  x &&& 0xFFFFFFFF

/-- Sign-extend low 32 bits of `UInt64` to `UInt64`. -/
def sextLow32 (x : UInt64) : UInt64 :=
  sext32To64 (Int32.ofUInt32 x.toUInt32)

/-- Arithmetic right shift on 64-bit value by `sh &&& 63`. -/
def arsh64 (x sh : UInt64) : UInt64 :=
  let s : Nat := (sh &&& 63).toNat
  let hi := x >>> s.toUInt64
  if (x &&& 0x8000000000000000) != 0 && s > 0 then
    let mask : UInt64 := ((0xFFFFFFFFFFFFFFFF : UInt64) <<< (64 - s).toUInt64)
    hi ||| mask
  else hi

/-- Arithmetic right shift on 32-bit value by `sh &&& 31`, zero-extended to 64 bits. -/
def arsh32 (x sh : UInt64) : UInt64 :=
  let x32 : UInt32 := x.toUInt32
  let s : Nat := (sh &&& 31).toNat
  let hi : UInt32 := x32 >>> s.toUInt32
  let res : UInt32 :=
    if (x32 &&& 0x80000000) != 0 && s > 0 then
      let mask : UInt32 := ((0xFFFFFFFF : UInt32) <<< (32 - s).toUInt32)
      hi ||| mask
    else hi
  res.toUInt64

/-- Signed 64-bit division matching Rust/x86-64 `idiv` (truncation toward zero);
    returns `none` on `divisor == 0` or `INT64_MIN / -1` (so hardware `#DE` never occurs). -/
def sdiv64Checked (a b : UInt64) : Option UInt64 :=
  let sa : Int := (Int64.ofUInt64 a).toInt
  let sb : Int := (Int64.ofUInt64 b).toInt
  if sb == 0 then none
  else if a == 0x8000000000000000 && b == 0xFFFFFFFFFFFFFFFF then none
  else some (Int64.toUInt64 (Int64.ofInt (Int.tdiv sa sb)))

/-- Signed 64-bit remainder matching Rust/x86-64 `idiv` (truncation toward zero);
    returns `none` on `divisor == 0` or `INT64_MIN % -1`. -/
def smod64Checked (a b : UInt64) : Option UInt64 :=
  let sa : Int := (Int64.ofUInt64 a).toInt
  let sb : Int := (Int64.ofUInt64 b).toInt
  if sb == 0 then none
  else if a == 0x8000000000000000 && b == 0xFFFFFFFFFFFFFFFF then none
  else some (Int64.toUInt64 (Int64.ofInt (Int.tmod sa sb)))

/-- Signed 32-bit division; returns `none` on `0` or `INT32_MIN / -1`. -/
def sdiv32Checked (a b : UInt32) : Option UInt32 :=
  let sa : Int := (Int32.ofUInt32 a).toInt
  let sb : Int := (Int32.ofUInt32 b).toInt
  if sb == 0 then none
  else if a == 0x80000000 && b == 0xFFFFFFFF then none
  else some (Int32.toUInt32 (Int32.ofInt (Int.tdiv sa sb)))

/-- Signed 32-bit remainder; returns `none` on `0` or `INT32_MIN % -1`. -/
def smod32Checked (a b : UInt32) : Option UInt32 :=
  let sa : Int := (Int32.ofUInt32 a).toInt
  let sb : Int := (Int32.ofUInt32 b).toInt
  if sb == 0 then none
  else if a == 0x80000000 && b == 0xFFFFFFFF then none
  else some (Int32.toUInt32 (Int32.ofInt (Int.tmod sa sb)))

/-- Evaluate 64-bit ALU operation (returns `none` on divide-by-zero / signed divide overflow). -/
def evalAlu64 (ver : Version) (op : AluOp) (isImm : Bool) (a b : UInt64) : Option UInt64 :=
  match op with
  | .add   => some (a + b)
  | .sub   => if isImm && ver.swapSubImm then some (b - a) else some (a - b)
  | .mul   => some (a * b)
  | .div   =>
    let d := if isImm && ver.enablePqr then zext32 b else b
    if d == 0 then none else some (a / d)
  | .mod   =>
    let d := if isImm && ver.enablePqr then zext32 b else b
    if d == 0 then none else some (a % d)
  | .sdiv  => sdiv64Checked a b
  | .smod  => smod64Checked a b
  | .or    => some (a ||| b)
  | .and   => some (a &&& b)
  | .lsh   => some (a <<< (b &&& 63))
  | .rsh   => some (a >>> (b &&& 63))
  | .neg   => some (0 - a)
  | .xor   => some (a ^^^ b)
  | .mov   => some b
  | .arsh  => some (arsh64 a b)
  | .uhmul =>
    let d := if isImm then zext32 b else b
    let prod : Nat := a.toNat * d.toNat
    some (UInt64.ofNat (prod / (2 ^ 64)))
  | .shmul =>
    let sa : Int := (Int64.ofUInt64 a).toInt
    let sb : Int := (Int64.ofUInt64 b).toInt
    let prod : Int := sa * sb
    some (Int64.toUInt64 (Int64.ofInt (prod / (2 ^ 64 : Int))))
  | .hor64 => some (a ||| ((zext32 b) <<< 32))

/-- Evaluate 32-bit ALU operation matching Agave 4.x / `solana-sbpf` 0.26.0 sign/zero extension. -/
def evalAlu32 (ver : Version) (op : AluOp) (isImm : Bool) (a b : UInt64) : Option UInt64 :=
  let a32 : UInt32 := a.toUInt32
  let b32 : UInt32 := b.toUInt32
  let extRes (r : UInt32) : UInt64 :=
    if ver.explicitSignExt then r.toUInt64 else sext32To64 (Int32.ofUInt32 r)
  match op with
  | .add  => some (extRes (a32 + b32))
  | .sub  =>
    let r := if isImm && ver.swapSubImm then b32 - a32 else a32 - b32
    some (extRes r)
  | .mul  =>
    if ver.enablePqr then some ((a32 * b32).toUInt64)
    else some (extRes (a32 * b32))
  | .div  => if b32 == 0 then none else some ((a32 / b32).toUInt64)
  | .mod  => if b32 == 0 then none else some ((a32 % b32).toUInt64)
  | .sdiv => (sdiv32Checked a32 b32).map UInt32.toUInt64
  | .smod => (smod32Checked a32 b32).map UInt32.toUInt64
  | .or   => some ((a32 ||| b32).toUInt64)
  | .and  => some ((a32 &&& b32).toUInt64)
  | .lsh  => some ((a32 <<< (b32 &&& 31)).toUInt64)
  | .rsh  => some ((a32 >>> (b32 &&& 31)).toUInt64)
  | .neg  => some ((0 - a32).toUInt64)
  | .xor  => some ((a32 ^^^ b32).toUInt64)
  | .mov  =>
    if !isImm && ver.explicitSignExt then some (sext32To64 (Int32.ofUInt32 b32))
    else some b32.toUInt64
  | .arsh => some (arsh32 a b)
  | .uhmul | .shmul | .hor64 => none

/-- Byte-swap helpers for `BE`/`LE` endianness instructions. -/
def bswap16 (x : UInt64) : UInt64 :=
  ((x &&& 0x00FF) <<< 8) ||| ((x &&& 0xFF00) >>> 8)

def bswap32 (x : UInt64) : UInt64 :=
  ((x &&& 0x000000FF) <<< 24) |||
  ((x &&& 0x0000FF00) <<< 8) |||
  ((x &&& 0x00FF0000) >>> 8) |||
  ((x &&& 0xFF000000) >>> 24)

def bswap64 (x : UInt64) : UInt64 :=
  (bswap32 (x &&& 0xFFFFFFFF) <<< 32) ||| bswap32 (x >>> 32)

def evalEndian (k : EndianKind) (x : UInt64) : UInt64 :=
  match k with
  | .le16 => x &&& 0xFFFF
  | .le32 => x &&& 0xFFFFFFFF
  | .le64 => x
  | .be16 => bswap16 x
  | .be32 => bswap32 x
  | .be64 => bswap64 x

/-- Evaluate 64-bit branch condition. -/
def evalJcc64 (c : JmpCond) (a b : UInt64) : Bool :=
  let sa : Int := (Int64.ofUInt64 a).toInt
  let sb : Int := (Int64.ofUInt64 b).toInt
  match c with
  | .eq  => a == b
  | .gt  => a > b
  | .ge  => a ≥ b
  | .set => (a &&& b) != 0
  | .ne  => a != b
  | .sgt => sa > sb
  | .sge => sa ≥ sb
  | .lt  => a < b
  | .le  => a ≤ b
  | .slt => sa < sb
  | .sle => sa ≤ sb

/-- Evaluate 32-bit branch condition. -/
def evalJcc32 (c : JmpCond) (a b : UInt64) : Bool :=
  let a32 := a.toUInt32
  let b32 := b.toUInt32
  let sa : Int := (Int32.ofUInt32 a32).toInt
  let sb : Int := (Int32.ofUInt32 b32).toInt
  match c with
  | .eq  => a32 == b32
  | .gt  => a32 > b32
  | .ge  => a32 ≥ b32
  | .set => (a32 &&& b32) != 0
  | .ne  => a32 != b32
  | .sgt => sa > sb
  | .sge => sa ≥ sb
  | .lt  => a32 < b32
  | .le  => a32 ≤ b32
  | .slt => sa < sb
  | .sle => sa ≤ sb

/-- Result of executing a single sBPF instruction or a full program. -/
inductive StepOutcome where
  | cont (st : VmState)
  | halt (code : ExitCode) (st : VmState)
  deriving Inhabited

/-- Syscall hook signature (`hash → VmState → StepOutcome`). -/
abbrev SyscallHandler := UInt32 → VmState → StepOutcome

/-- Default no-op syscall handler (aborts unknown syscalls). -/
def defaultSyscallHandler : SyscallHandler := fun _ st => .halt .syscallAbort st

/-- Execute one sBPF instruction at `st.pc` (deducting 1 CU). -/
def stepInsn (prog : VerifiedProgram) (sys : SyscallHandler) (st : VmState) : StepOutcome :=
  if st.cu ≤ 0 then
    .halt .outOfCompute st
  else if st.pc ≥ prog.numSlots then
    .halt .executionOverrun st
  else
    match prog.insns[st.pc]! with
    | none => .halt .invalidCallTarget st
    | some insn =>
      let st := { st with cu := st.cu - 1 }
      let nextPc := st.pc + insn.slots
      match insn with
      | .alu64Imm op dst imm =>
        let b := sext32To64 imm
        match evalAlu64 prog.version op true (st.getReg dst) b with
        | none => .halt .divByZeroOrOverflow st
        | some v => .cont { st.setReg dst v with pc := nextPc }
      | .alu64Reg op dst src =>
        match evalAlu64 prog.version op false (st.getReg dst) (st.getReg src) with
        | none => .halt .divByZeroOrOverflow st
        | some v => .cont { st.setReg dst v with pc := nextPc }
      | .alu32Imm op dst imm =>
        let b := sext32To64 imm
        match evalAlu32 prog.version op true (st.getReg dst) b with
        | none => .halt .divByZeroOrOverflow st
        | some v => .cont { st.setReg dst v with pc := nextPc }
      | .alu32Reg op dst src =>
        match evalAlu32 prog.version op false (st.getReg dst) (st.getReg src) with
        | none => .halt .divByZeroOrOverflow st
        | some v => .cont { st.setReg dst v with pc := nextPc }
      | .endian k dst =>
        .cont { st.setReg dst (evalEndian k (st.getReg dst)) with pc := nextPc }
      | .lddw dst imm =>
        .cont { st.setReg dst imm with pc := nextPc }
      | .ldx w dst src off =>
        let addr := st.getReg src + Int64.toUInt64 (Int64.ofInt off.toInt)
        match st.mem.load w addr with
        | none => .halt .accessViolation st
        | some v => .cont { st.setReg dst v with pc := nextPc }
      | .stx w dst src off =>
        let addr := st.getReg dst + Int64.toUInt64 (Int64.ofInt off.toInt)
        match st.mem.store w addr (st.getReg src) with
        | none => .halt .accessViolation st
        | some mem' => .cont { st with mem := mem', pc := nextPc }
      | .stImm w dst off imm =>
        let addr := st.getReg dst + Int64.toUInt64 (Int64.ofInt off.toInt)
        match st.mem.store w addr (sext32To64 imm) with
        | none => .halt .accessViolation st
        | some mem' => .cont { st with mem := mem', pc := nextPc }
      | .ja off =>
        .cont { st with pc := jumpTargetPc st.pc off }
      | .jcc64Imm cond dst off imm =>
        let taken := evalJcc64 cond (st.getReg dst) (sext32To64 imm)
        .cont { st with pc := if taken then jumpTargetPc st.pc off else nextPc }
      | .jcc64Reg cond dst src off =>
        let taken := evalJcc64 cond (st.getReg dst) (st.getReg src)
        .cont { st with pc := if taken then jumpTargetPc st.pc off else nextPc }
      | .jcc32Imm cond dst off imm =>
        let taken := evalJcc32 cond (st.getReg dst) (sext32To64 imm)
        .cont { st with pc := if taken then jumpTargetPc st.pc off else nextPc }
      | .jcc32Reg cond dst src off =>
        let taken := evalJcc32 cond (st.getReg dst) (st.getReg src)
        .cont { st with pc := if taken then jumpTargetPc st.pc off else nextPc }
      | .callImm tgt =>
        if st.frames.size + 1 ≥ 64 then
          .halt .callDepthExceeded st
        else
          let frame : CallFrame := {
            savedR6 := st.getReg 6
            savedR7 := st.getReg 7
            savedR8 := st.getReg 8
            savedR9 := st.getReg 9
            savedR10 := st.getReg 10
            returnPc := nextPc
          }
          let bump : UInt64 :=
            if prog.version.manualStackFrameBump then 0
            else 4096
          let st' := { st.setReg 10 (st.getReg 10 + bump) with
                       frames := st.frames.push frame, pc := tgt }
          .cont st'
      | .callSyscall hash =>
        match sys hash { st with pc := nextPc } with
        | .cont st' => .cont st'
        | .halt c st' => .halt c st'
      | .callReg r =>
        let vaddr := st.getReg r
        if vaddr < 0x100000000 then .halt .invalidCallTarget st
        else
          let off := vaddr - 0x100000000
          if off.toNat % 8 != 0 then .halt .invalidCallTarget st
          else
            let tgt := off.toNat / 8
            if tgt ≥ prog.numSlots || prog.insns[tgt]!.isNone then
              .halt .invalidCallTarget st
            else if st.frames.size + 1 ≥ 64 then
              .halt .callDepthExceeded st
            else
              let frame : CallFrame := {
                savedR6 := st.getReg 6
                savedR7 := st.getReg 7
                savedR8 := st.getReg 8
                savedR9 := st.getReg 9
                savedR10 := st.getReg 10
                returnPc := nextPc
              }
              let bump : UInt64 :=
                if prog.version.manualStackFrameBump then 0
                else 4096
              let st' := { st.setReg 10 (st.getReg 10 + bump) with
                           frames := st.frames.push frame, pc := tgt }
              .cont st'
      | .exit =>
        if st.frames.size > 0 then
          let frame := st.frames.back!
          let st' := st.setReg 6 frame.savedR6
            |>.setReg 7 frame.savedR7
            |>.setReg 8 frame.savedR8
            |>.setReg 9 frame.savedR9
            |>.setReg 10 frame.savedR10
          .cont { st' with frames := st.frames.pop, pc := frame.returnPc }
        else
          .halt .ok st

/-- Run up to `fuel` steps of sBPF execution. -/
def runFuel (prog : VerifiedProgram) (sys : SyscallHandler) : Nat → VmState → StepOutcome
  | 0, st => .halt .outOfCompute st
  | n + 1, st =>
    match stepInsn prog sys st with
    | .halt c st' => .halt c st'
    | .cont st'   => runFuel prog sys n st'

end LeanSvmJit.Sbpf
