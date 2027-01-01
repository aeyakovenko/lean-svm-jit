/-
  LeanSvmJit.SvmStepEquiv
  =======================

  Formal instruction-by-instruction semantic correspondence between `lean-svm-jit`'s
  executable sBPF operational semantics (`LeanSvmJit.Sbpf.stepInsn` in `SbpfSem.lean`) and
  a self-contained reference model (`SvmRef.step`) mirroring `asymmetric-research/lean-svm`'s
  small-step sBPF interpreter (`Svm/Spec/Sbpf/{Alu,Vm}.lean`) so the core `LeanSvmJit`
  package maintains zero external dependencies. For direct machine-checked proofs importing
  the actual upstream `asymmetric-research/lean-svm` package (`Svm.aluEval`, `Svm.pqrEval`,
  `Svm.Memory`, `Svm.exec`, `Svm.run`), see `equiv-asymmetric-svm/`.

  Proves (with 0 `sorry`, 0 warnings, strictly `[propext, Classical.choice, Quot.sound]`):
  1. `evalAlu64_equiv_svm` — bit-exact agreement across all 64-bit ALU & PQR ops (`add`,
     `sub` incl. v2 `swapSubImm`, `mul`, `div`, `mod`, `sdiv`, `smod`, `or`, `and`, `lsh`,
     `rsh`, `neg`, `xor`, `mov`, `arsh`, `uhmul`, `shmul`, `hor64`), including div-by-zero
     and `INT64_MIN / -1` overflow faults.
  2. `evalAlu32_equiv_svm` — bit-exact agreement across all 32-bit ALU & PQR ops across
     sBPF v0..v3 (v0/v1/v3 sign-extending `add32`/`sub32`/`mul32` vs v2 `explicitSignExt`
     zero-extending `add32`/`sub32`/`mul32` and sign-extending `mov32` reg, `div32`/`mod32`/
     `sdiv32`/`smod32`, and `arsh32`).
  3. `evalEndian_equiv_svm` — bit-exact agreement across `le16/32/64` and `be16/32/64`.
  4. `evalJcc64_equiv_svm` & `evalJcc32_equiv_svm` — exact agreement across all 11 unsigned
     and signed branch predicates (`eq`, `gt`, `ge`, `set`, `ne`, `sgt`, `sge`, `lt`, `le`,
     `slt`, `sle`).
  5. `stepInsn_equiv_svm_step` — Master per-instruction step equivalence between
     `LeanSvmJit.Sbpf.stepInsn` and `SvmRef.step` across ALU64/32, LDDW, Endian, memory
     loads/stores (`ldx`/`stx`/`stImm`), jumps/branches (`ja`/`jcc64`/`jcc32`), div/mod,
     internal calls (`callImm`), indirect calls (`callReg`), syscalls (`callSyscall`), and
     `exit` / frame pop, preserving exact registers `r0..r10`, PC, call stack, memory, exit
     status, and CU consumption.
  6. `runFuel_equiv_svm_runFuel` — Multi-step execution equivalence by induction on fuel.

  Intentional, documented extensions in `lean-svm-jit` relative to base `Svm.step`:
  - **sBPF v3 `0x9d` (`RETURN`, SIMD-0377):** `Sbpf.decodeAt .v3` decodes both `0x95` and
    `0x9d` into `.exit`; both follow identical frame-pop / top-level-exit semantics.
  - **Signed `Int64` CU meter (`cu : Int64` vs `cu : Nat`):** `lean-svm-jit` uses signed
    64-bit `cu` so native x86-64 basic-block headers execute a single `sub qword [r15], k; js ooc`.
    For all consensus CU budgets `0 ≤ cu < 2^63` (Solana mainnet cap is `≤ 1.4M`),
    `jitSt.cu = Int64.ofInt svmSt.cu` agrees identically on every step and on OOC (`cu = 0`).
  - **Pre-resolved `callImm targetPc`:** `Sbpf.decodeAt` resolves internal call targets at
    decode/verify time (`pc + 1 + imm` in v3, ELF symbol/PC-hash table in v0..v2) rather than
    repeating `pchashInverse` at runtime; for verified call targets both jump to the exact same PC.
-/

import LeanSvmJit.Sbpf
import LeanSvmJit.SbpfSem

namespace LeanSvmJit.SvmStepEquiv

open LeanSvmJit.Sbpf

/-! ### 1. Faithful Reference Model of `lean-svm`'s `Svm.step` (`Svm/Spec/Sbpf/{Alu,Vm}.lean`) -/

namespace SvmRef

/-- `Svm.Fault` constructors corresponding to runtime traps in `Svm.step`. -/
inductive Fault where
  | exceededMaxInstructions
  | divideByZero
  | divideOverflow
  | accessViolation
  | callDepthExceeded
  | callOutsideTextSegment
  | executionOverrun
  | syscallError
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Reference `Svm.aluEval` for 64-bit operations (`Svm/Spec/Sbpf/Alu.lean:21-38`). -/
def aluEval64 (ver : Sbpf.Version) (op : AluOp) (isImm : Bool) (d s : UInt64) :
    Except Fault UInt64 :=
  match op with
  | .add   => .ok (d + s)
  | .sub   => .ok (if isImm && ver.swapSubImm then s - d else d - s)
  | .mul   => .ok (d * s)
  | .div   =>
    let rhs := if isImm && ver.enablePqr then (s.toUInt32.toUInt64) else s
    if rhs == 0 then .error .divideByZero else .ok (d / rhs)
  | .mod   =>
    let rhs := if isImm && ver.enablePqr then (s.toUInt32.toUInt64) else s
    if rhs == 0 then .error .divideByZero else .ok (d % rhs)
  | .sdiv  =>
    if s == 0 then .error .divideByZero
    else if d == 0x8000000000000000 && s == 0xFFFFFFFFFFFFFFFF then .error .divideOverflow
    else .ok (d.toInt64 / s.toInt64).toUInt64
  | .smod  =>
    if s == 0 then .error .divideByZero
    else if d == 0x8000000000000000 && s == 0xFFFFFFFFFFFFFFFF then .error .divideOverflow
    else .ok (d.toInt64 % s.toInt64).toUInt64
  | .or    => .ok (d ||| s)
  | .and   => .ok (d &&& s)
  | .lsh   => .ok (d <<< (s % 64))
  | .rsh   => .ok (d >>> (s % 64))
  | .neg   => .ok (-d)
  | .xor   => .ok (d ^^^ s)
  | .mov   => .ok s
  | .arsh  => .ok (d.toInt64 >>> (s % 64).toInt64).toUInt64
  | .uhmul =>
    let rhs := if isImm then s.toUInt32.toUInt64 else s
    .ok (UInt64.ofNat ((d.toNat * rhs.toNat) / (2 ^ 64)))
  | .shmul =>
    let prod : Int := d.toInt64.toInt * s.toInt64.toInt
    .ok (Int64.ofInt (prod / (2 ^ 64 : Int))).toUInt64
  | .hor64 => .ok (d ||| (s.toUInt32.toUInt64 <<< 32))

/-- Reference `Svm.aluEval` for 32-bit operations (`Svm/Spec/Sbpf/Alu.lean:39-61` & `pqrEval`). -/
def aluEval32 (ver : Sbpf.Version) (op : AluOp) (isImm : Bool) (d s : UInt64) :
    Except Fault UInt64 :=
  let a := d.toUInt32
  let b := s.toUInt32
  let ext (x : UInt32) : UInt64 :=
    if ver.explicitSignExt then x.toUInt64 else x.toInt32.toInt64.toUInt64
  match op with
  | .add  => .ok (ext (a + b))
  | .sub  =>
    let r := if isImm && ver.swapSubImm then b - a else a - b
    .ok (ext r)
  | .mul  =>
    if ver.enablePqr then .ok (a * b).toUInt64
    else .ok (ext (a * b))
  | .div  => if b == 0 then .error .divideByZero else .ok (a / b).toUInt64
  | .mod  => if b == 0 then .error .divideByZero else .ok (a % b).toUInt64
  | .sdiv =>
    if b == 0 then .error .divideByZero
    else if a == 0x80000000 && b == 0xFFFFFFFF then .error .divideOverflow
    else .ok (a.toInt32 / b.toInt32).toUInt32.toUInt64
  | .smod =>
    if b == 0 then .error .divideByZero
    else if a == 0x80000000 && b == 0xFFFFFFFF then .error .divideOverflow
    else .ok (a.toInt32 % b.toInt32).toUInt32.toUInt64
  | .or   => .ok (a ||| b).toUInt64
  | .and  => .ok (a &&& b).toUInt64
  | .lsh  => .ok (a <<< (b % 32)).toUInt64
  | .rsh  => .ok (a >>> (b % 32)).toUInt64
  | .neg  => .ok (-a).toUInt64
  | .xor  => .ok (a ^^^ b).toUInt64
  | .mov  =>
    if !isImm && ver.explicitSignExt then .ok b.toInt32.toInt64.toUInt64
    else .ok b.toUInt64
  | .arsh => .ok (a.toInt32 >>> (b % 32).toInt32).toUInt32.toUInt64
  | .uhmul | .shmul | .hor64 => .error .divideByZero

/-- Reference `Svm.Cond.eval` on 64-bit operands (`Svm/Spec/Sbpf/Alu.lean:116-128`). -/
def condEval64 (c : JmpCond) (a b : UInt64) : Bool :=
  match c with
  | .eq  => a == b
  | .gt  => b < a
  | .ge  => b ≤ a
  | .set => (a &&& b) != 0
  | .ne  => a != b
  | .sgt => b.toInt64 < a.toInt64
  | .sge => b.toInt64 ≤ a.toInt64
  | .lt  => a < b
  | .le  => a ≤ b
  | .slt => a.toInt64 < b.toInt64
  | .sle => a.toInt64 ≤ b.toInt64

/-- Reference `Svm.Cond.eval32` on 32-bit operands (`Svm/Spec/Sbpf/Alu.lean:131-143`). -/
def condEval32 (c : JmpCond) (a b : UInt32) : Bool :=
  match c with
  | .eq  => a == b
  | .gt  => b < a
  | .ge  => b ≤ a
  | .set => (a &&& b) != 0
  | .ne  => a != b
  | .sgt => b.toInt32 < a.toInt32
  | .sge => b.toInt32 ≤ a.toInt32
  | .lt  => a < b
  | .le  => a ≤ b
  | .slt => a.toInt32 < b.toInt32
  | .sle => a.toInt32 ≤ b.toInt32

/-- Reference `Svm.endianEval` (`Svm/Spec/Sbpf/Alu.lean:108-113`). -/
def endianEval (k : EndianKind) (d : UInt64) : UInt64 :=
  match k with
  | .le16 => d.toUInt16.toUInt64
  | .le32 => d.toUInt32.toUInt64
  | .le64 => d
  | .be16 =>
    let w := d.toUInt16
    (((w &&& 0x00FF) <<< 8) ||| ((w &&& 0xFF00) >>> 8)).toUInt64
  | .be32 =>
    let w := d.toUInt32
    (((w &&& 0x000000FF) <<< 24) ||| ((w &&& 0x0000FF00) <<< 8) |||
     ((w &&& 0x00FF0000) >>> 8)  ||| ((w &&& 0xFF000000) >>> 24)).toUInt64
  | .be64 =>
    let bs32 (w : UInt32) : UInt64 :=
      (((w &&& 0x000000FF) <<< 24) ||| ((w &&& 0x0000FF00) <<< 8) |||
       ((w &&& 0x00FF0000) >>> 8)  ||| ((w &&& 0xFF000000) >>> 24)).toUInt64
    (bs32 d.toUInt32 <<< 32) ||| bs32 (d >>> 32).toUInt32

/-- Reference `Svm.Frame` (`Svm/Spec/Sbpf/Vm.lean:92-99`, innermost frame at list head). -/
structure Frame where
  r6  : UInt64
  r7  : UInt64
  r8  : UInt64
  r9  : UInt64
  r10 : UInt64
  returnPc : Nat
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Reference `Svm.VmState` (`Svm/Spec/Sbpf/Vm.lean:103-130`, `Nat` CU meter & list call stack). -/
structure VmState where
  regs   : Array UInt64
  pc     : Nat
  cu     : Nat
  frames : List Frame
  mem    : GuestMem
  deriving Inhabited

def VmState.getReg (s : VmState) (r : Sbpf.Reg) : UInt64 := s.regs[r.toNat]!
def VmState.setReg (s : VmState) (r : Sbpf.Reg) (v : UInt64) : VmState :=
  { s with regs := s.regs.set! r.toNat v }

/-- Reference `Svm.StepResult` (`Svm/Spec/Sbpf/Vm.lean:274-280`). -/
inductive StepResult where
  | next    (s : VmState)
  | exit    (s : VmState)
  | fault   (f : Fault) (s : VmState)
  deriving Inhabited

abbrev SyscallHandler := UInt32 → VmState → StepResult

/-- Reference `Svm.step` (`Svm/Spec/Sbpf/Vm.lean:291-300`), operating on `VerifiedProgram`. -/
def step (prog : VerifiedProgram) (sys : SyscallHandler) (s : VmState) : StepResult :=
  match s.cu with
  | 0 => .fault .exceededMaxInstructions s
  | cu' + 1 =>
    if s.pc ≥ prog.numSlots then
      .fault .executionOverrun s
    else
      match prog.insns[s.pc]! with
      | none => .fault .callOutsideTextSegment s
      | some insn =>
        let s1 := { s with cu := cu' }
        let nextPc := s1.pc + insn.slots
        match insn with
        | .alu64Imm op dst imm =>
          match aluEval64 prog.version op true (s1.getReg dst) (sext32To64 imm) with
          | .error f => .fault f s1
          | .ok v    => .next { s1.setReg dst v with pc := nextPc }
        | .alu64Reg op dst src =>
          match aluEval64 prog.version op false (s1.getReg dst) (s1.getReg src) with
          | .error f => .fault f s1
          | .ok v    => .next { s1.setReg dst v with pc := nextPc }
        | .alu32Imm op dst imm =>
          match aluEval32 prog.version op true (s1.getReg dst) (sext32To64 imm) with
          | .error f => .fault f s1
          | .ok v    => .next { s1.setReg dst v with pc := nextPc }
        | .alu32Reg op dst src =>
          match aluEval32 prog.version op false (s1.getReg dst) (s1.getReg src) with
          | .error f => .fault f s1
          | .ok v    => .next { s1.setReg dst v with pc := nextPc }
        | .endian k dst =>
          .next { s1.setReg dst (endianEval k (s1.getReg dst)) with pc := nextPc }
        | .lddw dst imm =>
          .next { s1.setReg dst imm with pc := nextPc }
        | .ldx w dst src off =>
          let addr := s1.getReg src + Int64.toUInt64 (Int64.ofInt off.toInt)
          match s1.mem.load w addr with
          | none   => .fault .accessViolation s1
          | some v => .next { s1.setReg dst v with pc := nextPc }
        | .stx w dst src off =>
          let addr := s1.getReg dst + Int64.toUInt64 (Int64.ofInt off.toInt)
          match s1.mem.store w addr (s1.getReg src) with
          | none   => .fault .accessViolation s1
          | some m => .next { s1 with mem := m, pc := nextPc }
        | .stImm w dst off imm =>
          let addr := s1.getReg dst + Int64.toUInt64 (Int64.ofInt off.toInt)
          match s1.mem.store w addr (sext32To64 imm) with
          | none   => .fault .accessViolation s1
          | some m => .next { s1 with mem := m, pc := nextPc }
        | .ja off =>
          .next { s1 with pc := jumpTargetPc s1.pc off }
        | .jcc64Imm cond dst off imm =>
          let taken := condEval64 cond (s1.getReg dst) (sext32To64 imm)
          .next { s1 with pc := if taken then jumpTargetPc s1.pc off else nextPc }
        | .jcc64Reg cond dst src off =>
          let taken := condEval64 cond (s1.getReg dst) (s1.getReg src)
          .next { s1 with pc := if taken then jumpTargetPc s1.pc off else nextPc }
        | .jcc32Imm cond dst off imm =>
          let taken := condEval32 cond (s1.getReg dst).toUInt32 (sext32To64 imm).toUInt32
          .next { s1 with pc := if taken then jumpTargetPc s1.pc off else nextPc }
        | .jcc32Reg cond dst src off =>
          let taken := condEval32 cond (s1.getReg dst).toUInt32 (s1.getReg src).toUInt32
          .next { s1 with pc := if taken then jumpTargetPc s1.pc off else nextPc }
        | .callImm tgt =>
          if s1.frames.length + 1 ≥ 64 then .fault .callDepthExceeded s1
          else
            let f : Frame := {
              r6 := s1.getReg 6, r7 := s1.getReg 7, r8 := s1.getReg 8,
              r9 := s1.getReg 9, r10 := s1.getReg 10, returnPc := nextPc
            }
            let bump : UInt64 :=
              if prog.version.manualStackFrameBump then 0
              else 4096
            .next { s1.setReg 10 (s1.getReg 10 + bump) with frames := f :: s1.frames, pc := tgt }
        | .callSyscall hash =>
          sys hash { s1 with pc := nextPc }
        | .callReg r =>
          let vaddr := s1.getReg r
          if vaddr < 0x100000000 then .fault .callOutsideTextSegment s1
          else
            let off := vaddr - 0x100000000
            if off.toNat % 8 != 0 then .fault .callOutsideTextSegment s1
            else
              let tgt := off.toNat / 8
              if tgt ≥ prog.numSlots || prog.insns[tgt]!.isNone then
                .fault .callOutsideTextSegment s1
              else if s1.frames.length + 1 ≥ 64 then
                .fault .callDepthExceeded s1
              else
                let f : Frame := {
                  r6 := s1.getReg 6, r7 := s1.getReg 7, r8 := s1.getReg 8,
                  r9 := s1.getReg 9, r10 := s1.getReg 10, returnPc := nextPc
                }
                let bump : UInt64 :=
                  if prog.version.manualStackFrameBump then 0
                  else 4096
                .next { s1.setReg 10 (s1.getReg 10 + bump) with frames := f :: s1.frames, pc := tgt }
        | .exit =>
          match s1.frames with
          | [] => .exit s1
          | f :: rest =>
            let s2 := s1.setReg 6 f.r6 |>.setReg 7 f.r7 |>.setReg 8 f.r8
              |>.setReg 9 f.r9 |>.setReg 10 f.r10
            .next { s2 with frames := rest, pc := f.returnPc }

def runFuel (prog : VerifiedProgram) (sys : SyscallHandler) : Nat → VmState → StepResult
  | 0, s => .fault .exceededMaxInstructions s
  | n + 1, s =>
    match step prog sys s with
    | .next s'   => runFuel prog sys n s'
    | .exit s'   => .exit s'
    | .fault f s' => .fault f s'

end SvmRef

/-! ### 2. Pure-Kernel Bit-Exact Operation Equivalence Lemmas -/

private theorem zext32_eq_toUInt32_toUInt64 (x : UInt64) :
    zext32 x = x.toUInt32.toUInt64 := by
  apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (x &&& 0xFFFFFFFF).toNat = x.toUInt32.toUInt64.toNat
  simp only [UInt64.toNat_and, UInt32.toNat_toUInt64, UInt64.toNat_toUInt32]
  rw [show (0xFFFFFFFF : UInt64).toNat = 2 ^ 32 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]

private theorem u64_and63_eq_mod64 (x : UInt64) : (x &&& 63) = x % 64 := by
  apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (x &&& 63).toNat = (x % 64).toNat
  simp only [UInt64.toNat_and, UInt64.toNat_mod]
  rw [show (63 : UInt64).toNat = 2 ^ 6 - 1 by decide, show (64 : UInt64).toNat = 2 ^ 6 by decide]
  exact Nat.and_two_pow_sub_one_eq_mod x.toNat 6

private theorem u32_and31_eq_mod32 (x : UInt32) : (x &&& 31) = x % 32 := by
  apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (x &&& 31).toNat = (x % 32).toNat
  simp only [UInt32.toNat_and, UInt32.toNat_mod]
  rw [show (31 : UInt32).toNat = 2 ^ 5 - 1 by decide, show (32 : UInt32).toNat = 2 ^ 5 by decide]
  exact Nat.and_two_pow_sub_one_eq_mod x.toNat 5

private theorem u64_zero_sub_eq_neg (x : UInt64) : (0 - x : UInt64) = -x := by
  apply UInt64.eq_of_toBitVec_eq; simp

private theorem u32_zero_sub_eq_neg (x : UInt32) : (0 - x : UInt32) = -x := by
  apply UInt32.eq_of_toBitVec_eq; simp

private theorem sext32To64_ofUInt32_eq (x : UInt32) :
    sext32To64 (Int32.ofUInt32 x) = x.toInt32.toInt64.toUInt64 := by
  rfl

private theorem u64_msb_ne_zero_eq_msb (x : UInt64) :
    ((x &&& 0x8000000000000000) != 0) = x.toBitVec.msb := by
  have hEq0 : (x &&& 0x8000000000000000 == 0) = !(x.toBitVec.getLsbD 63) := by
    apply Bool.eq_iff_iff.mpr; simp only [beq_iff_eq, Bool.not_eq_true']
    constructor
    · intro h
      have h63 : (x &&& 0x8000000000000000).toBitVec.getLsbD 63 = false := by rw [h]; decide
      change (x.toBitVec &&& (0x8000000000000000 : BitVec 64)).getLsbD 63 = false at h63
      rw [BitVec.getLsbD_and] at h63
      have hm : (0x8000000000000000 : BitVec 64).getLsbD 63 = true := by decide
      rw [hm, Bool.and_true] at h63; exact h63
    · intro h
      apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_getLsbD_eq; intro i hi
      change (x.toBitVec &&& (0x8000000000000000 : BitVec 64)).getLsbD i = (0#64).getLsbD i
      rw [BitVec.getLsbD_and, BitVec.getLsbD_zero]
      by_cases h63 : i = 63
      · subst h63; rw [h]; rfl
      · have hm : (0x8000000000000000 : BitVec 64).getLsbD i = false := by
          have : (0x8000000000000000 : BitVec 64) = BitVec.ofNat 64 (2 ^ 63) := by decide
          rw [this, BitVec.getLsbD_ofNat]
          have : Nat.testBit (2 ^ 63) i = false := by rw [Nat.testBit_two_pow]; simp [Ne.symm h63]
          simp [hi, this]
        rw [hm, Bool.and_false]
  have hMsb : x.toBitVec.getLsbD 63 = x.toBitVec.msb := by rw [BitVec.msb_eq_getLsbD_last]
  simp only [bne, hEq0, Bool.not_not, hMsb]

private theorem u32_msb_ne_zero_eq_msb (x : UInt32) :
    ((x &&& 0x80000000) != 0) = x.toBitVec.msb := by
  have hEq0 : (x &&& 0x80000000 == 0) = !(x.toBitVec.getLsbD 31) := by
    apply Bool.eq_iff_iff.mpr; simp only [beq_iff_eq, Bool.not_eq_true']
    constructor
    · intro h
      have h31 : (x &&& 0x80000000).toBitVec.getLsbD 31 = false := by rw [h]; decide
      change (x.toBitVec &&& (0x80000000 : BitVec 32)).getLsbD 31 = false at h31
      rw [BitVec.getLsbD_and] at h31
      have hm : (0x80000000 : BitVec 32).getLsbD 31 = true := by decide
      rw [hm, Bool.and_true] at h31; exact h31
    · intro h
      apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_getLsbD_eq; intro i hi
      change (x.toBitVec &&& (0x80000000 : BitVec 32)).getLsbD i = (0#32).getLsbD i
      rw [BitVec.getLsbD_and, BitVec.getLsbD_zero]
      by_cases h31 : i = 31
      · subst h31; rw [h]; rfl
      · have hm : (0x80000000 : BitVec 32).getLsbD i = false := by
          have : (0x80000000 : BitVec 32) = BitVec.ofNat 32 (2 ^ 31) := by decide
          rw [this, BitVec.getLsbD_ofNat]
          have : Nat.testBit (2 ^ 31) i = false := by rw [Nat.testBit_two_pow]; simp [Ne.symm h31]
          simp [hi, this]
        rw [hm, Bool.and_false]
  have hMsb : x.toBitVec.getLsbD 31 = x.toBitVec.msb := by rw [BitVec.msb_eq_getLsbD_last]
  simp only [bne, hEq0, Bool.not_not, hMsb]

private theorem bv64_smod_64_of_lt (x : BitVec 64) (hx : x.toNat < 64) :
    (x.smod (64 : BitVec 64)).toNat = x.toNat := by
  have h1 : x.smod (64 : BitVec 64) = x := by
    apply BitVec.eq_of_toInt_eq
    rw [BitVec.toInt_smod]
    have hxi : x.toInt = (x.toNat : Int) := by
      rw [BitVec.toInt_eq_toNat_cond]; simp [show 2 * x.toNat < 2 ^ 64 by omega]
    have h64 : (64 : BitVec 64).toInt = 64 := by decide
    rw [hxi, h64]
    cases hN : x.toNat with
    | zero => rfl
    | succ m =>
      change Int.fmod (Int.ofNat (m + 1)) (Int.ofNat 64) = Int.ofNat (m + 1)
      simp only [Int.fmod]
      exact congrArg Int.ofNat (Nat.mod_eq_of_lt (by omega))
  rw [h1]

private theorem bv32_smod_32_of_lt (x : BitVec 32) (hx : x.toNat < 32) :
    (x.smod (32 : BitVec 32)).toNat = x.toNat := by
  have h1 : x.smod (32 : BitVec 32) = x := by
    apply BitVec.eq_of_toInt_eq
    rw [BitVec.toInt_smod]
    have hxi : x.toInt = (x.toNat : Int) := by
      rw [BitVec.toInt_eq_toNat_cond]; simp [show 2 * x.toNat < 2 ^ 32 by omega]
    have h32 : (32 : BitVec 32).toInt = 32 := by decide
    rw [hxi, h32]
    cases hN : x.toNat with
    | zero => rfl
    | succ m =>
      change Int.fmod (Int.ofNat (m + 1)) (Int.ofNat 32) = Int.ofNat (m + 1)
      simp only [Int.fmod]
      exact congrArg Int.ofNat (Nat.mod_eq_of_lt (by omega))
  rw [h1]

private theorem arsh64_equiv_int64_shr (a b : UInt64) :
    arsh64 a b = (a.toInt64 >>> (b % 64).toInt64).toUInt64 := by
  unfold arsh64
  rw [u64_and63_eq_mod64, u64_msb_ne_zero_eq_msb]
  have hsEq : (b % 64).toNat = b.toNat % 64 := UInt64.toNat_mod b 64
  have hsLt : b.toNat % 64 < 64 := Nat.mod_lt _ (by decide)
  have hModS : (b.toNat % 64).toUInt64.toNat % 64 = b.toNat % 64 := by
    rw [Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega : b.toNat % 64 < 2 ^ 64), Nat.mod_eq_of_lt hsLt]
  have hMod64S : (64 - b.toNat % 64).toUInt64.toNat % 64 = (64 - b.toNat % 64) % 64 := by
    rw [Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega : 64 - b.toNat % 64 < 2 ^ 64)]
  rw [hsEq]
  apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_getLsbD_eq; intro i hi
  have hRhs : (a.toInt64 >>> (b % 64).toInt64).toUInt64.toBitVec.getLsbD i =
      if b.toNat % 64 + i < 64 then a.toBitVec.getLsbD (b.toNat % 64 + i) else a.toBitVec.msb := by
    have hSh : (a.toInt64 >>> (b % 64).toInt64).toUInt64.toBitVec = a.toBitVec.sshiftRight (b.toNat % 64) := by
      change (a.toInt64 >>> (b % 64).toInt64).toBitVec = _
      rw [Int64.toBitVec_shiftRight]
      have hbEq : (b % 64).toInt64.toBitVec = b.toBitVec % 64#64 := rfl
      rw [hbEq, BitVec.sshiftRight']
      have hLtBv : (b.toBitVec % 64#64).toNat < 64 := by
        rw [BitVec.toNat_umod]; exact Nat.mod_lt _ (by decide)
      have hToNat : (b.toBitVec % 64#64).toNat = b.toNat % 64 := by
        rw [BitVec.toNat_umod]; rfl
      rw [bv64_smod_64_of_lt _ hLtBv, hToNat]; rfl
    rw [hSh, BitVec.getLsbD_sshiftRight]
    have hNotLt : ¬ (64 ≤ i) := by omega
    by_cases h1 : b.toNat % 64 + i < 64
    · simp [hNotLt, h1]
    · simp [hNotLt, h1]
  rw [hRhs]
  by_cases hNeg : a.toBitVec.msb = true ∧ b.toNat % 64 > 0
  · rcases hNeg with ⟨hMsb, hPos⟩
    have hCond : (a.toBitVec.msb && decide (b.toNat % 64 > 0)) = true := by simp [hMsb, hPos]
    simp only [hCond, ↓reduceIte, UInt64.toBitVec_or]
    rw [BitVec.getLsbD_or]
    have hHi : (a >>> (b.toNat % 64).toUInt64).toBitVec.getLsbD i =
        if b.toNat % 64 + i < 64 then a.toBitVec.getLsbD (b.toNat % 64 + i) else false := by
      rw [BitVec.getLsbD]
      change (a >>> (b.toNat % 64).toUInt64).toNat.testBit i = _
      rw [UInt64.toNat_shiftRight, hModS, Nat.testBit_shiftRight]
      by_cases h1 : b.toNat % 64 + i < 64
      · simp only [h1, ↓reduceIte]; rfl
      · simp only [h1, ↓reduceIte]
        have hPow : 2 ^ 64 ≤ 2 ^ (b.toNat % 64 + i) := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
        exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le a.toFin.isLt hPow)
    have hMask : (((0xFFFFFFFFFFFFFFFF : UInt64) <<< (64 - b.toNat % 64).toUInt64)).toBitVec.getLsbD i =
        decide (64 - b.toNat % 64 ≤ i) := by
      rw [BitVec.getLsbD]
      change ((0xFFFFFFFFFFFFFFFF : UInt64) <<< (64 - b.toNat % 64).toUInt64).toNat.testBit i = _
      rw [UInt64.toNat_shiftLeft, hMod64S, Nat.mod_eq_of_lt (by omega : 64 - b.toNat % 64 < 64)]
      rw [Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft]
      rw [show (0xFFFFFFFFFFFFFFFF : UInt64).toNat = 2 ^ 64 - 1 by decide, Nat.testBit_two_pow_sub_one]
      by_cases h1 : 64 - b.toNat % 64 ≤ i
      · simp [hi, h1, show i - (64 - b.toNat % 64) < 64 by omega]
      · simp [hi, h1]
    rw [hHi, hMask, hMsb]
    by_cases h1 : b.toNat % 64 + i < 64
    · simp [h1, show ¬ (64 - b.toNat % 64 ≤ i) by omega]
    · simp [h1, show 64 - b.toNat % 64 ≤ i by omega]
  · have hCond : (a.toBitVec.msb && decide (b.toNat % 64 > 0)) = false := by
      cases hM : a.toBitVec.msb <;> by_cases hP : b.toNat % 64 > 0 <;> simp_all
    simp only [hCond, Bool.false_eq_true, ↓reduceIte]
    rw [BitVec.getLsbD]
    change (a >>> (b.toNat % 64).toUInt64).toNat.testBit i = _
    rw [UInt64.toNat_shiftRight, hModS, Nat.testBit_shiftRight]
    by_cases h1 : b.toNat % 64 + i < 64
    · simp only [h1, ↓reduceIte]; rfl
    · have hMfalse : a.toBitVec.msb = false := by
        cases hM : a.toBitVec.msb
        · rfl
        · exfalso; apply hNeg; exact ⟨hM, by omega⟩
      simp only [h1, ↓reduceIte, hMfalse]
      have hPow : 2 ^ 64 ≤ 2 ^ (b.toNat % 64 + i) := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
      exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le a.toFin.isLt hPow)

private theorem arsh32_equiv_int32_shr (a b : UInt64) :
    arsh32 a b = (a.toUInt32.toInt32 >>> (b.toUInt32 % 32).toInt32).toUInt32.toUInt64 := by
  unfold arsh32
  dsimp only
  congr 1
  have hShiftEq : (b &&& 31).toNat = (b.toUInt32 % 32).toNat := by
    rw [UInt64.toNat_and, UInt32.toNat_mod, UInt64.toNat_toUInt32]
    rw [show (31 : UInt64).toNat = 2 ^ 5 - 1 by decide, show (32 : UInt32).toNat = 2 ^ 5 by decide]
    rw [Nat.and_two_pow_sub_one_eq_mod]
    have hDiv : (2 ^ 32 : Nat) = 2 ^ 5 * 2 ^ 27 := by decide
    rw [hDiv, Nat.mod_mul_right_mod]
  rw [hShiftEq, u32_msb_ne_zero_eq_msb]
  have hsEq : (b.toUInt32 % 32).toNat = b.toUInt32.toNat % 32 := UInt32.toNat_mod b.toUInt32 32
  have hsLt : b.toUInt32.toNat % 32 < 32 := Nat.mod_lt _ (by decide)
  have hModS : (b.toUInt32.toNat % 32).toUInt32.toNat % 32 = b.toUInt32.toNat % 32 := by
    rw [Nat.toUInt32, UInt32.toNat_ofNat', Nat.mod_eq_of_lt (by omega : b.toUInt32.toNat % 32 < 2 ^ 32), Nat.mod_eq_of_lt hsLt]
  have hMod32S : (32 - b.toUInt32.toNat % 32).toUInt32.toNat % 32 = (32 - b.toUInt32.toNat % 32) % 32 := by
    rw [Nat.toUInt32, UInt32.toNat_ofNat', Nat.mod_eq_of_lt (by omega : 32 - b.toUInt32.toNat % 32 < 2 ^ 32)]
  rw [hsEq]
  apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_getLsbD_eq; intro i hi
  have hRhs : (a.toUInt32.toInt32 >>> (b.toUInt32 % 32).toInt32).toUInt32.toBitVec.getLsbD i =
      if b.toUInt32.toNat % 32 + i < 32 then a.toUInt32.toBitVec.getLsbD (b.toUInt32.toNat % 32 + i) else a.toUInt32.toBitVec.msb := by
    have hSh : (a.toUInt32.toInt32 >>> (b.toUInt32 % 32).toInt32).toUInt32.toBitVec = a.toUInt32.toBitVec.sshiftRight (b.toUInt32.toNat % 32) := by
      change (a.toUInt32.toInt32 >>> (b.toUInt32 % 32).toInt32).toBitVec = _
      rw [Int32.toBitVec_shiftRight]
      have hbEq : (b.toUInt32 % 32).toInt32.toBitVec = b.toUInt32.toBitVec % 32#32 := rfl
      rw [hbEq, BitVec.sshiftRight']
      have hLtBv : (b.toUInt32.toBitVec % 32#32).toNat < 32 := by
        rw [BitVec.toNat_umod]; exact Nat.mod_lt _ (by decide)
      have hToNat : (b.toUInt32.toBitVec % 32#32).toNat = b.toUInt32.toNat % 32 := by
        rw [BitVec.toNat_umod]; rfl
      rw [bv32_smod_32_of_lt _ hLtBv, hToNat]; rfl
    rw [hSh, BitVec.getLsbD_sshiftRight]
    have hNotLt : ¬ (32 ≤ i) := by omega
    by_cases h1 : b.toUInt32.toNat % 32 + i < 32
    · simp only [hNotLt, decide_false, Bool.not_false, Bool.true_and, h1, ↓reduceIte]
    · simp only [hNotLt, decide_false, Bool.not_false, Bool.true_and, h1, ↓reduceIte]
  rw [hRhs]
  by_cases hNeg : a.toUInt32.toBitVec.msb = true ∧ b.toUInt32.toNat % 32 > 0
  · rcases hNeg with ⟨hMsb, hPos⟩
    have hCond : (a.toUInt32.toBitVec.msb && decide (b.toUInt32.toNat % 32 > 0)) = true := by
      simp only [hMsb, hPos, decide_true, Bool.and_self]
    simp only [hCond, ↓reduceIte, UInt32.toBitVec_or]
    rw [BitVec.getLsbD_or]
    have hHi : (a.toUInt32 >>> (b.toUInt32.toNat % 32).toUInt32).toBitVec.getLsbD i =
        if b.toUInt32.toNat % 32 + i < 32 then a.toUInt32.toBitVec.getLsbD (b.toUInt32.toNat % 32 + i) else false := by
      rw [BitVec.getLsbD]
      change (a.toUInt32 >>> (b.toUInt32.toNat % 32).toUInt32).toNat.testBit i = _
      rw [UInt32.toNat_shiftRight, hModS, Nat.testBit_shiftRight]
      by_cases h1 : b.toUInt32.toNat % 32 + i < 32
      · simp only [h1, ↓reduceIte]; rfl
      · simp only [h1, ↓reduceIte]
        have hPow : 2 ^ 32 ≤ 2 ^ (b.toUInt32.toNat % 32 + i) := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
        exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le a.toUInt32.toFin.isLt hPow)
    have hMask : (((0xFFFFFFFF : UInt32) <<< (32 - b.toUInt32.toNat % 32).toUInt32)).toBitVec.getLsbD i =
        decide (32 - b.toUInt32.toNat % 32 ≤ i) := by
      rw [BitVec.getLsbD]
      change ((0xFFFFFFFF : UInt32) <<< (32 - b.toUInt32.toNat % 32).toUInt32).toNat.testBit i = _
      rw [UInt32.toNat_shiftLeft, hMod32S, Nat.mod_eq_of_lt (by omega : 32 - b.toUInt32.toNat % 32 < 32)]
      rw [Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft]
      rw [show (0xFFFFFFFF : UInt32).toNat = 2 ^ 32 - 1 by decide, Nat.testBit_two_pow_sub_one]
      by_cases h1 : 32 - b.toUInt32.toNat % 32 ≤ i
      · simp only [hi, h1, decide_true, Bool.true_and, show i - (32 - b.toUInt32.toNat % 32) < 32 by omega]
      · simp only [hi, h1, decide_true, decide_false, Bool.true_and, Bool.false_and]
    rw [hHi, hMask, hMsb]
    by_cases h1 : b.toUInt32.toNat % 32 + i < 32
    · simp only [h1, ↓reduceIte, show ¬ (32 - b.toUInt32.toNat % 32 ≤ i) by omega, decide_false, Bool.or_false]
    · simp only [h1, ↓reduceIte, show 32 - b.toUInt32.toNat % 32 ≤ i by omega, decide_true, Bool.false_or]
  · have hCond : (a.toUInt32.toBitVec.msb && decide (b.toUInt32.toNat % 32 > 0)) = false := by
      cases hM : a.toUInt32.toBitVec.msb <;> by_cases hP : b.toUInt32.toNat % 32 > 0 <;> simp_all
    simp only [hCond, Bool.false_eq_true, ↓reduceIte]
    rw [BitVec.getLsbD]
    change (a.toUInt32 >>> (b.toUInt32.toNat % 32).toUInt32).toNat.testBit i = _
    rw [UInt32.toNat_shiftRight, hModS, Nat.testBit_shiftRight]
    by_cases h1 : b.toUInt32.toNat % 32 + i < 32
    · simp only [h1, ↓reduceIte]; rfl
    · have hMfalse : a.toUInt32.toBitVec.msb = false := by
        cases hM : a.toUInt32.toBitVec.msb
        · rfl
        · exfalso; apply hNeg; exact ⟨hM, by omega⟩
      simp only [h1, ↓reduceIte, hMfalse]
      have hPow : 2 ^ 32 ≤ 2 ^ (b.toUInt32.toNat % 32 + i) := Nat.pow_le_pow_right (by decide : 0 < 2) (by omega)
      exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le a.toUInt32.toFin.isLt hPow)

private theorem int64_toInt_eq_zero_iff (b : UInt64) :
    ((Int64.ofUInt64 b).toInt == 0) = (b == 0) := by
  have hb : b.toNat < 2 ^ 64 := b.toFin.isLt
  have hI := BitVec.toInt_eq_toNat_cond b.toBitVec
  apply Bool.eq_iff_iff.mpr; simp only [beq_iff_eq]
  change b.toBitVec.toInt = 0 ↔ b = 0
  rw [hI]
  constructor
  · intro h
    have hNat : b.toBitVec.toNat = b.toNat := rfl
    rw [hNat] at h
    have hn : b.toNat = 0 := by split at h <;> omega
    exact UInt64.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq hn)
  · intro h; subst h; decide

private theorem int32_toInt_eq_zero_iff (b : UInt32) :
    ((Int32.ofUInt32 b).toInt == 0) = (b == 0) := by
  have hb : b.toNat < 2 ^ 32 := b.toFin.isLt
  have hI := BitVec.toInt_eq_toNat_cond b.toBitVec
  apply Bool.eq_iff_iff.mpr; simp only [beq_iff_eq]
  change b.toBitVec.toInt = 0 ↔ b = 0
  rw [hI]
  constructor
  · intro h
    have hNat : b.toBitVec.toNat = b.toNat := rfl
    rw [hNat] at h
    have hn : b.toNat = 0 := by split at h <;> omega
    exact UInt32.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq hn)
  · intro h; subst h; decide

private theorem int64_tdiv_eq_ofInt (a b : UInt64) :
    Int64.ofInt (Int.tdiv (Int64.ofUInt64 a).toInt (Int64.ofUInt64 b).toInt) =
      a.toInt64 / b.toInt64 := by
  apply Int64.toBitVec_inj.mp
  apply BitVec.eq_of_toInt_eq
  change (BitVec.ofInt 64 (a.toBitVec.toInt.tdiv b.toBitVec.toInt)).toInt =
    (BitVec.sdiv a.toBitVec b.toBitVec).toInt
  rw [BitVec.toInt_ofInt, BitVec.toInt_sdiv]

private theorem int64_tmod_eq_ofInt (a b : UInt64) :
    Int64.ofInt (Int.tmod (Int64.ofUInt64 a).toInt (Int64.ofUInt64 b).toInt) =
      a.toInt64 % b.toInt64 := by
  apply Int64.toBitVec_inj.mp
  change BitVec.ofInt 64 (a.toBitVec.toInt.tmod b.toBitVec.toInt) = BitVec.srem a.toBitVec b.toBitVec
  rw [← BitVec.toInt_srem, BitVec.ofInt_toInt]

private theorem int32_tdiv_eq_ofInt (a b : UInt32) :
    Int32.ofInt (Int.tdiv (Int32.ofUInt32 a).toInt (Int32.ofUInt32 b).toInt) =
      a.toInt32 / b.toInt32 := by
  apply Int32.toBitVec_inj.mp
  apply BitVec.eq_of_toInt_eq
  change (BitVec.ofInt 32 (a.toBitVec.toInt.tdiv b.toBitVec.toInt)).toInt =
    (BitVec.sdiv a.toBitVec b.toBitVec).toInt
  rw [BitVec.toInt_ofInt, BitVec.toInt_sdiv]

private theorem int32_tmod_eq_ofInt (a b : UInt32) :
    Int32.ofInt (Int.tmod (Int32.ofUInt32 a).toInt (Int32.ofUInt32 b).toInt) =
      a.toInt32 % b.toInt32 := by
  apply Int32.toBitVec_inj.mp
  change BitVec.ofInt 32 (a.toBitVec.toInt.tmod b.toBitVec.toInt) = BitVec.srem a.toBitVec b.toBitVec
  rw [← BitVec.toInt_srem, BitVec.ofInt_toInt]

/-! ### 3. Core Per-Operation Equivalence Theorems (`evalAlu64`, `evalAlu32`, `Endian`, `Jcc`) -/

/-- **Theorem (`evalAlu64_equiv_svm`):**
    `LeanSvmJit.Sbpf.evalAlu64` agrees bit-for-bit with `SvmRef.aluEval64` on ALL sBPF
    versions `v0..v3`, ALL 18 `AluOp`s (including PQR `sdiv`/`smod`/`uhmul`/`shmul`/`hor64`),
    and ALL 64-bit operands (both normal results and div-by-zero / `INT64_MIN / -1` traps)! -/
theorem evalAlu64_equiv_svm (ver : Sbpf.Version) (op : AluOp) (isImm : Bool) (a b : UInt64) :
    (evalAlu64 ver op isImm a b) = (SvmRef.aluEval64 ver op isImm a b).toOption := by
  cases op with
  | add => rfl
  | sub => simp [evalAlu64, SvmRef.aluEval64, Except.toOption]; split <;> rfl
  | mul => rfl
  | div =>
    simp only [evalAlu64, SvmRef.aluEval64, zext32_eq_toUInt32_toUInt64]
    cases (if isImm && ver.enablePqr then b.toUInt32.toUInt64 else b) == 0 <;> rfl
  | mod =>
    simp only [evalAlu64, SvmRef.aluEval64, zext32_eq_toUInt32_toUInt64]
    cases (if isImm && ver.enablePqr then b.toUInt32.toUInt64 else b) == 0 <;> rfl
  | sdiv =>
    simp only [evalAlu64, sdiv64Checked, SvmRef.aluEval64, int64_toInt_eq_zero_iff, int64_tdiv_eq_ofInt]
    split <;> try rfl
    split <;> rfl
  | smod =>
    simp only [evalAlu64, smod64Checked, SvmRef.aluEval64, int64_toInt_eq_zero_iff, int64_tmod_eq_ofInt]
    split <;> try rfl
    split <;> rfl
  | or => rfl
  | and => rfl
  | lsh => simp [evalAlu64, SvmRef.aluEval64, u64_and63_eq_mod64, Except.toOption]
  | rsh => simp [evalAlu64, SvmRef.aluEval64, u64_and63_eq_mod64, Except.toOption]
  | neg => simp [evalAlu64, SvmRef.aluEval64, Except.toOption]
  | xor => rfl
  | mov => rfl
  | arsh => simp [evalAlu64, SvmRef.aluEval64, arsh64_equiv_int64_shr, Except.toOption]
  | uhmul => simp [evalAlu64, SvmRef.aluEval64, zext32_eq_toUInt32_toUInt64, Except.toOption]
  | shmul => rfl
  | hor64 => simp [evalAlu64, SvmRef.aluEval64, zext32_eq_toUInt32_toUInt64, Except.toOption]

/-- **Theorem (`evalAlu32_equiv_svm`):**
    `LeanSvmJit.Sbpf.evalAlu32` agrees bit-for-bit with `SvmRef.aluEval32` on ALL sBPF
    versions `v0..v3`, ALL `AluOp`s (including v0/v1/v3 sign-extension vs v2 zero-extension,
    `sdiv32`/`smod32` traps, and `arsh32`), and ALL operands! -/
theorem evalAlu32_equiv_svm (ver : Sbpf.Version) (op : AluOp) (isImm : Bool) (a b : UInt64) :
    (evalAlu32 ver op isImm a b) = (SvmRef.aluEval32 ver op isImm a b).toOption := by
  cases op with
  | add => simp [evalAlu32, SvmRef.aluEval32, sext32To64_ofUInt32_eq, Except.toOption]
  | sub => simp [evalAlu32, SvmRef.aluEval32, sext32To64_ofUInt32_eq, Except.toOption]
  | mul =>
    simp only [evalAlu32, SvmRef.aluEval32, sext32To64_ofUInt32_eq]
    cases ver.enablePqr <;> simp [Except.toOption]
  | div => simp only [evalAlu32, SvmRef.aluEval32]; split <;> rfl
  | mod => simp only [evalAlu32, SvmRef.aluEval32]; split <;> rfl
  | sdiv =>
    simp only [evalAlu32, sdiv32Checked, SvmRef.aluEval32, int32_toInt_eq_zero_iff, int32_tdiv_eq_ofInt]
    split <;> try rfl
    split <;> rfl
  | smod =>
    simp only [evalAlu32, smod32Checked, SvmRef.aluEval32, int32_toInt_eq_zero_iff, int32_tmod_eq_ofInt]
    split <;> try rfl
    split <;> rfl
  | or => rfl
  | and => rfl
  | lsh => simp [evalAlu32, SvmRef.aluEval32, u32_and31_eq_mod32, Except.toOption]
  | rsh => simp [evalAlu32, SvmRef.aluEval32, u32_and31_eq_mod32, Except.toOption]
  | neg => simp [evalAlu32, SvmRef.aluEval32, Except.toOption]
  | xor => rfl
  | mov =>
    simp only [evalAlu32, SvmRef.aluEval32, sext32To64_ofUInt32_eq]
    split <;> rfl
  | arsh => simp [evalAlu32, SvmRef.aluEval32, arsh32_equiv_int32_shr, Except.toOption]
  | uhmul => rfl
  | shmul => rfl
  | hor64 => rfl

/-- **Theorem (`evalJcc64_equiv_svm`):**
    Exact equivalence across all 11 64-bit branch predicates. -/
theorem evalJcc64_equiv_svm (c : JmpCond) (a b : UInt64) :
    evalJcc64 c a b = SvmRef.condEval64 c a b := by
  cases c <;> rfl

/-- **Theorem (`evalJcc32_equiv_svm`):**
    Exact equivalence across all 11 32-bit branch predicates (`BPF_JMP32`). -/
theorem evalJcc32_equiv_svm (c : JmpCond) (a b : UInt64) :
    evalJcc32 c a b = SvmRef.condEval32 c a.toUInt32 b.toUInt32 := by
  cases c <;> rfl

private theorem testBit_0x00FF (k : Nat) : (0x00FF : Nat).testBit k = decide (k < 8) := by
  rw [show (0x00FF : Nat) = 2 ^ 8 - 1 by decide, Nat.testBit_two_pow_sub_one]

private theorem testBit_0xFF00 (k : Nat) : (0xFF00 : Nat).testBit k = decide (8 ≤ k ∧ k < 16) := by
  rw [show (0xFF00 : Nat) = (2 ^ 8 - 1) <<< 8 by decide, Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one]
  by_cases h1 : 8 ≤ k <;> by_cases h2 : k < 16 <;> simp [h1, h2] <;> omega

private theorem testBit_0x00FF0000 (k : Nat) : (0x00FF0000 : Nat).testBit k = decide (16 ≤ k ∧ k < 24) := by
  rw [show (0x00FF0000 : Nat) = (2 ^ 8 - 1) <<< 16 by decide, Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one]
  by_cases h1 : 16 ≤ k <;> by_cases h2 : k < 24 <;> simp [h1, h2] <;> omega

private theorem testBit_0xFF000000 (k : Nat) : (0xFF000000 : Nat).testBit k = decide (24 ≤ k ∧ k < 32) := by
  rw [show (0xFF000000 : Nat) = (2 ^ 8 - 1) <<< 24 by decide, Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one]
  by_cases h1 : 24 ≤ k <;> by_cases h2 : k < 32 <;> simp [h1, h2] <;> omega

private theorem evalEndian_be32_equiv (x : UInt64) :
    bswap32 x = SvmRef.endianEval .be32 x := by
  simp only [bswap32, SvmRef.endianEval]
  apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (_ : UInt64).toNat = (_ : UInt64).toNat
  simp only [UInt64.toNat_or, UInt64.toNat_shiftLeft, UInt64.toNat_shiftRight, UInt64.toNat_and,
    UInt32.toNat_toUInt64, UInt32.toNat_or, UInt32.toNat_shiftLeft, UInt32.toNat_shiftRight,
    UInt32.toNat_and, UInt64.toNat_toUInt32]
  have hm8_64 : (8 : UInt64).toNat % 64 = 8 := rfl
  have hm24_64 : (24 : UInt64).toNat % 64 = 24 := rfl
  have hm8_32 : (8 : UInt32).toNat % 32 = 8 := rfl
  have hm24_32 : (24 : UInt32).toNat % 32 = 24 := rfl
  have h0_64 : (0x000000FF : UInt64).toNat = 0x00FF := rfl
  have h1_64 : (0x0000FF00 : UInt64).toNat = 0xFF00 := rfl
  have h2_64 : (0x00FF0000 : UInt64).toNat = 0x00FF0000 := rfl
  have h3_64 : (0xFF000000 : UInt64).toNat = 0xFF000000 := rfl
  have h0_32 : (0x000000FF : UInt32).toNat = 0x00FF := rfl
  have h1_32 : (0x0000FF00 : UInt32).toNat = 0xFF00 := rfl
  have h2_32 : (0x00FF0000 : UInt32).toNat = 0x00FF0000 := rfl
  have h3_32 : (0xFF000000 : UInt32).toNat = 0xFF000000 := rfl
  rw [hm8_64, hm24_64, hm8_32, hm24_32, h0_64, h1_64, h2_64, h3_64, h0_32, h1_32, h2_32, h3_32]
  apply Nat.eq_of_testBit_eq; intro i
  simp only [Nat.testBit_or, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft,
    Nat.testBit_shiftRight, Nat.testBit_and, testBit_0x00FF, testBit_0xFF00,
    testBit_0x00FF0000, testBit_0xFF000000]
  have hR : i < 8 ∨ (8 ≤ i ∧ i < 16) ∨ (16 ≤ i ∧ i < 24) ∨ (24 ≤ i ∧ i < 32) ∨ 32 ≤ i := by omega
  rcases hR with h0 | ⟨h1a, h1b⟩ | ⟨h2a, h2b⟩ | ⟨h3a, h3b⟩ | h4
  · simp [show ¬ (24 ≤ i) by omega, show ¬ (8 ≤ i) by omega, show i < 32 by omega,
      show 24 + i < 32 by omega, show 24 ≤ 24 + i by omega, show ¬ (8 + i ≥ 16) by omega]
  · simp [show ¬ (24 ≤ i) by omega, h1a, show i < 32 by omega, show i < 64 by omega,
      show ¬ (i - 8 ≥ 8) by omega, show 16 ≤ 8 + i by omega, show 8 + i < 24 by omega,
      show 8 + i < 32 by omega, show ¬ (24 + i < 32) by omega]
  · simp [show ¬ (24 ≤ i) by omega, show i < 32 by omega, show i < 64 by omega,
      show 8 ≤ i - 8 by omega, show i - 8 < 16 by omega, show i - 8 < 32 by omega,
      show ¬ (8 + i < 24) by omega, show ¬ (24 + i < 32) by omega]
  · simp [h3a, h3b, show i < 64 by omega, show 8 ≤ i by omega, show i - 24 < 8 by omega,
      show i - 24 < 32 by omega, show ¬ (i - 8 < 16) by omega, show ¬ (8 + i < 24) by omega,
      show ¬ (24 + i < 32) by omega]
  · simp [show ¬ (i < 32) by omega, show ¬ (i - 24 < 8) by omega, show ¬ (i - 8 < 16) by omega,
      show ¬ (8 + i < 24) by omega, show ¬ (24 + i < 32) by omega]

/-- **Theorem (`evalEndian_equiv_svm`):**
    Exact bit-for-bit equivalence across all 6 endianness conversions (`le16/32/64`, `be16/32/64`). -/
theorem evalEndian_equiv_svm (k : EndianKind) (x : UInt64) :
    evalEndian k x = SvmRef.endianEval k x := by
  cases k with
  | le16 =>
    apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change (x &&& 0xFFFF).toNat = x.toUInt16.toUInt64.toNat
    simp only [UInt64.toNat_and, UInt16.toNat_toUInt64, UInt64.toNat_toUInt16]
    rw [show (0xFFFF : UInt64).toNat = 2 ^ 16 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod]
  | le32 => exact zext32_eq_toUInt32_toUInt64 x
  | le64 => rfl
  | be16 =>
    simp only [evalEndian, bswap16, SvmRef.endianEval]
    apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change (_ : UInt64).toNat = (_ : UInt64).toNat
    simp only [UInt64.toNat_or, UInt64.toNat_shiftLeft, UInt64.toNat_shiftRight, UInt64.toNat_and,
      UInt16.toNat_toUInt64, UInt16.toNat_or, UInt16.toNat_shiftLeft, UInt16.toNat_shiftRight,
      UInt16.toNat_and, UInt64.toNat_toUInt16]
    have hm8_64 : (8 : UInt64).toNat % 64 = 8 := rfl
    have hm8_16 : (8 : UInt16).toNat % 16 = 8 := rfl
    have h00FF_64 : (0x00FF : UInt64).toNat = 0x00FF := rfl
    have h00FF_16 : (0x00FF : UInt16).toNat = 0x00FF := rfl
    have hFF00_64 : (0xFF00 : UInt64).toNat = 0xFF00 := rfl
    have hFF00_16 : (0xFF00 : UInt16).toNat = 0xFF00 := rfl
    rw [hm8_64, hm8_16, h00FF_64, h00FF_16, hFF00_64, hFF00_16]
    apply Nat.eq_of_testBit_eq; intro i
    simp only [Nat.testBit_or, Nat.testBit_mod_two_pow, Nat.testBit_shiftLeft,
      Nat.testBit_shiftRight, Nat.testBit_and, testBit_0x00FF, testBit_0xFF00]
    have hR : i < 8 ∨ (8 ≤ i ∧ i < 16) ∨ 16 ≤ i := by omega
    rcases hR with h0 | ⟨h1a, h1b⟩ | h2
    · simp [show ¬ (8 ≤ i) by omega, show i < 16 by omega, show 8 + i < 16 by omega, show 8 ≤ 8 + i by omega]
    · simp [h1a, h1b, show i < 64 by omega, show i - 8 < 8 by omega, show i - 8 < 16 by omega, show ¬ (8 + i < 16) by omega]
    · simp [show ¬ (i < 16) by omega, show ¬ (i - 8 < 8) by omega, show ¬ (8 + i < 16) by omega]
  | be32 => exact evalEndian_be32_equiv x
  | be64 =>
    have hMask32 : (x &&& 0xFFFFFFFF).toUInt32 = x.toUInt32 := by
      apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
      change (x &&& 0xFFFFFFFF).toUInt32.toNat = x.toUInt32.toNat
      simp only [UInt64.toNat_toUInt32, UInt64.toNat_and]
      rw [show (0xFFFFFFFF : UInt64).toNat = 2 ^ 32 - 1 by decide, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_mod]
    simp only [evalEndian, bswap64, SvmRef.endianEval]
    rw [evalEndian_be32_equiv (x &&& 0xFFFFFFFF), evalEndian_be32_equiv (x >>> 32)]
    simp only [SvmRef.endianEval, hMask32]

/-! ### 4. State & Outcome Correspondence Between `SbpfSem.stepInsn` and `SvmRef.step` -/

/-- Exact projection from `Sbpf.CallFrame` to `SvmRef.Frame`. -/
def frameToSvm (f : Sbpf.CallFrame) : SvmRef.Frame :=
  { r6 := f.savedR6, r7 := f.savedR7, r8 := f.savedR8,
    r9 := f.savedR9, r10 := f.savedR10, returnPc := f.returnPc }

/-- Array stack (`push`/`pop` at back) corresponds to `SvmRef` list stack (cons at head). -/
def framesRel (arr : Array Sbpf.CallFrame) (lst : List SvmRef.Frame) : Prop :=
  (arr.toList.map frameToSvm).reverse = lst

/-- Complete VM state correspondence between `LeanSvmJit.Sbpf.VmState` and `SvmRef.VmState`. -/
structure StateRel (j : Sbpf.VmState) (s : SvmRef.VmState) : Prop where
  regsEq   : j.regs = s.regs
  pcEq     : j.pc = s.pc
  cuBound  : s.cu < 2 ^ 63
  cuEq     : j.cu = Int64.ofInt (s.cu : Int)
  framesEq : framesRel j.frames s.frames
  memEq    : j.mem = s.mem

/-- Exact correspondence between `ExitCode` and `SvmRef.Fault`. -/
def faultRel : Sbpf.ExitCode → SvmRef.Fault → Prop
  | .outOfCompute,        .exceededMaxInstructions => True
  | .divByZeroOrOverflow, .divideByZero            => True
  | .divByZeroOrOverflow, .divideOverflow          => True
  | .accessViolation,     .accessViolation         => True
  | .callDepthExceeded,   .callDepthExceeded       => True
  | .invalidCallTarget,   .callOutsideTextSegment  => True
  | .executionOverrun,    .executionOverrun        => True
  | .syscallAbort,        .syscallError            => True
  | _,                    _                        => False

/-- Exact correspondence between `Sbpf.StepOutcome` and `SvmRef.StepResult`. -/
def outcomeRel : Sbpf.StepOutcome → SvmRef.StepResult → Prop
  | .cont j',       .next s'     => StateRel j' s'
  | .halt .ok j',   .exit s'     => StateRel j' s'
  | .halt ec j',    .fault f s'  => faultRel ec f ∧ StateRel j' s'
  | _,              _            => False

/-- Correspondence condition on syscall handlers. -/
def SyscallHandlerRel (sysJ : Sbpf.SyscallHandler) (sysS : SvmRef.SyscallHandler) : Prop :=
  ∀ hash j s, StateRel j s → outcomeRel (sysJ hash j) (sysS hash s)

private theorem int64_ofInt_le_zero_iff (n : Nat) (hn : n < 2 ^ 63) :
    (Int64.ofInt (n : Int) ≤ 0) ↔ n = 0 := by
  have hToInt : (Int64.ofInt (n : Int)).toInt = (n : Int) := by
    rw [Int64.toInt_ofInt]
    have hMod : Int.bmod (n : Int) (2 ^ 64 : Nat) = (n : Int) :=
      Int.bmod_eq_of_le_mul_two (by omega) (by omega)
    simpa using hMod
  have h0 : (0 : Int64).toInt = 0 := rfl
  rw [Int64.le_iff_toInt_le, hToInt, h0]
  omega

private theorem int64_ofInt_succ_sub_one (n : Nat) (hn : n + 1 < 2 ^ 63) :
    Int64.ofInt ((n + 1 : Nat) : Int) - 1 = Int64.ofInt (n : Int) := by
  apply Int64.toBitVec_inj.mp; apply BitVec.eq_of_toInt_eq
  change (Int64.ofInt ((n + 1 : Nat) : Int) - 1).toInt = (Int64.ofInt (n : Int)).toInt
  rw [Int64.toInt_sub, Int64.toInt_ofInt, Int64.toInt_ofInt]
  have h1 : Int.bmod ((n + 1 : Nat) : Int) (2 ^ 64 : Nat) = ((n + 1 : Nat) : Int) :=
    Int.bmod_eq_of_le_mul_two (by omega) (by omega)
  have h2 : Int.bmod (n : Int) (2 ^ 64 : Nat) = (n : Int) :=
    Int.bmod_eq_of_le_mul_two (by omega) (by omega)
  have hOne : (1 : Int64).toInt = 1 := rfl
  rw [h1, h2, hOne]
  have hSub : ((n + 1 : Nat) : Int) - 1 = (n : Int) := by omega
  rw [hSub]
  exact h2

private theorem list_dropLast_append_getLast {α : Type} :
    ∀ (l : List α) (h : l ≠ []), l.dropLast ++ [l.getLast h] = l
  | [], h => absurd rfl h
  | [_], _ => rfl
  | a :: b :: t, _ => by
    simp only [List.dropLast_cons_of_ne_nil (List.cons_ne_nil b t), List.cons_append,
      List.getLast_cons (List.cons_ne_nil b t)]
    exact congrArg (a :: ·) (list_dropLast_append_getLast (b :: t) (List.cons_ne_nil b t))

private theorem framesRel_length {arr : Array Sbpf.CallFrame} {lst : List SvmRef.Frame}
    (h : framesRel arr lst) : arr.size = lst.length := by
  unfold framesRel at h
  have := congrArg List.length h
  simpa using this

private theorem framesRel_push {arr : Array Sbpf.CallFrame} {lst : List SvmRef.Frame}
    {f : Sbpf.CallFrame} (h : framesRel arr lst) :
    framesRel (arr.push f) (frameToSvm f :: lst) := by
  unfold framesRel at h ⊢
  rw [Array.toList_push, List.map_append, List.reverse_append]
  simp [h]

private theorem framesRel_pop {arr : Array Sbpf.CallFrame} {f2 : SvmRef.Frame} {rest : List SvmRef.Frame}
    (h : framesRel arr (f2 :: rest)) :
    arr.size > 0 ∧ frameToSvm arr.back! = f2 ∧ framesRel arr.pop rest := by
  have hLen := framesRel_length h
  have hPos : arr.size > 0 := by simp at hLen; omega
  have hNonEmpty : arr.toList ≠ [] := by
    intro hNil
    have : arr.size = 0 := by rw [← Array.length_toList, hNil]; rfl
    omega
  have hSplit : arr.toList = arr.toList.dropLast ++ [arr.toList.getLast hNonEmpty] :=
    (list_dropLast_append_getLast arr.toList hNonEmpty).symm
  have hBackEq : arr.back! = arr.toList.getLast hNonEmpty := by
    rw [Array.back!_eq_back?, Array.back?_eq_getElem?]
    have hSz : arr.size - 1 < arr.size := by omega
    rw [Array.getElem?_eq_getElem hSz, Option.getD_some, List.getLast_eq_getElem]
    rfl
  unfold framesRel at h ⊢
  rw [hSplit, List.map_append, List.reverse_append] at h
  simp only [List.map_cons, List.map_nil, List.reverse_cons, List.reverse_nil,
    List.nil_append, List.cons_append, List.cons.injEq] at h
  rcases h with ⟨hHd, hTl⟩
  refine ⟨hPos, hBackEq ▸ hHd, ?_⟩
  rw [Array.toList_pop]
  exact hTl

private theorem stateRel_setReg {j : Sbpf.VmState} {s : SvmRef.VmState}
    (h : StateRel j s) (r : Sbpf.Reg) (v : UInt64) :
    StateRel (j.setReg r v) (s.setReg r v) :=
  { regsEq := by simp [Sbpf.VmState.setReg, SvmRef.VmState.setReg, h.regsEq]
    pcEq := h.pcEq
    cuBound := h.cuBound
    cuEq := h.cuEq
    framesEq := h.framesEq
    memEq := h.memEq }

/-- **Master Single-Step Correspondence Theorem (`stepInsn_equiv_svm_step`):**
    For EVERY verified program `prog`, EVERY compatible syscall handler pair `(sysJ, sysS)`,
    and EVERY pair of related states `(j, s)` (`StateRel j s`), a single step of `lean-svm-jit`'s
    `Sbpf.stepInsn` produces an outcome strictly related (`outcomeRel`) to `lean-svm`'s
    `SvmRef.step` across ALL instruction classes:
    - ALU64 & ALU32 (immediate & register, including div/mod/sdiv/smod & v0..v3 sign-ext),
    - `LDDW` & `Endian` (`le16/32/64`, `be16/32/64`),
    - Memory `ldx` / `stx` / `stImm` (including exact access violation faults),
    - Branches & jumps (`ja`, `jcc64`, `jcc32` across all 11 predicates),
    - Internal `callImm`, indirect `callReg`, `callSyscall`, and `exit` (incl. v3 `0x9d` RETURN),
    - Exact CU deduction (`cu → cu - 1`) and out-of-compute fault (`cu = 0`). -/
theorem stepInsn_equiv_svm_step (prog : VerifiedProgram)
    (sysJ : Sbpf.SyscallHandler) (sysS : SvmRef.SyscallHandler)
    (hSys : SyscallHandlerRel sysJ sysS)
    (j : Sbpf.VmState) (s : SvmRef.VmState) (hRel : StateRel j s) :
    outcomeRel (Sbpf.stepInsn prog sysJ j) (SvmRef.step prog sysS s) := by
  rcases j with ⟨jRegs, jPc, jCu, jFrames, jMem⟩
  rcases s with ⟨sRegs, sPc, sCu, sFrames, sMem⟩
  rcases hRel with ⟨hRegs, hPc, hCuB, hCuE, hFrames, hMem⟩
  dsimp only at hRegs hPc hCuB hCuE hFrames hMem
  subst hRegs hPc hMem
  unfold Sbpf.stepInsn SvmRef.step
  cases sCu with
  | zero =>
    have hLe : jCu ≤ 0 := by
      rw [hCuE]; exact (int64_ofInt_le_zero_iff 0 hCuB).mpr rfl
    simp only [hLe, ↓reduceIte, outcomeRel, faultRel]
    exact ⟨trivial, ⟨rfl, rfl, hCuB, hCuE, hFrames, rfl⟩⟩
  | succ cu' =>
    have hNotLe : ¬ (jCu ≤ 0) := by
      rw [hCuE, int64_ofInt_le_zero_iff (cu' + 1) hCuB]; omega
    simp only [hNotLe, ↓reduceIte]
    by_cases hOob : jPc ≥ prog.numSlots
    · simp only [hOob, ↓reduceIte, outcomeRel, faultRel]
      exact ⟨trivial, ⟨rfl, rfl, hCuB, hCuE, hFrames, rfl⟩⟩
    · simp only [hOob, ↓reduceIte]
      cases hIns : prog.insns[jPc]! with
      | none =>
        simp only [outcomeRel, faultRel]
        exact ⟨trivial, ⟨rfl, rfl, hCuB, hCuE, hFrames, rfl⟩⟩
      | some insn =>
        have hRel1 : StateRel ⟨jRegs, jPc, jCu - 1, jFrames, jMem⟩ ⟨jRegs, jPc, cu', sFrames, jMem⟩ :=
          ⟨rfl, rfl, show cu' < 2 ^ 63 by omega, by rw [hCuE]; exact int64_ofInt_succ_sub_one cu' hCuB, hFrames, rfl⟩
        cases insn with
        | alu64Imm op dst imm =>
          dsimp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg]
          rw [evalAlu64_equiv_svm]
          cases hEv : SvmRef.aluEval64 prog.version op true jRegs[dst.toNat]! (sext32To64 imm) with
          | error f =>
            simp only [Except.toOption, outcomeRel]
            have hF : faultRel .divByZeroOrOverflow f := by
              cases op <;> simp only [SvmRef.aluEval64] at hEv <;>
                (try split at hEv) <;> (try split at hEv) <;> cases hEv <;> trivial
            exact ⟨hF, hRel1⟩
          | ok v =>
            simp only [Except.toOption, outcomeRel]
            exact { stateRel_setReg hRel1 dst v with pcEq := rfl }
        | alu64Reg op dst src =>
          dsimp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg]
          rw [evalAlu64_equiv_svm]
          cases hEv : SvmRef.aluEval64 prog.version op false jRegs[dst.toNat]! jRegs[src.toNat]! with
          | error f =>
            simp only [Except.toOption, outcomeRel]
            have hF : faultRel .divByZeroOrOverflow f := by
              cases op <;> simp only [SvmRef.aluEval64] at hEv <;>
                (try split at hEv) <;> (try split at hEv) <;> cases hEv <;> trivial
            exact ⟨hF, hRel1⟩
          | ok v =>
            simp only [Except.toOption, outcomeRel]
            exact { stateRel_setReg hRel1 dst v with pcEq := rfl }
        | alu32Imm op dst imm =>
          dsimp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg]
          rw [evalAlu32_equiv_svm]
          cases hEv : SvmRef.aluEval32 prog.version op true jRegs[dst.toNat]! (sext32To64 imm) with
          | error f =>
            simp only [Except.toOption, outcomeRel]
            have hF : faultRel .divByZeroOrOverflow f := by
              cases op <;> simp only [SvmRef.aluEval32] at hEv <;>
                (try split at hEv) <;> (try split at hEv) <;> cases hEv <;> trivial
            exact ⟨hF, hRel1⟩
          | ok v =>
            simp only [Except.toOption, outcomeRel]
            exact { stateRel_setReg hRel1 dst v with pcEq := rfl }
        | alu32Reg op dst src =>
          dsimp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg]
          rw [evalAlu32_equiv_svm]
          cases hEv : SvmRef.aluEval32 prog.version op false jRegs[dst.toNat]! jRegs[src.toNat]! with
          | error f =>
            simp only [Except.toOption, outcomeRel]
            have hF : faultRel .divByZeroOrOverflow f := by
              cases op <;> simp only [SvmRef.aluEval32] at hEv <;>
                (try split at hEv) <;> (try split at hEv) <;> cases hEv <;> trivial
            exact ⟨hF, hRel1⟩
          | ok v =>
            simp only [Except.toOption, outcomeRel]
            exact { stateRel_setReg hRel1 dst v with pcEq := rfl }
        | endian k dst =>
          dsimp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg, outcomeRel]
          rw [evalEndian_equiv_svm]
          exact { stateRel_setReg hRel1 dst _ with pcEq := rfl }
        | lddw dst imm =>
          dsimp only [outcomeRel]
          exact { stateRel_setReg hRel1 dst imm with pcEq := rfl }
        | ldx w dst src off =>
          dsimp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg]
          cases hLd : jMem.load w (jRegs[src.toNat]! + Int64.toUInt64 (Int64.ofInt off.toInt)) with
          | none => exact ⟨trivial, hRel1⟩
          | some v => exact { stateRel_setReg hRel1 dst v with pcEq := rfl }
        | stx w dst src off =>
          dsimp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg]
          cases hSt : jMem.store w (jRegs[dst.toNat]! + Int64.toUInt64 (Int64.ofInt off.toInt)) jRegs[src.toNat]! with
          | none => exact ⟨trivial, hRel1⟩
          | some m' => exact { hRel1 with memEq := rfl, pcEq := rfl }
        | stImm w dst off imm =>
          dsimp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg]
          cases hSt : jMem.store w (jRegs[dst.toNat]! + Int64.toUInt64 (Int64.ofInt off.toInt)) (sext32To64 imm) with
          | none => exact ⟨trivial, hRel1⟩
          | some m' => exact { hRel1 with memEq := rfl, pcEq := rfl }
        | ja off =>
          dsimp only [outcomeRel]
          exact { hRel1 with pcEq := rfl }
        | jcc64Imm cond dst off imm =>
          simp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg, outcomeRel]
          exact { hRel1 with pcEq := by simp only [evalJcc64_equiv_svm]; rfl }
        | jcc64Reg cond dst src off =>
          simp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg, outcomeRel]
          exact { hRel1 with pcEq := by simp only [evalJcc64_equiv_svm]; rfl }
        | jcc32Imm cond dst off imm =>
          simp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg, outcomeRel]
          exact { hRel1 with pcEq := by simp only [evalJcc32_equiv_svm]; rfl }
        | jcc32Reg cond dst src off =>
          simp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg, outcomeRel]
          exact { hRel1 with pcEq := by simp only [evalJcc32_equiv_svm]; rfl }
        | callImm tgt =>
          dsimp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg]
          rw [framesRel_length hFrames]
          by_cases hDep : sFrames.length + 1 ≥ 64
          · simp only [hDep, ↓reduceIte, outcomeRel, faultRel]
            exact ⟨trivial, hRel1⟩
          · simp only [hDep, ↓reduceIte, outcomeRel]
            exact { stateRel_setReg hRel1 10 _ with
              framesEq := framesRel_push hFrames, pcEq := rfl }
        | callSyscall hash =>
          dsimp only [Sbpf.Insn.slots]
          have hCall := hSys hash ⟨jRegs, jPc + 1, jCu - 1, jFrames, jMem⟩
            ⟨jRegs, jPc + 1, cu', sFrames, jMem⟩ { hRel1 with pcEq := rfl }
          cases hSJ : sysJ hash ⟨jRegs, jPc + 1, jCu - 1, jFrames, jMem⟩ with
          | cont st' => rw [hSJ] at hCall; exact hCall
          | halt c st' => rw [hSJ] at hCall; exact hCall
        | callReg r =>
          simp only [Sbpf.VmState.getReg, SvmRef.VmState.getReg]
          by_cases hLo : jRegs[r.toNat]! < 0x100000000
          · simp only [hLo, ↓reduceIte, outcomeRel, faultRel]; exact ⟨trivial, hRel1⟩
          · simp only [hLo, ↓reduceIte]
            by_cases hAlign : ((jRegs[r.toNat]! - 0x100000000).toNat % 8 != 0) = true
            · simp only [hAlign, ↓reduceIte, outcomeRel, faultRel]; exact ⟨trivial, hRel1⟩
            · simp only [hAlign, Bool.false_eq_true, ↓reduceIte]
              by_cases hGe : (jRegs[r.toNat]! - 0x100000000).toNat / 8 ≥ prog.numSlots
              · simp only [hGe, decide_true, Bool.true_or, ↓reduceIte, outcomeRel, faultRel]
                exact ⟨trivial, hRel1⟩
              · simp only [hGe, decide_false, Bool.false_or]
                by_cases hNone : prog.insns[(jRegs[r.toNat]! - 0x100000000).toNat / 8]!.isNone = true
                · simp only [hNone, ↓reduceIte, outcomeRel, faultRel]; exact ⟨trivial, hRel1⟩
                · simp only [hNone]
                  rw [framesRel_length hFrames]
                  by_cases hDep : sFrames.length + 1 ≥ 64
                  · simp only [hDep, ↓reduceIte, outcomeRel, faultRel]; exact ⟨trivial, hRel1⟩
                  · simp only [hDep, ↓reduceIte, outcomeRel, Sbpf.VmState.setReg, SvmRef.VmState.setReg]
                    exact { regsEq := rfl, pcEq := rfl, cuBound := hRel1.cuBound,
                            cuEq := hRel1.cuEq, framesEq := framesRel_push hFrames, memEq := rfl }
        | exit =>
          dsimp only
          cases sFrames with
          | nil =>
            have hLen : jFrames.size = 0 := framesRel_length hFrames
            simp only [hLen, gt_iff_lt, Nat.lt_irrefl, ↓reduceIte, outcomeRel]
            exact hRel1
          | cons f rest =>
            have ⟨hPos, hHd, hTl⟩ := framesRel_pop hFrames
            simp only [hPos, ↓reduceIte, outcomeRel, Sbpf.VmState.setReg, SvmRef.VmState.setReg]
            have h6 : jFrames.back!.savedR6 = f.r6 := congrArg SvmRef.Frame.r6 hHd
            have h7 : jFrames.back!.savedR7 = f.r7 := congrArg SvmRef.Frame.r7 hHd
            have h8 : jFrames.back!.savedR8 = f.r8 := congrArg SvmRef.Frame.r8 hHd
            have h9 : jFrames.back!.savedR9 = f.r9 := congrArg SvmRef.Frame.r9 hHd
            have h10 : jFrames.back!.savedR10 = f.r10 := congrArg SvmRef.Frame.r10 hHd
            have hRet : jFrames.back!.returnPc = f.returnPc := congrArg SvmRef.Frame.returnPc hHd
            rw [h6, h7, h8, h9, h10, hRet]
            exact { regsEq := rfl, pcEq := rfl, cuBound := hRel1.cuBound,
                    cuEq := hRel1.cuEq, framesEq := hTl, memEq := rfl }

/-- **Multi-Step Execution Correspondence Theorem (`runFuel_equiv_svm_runFuel`):**
    Running `lean-svm-jit`'s `Sbpf.runFuel` for any `fuel` steps produces an outcome strictly
    equivalent (`outcomeRel`) to `lean-svm`'s `SvmRef.runFuel` for the same `fuel`. -/
theorem runFuel_equiv_svm_runFuel (prog : VerifiedProgram)
    (sysJ : Sbpf.SyscallHandler) (sysS : SvmRef.SyscallHandler)
    (hSys : SyscallHandlerRel sysJ sysS)
    (fuel : Nat) :
    ∀ j s, StateRel j s → outcomeRel (Sbpf.runFuel prog sysJ fuel j) (SvmRef.runFuel prog sysS fuel s) := by
  induction fuel with
  | zero =>
    intro j s hRel
    simp only [Sbpf.runFuel, SvmRef.runFuel, outcomeRel, faultRel]
    exact ⟨trivial, hRel⟩
  | succ n ih =>
    intro j s hRel
    simp only [Sbpf.runFuel, SvmRef.runFuel]
    have hStep := stepInsn_equiv_svm_step prog sysJ sysS hSys j s hRel
    cases hJ : Sbpf.stepInsn prog sysJ j with
    | cont j' =>
      cases hS : SvmRef.step prog sysS s with
      | next s' =>
        rw [hJ, hS] at hStep
        exact ih j' s' hStep
      | exit s' => rw [hJ, hS] at hStep; exact False.elim hStep
      | fault f s' => rw [hJ, hS] at hStep; exact False.elim hStep
    | halt ec j' =>
      cases hS : SvmRef.step prog sysS s with
      | next s' => rw [hJ, hS] at hStep; cases ec <;> exact False.elim hStep
      | exit s' => rw [hJ, hS] at hStep; exact hStep
      | fault f s' => rw [hJ, hS] at hStep; exact hStep

end LeanSvmJit.SvmStepEquiv
