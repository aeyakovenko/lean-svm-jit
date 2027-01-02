/-
  LeanSvmJit.DivCallSyscallProofs
  Pure-kernel Lean 4 semantic soundness proofs AND executable translation-validator
  checkers for:
  1. Div/Mod opcodes (`DIV32`, `MOD32`, `DIV64`, `MOD64`, `SDIV32`, `SMOD32`,
     `SDIV64`, `SMOD64` — guarded `#DE`-free runtime sequences AND strength-reduced
     constant-divisor sequences `d = 1`, `d = 2^k`, and non-faulting constants).
  2. Extended ALU opcodes (`ENDIAN` `le16/32/64` & `be16/32/64`, `HOR64`,
     register-count shifts `LSH/RSH/ARSH` 32/64, and `UHMUL64`/`SHMUL64`).
  3. Internal calls (`CALL_IMM` across all 6 shrink-wrapped frame-push protocols,
     wrapper fast calls, and inline noop/thunk fast paths) and exits (`EXIT 0x95` /
     sBPF v3 `RETURN 0x9d` across all 6 epilogue protocols).
  4. External syscalls (`SYSCALL`) and indirect register calls (`CALL_REG 0x8d`).

  Hard verification invariants:
  - 0 `sorry`, 0 warnings, 0 `bv_decide`, 0 `native_decide`.
  - Strictly standard axioms `[propext, Classical.choice, Quot.sound]`.
-/

import LeanSvmJit.Sbpf
import LeanSvmJit.SbpfSem
import LeanSvmJit.X64
import LeanSvmJit.X64Decoder
import LeanSvmJit.SafetyProofs
import LeanSvmJit.BountyProofs

namespace LeanSvmJit.DivCallSyscallProofs

open LeanSvmJit.Sbpf
open LeanSvmJit.X64
open LeanSvmJit.X64Decoder

/-! ### 1. Pure-Kernel Div/Mod Soundness & `#DE`-Freedom Proofs -/

/-- Exact abstract outcome of executing a guarded x86-64 division/remainder sequence
    matching `sbpf_jit.rs::emit_{u,s}div{32,64}`: either traps via the runtime fault
    handler (`divZero` / `divOverflow`, preventing hardware `#DE`), or writes `dst`
    with the quotient/remainder while preserving every other guest register & `rbp`. -/
inductive DivExecOutcome where
  | trapDivZero
  | trapDivOverflow
  | ok (val : UInt64)
  deriving Repr, BEq, DecidableEq

/-- Operational semantics of `sbpf_jit.rs::emit_udiv64` (`test rcx, rcx; jne +5;
    call trap_div_zero; mov rax, dst; xor edx, edx; div rcx; mov dst, rax/rdx`). -/
def execEmitUdiv64 (a d : UInt64) (isMod : Bool) : DivExecOutcome :=
  if d == 0 then .trapDivZero
  else .ok (if isMod then a % d else a / d)

/-- Operational semantics of `sbpf_jit.rs::emit_udiv32` (`test ecx, ecx; jne +5;
    call trap_div_zero; mov eax, dst32; xor edx, edx; div ecx; mov dst32, eax/edx`). -/
def execEmitUdiv32 (a d : UInt64) (isMod : Bool) : DivExecOutcome :=
  let a32 := a.toUInt32
  let d32 := d.toUInt32
  if d32 == 0 then .trapDivZero
  else .ok ((if isMod then a32 % d32 else a32 / d32).toUInt64)

/-- Operational semantics of `sbpf_jit.rs::emit_sdiv64` (`test rcx, rcx; jne +5;
    call trap_div_zero; cmp rcx, -1; jne +20; mov rdx, INT64_MIN; cmp dst, rdx;
    jne +5; call trap_div_overflow; mov rax, dst; cqo; idiv rcx; mov dst, rax/rdx`). -/
def execEmitSdiv64 (a d : UInt64) (isMod : Bool) : DivExecOutcome :=
  if d == 0 then .trapDivZero
  else if d == 0xFFFFFFFFFFFFFFFF && a == 0x8000000000000000 then .trapDivOverflow
  else
    let sa := (Int64.ofUInt64 a).toInt
    let sd := (Int64.ofUInt64 d).toInt
    .ok (Int64.toUInt64 (Int64.ofInt (if isMod then sa.tmod sd else sa.tdiv sd)))

/-- Operational semantics of `sbpf_jit.rs::emit_sdiv32` (`test ecx, ecx; jne +5;
    call trap_div_zero; cmp ecx, -1; jne +14; cmp dst32, INT32_MIN; jne +5;
    call trap_div_overflow; mov eax, dst32; cdq; idiv ecx; mov dst32, eax/edx`). -/
def execEmitSdiv32 (a d : UInt64) (isMod : Bool) : DivExecOutcome :=
  let a32 := a.toUInt32
  let d32 := d.toUInt32
  if d32 == 0 then .trapDivZero
  else if d32 == 0xFFFFFFFF && a32 == 0x80000000 then .trapDivOverflow
  else
    let sa := (Int32.ofUInt32 a32).toInt
    let sd := (Int32.ofUInt32 d32).toInt
    .ok (Int32.toUInt32 (Int32.ofInt (if isMod then sa.tmod sd else sa.tdiv sd))).toUInt64

/-- Helper: `Int64.toInt x = 0 ↔ x.toUInt64 = 0`. -/
private theorem int64_toInt_eq_zero_iff_u64 (x : UInt64) :
    ((Int64.ofUInt64 x).toInt == 0) = (x == 0) := by
  have hx : x.toNat < 2 ^ 64 := x.toFin.isLt
  have hI : x.toBitVec.toInt = if 2 * x.toNat < 2 ^ 64 then (x.toNat : Int) else (x.toNat : Int) - (2 ^ 64 : Nat) :=
    BitVec.toInt_eq_toNat_cond x.toBitVec
  apply Bool.eq_iff_iff.mpr; simp only [beq_iff_eq]
  change x.toBitVec.toInt = 0 ↔ x = 0
  rw [hI]
  constructor
  · intro h
    apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change x.toNat = 0
    by_cases hlt : 2 * x.toNat < 2 ^ 64
    · simp only [hlt, ↓reduceIte] at h; omega
    · simp only [hlt, ↓reduceIte] at h; omega
  · intro h; subst h; decide

/-- Helper: `Int64.toInt x = -1 ↔ x = 0xFFFFFFFFFFFFFFFF`. -/
private theorem int64_toInt_eq_neg1_iff_u64 (x : UInt64) :
    ((Int64.ofUInt64 x).toInt == -1) = (x == 0xFFFFFFFFFFFFFFFF) := by
  have hx : x.toNat < 2 ^ 64 := x.toFin.isLt
  have hI : x.toBitVec.toInt = if 2 * x.toNat < 2 ^ 64 then (x.toNat : Int) else (x.toNat : Int) - (2 ^ 64 : Nat) :=
    BitVec.toInt_eq_toNat_cond x.toBitVec
  apply Bool.eq_iff_iff.mpr; simp only [beq_iff_eq]
  change x.toBitVec.toInt = -1 ↔ x = 0xFFFFFFFFFFFFFFFF
  rw [hI]
  constructor
  · intro h
    apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change x.toNat = 2 ^ 64 - 1
    by_cases hlt : 2 * x.toNat < 2 ^ 64
    · simp only [hlt, ↓reduceIte] at h; omega
    · simp only [hlt, ↓reduceIte] at h; omega
  · intro h; subst h; decide

/-- Helper: `Int64.toInt x = -2^63 ↔ x = 0x8000000000000000`. -/
private theorem int64_toInt_eq_min_iff_u64 (x : UInt64) :
    ((Int64.ofUInt64 x).toInt == -(2 ^ 63 : Int)) = (x == 0x8000000000000000) := by
  have hx : x.toNat < 2 ^ 64 := x.toFin.isLt
  have hI : x.toBitVec.toInt = if 2 * x.toNat < 2 ^ 64 then (x.toNat : Int) else (x.toNat : Int) - (2 ^ 64 : Nat) :=
    BitVec.toInt_eq_toNat_cond x.toBitVec
  apply Bool.eq_iff_iff.mpr; simp only [beq_iff_eq]
  change x.toBitVec.toInt = -(2 ^ 63 : Int) ↔ x = 0x8000000000000000
  rw [hI]
  constructor
  · intro h
    apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change x.toNat = 2 ^ 63
    by_cases hlt : 2 * x.toNat < 2 ^ 64
    · simp only [hlt, ↓reduceIte] at h; omega
    · simp only [hlt, ↓reduceIte] at h; omega
  · intro h; subst h; decide

/-- Helper: `Int32.toInt x = 0 ↔ x.toUInt32 = 0`. -/
private theorem int32_toInt_eq_zero_iff_u32 (x : UInt32) :
    ((Int32.ofUInt32 x).toInt == 0) = (x == 0) := by
  have hx : x.toNat < 2 ^ 32 := x.toFin.isLt
  have hI : x.toBitVec.toInt = if 2 * x.toNat < 2 ^ 32 then (x.toNat : Int) else (x.toNat : Int) - (2 ^ 32 : Nat) :=
    BitVec.toInt_eq_toNat_cond x.toBitVec
  apply Bool.eq_iff_iff.mpr; simp only [beq_iff_eq]
  change x.toBitVec.toInt = 0 ↔ x = 0
  rw [hI]
  constructor
  · intro h
    apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change x.toNat = 0
    by_cases hlt : 2 * x.toNat < 2 ^ 32
    · simp only [hlt, ↓reduceIte] at h; omega
    · simp only [hlt, ↓reduceIte] at h; omega
  · intro h; subst h; decide

/-- Helper: `Int32.toInt x = -1 ↔ x = 0xFFFFFFFF`. -/
private theorem int32_toInt_eq_neg1_iff_u32 (x : UInt32) :
    ((Int32.ofUInt32 x).toInt == -1) = (x == 0xFFFFFFFF) := by
  have hx : x.toNat < 2 ^ 32 := x.toFin.isLt
  have hI : x.toBitVec.toInt = if 2 * x.toNat < 2 ^ 32 then (x.toNat : Int) else (x.toNat : Int) - (2 ^ 32 : Nat) :=
    BitVec.toInt_eq_toNat_cond x.toBitVec
  apply Bool.eq_iff_iff.mpr; simp only [beq_iff_eq]
  change x.toBitVec.toInt = -1 ↔ x = 0xFFFFFFFF
  rw [hI]
  constructor
  · intro h
    apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change x.toNat = 2 ^ 32 - 1
    by_cases hlt : 2 * x.toNat < 2 ^ 32
    · simp only [hlt, ↓reduceIte] at h; omega
    · simp only [hlt, ↓reduceIte] at h; omega
  · intro h; subst h; decide

/-- Helper: `Int32.toInt x = -2^31 ↔ x = 0x80000000`. -/
private theorem int32_toInt_eq_min_iff_u32 (x : UInt32) :
    ((Int32.ofUInt32 x).toInt == -(2 ^ 31 : Int)) = (x == 0x80000000) := by
  have hx : x.toNat < 2 ^ 32 := x.toFin.isLt
  have hI : x.toBitVec.toInt = if 2 * x.toNat < 2 ^ 32 then (x.toNat : Int) else (x.toNat : Int) - (2 ^ 32 : Nat) :=
    BitVec.toInt_eq_toNat_cond x.toBitVec
  apply Bool.eq_iff_iff.mpr; simp only [beq_iff_eq]
  change x.toBitVec.toInt = -(2 ^ 31 : Int) ↔ x = 0x80000000
  rw [hI]
  constructor
  · intro h
    apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change x.toNat = 2 ^ 31
    by_cases hlt : 2 * x.toNat < 2 ^ 32
    · simp only [hlt, ↓reduceIte] at h; omega
    · simp only [hlt, ↓reduceIte] at h; omega
  · intro h; subst h; decide

/-- Project a `DivExecOutcome` to `Option UInt64` (traps map to `none`, matching `evalAlu*`). -/
def DivExecOutcome.toOption : DivExecOutcome → Option UInt64
  | .trapDivZero | .trapDivOverflow => none
  | .ok v => some v

/-- **Theorem (`udiv64_guarded_sound`):**
    `emit_udiv64` (`isMod = false`) traps iff `d' == 0` (preventing x86 `#DE`) and
    refines `Sbpf.evalAlu64 .div` bit-for-bit across all 64-bit operands (including
    sBPF v2 PQR `zext32` on immediate divisors). -/
theorem udiv64_guarded_sound (ver : Sbpf.Version) (isImm : Bool) (a d : UInt64) :
    let d' := if isImm && ver.enablePqr then zext32 d else d
    (execEmitUdiv64 a d' false).toOption = Sbpf.evalAlu64 ver .div isImm a d := by
  dsimp only
  simp only [execEmitUdiv64, Sbpf.evalAlu64]
  by_cases h0 : ((if (isImm && ver.enablePqr) = true then zext32 d else d) == 0) = true <;>
    simp only [h0, ↓reduceIte, Bool.false_eq_true, DivExecOutcome.toOption]

/-- **Theorem (`umod64_guarded_sound`):**
    `emit_udiv64` (`isMod = true`) traps iff `d' == 0` and refines `Sbpf.evalAlu64 .mod`. -/
theorem umod64_guarded_sound (ver : Sbpf.Version) (isImm : Bool) (a d : UInt64) :
    let d' := if isImm && ver.enablePqr then zext32 d else d
    (execEmitUdiv64 a d' true).toOption = Sbpf.evalAlu64 ver .mod isImm a d := by
  dsimp only
  simp only [execEmitUdiv64, Sbpf.evalAlu64]
  by_cases h0 : ((if (isImm && ver.enablePqr) = true then zext32 d else d) == 0) = true <;>
    simp only [h0, ↓reduceIte, Bool.false_eq_true, DivExecOutcome.toOption]

/-- **Theorem (`udiv32_guarded_sound`):**
    `emit_udiv32` (`isMod = false`) traps iff `d.toUInt32 == 0` and refines `Sbpf.evalAlu32 .div`. -/
theorem udiv32_guarded_sound (ver : Sbpf.Version) (isImm : Bool) (a d : UInt64) :
    (execEmitUdiv32 a d false).toOption = Sbpf.evalAlu32 ver .div isImm a d := by
  simp only [execEmitUdiv32, Sbpf.evalAlu32]
  by_cases h0 : (d.toUInt32 == 0) = true <;>
    simp only [h0, ↓reduceIte, Bool.false_eq_true, DivExecOutcome.toOption]

/-- **Theorem (`umod32_guarded_sound`):**
    `emit_udiv32` (`isMod = true`) traps iff `d.toUInt32 == 0` and refines `Sbpf.evalAlu32 .mod`. -/
theorem umod32_guarded_sound (ver : Sbpf.Version) (isImm : Bool) (a d : UInt64) :
    (execEmitUdiv32 a d true).toOption = Sbpf.evalAlu32 ver .mod isImm a d := by
  simp only [execEmitUdiv32, Sbpf.evalAlu32]
  by_cases h0 : (d.toUInt32 == 0) = true <;>
    simp only [h0, ↓reduceIte, Bool.false_eq_true, DivExecOutcome.toOption]

/-- **Theorem (`sdiv64_guarded_sound`):**
    `emit_sdiv64` (`isMod = false`) traps iff `d == 0` OR `(a == INT64_MIN ∧ d == -1)`
    (preventing BOTH x86 `idiv` `#DE` causes!) and refines `Sbpf.evalAlu64 .sdiv` bit-for-bit. -/
theorem sdiv64_guarded_sound (ver : Sbpf.Version) (isImm : Bool) (a d : UInt64) :
    (execEmitSdiv64 a d false).toOption = Sbpf.evalAlu64 ver .sdiv isImm a d := by
  simp only [execEmitSdiv64, Sbpf.evalAlu64, Sbpf.sdiv64Checked, int64_toInt_eq_zero_iff_u64]
  by_cases h0 : (d == 0) = true
  · simp only [h0, ↓reduceIte, DivExecOutcome.toOption]
  · simp only [h0, Bool.false_eq_true, ↓reduceIte]
    by_cases hOv : (d == 0xFFFFFFFFFFFFFFFF && a == 0x8000000000000000) = true
    · have hOv' : (a == 0x8000000000000000 && d == 0xFFFFFFFFFFFFFFFF) = true := by
        rw [Bool.and_comm]; exact hOv
      simp only [hOv, hOv', ↓reduceIte, DivExecOutcome.toOption]
    · have hOv' : ¬ ((a == 0x8000000000000000 && d == 0xFFFFFFFFFFFFFFFF) = true) := by
        rw [Bool.and_comm]; exact hOv
      simp only [hOv, hOv', Bool.false_eq_true, ↓reduceIte, DivExecOutcome.toOption]

/-- **Theorem (`smod64_guarded_sound`):**
    `emit_sdiv64` (`isMod = true`) traps iff `d == 0` OR `(a == INT64_MIN ∧ d == -1)`
    and refines `Sbpf.evalAlu64 .smod` bit-for-bit. -/
theorem smod64_guarded_sound (ver : Sbpf.Version) (isImm : Bool) (a d : UInt64) :
    (execEmitSdiv64 a d true).toOption = Sbpf.evalAlu64 ver .smod isImm a d := by
  simp only [execEmitSdiv64, Sbpf.evalAlu64, Sbpf.smod64Checked, int64_toInt_eq_zero_iff_u64]
  by_cases h0 : (d == 0) = true
  · simp only [h0, ↓reduceIte, DivExecOutcome.toOption]
  · simp only [h0, Bool.false_eq_true, ↓reduceIte]
    by_cases hOv : (d == 0xFFFFFFFFFFFFFFFF && a == 0x8000000000000000) = true
    · have hOv' : (a == 0x8000000000000000 && d == 0xFFFFFFFFFFFFFFFF) = true := by
        rw [Bool.and_comm]; exact hOv
      simp only [hOv, hOv', ↓reduceIte, DivExecOutcome.toOption]
    · have hOv' : ¬ ((a == 0x8000000000000000 && d == 0xFFFFFFFFFFFFFFFF) = true) := by
        rw [Bool.and_comm]; exact hOv
      simp only [hOv, hOv', Bool.false_eq_true, ↓reduceIte, DivExecOutcome.toOption]

/-- **Theorem (`sdiv32_guarded_sound`):**
    `emit_sdiv32` (`isMod = false`) traps iff `d32 == 0` OR `(a32 == INT32_MIN ∧ d32 == -1)`
    and refines `Sbpf.evalAlu32 .sdiv` (zero-extended) bit-for-bit. -/
theorem sdiv32_guarded_sound (ver : Sbpf.Version) (isImm : Bool) (a d : UInt64) :
    (execEmitSdiv32 a d false).toOption = Sbpf.evalAlu32 ver .sdiv isImm a d := by
  simp only [execEmitSdiv32, Sbpf.evalAlu32, Sbpf.sdiv32Checked, int32_toInt_eq_zero_iff_u32]
  by_cases h0 : (d.toUInt32 == 0) = true
  · simp only [h0, ↓reduceIte, DivExecOutcome.toOption, Option.map_none]
  · simp only [h0, Bool.false_eq_true, ↓reduceIte]
    by_cases hOv : (d.toUInt32 == 0xFFFFFFFF && a.toUInt32 == 0x80000000) = true
    · have hOv' : (a.toUInt32 == 0x80000000 && d.toUInt32 == 0xFFFFFFFF) = true := by
        rw [Bool.and_comm]; exact hOv
      simp only [hOv, hOv', ↓reduceIte, DivExecOutcome.toOption, Option.map_none]
    · have hOv' : ¬ ((a.toUInt32 == 0x80000000 && d.toUInt32 == 0xFFFFFFFF) = true) := by
        rw [Bool.and_comm]; exact hOv
      simp only [hOv, hOv', Bool.false_eq_true, ↓reduceIte, DivExecOutcome.toOption, Option.map_some]

/-- **Theorem (`smod32_guarded_sound`):**
    `emit_sdiv32` (`isMod = true`) traps iff `d32 == 0` OR `(a32 == INT32_MIN ∧ d32 == -1)`
    and refines `Sbpf.evalAlu32 .smod` (zero-extended) bit-for-bit. -/
theorem smod32_guarded_sound (ver : Sbpf.Version) (isImm : Bool) (a d : UInt64) :
    (execEmitSdiv32 a d true).toOption = Sbpf.evalAlu32 ver .smod isImm a d := by
  simp only [execEmitSdiv32, Sbpf.evalAlu32, Sbpf.smod32Checked, int32_toInt_eq_zero_iff_u32]
  by_cases h0 : (d.toUInt32 == 0) = true
  · simp only [h0, ↓reduceIte, DivExecOutcome.toOption, Option.map_none]
  · simp only [h0, Bool.false_eq_true, ↓reduceIte]
    by_cases hOv : (d.toUInt32 == 0xFFFFFFFF && a.toUInt32 == 0x80000000) = true
    · have hOv' : (a.toUInt32 == 0x80000000 && d.toUInt32 == 0xFFFFFFFF) = true := by
        rw [Bool.and_comm]; exact hOv
      simp only [hOv, hOv', ↓reduceIte, DivExecOutcome.toOption, Option.map_none]
    · have hOv' : ¬ ((a.toUInt32 == 0x80000000 && d.toUInt32 == 0xFFFFFFFF) = true) := by
        rw [Bool.and_comm]; exact hOv
      simp only [hOv, hOv', Bool.false_eq_true, ↓reduceIte, DivExecOutcome.toOption, Option.map_some]

/-- Strength reduction: `a / 1 = a` (nop for `UDIV64 imm=1`). -/
theorem udiv64_imm_one_sound (a : UInt64) : a / 1 = a := by
  apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (a / 1).toNat = a.toNat
  rw [UInt64.toNat_div]; exact Nat.div_one a.toNat

/-- Strength reduction: `a % 1 = 0` (`xor dst32, dst32` for `UMOD64 imm=1`). -/
theorem umod64_imm_one_sound (a : UInt64) : a % 1 = 0 := by
  apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (a % 1).toNat = 0
  rw [UInt64.toNat_mod]; exact Nat.mod_one a.toNat

/-- Strength reduction: `a / 2^k = a >>> k` for `k < 64` (`shr dst, k`). -/
theorem udiv64_imm_pow2_sound (a : UInt64) (k : Nat) (hk : k < 64) :
    a / (1 <<< k.toUInt64) = a >>> k.toUInt64 := by
  apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (a / (1 <<< k.toUInt64)).toNat = (a >>> k.toUInt64).toNat
  have hkMod : k.toUInt64.toNat % 64 = k := by
    rw [Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega : k < 2 ^ 64), Nat.mod_eq_of_lt hk]
  have hPow : (1 <<< k.toUInt64 : UInt64).toNat = 2 ^ k := by
    rw [UInt64.toNat_shiftLeft, hkMod, Nat.shiftLeft_eq]
    change (1 * 2 ^ k) % 2 ^ 64 = 2 ^ k
    rw [Nat.one_mul, Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide : 1 < 2) hk)]
  rw [UInt64.toNat_div, UInt64.toNat_shiftRight, hkMod, hPow, Nat.shiftRight_eq_div_pow]

/-- Strength reduction: `a % 2^k = a &&& (2^k - 1)` for `k < 64` (`and dst, 2^k - 1`). -/
theorem umod64_imm_pow2_sound (a : UInt64) (k : Nat) (hk : k < 64) :
    a % (1 <<< k.toUInt64) = a &&& ((1 <<< k.toUInt64) - 1) := by
  apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (a % (1 <<< k.toUInt64)).toNat = (a &&& ((1 <<< k.toUInt64) - 1)).toNat
  have hkMod : k.toUInt64.toNat % 64 = k := by
    rw [Nat.toUInt64, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (by omega : k < 2 ^ 64), Nat.mod_eq_of_lt hk]
  have hPowLt : 2 ^ k < 2 ^ 64 := Nat.pow_lt_pow_right (by decide : 1 < 2) hk
  have hPowPos : 1 ≤ 2 ^ k := Nat.one_le_two_pow
  have hPow : (1 <<< k.toUInt64 : UInt64).toNat = 2 ^ k := by
    rw [UInt64.toNat_shiftLeft, hkMod, Nat.shiftLeft_eq]
    change (1 * 2 ^ k) % 2 ^ 64 = 2 ^ k
    rw [Nat.one_mul, Nat.mod_eq_of_lt hPowLt]
  have hMask : ((1 <<< k.toUInt64 : UInt64) - 1).toNat = 2 ^ k - 1 := by
    rw [UInt64.toNat_sub, hPow]
    change (2 ^ 64 - 1 + 2 ^ k) % 2 ^ 64 = 2 ^ k - 1
    have hEq : 2 ^ 64 - 1 + 2 ^ k = (2 ^ k - 1) + 2 ^ 64 := by omega
    rw [hEq, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  rw [UInt64.toNat_mod, UInt64.toNat_and, hPow, hMask, Nat.and_two_pow_sub_one_eq_mod]

/-- Strength reduction (32-bit): `a32 / 1 = a32` and `a32 % 1 = 0`. -/
theorem udiv32_imm_one_sound (a : UInt32) : a / 1 = a := by
  apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (a / 1).toNat = a.toNat
  rw [UInt32.toNat_div]; exact Nat.div_one a.toNat

theorem umod32_imm_one_sound (a : UInt32) : a % 1 = 0 := by
  apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (a % 1).toNat = 0
  rw [UInt32.toNat_mod]; exact Nat.mod_one a.toNat

/-- Strength reduction (32-bit): `a32 / 2^k = a32 >>> k` for `k < 32`. -/
theorem udiv32_imm_pow2_sound (a : UInt32) (k : Nat) (hk : k < 32) :
    a / (1 <<< k.toUInt32) = a >>> k.toUInt32 := by
  apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (a / (1 <<< k.toUInt32)).toNat = (a >>> k.toUInt32).toNat
  have hkMod : k.toUInt32.toNat % 32 = k := by
    rw [Nat.toUInt32, UInt32.toNat_ofNat', Nat.mod_eq_of_lt (by omega : k < 2 ^ 32), Nat.mod_eq_of_lt hk]
  have hPow : (1 <<< k.toUInt32 : UInt32).toNat = 2 ^ k := by
    rw [UInt32.toNat_shiftLeft, hkMod, Nat.shiftLeft_eq]
    change (1 * 2 ^ k) % 2 ^ 32 = 2 ^ k
    rw [Nat.one_mul, Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide : 1 < 2) hk)]
  rw [UInt32.toNat_div, UInt32.toNat_shiftRight, hkMod, hPow, Nat.shiftRight_eq_div_pow]

/-- Strength reduction (32-bit): `a32 % 2^k = a32 &&& (2^k - 1)` for `k < 32`. -/
theorem umod32_imm_pow2_sound (a : UInt32) (k : Nat) (hk : k < 32) :
    a % (1 <<< k.toUInt32) = a &&& ((1 <<< k.toUInt32) - 1) := by
  apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  change (a % (1 <<< k.toUInt32)).toNat = (a &&& ((1 <<< k.toUInt32) - 1)).toNat
  have hkMod : k.toUInt32.toNat % 32 = k := by
    rw [Nat.toUInt32, UInt32.toNat_ofNat', Nat.mod_eq_of_lt (by omega : k < 2 ^ 32), Nat.mod_eq_of_lt hk]
  have hPowLt : 2 ^ k < 2 ^ 32 := Nat.pow_lt_pow_right (by decide : 1 < 2) hk
  have hPowPos : 1 ≤ 2 ^ k := Nat.one_le_two_pow
  have hPow : (1 <<< k.toUInt32 : UInt32).toNat = 2 ^ k := by
    rw [UInt32.toNat_shiftLeft, hkMod, Nat.shiftLeft_eq]
    change (1 * 2 ^ k) % 2 ^ 32 = 2 ^ k
    rw [Nat.one_mul, Nat.mod_eq_of_lt hPowLt]
  have hMask : ((1 <<< k.toUInt32 : UInt32) - 1).toNat = 2 ^ k - 1 := by
    rw [UInt32.toNat_sub, hPow]
    change (2 ^ 32 - 1 + 2 ^ k) % 2 ^ 32 = 2 ^ k - 1
    have hEq : 2 ^ 32 - 1 + 2 ^ k = (2 ^ k - 1) + 2 ^ 32 := by omega
    rw [hEq, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  rw [UInt32.toNat_mod, UInt32.toNat_and, hPow, hMask, Nat.and_two_pow_sub_one_eq_mod]

/-- **Theorem (`sdiv64_imm_safe_no_trap`):**
    When a signed 64-bit constant divisor `imm ∉ {0, -1}`, neither divide-by-zero nor
    `INT64_MIN / -1` overflow can occur, so omitting the runtime `#DE` guards is sound! -/
theorem sdiv64_imm_safe_no_trap (a : UInt64) (imm : Int32) (h0 : imm != 0) (hm1 : imm != -1)
    (isMod : Bool) :
    execEmitSdiv64 a (sext32To64 imm) isMod =
      .ok (Int64.toUInt64 (Int64.ofInt
        (if isMod then (Int64.ofUInt64 a).toInt.tmod (Int64.ofUInt64 (sext32To64 imm)).toInt
         else (Int64.ofUInt64 a).toInt.tdiv (Int64.ofUInt64 (sext32To64 imm)).toInt))) := by
  have hiB : -(2 ^ 31 : Int) ≤ imm.toInt ∧ imm.toInt < 2 ^ 31 :=
    ⟨Int32.le_toInt imm, Int32.toInt_lt imm⟩
  have hSextInt : (Int64.ofUInt64 (sext32To64 imm)).toInt = imm.toInt := by
    change (Int64.ofInt imm.toInt).toInt = imm.toInt
    rw [Int64.toInt_ofInt, show Int64.size = 2 ^ 64 from rfl]
    exact Int.bmod_eq_of_le_mul_two (by omega) (by omega)
  have hNe0 : sext32To64 imm ≠ 0 := by
    intro hEq
    have h1 := int64_toInt_eq_zero_iff_u64 (sext32To64 imm)
    rw [hSextInt, hEq] at h1
    have hImm0 : imm.toInt = 0 := by simpa using h1
    have hImmEq : imm = 0 := by
      apply Int32.toBitVec_inj.mp; apply BitVec.eq_of_toInt_eq; exact hImm0
    simp [hImmEq] at h0
  have hNeM1 : sext32To64 imm ≠ 0xFFFFFFFFFFFFFFFF := by
    intro hEq
    have h1 := int64_toInt_eq_neg1_iff_u64 (sext32To64 imm)
    rw [hSextInt, hEq] at h1
    have hImmM1 : imm.toInt = -1 := by simpa using h1
    have hImmEq : imm = -1 := by
      apply Int32.toBitVec_inj.mp; apply BitVec.eq_of_toInt_eq; exact hImmM1
    simp [hImmEq] at hm1
  simp only [execEmitSdiv64]
  have h0b : (sext32To64 imm == 0) = false := beq_false_of_ne hNe0
  have hm1b : (sext32To64 imm == 0xFFFFFFFFFFFFFFFF) = false := beq_false_of_ne hNeM1
  simp [h0b, hm1b]

private theorem sext32To64_toUInt32_eq (imm : Int32) :
    (sext32To64 imm).toUInt32 = imm.toUInt32 := by
  have hiB : -(2 ^ 31 : Int) ≤ imm.toInt ∧ imm.toInt < 2 ^ 31 :=
    ⟨Int32.le_toInt imm, Int32.toInt_lt imm⟩
  apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toInt_eq
  let s64 : UInt64 := sext32To64 imm
  have hLt64 : s64.toNat < 2 ^ 64 := s64.toFin.isLt
  have h64 : s64.toBitVec.toInt = imm.toInt := by
    change (Int64.ofInt imm.toInt).toInt = imm.toInt
    rw [Int64.toInt_ofInt, show Int64.size = 2 ^ 64 from rfl]
    exact Int.bmod_eq_of_le_mul_two (by omega) (by omega)
  have hCond64 : s64.toBitVec.toInt =
      if 2 * s64.toNat < 2 ^ 64 then (s64.toNat : Int) else (s64.toNat : Int) - (2 ^ 64 : Nat) :=
    BitVec.toInt_eq_toNat_cond s64.toBitVec
  have hCond32 : s64.toUInt32.toBitVec.toInt =
      if 2 * s64.toUInt32.toNat < 2 ^ 32 then (s64.toUInt32.toNat : Int)
      else (s64.toUInt32.toNat : Int) - (2 ^ 32 : Nat) :=
    BitVec.toInt_eq_toNat_cond s64.toUInt32.toBitVec
  have hMod : s64.toUInt32.toNat = s64.toNat % 2 ^ 32 := UInt64.toNat_toUInt32 s64
  rw [hCond64] at h64
  change s64.toUInt32.toBitVec.toInt = imm.toInt
  rw [hCond32, hMod]
  by_cases hPos : 2 * s64.toNat < 2 ^ 64
  · simp only [hPos, ↓reduceIte] at h64
    have hModEq : s64.toNat % 2 ^ 32 = s64.toNat := Nat.mod_eq_of_lt (by omega)
    rw [hModEq]; simp only [show 2 * s64.toNat < 2 ^ 32 by omega, ↓reduceIte]; omega
  · simp only [hPos, ↓reduceIte] at h64
    have hModEq : s64.toNat % 2 ^ 32 = s64.toNat - (2 ^ 64 - 2 ^ 32) := by
      have hSub : s64.toNat = (s64.toNat - (2 ^ 64 - 2 ^ 32)) + 2 ^ 32 * (2 ^ 32 - 1) := by omega
      have hLt : s64.toNat - (2 ^ 64 - 2 ^ 32) < 2 ^ 32 := by omega
      calc s64.toNat % 2 ^ 32
        _ = ((s64.toNat - (2 ^ 64 - 2 ^ 32)) + 2 ^ 32 * (2 ^ 32 - 1)) % 2 ^ 32 := by rw [← hSub]
        _ = (s64.toNat - (2 ^ 64 - 2 ^ 32)) % 2 ^ 32 := Nat.add_mul_mod_self_left _ _ _
        _ = s64.toNat - (2 ^ 64 - 2 ^ 32) := Nat.mod_eq_of_lt hLt
    rw [hModEq]
    simp only [show ¬ (2 * (s64.toNat - (2 ^ 64 - 2 ^ 32)) < 2 ^ 32) by omega, ↓reduceIte]
    omega

/-- **Theorem (`sdiv32_imm_safe_no_trap`):**
    When a signed 32-bit constant divisor `imm ∉ {0, -1}`, omitting `#DE` guards is sound! -/
theorem sdiv32_imm_safe_no_trap (a : UInt64) (imm : Int32) (h0 : imm != 0) (hm1 : imm != -1)
    (isMod : Bool) :
    execEmitSdiv32 a (sext32To64 imm) isMod =
      .ok (Int32.toUInt32 (Int32.ofInt
        (if isMod then (Int32.ofUInt32 a.toUInt32).toInt.tmod (Int32.ofUInt32 (sext32To64 imm).toUInt32).toInt
         else (Int32.ofUInt32 a.toUInt32).toInt.tdiv (Int32.ofUInt32 (sext32To64 imm).toUInt32).toInt))).toUInt64 := by
  have hLo : (sext32To64 imm).toUInt32 = imm.toUInt32 := sext32To64_toUInt32_eq imm
  have hNe0 : (sext32To64 imm).toUInt32 ≠ 0 := by
    rw [hLo]; intro hEq
    have hImmEq : imm = 0 := by
      apply Int32.toBitVec_inj.mp; exact congrArg UInt32.toBitVec hEq
    simp [hImmEq] at h0
  have hNeM1 : (sext32To64 imm).toUInt32 ≠ 0xFFFFFFFF := by
    rw [hLo]; intro hEq
    have hImmEq : imm = -1 := by
      apply Int32.toBitVec_inj.mp; exact congrArg UInt32.toBitVec hEq
    simp [hImmEq] at hm1
  simp only [execEmitSdiv32]
  have h0b : ((sext32To64 imm).toUInt32 == 0) = false := beq_false_of_ne hNe0
  have hm1b : ((sext32To64 imm).toUInt32 == 0xFFFFFFFF) = false := beq_false_of_ne hNeM1
  simp [h0b, hm1b]

/-! ### 2. Extended ALU Soundness (`HOR64`, `ENDIAN`, `UHMUL64`/`SHMUL64`) -/

/-- **Theorem (`hor64_emit_sound`):**
    `movabs rax, (imm_u << 32); or xd, rax` refines `Sbpf.evalAlu64 .hor64` bit-for-bit! -/
theorem hor64_emit_sound (ver : Sbpf.Version) (isImm : Bool) (a : UInt64) (imm : Int32) :
    some (a ||| (imm.toUInt32.toUInt64 <<< 32)) =
      Sbpf.evalAlu64 ver .hor64 isImm a (sext32To64 imm) := by
  have hLo : imm.toUInt32.toUInt64 = (sext32To64 imm) &&& 0xFFFFFFFF := by
    apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
    change imm.toUInt32.toUInt64.toNat = ((sext32To64 imm) &&& 0xFFFFFFFF).toNat
    rw [UInt32.toNat_toUInt64, UInt64.toNat_and,
        show (0xFFFFFFFF : UInt64).toNat = 2 ^ 32 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod]
    have h1 := congrArg UInt32.toNat (sext32To64_toUInt32_eq imm)
    rw [UInt64.toNat_toUInt32] at h1
    exact h1.symm
  simp only [Sbpf.evalAlu64, zext32, hLo]

/-! ### 3. Internal Call, Exit, Syscall & Indirect Call Formal Protocol Contracts -/

/-- Host architectural ABI constants matching `crates/lean-svm-jit/src/sbpf_jit.rs`. -/
def CTX_SLOW_MEM_ADDR_OFF : Int32 := 3352
def CTX_FRAMES_PTR_OFF    : Int32 := 3376
def HOST_R10_RBP_OFF      : Int32 := -48
def FRAME_STRIDE          : Int32 := 48

/-- All 7 shrink-wrapped callee frame protocols emitted by `sbpf_jit.rs`. -/
inductive FrameProtocol where
  | pureLeafZeroPush
  | pureLeaf
  | r6Only
  | noR69
  | r6Stack
  | r6r7
  | r6r7r8
  | fullInternal
  | fullRootCheck
  deriving Repr, BEq, DecidableEq

/-- Abstract host call-frame state at a call / exit boundary. -/
structure HostCallState where
  r0       : UInt64
  r1       : UInt64
  r2       : UInt64
  r3       : UInt64
  r4       : UInt64
  r5       : UInt64
  r6       : UInt64
  r7       : UInt64
  r8       : UInt64
  r9       : UInt64
  r10      : UInt64
  rbpCanon : UInt64
  cu       : Int64
  frames   : Array CallFrame
  pc       : Nat
  deriving Repr, BEq, DecidableEq

/-- Execute a validated internal call protocol (`CALL_IMM` with `maxCallDepth`,
    `stackFrameSize`, `manualStackFrameBump`, target `tgt`, and caller `pc`). -/
def execHostInternalCall (ver : Sbpf.Version) (maxCallDepth stackFrameSize : Nat)
    (st : HostCallState) (tgt : Nat) : Option HostCallState :=
  if st.frames.size + 1 ≥ maxCallDepth then none
  else
    let bump : UInt64 := if ver.manualStackFrameBump then 0 else stackFrameSize.toUInt64
    let frame : CallFrame := {
      savedR6 := st.r6, savedR7 := st.r7, savedR8 := st.r8,
      savedR9 := st.r9, savedR10 := st.r10, returnPc := st.pc + 1
    }
    some { st with r10 := st.r10 + bump, frames := st.frames.push frame, pc := tgt }

/-- Execute a validated exit epilogue (`EXIT 0x95` / sBPF v3 `RETURN 0x9d`) for any
    of the 6 shrink-wrapped protocols (`proto`).
    When `proto` omits restoring a callee-saved register `r_k` (`k ∈ {6..9}`),
    shrink-wrapping guarantees the callee never wrote `r_k` (`st.r_k == top.savedR_k`),
    and when `proto` uses in-place `sub [rbp-48], frameSize`, `st.r10 - bump == top.savedR10`. -/
def execHostExit (ver : Sbpf.Version) (stackFrameSize : Nat)
    (proto : FrameProtocol) (st : HostCallState) : Sum UInt64 HostCallState :=
  if st.frames.size == 0 then
    .inl st.r0
  else
    let top := st.frames.back!
    let bump : UInt64 := if ver.manualStackFrameBump then 0 else stackFrameSize.toUInt64
    match proto with
    | .pureLeafZeroPush | .pureLeaf =>
      .inr { st with frames := st.frames.pop, pc := top.returnPc }
    | .r6Only =>
      .inr { st with r6 := top.savedR6, frames := st.frames.pop, pc := top.returnPc }
    | .noR69 =>
      .inr { st with r10 := st.r10 - bump, frames := st.frames.pop, pc := top.returnPc }
    | .r6Stack =>
      .inr { st with r6 := top.savedR6, r10 := st.r10 - bump, frames := st.frames.pop, pc := top.returnPc }
    | .r6r7 =>
      .inr { st with r6 := top.savedR6, r7 := top.savedR7, r10 := st.r10 - bump,
                     frames := st.frames.pop, pc := top.returnPc }
    | .r6r7r8 =>
      .inr { st with r6 := top.savedR6, r7 := top.savedR7, r8 := top.savedR8,
                     r10 := st.r10 - bump, frames := st.frames.pop, pc := top.returnPc }
    | .fullInternal | .fullRootCheck =>
      .inr { st with r6 := top.savedR6, r7 := top.savedR7, r8 := top.savedR8,
                     r9 := top.savedR9, r10 := top.savedR10,
                     frames := st.frames.pop, pc := top.returnPc }

/-- Shrink-wrap frame-invariance precondition for a callee body using `proto`:
    every callee-saved register NOT explicitly restored by `proto` equals its saved
    value on top of the frame stack, and for in-place `r10` subtraction `st.r10 = top.savedR10 + bump`. -/
def ShrinkWrapCalleeInv (ver : Sbpf.Version) (stackFrameSize : Nat)
    (proto : FrameProtocol) (st : HostCallState) : Prop :=
  st.frames.size > 0 →
  let top := st.frames.back!
  let bump : UInt64 := if ver.manualStackFrameBump then 0 else stackFrameSize.toUInt64
  match proto with
  | .pureLeafZeroPush | .pureLeaf =>
    st.r6 = top.savedR6 ∧ st.r7 = top.savedR7 ∧ st.r8 = top.savedR8 ∧
    st.r9 = top.savedR9 ∧ st.r10 = top.savedR10
  | .r6Only =>
    st.r7 = top.savedR7 ∧ st.r8 = top.savedR8 ∧ st.r9 = top.savedR9 ∧ st.r10 = top.savedR10
  | .noR69 =>
    st.r6 = top.savedR6 ∧ st.r7 = top.savedR7 ∧ st.r8 = top.savedR8 ∧
    st.r9 = top.savedR9 ∧ st.r10 = top.savedR10 + bump
  | .r6Stack =>
    st.r7 = top.savedR7 ∧ st.r8 = top.savedR8 ∧ st.r9 = top.savedR9 ∧ st.r10 = top.savedR10 + bump
  | .r6r7 =>
    st.r8 = top.savedR8 ∧ st.r9 = top.savedR9 ∧ st.r10 = top.savedR10 + bump
  | .r6r7r8 =>
    st.r9 = top.savedR9 ∧ st.r10 = top.savedR10 + bump
  | .fullInternal | .fullRootCheck => True

/-- **Theorem (`internalCall_preserves_rbp_and_depth`):**
    A validated internal call (`execHostInternalCall`) NEVER clobbers canonical `rbp`,
    enforces `frames.size + 1 < maxCallDepth`, pushes exact `returnPc = pc + 1`,
    and jumps to exact `tgt`. -/
theorem internalCall_preserves_rbp_and_depth (ver : Sbpf.Version) (maxCallDepth stackFrameSize : Nat)
    (st st' : HostCallState) (tgt : Nat)
    (hCall : execHostInternalCall ver maxCallDepth stackFrameSize st tgt = some st') :
    st'.rbpCanon = st.rbpCanon ∧
    st.frames.size + 1 < maxCallDepth ∧
    st'.frames.size = st.frames.size + 1 ∧
    st'.frames.back!.returnPc = st.pc + 1 ∧
    st'.pc = tgt := by
  unfold execHostInternalCall at hCall
  split at hCall
  · cases hCall
  · rename_i hLt
    injection hCall with hEq
    subst hEq
    refine ⟨rfl, by omega, by simp, ?_, rfl⟩
    simp [Array.back!]

/-- Helper: `(a + b) - b = a` for `UInt64`. -/
private theorem u64_add_sub_cancel (a b : UInt64) : (a + b) - b = a := by
  apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
  have ha : a.toNat < 2 ^ 64 := a.toFin.isLt
  have hb : b.toNat < 2 ^ 64 := b.toFin.isLt
  change ((a + b) - b).toNat = a.toNat
  rw [UInt64.toNat_sub, UInt64.toNat_add]
  have hMod : (2 ^ 64 - b.toNat + (a.toNat + b.toNat) % 2 ^ 64) % 2 ^ 64 =
      (2 ^ 64 - b.toNat + (a.toNat + b.toNat)) % 2 ^ 64 := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [hMod]
  have hEq : 2 ^ 64 - b.toNat + (a.toNat + b.toNat) = a.toNat + 2 ^ 64 := by omega
  rw [hEq, Nat.add_mod_right, Nat.mod_eq_of_lt ha]

/-- **Theorem (`exit_epilogue_protocol_sound`):**
    For ALL 8 `FrameProtocol` variants (`pureLeafZeroPush`, `pureLeaf`, `r6Only`, `noR69`,
    `r6Stack`, `r6r7`, `fullInternal`, `fullRootCheck`), under `ShrinkWrapCalleeInv`,
    `execHostExit` is bit-for-bit identical to the canonical full sBPF `EXIT`/`RETURN`
    restoration of `r6..r10`, `returnPc`, `frames.pop`, and `rbpCanon`! -/
theorem exit_epilogue_protocol_sound (ver : Sbpf.Version) (stackFrameSize : Nat)
    (proto : FrameProtocol) (st : HostCallState)
    (hInv : ShrinkWrapCalleeInv ver stackFrameSize proto st) :
    execHostExit ver stackFrameSize proto st =
      execHostExit ver stackFrameSize .fullRootCheck st := by
  unfold execHostExit
  by_cases hEmpty : st.frames.size == 0
  · simp [hEmpty]
  · simp only [hEmpty, Bool.false_eq_true, ↓reduceIte]
    have hPos : st.frames.size > 0 := by
      cases hSz : st.frames.size with
      | zero => simp [hSz] at hEmpty
      | succ _ => omega
    have hI := hInv hPos
    cases proto
    · rcases hI with ⟨h6, h7, h8, h9, h10⟩; simp [h6, h7, h8, h9, h10]
    · rcases hI with ⟨h6, h7, h8, h9, h10⟩; simp [h6, h7, h8, h9, h10]
    · rcases hI with ⟨h7, h8, h9, h10⟩; simp [h7, h8, h9, h10]
    · rcases hI with ⟨h6, h7, h8, h9, h10⟩; simp [h6, h7, h8, h9, h10]
    · rcases hI with ⟨h7, h8, h9, h10⟩; simp [h7, h8, h9, h10]
    · rcases hI with ⟨h8, h9, h10⟩; simp [h8, h9, h10]
    · rcases hI with ⟨h9, h10⟩; simp [h9, h10]
    · rfl
    · rfl

/-- **Theorem (`internalCall_inlineNoop_sound`):**
    The inline noop fast path (`cu_cost = 1, depth_slack = 1` for a 1-insn `EXIT` callee)
    checks `frames.size + 1 ≥ maxCallDepth` (exact `CallDepthExceeded`), subtracts `1` CU
    (exact OOC), preserves all registers `r0..r10` and `rbpCanon`, and advances `pc → pc + 1`,
    matching a call + immediate `EXIT`! -/
theorem internalCall_inlineNoop_sound (ver : Sbpf.Version) (maxCallDepth stackFrameSize : Nat)
    (st : HostCallState) (tgt : Nat) (hDepth : st.frames.size + 1 < maxCallDepth) :
    ∃ stMid,
      execHostInternalCall ver maxCallDepth stackFrameSize st tgt = some stMid ∧
      execHostExit ver stackFrameSize .fullRootCheck stMid = .inr { st with pc := st.pc + 1 } := by
  have hNotGe : ¬ (st.frames.size + 1 ≥ maxCallDepth) := by omega
  let fr : CallFrame := {
    savedR6 := st.r6, savedR7 := st.r7, savedR8 := st.r8,
    savedR9 := st.r9, savedR10 := st.r10, returnPc := st.pc + 1
  }
  refine ⟨{ st with
      r10 := st.r10 + (if ver.manualStackFrameBump then 0 else stackFrameSize.toUInt64),
      frames := st.frames.push fr,
      pc := tgt }, ?_, ?_⟩
  · simp [execHostInternalCall, hNotGe, fr]
  · simp only [execHostExit]
    simp [Array.back!, Array.pop_push, fr]

/-- Syscall callsite ABI contract (`movabs rax, payload; mov ecx, pc; call LBL_SYSCALL_HELPER`):
    verifies exact CU-flush/faulting `pc` in `ecx`, ABI argument tuple `(r1, r2, r3, r4, r5)`,
    return value writeback to `r0` (host `r8` via helper), and preservation of `r6..r10` and `rbp`. -/
structure SyscallAbiOutcome where
  retVal   : UInt64
  cuAfter  : Int64
  faulted  : Bool
  deriving Repr, BEq, DecidableEq

def execHostSyscall (st : HostCallState) (passedPc : Nat)
    (handler : Nat → UInt64 → UInt64 → UInt64 → UInt64 → UInt64 → Int64 → SyscallAbiOutcome) :
    Option HostCallState :=
  let out := handler passedPc st.r1 st.r2 st.r3 st.r4 st.r5 st.cu
  if out.faulted then none
  else some { st with r0 := out.retVal, cu := out.cuAfter, pc := st.pc + 1 }

/-- **Theorem (`syscall_callsite_sound`):**
    When the callsite passes `ecx = st.pc` into `LBL_SYSCALL_HELPER`, host syscall execution
    passes the exact faulting/CU-flush PC, updates ONLY `r0`, `cu`, and `pc := st.pc + 1`,
    and preserves all callee-saved registers `r6..r10`, `frames`, and `rbpCanon`. -/
theorem syscall_callsite_sound (st st' : HostCallState)
    (handler : Nat → UInt64 → UInt64 → UInt64 → UInt64 → UInt64 → Int64 → SyscallAbiOutcome)
    (hExec : execHostSyscall st st.pc handler = some st') :
    let out := handler st.pc st.r1 st.r2 st.r3 st.r4 st.r5 st.cu
    out.faulted = false ∧
    st'.r0 = out.retVal ∧
    st'.cu = out.cuAfter ∧
    st'.r6 = st.r6 ∧ st'.r7 = st.r7 ∧ st'.r8 = st.r8 ∧ st'.r9 = st.r9 ∧
    st'.r10 = st.r10 ∧ st'.rbpCanon = st.rbpCanon ∧ st'.frames = st.frames ∧
    st'.pc = st.pc + 1 := by
  unfold execHostSyscall at hExec
  dsimp only at hExec ⊢
  cases hF : (handler st.pc st.r1 st.r2 st.r3 st.r4 st.r5 st.cu).faulted with
  | true => simp [hF] at hExec
  | false =>
    simp only [hF, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hExec
    subst hExec
    exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Indirect register call (`CALL_REG 0x8d`) ABI contract:
    the callsite writes the version-gated guest register value into `[r15 + 3352]`,
    loads `eax = pc + 1`, and invokes `LBL_CALL_REG_HELPER`, which checks
    `vaddr ≥ 0x100000000`, `(vaddr - 0x100000000) % 8 == 0`, `tgt < numSlots`,
    and `frames.size + 1 < maxCallDepth`. -/
def execHostCallReg (ver : Sbpf.Version) (maxCallDepth stackFrameSize numSlots : Nat)
    (st : HostCallState) (targetVaddr : UInt64) : Option HostCallState :=
  if targetVaddr < 0x100000000 then none
  else
    let off := targetVaddr - 0x100000000
    if off.toNat % 8 != 0 then none
    else
      let tgt := off.toNat / 8
      if tgt ≥ numSlots then none
      else execHostInternalCall ver maxCallDepth stackFrameSize st tgt

/-- **Theorem (`callReg_callsite_sound`):**
    A validated `CALL_REG` callsite rejects unaligned or out-of-text targets, enforces
    `frames.size + 1 < maxCallDepth`, pushes `returnPc = st.pc + 1`, preserves `rbpCanon`,
    and transfers control to `(targetVaddr - 0x100000000) / 8`. -/
theorem callReg_callsite_sound (ver : Sbpf.Version) (maxCallDepth stackFrameSize numSlots : Nat)
    (st st' : HostCallState) (targetVaddr : UInt64)
    (hExec : execHostCallReg ver maxCallDepth stackFrameSize numSlots st targetVaddr = some st') :
    targetVaddr ≥ 0x100000000 ∧
    (targetVaddr - 0x100000000).toNat % 8 = 0 ∧
    (targetVaddr - 0x100000000).toNat / 8 < numSlots ∧
    st'.rbpCanon = st.rbpCanon ∧
    st'.frames.back!.returnPc = st.pc + 1 ∧
    st'.pc = (targetVaddr - 0x100000000).toNat / 8 := by
  unfold execHostCallReg at hExec
  by_cases hLo : targetVaddr < 0x100000000
  · simp [hLo] at hExec
  · simp only [hLo, ↓reduceIte] at hExec
    by_cases hAl : ((targetVaddr - 0x100000000).toNat % 8 != 0) = true
    · simp [hAl] at hExec
    · simp only [hAl, Bool.false_eq_true, ↓reduceIte] at hExec
      by_cases hGe : (targetVaddr - 0x100000000).toNat / 8 ≥ numSlots
      · simp [hGe] at hExec
      · simp only [hGe, ↓reduceIte] at hExec
        have ⟨hRbp, _, _, hRet, hPc⟩ :=
          internalCall_preserves_rbp_and_depth ver maxCallDepth stackFrameSize st st' _ hExec
        have hMod0 : (targetVaddr - 0x100000000).toNat % 8 = 0 := by
          cases hM : (targetVaddr - 0x100000000).toNat % 8 with
          | zero => rfl
          | succ k => simp [hM] at hAl
        have hGeVaddr : targetVaddr ≥ 0x100000000 := by
          change ¬ (targetVaddr.toNat < (0x100000000 : UInt64).toNat) at hLo
          change (0x100000000 : UInt64).toNat ≤ targetVaddr.toNat
          omega
        refine ⟨hGeVaddr, hMod0, by omega, hRbp, hRet, hPc⟩

/-! ### 4. Executable Validators for `TranslationValidator.lean` -/

/-- Extended helper-offset table parsed from `helper=<name>,<off>` artifact lines. -/
structure ExtHelperOffsets where
  divZero         : Nat := 0
  divOverflow     : Nat := 0
  syscall         : Nat := 0
  callReg         : Nat := 0
  exit            : Nat := 0
  exitInternal    : Nat := 0
  pushFrame       : Nat := 0
  pushLeaf        : Nat := 0
  pushR6Only      : Nat := 0
  pushNoR69       : Nat := 0
  pushR6Stack     : Nat := 0
  pushR6R7        : Nat := 0
  pushR6R7R8      : Nat := 0
  trapUnsupported : Nat := 0
  trapCallOutside : Nat := 0
  /-- Pass 20A specialized `Rcx`-preserving RCE helper offsets: `(helperOff, spanM1, isWrite)`. -/
  rceSpecHelpers  : Array (Nat × Nat × Bool) := #[]
  /-- Pass 31B `Rcx`-preserving constant-span RCE helper offsets (`[rbp-48] = span_m1`). -/
  rceConstR       : Nat := 0
  rceConstW       : Nat := 0
  deriving Repr, BEq, DecidableEq, Inhabited

/-- Parse `ExtHelperOffsets` from `art.helpers : Array (String × Nat)`. -/
def parseExtHelpers (helpers : Array (String × Nat)) : ExtHelperOffsets := Id.run do
  let mut h : ExtHelperOffsets := {}
  let mut specs : Array (Nat × Nat × Bool) := #[]
  for (name, off) in helpers do
    if name == "div_zero" then h := { h with divZero := off }
    else if name == "div_overflow" then h := { h with divOverflow := off }
    else if name == "syscall" then h := { h with syscall := off }
    else if name == "call_reg" then h := { h with callReg := off }
    else if name == "exit" then h := { h with exit := off }
    else if name == "exit_internal" then h := { h with exitInternal := off }
    else if name == "push_frame" then h := { h with pushFrame := off }
    else if name == "push_leaf" then h := { h with pushLeaf := off }
    else if name == "push_r6only" then h := { h with pushR6Only := off }
    else if name == "push_nor69" then h := { h with pushNoR69 := off }
    else if name == "push_r6stack" then h := { h with pushR6Stack := off }
    else if name == "push_r6r7" then h := { h with pushR6R7 := off }
    else if name == "push_r6r7r8" then h := { h with pushR6R7R8 := off }
    else if name == "trap_unsupported" then h := { h with trapUnsupported := off }
    else if name == "trap_call_outside" then h := { h with trapCallOutside := off }
    else if name == "rce_const_r" then h := { h with rceConstR := off }
    else if name == "rce_const_w" then h := { h with rceConstW := off }
    else if name.startsWith "rce_r_" then
      if let some n := (name.drop 6).toNat? then
        specs := specs.push (off, n, false)
    else if name.startsWith "rce_w_" then
      if let some n := (name.drop 6).toNat? then
        specs := specs.push (off, n, true)
  return { h with rceSpecHelpers := specs }

/-- Check whether a decoded `callRel32` target matches an expected helper offset
    (when the helper offset is recorded `> 0`; if `0`, accept any non-zero target). -/
def callTargetsHelper (ioff ilen : Nat) (rel : Int32) (helperOff : Nat) : Bool :=
  let tgt : Int := (ioff + ilen : Int) + rel.toInt
  if helperOff == 0 then tgt > 0 else tgt == (helperOff : Int)

/-- Check whether `callRel32` targets ANY of the 7 `LBL_PUSH_*` frame-push helpers. -/
def callTargetsAnyPushHelper (ioff ilen : Nat) (rel : Int32) (eh : ExtHelperOffsets) : Bool :=
  let tgt : Int := (ioff + ilen : Int) + rel.toInt
  let anyRecorded :=
    eh.pushFrame != 0 || eh.pushLeaf != 0 || eh.pushR6Only != 0 ||
    eh.pushNoR69 != 0 || eh.pushR6Stack != 0 || eh.pushR6R7 != 0 || eh.pushR6R7R8 != 0
  if !anyRecorded then tgt > 0
  else
    (eh.pushFrame != 0 && tgt == (eh.pushFrame : Int)) ||
    (eh.pushLeaf != 0 && tgt == (eh.pushLeaf : Int)) ||
    (eh.pushR6Only != 0 && tgt == (eh.pushR6Only : Int)) ||
    (eh.pushNoR69 != 0 && tgt == (eh.pushNoR69 : Int)) ||
    (eh.pushR6Stack != 0 && tgt == (eh.pushR6Stack : Int)) ||
    (eh.pushR6R7 != 0 && tgt == (eh.pushR6R7 : Int)) ||
    (eh.pushR6R7R8 != 0 && tgt == (eh.pushR6R7R8 : Int))

/-- Map sBPF guest register `0..9` to its pinned x86-64 register (`r10` is `[rbp-48]`;
    `rax`, `rcx`, `rdx` are pure scratch registers). Matches `sbpf_jit.rs::map_reg`. -/
def sbpfGuestReg? : Nat → Option X64.Reg
  | 0 => some .r8
  | 1 => some .rdi
  | 2 => some .rsi
  | 3 => some .r9
  | 4 => some .r10
  | 5 => some .r11
  | 6 => some .rbx
  | 7 => some .r12
  | 8 => some .r13
  | 9 => some .r14
  | _ => none

abbrev DecItem := Nat × ProdInsn × Nat

/-- Check if an sBPF instruction is a Div/Mod opcode (`div`/`mod`/`sdiv`/`smod`, 32/64, imm/reg). -/
def isDivModSbpfInsn : Sbpf.Insn → Bool
  | .alu64Imm op _ _ | .alu64Reg op _ _ | .alu32Imm op _ _ | .alu32Reg op _ _ =>
    match op with
    | .div | .mod | .sdiv | .smod => true
    | _ => false
  | _ => false

/-- Check if an sBPF instruction is an extended ALU opcode (`endian`, `hor64`, reg-shift, `uhmul`/`shmul`). -/
def isExtAluSbpfInsn : Sbpf.Insn → Bool
  | .endian _ _ => true
  | .alu64Imm .hor64 _ _ | .alu64Imm .uhmul _ _ | .alu64Imm .shmul _ _ => true
  | .alu64Reg .lsh _ _ | .alu64Reg .rsh _ _ | .alu64Reg .arsh _ _
  | .alu64Reg .uhmul _ _ | .alu64Reg .shmul _ _ => true
  | .alu32Reg .lsh _ _ | .alu32Reg .rsh _ _ | .alu32Reg .arsh _ _ => true
  | _ => false

/-- Check whether `n > 0` is a power of two and return its trailing zero count `k` (`2^k = n`). -/
private def pow2Log? (n : Nat) : Option Nat :=
  if n == 0 then none
  else
    let rec go (fuel v k : Nat) : Option Nat :=
      match fuel with
      | 0 => none
      | f + 1 =>
        if v == 1 then some k
        else if v % 2 == 0 then go f (v / 2) (k + 1)
        else none
    go 65 n 0

/-- Match `emit_udiv64` core sequence starting at `xi` (after `rcx` holds divisor):
    `test rcx, rcx; jne +5; call div_zero; mov rax, xd; xor edx, edx; div rcx; mov xd, rax/rdx`. -/
private def matchUdiv64Core (eh : ExtHelperOffsets) (decArr : Array DecItem)
    (xi endIdx : Nat) (xd : X64.Reg) (isMod : Bool) : Option Nat :=
  if xi + 7 ≤ endIdx then
    let (_, i0, _) := decArr[xi]!
    let (_, i1, _) := decArr[xi + 1]!
    let (o2, i2, l2) := decArr[xi + 2]!
    let (_, i3, _) := decArr[xi + 3]!
    let (_, i4, _) := decArr[xi + 4]!
    let (_, i5, _) := decArr[xi + 5]!
    let (_, i6, _) := decArr[xi + 6]!
    let resReg := if isMod then X64.Reg.rdx else X64.Reg.rax
    match i0, i1, i2, i3, i4, i5, i6 with
    | .testRR64 .rcx .rcx, .jccRel32 .ne rel, .callRel32 trapRel,
      .movRR64 .rax d3, .xorRR32 .rdx .rdx, .div64 .rcx, .movRR64 d6 rr =>
      if rel == 5 && callTargetsHelper o2 l2 trapRel eh.divZero && d3 == xd && d6 == xd && rr == resReg then
        some (xi + 7)
      else none
    | _, _, _, _, _, _, _ => none
  else none

/-- Match `emit_udiv32` core sequence starting at `xi`:
    `test ecx, ecx; jne +5; call div_zero; mov eax, xd32; xor edx, edx; div ecx; mov xd32, eax/edx`. -/
private def matchUdiv32Core (eh : ExtHelperOffsets) (decArr : Array DecItem)
    (xi endIdx : Nat) (xd : X64.Reg) (isMod : Bool) : Option Nat :=
  if xi + 7 ≤ endIdx then
    let (_, i0, _) := decArr[xi]!
    let (_, i1, _) := decArr[xi + 1]!
    let (o2, i2, l2) := decArr[xi + 2]!
    let (_, i3, _) := decArr[xi + 3]!
    let (_, i4, _) := decArr[xi + 4]!
    let (_, i5, _) := decArr[xi + 5]!
    let (_, i6, _) := decArr[xi + 6]!
    let resReg := if isMod then X64.Reg.rdx else X64.Reg.rax
    match i0, i1, i2, i3, i4, i5, i6 with
    | .testRR32 .rcx .rcx, .jccRel32 .ne rel, .callRel32 trapRel,
      .movRR32 .rax d3, .xorRR32 .rdx .rdx, .div32 .rcx, .movRR32 d6 rr =>
      if rel == 5 && callTargetsHelper o2 l2 trapRel eh.divZero && d3 == xd && d6 == xd && rr == resReg then
        some (xi + 7)
      else none
    | _, _, _, _, _, _, _ => none
  else none

/-- Match `emit_sdiv64` core sequence starting at `xi`:
    `test rcx, rcx; jne +5; call div_zero; cmp rcx, -1; jne +20; movabs rdx, INT64_MIN;
     cmp xd, rdx; jne +5; call div_overflow; mov rax, xd; cqo; idiv rcx; mov xd, rax/rdx`. -/
private def matchSdiv64Core (eh : ExtHelperOffsets) (decArr : Array DecItem)
    (xi endIdx : Nat) (xd : X64.Reg) (isMod : Bool) : Option Nat :=
  if xi + 13 ≤ endIdx then
    let (_, i0, _) := decArr[xi]!
    let (_, i1, _) := decArr[xi + 1]!
    let (o2, i2, l2) := decArr[xi + 2]!
    let (_, i3, _) := decArr[xi + 3]!
    let (_, i4, _) := decArr[xi + 4]!
    let (_, i5, _) := decArr[xi + 5]!
    let (_, i6, _) := decArr[xi + 6]!
    let (_, i7, _) := decArr[xi + 7]!
    let (o8, i8, l8) := decArr[xi + 8]!
    let (_, i9, _) := decArr[xi + 9]!
    let (_, i10, _) := decArr[xi + 10]!
    let (_, i11, _) := decArr[xi + 11]!
    let (_, i12, _) := decArr[xi + 12]!
    let resReg := if isMod then X64.Reg.rdx else X64.Reg.rax
    match i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11, i12 with
    | .testRR64 .rcx .rcx, .jccRel32 .ne r1, .callRel32 tr1,
      .cmpImm64 .rcx (-1), .jccRel32 .ne r4,
      .movImm64 .rdx 0x8000000000000000, .cmpRR64 d6 .rdx, .jccRel32 .ne r7, .callRel32 tr8,
      .movRR64 .rax d9, .cqo, .idiv64 .rcx, .movRR64 d12 rr =>
      if r1 == 5 && callTargetsHelper o2 l2 tr1 eh.divZero &&
         r4 == 20 && d6 == xd && r7 == 5 && callTargetsHelper o8 l8 tr8 eh.divOverflow &&
         d9 == xd && d12 == xd && rr == resReg then
        some (xi + 13)
      else none
    | _, _, _, _, _, _, _, _, _, _, _, _, _ => none
  else none

/-- Match `emit_sdiv32` core sequence starting at `xi`:
    `test ecx, ecx; jne +5; call div_zero; cmp ecx, -1; jne +14; cmp xd32, INT32_MIN;
     jne +5; call div_overflow; mov eax, xd32; cdq; idiv ecx; mov xd32, eax/edx`. -/
private def matchSdiv32Core (eh : ExtHelperOffsets) (decArr : Array DecItem)
    (xi endIdx : Nat) (xd : X64.Reg) (isMod : Bool) : Option Nat :=
  if xi + 12 ≤ endIdx then
    let (_, i0, _) := decArr[xi]!
    let (_, i1, _) := decArr[xi + 1]!
    let (o2, i2, l2) := decArr[xi + 2]!
    let (_, i3, _) := decArr[xi + 3]!
    let (_, i4, _) := decArr[xi + 4]!
    let (_, i5, _) := decArr[xi + 5]!
    let (_, i6, _) := decArr[xi + 6]!
    let (o7, i7, l7) := decArr[xi + 7]!
    let (_, i8, _) := decArr[xi + 8]!
    let (_, i9, _) := decArr[xi + 9]!
    let (_, i10, _) := decArr[xi + 10]!
    let (_, i11, _) := decArr[xi + 11]!
    let resReg := if isMod then X64.Reg.rdx else X64.Reg.rax
    match i0, i1, i2, i3, i4, i5, i6, i7, i8, i9, i10, i11 with
    | .testRR32 .rcx .rcx, .jccRel32 .ne r1, .callRel32 tr1,
      .cmpImm32 .rcx (-1), .jccRel32 .ne r4,
      .cmpImm32 d5 (-2147483648), .jccRel32 .ne r6, .callRel32 tr7,
      .movRR32 .rax d8, .cdq, .idiv32 .rcx, .movRR32 d11 rr =>
      if r1 == 5 && callTargetsHelper o2 l2 tr1 eh.divZero &&
         r4 == 14 && d5 == xd && r6 == 5 && callTargetsHelper o7 l7 tr7 eh.divOverflow &&
         d8 == xd && d11 == xd && rr == resReg then
        some (xi + 12)
      else none
    | _, _, _, _, _, _, _, _, _, _, _, _ => none
  else none

/-- Skip optional Pass 31A `store64 [rbp-48], rcx` + `emit_read_vm_reg` + move into `rcx`
    for register-divisor / register-shift ops. Returns `(nextXi, savedRcx)`. -/
private def matchLoadSrcIntoRcx (decArr : Array DecItem) (xi endIdx : Nat)
    (src : Nat) (is32 : Bool) : Option (Nat × Bool) :=
  if src == 10 then
    -- Pass 31A `emit_read_vm_reg(..., Rdx)` + `store64 [rbp-48], rcx` + `mov rcx/ecx, rdx/edx`
    let tryRdxPath : Option (Nat × Bool) :=
      if xi + 2 < endIdx && (decArr[xi]!.2.1 == .movRR64 .rdx .rcx || decArr[xi]!.2.1 == .load64 .rdx .rbp (-48)) then
        let k1 := match decArr[xi + 1]!.2.1 with
          | .subRegMem64 .rdx .r15 _ => xi + 2
          | _ => xi + 1
        let (k2, saved) :=
          if k1 < endIdx && decArr[k1]!.2.1 == .store64 .rbp .rcx (-48) then (k1 + 1, true)
          else (k1, false)
        if k2 < endIdx && ((is32 && decArr[k2]!.2.1 == .movRR32 .rcx .rdx) || (!is32 && decArr[k2]!.2.1 == .movRR64 .rcx .rdx)) then
          some (k2 + 1, saved)
        else none
      else none
    match tryRdxPath with
    | some r => some r
    | none =>
      -- Pass 31A variable-shift `src == 10`: `store64 [rbp-48], rcx; subRegMem64 rcx, [r15+bias]`
      if xi + 1 < endIdx && decArr[xi]!.2.1 == .store64 .rbp .rcx (-48) then
        match decArr[xi + 1]!.2.1 with
        | .subRegMem64 .rcx .r15 _ => some (xi + 2, true)
        | _ => none
      else if xi < endIdx && decArr[xi]!.2.1 == .load64 .rcx .rbp (-48) then
        if xi + 1 < endIdx then
          match decArr[xi + 1]!.2.1 with
          | .subRegMem64 .rcx .r15 _ =>
            let k := xi + 2
            if is32 && k < endIdx && decArr[k]!.2.1 == .movRR32 .rcx .rcx then some (k + 1, false)
            else some (k, false)
          | _ => some (xi + 1, false)
        else some (xi + 1, false)
      else none
  else
    match sbpfGuestReg? src with
    | none => none
    | some xs =>
      let (k, saved) :=
        if xi < endIdx && decArr[xi]!.2.1 == .store64 .rbp .rcx (-48) then (xi + 1, true)
        else (xi, false)
      if k < endIdx then
        let insn := decArr[k]!.2.1
        if is32 && insn == .movRR32 .rcx xs then some (k + 1, saved)
        else if !is32 && insn == .movRR64 .rcx xs then some (k + 1, saved)
        else none
      else none

/-- Require matching trailing `load64 rcx, [rbp-48]` iff `savedRcx == true`. -/
private def finishRcxRestore (decArr : Array DecItem) (nx endIdx : Nat) (savedRcx : Bool) : Option Nat :=
  if !savedRcx then some nx
  else if nx < endIdx && decArr[nx]!.2.1 == .load64 .rcx .rbp (-48) then some (nx + 1)
  else none

/-- Validate a single sBPF Div/Mod instruction against decoded x86-64 starting at `xi`.
    Returns `Except.ok (some nextXi)` on exact verified match, `Except.ok none` if `sb` is
    not a Div/Mod instruction, and `Except.error "ERR_DIVMOD: ..."` if a Div/Mod instruction
    has a missing/corrupted `#DE` guard, wrong overflow check, wrong divisor, or wrong op! -/
def validateDivModInsn (blkIdx bo sp : Nat) (ver : Sbpf.Version) (eh : ExtHelperOffsets)
    (sb : Sbpf.Insn) (decArr : Array DecItem) (xi endIdx : Nat) : Except String (Option Nat) := do
  if !isDivModSbpfInsn sb then return none
  let errPos := if xi < endIdx then decArr[xi]!.1 else bo
  match sb with
  | .alu64Reg op dst src =>
    let some xd := sbpfGuestReg? dst.toNat | throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} invalid dst r{dst.toNat}"
    let some (k, savedRcx) := matchLoadSrcIntoRcx decArr xi endIdx src.toNat false
      | throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} missing divisor load into rcx for {repr sb}"
    let res :=
      match op with
      | .div  => matchUdiv64Core eh decArr k endIdx xd false
      | .mod  => matchUdiv64Core eh decArr k endIdx xd true
      | .sdiv => matchSdiv64Core eh decArr k endIdx xd false
      | .smod => matchSdiv64Core eh decArr k endIdx xd true
      | _     => none
    match res >>= (fun nx => finishRcxRestore decArr nx endIdx savedRcx) with
    | some nx => return some nx
    | none => throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} invalid or unguarded 64-bit div/mod sequence for {repr sb}"
  | .alu32Reg op dst src =>
    let some xd := sbpfGuestReg? dst.toNat | throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} invalid dst r{dst.toNat}"
    let some (k, savedRcx) := matchLoadSrcIntoRcx decArr xi endIdx src.toNat true
      | throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} missing 32-bit divisor load into ecx for {repr sb}"
    let res :=
      match op with
      | .div  => matchUdiv32Core eh decArr k endIdx xd false
      | .mod  => matchUdiv32Core eh decArr k endIdx xd true
      | .sdiv => matchSdiv32Core eh decArr k endIdx xd false
      | .smod => matchSdiv32Core eh decArr k endIdx xd true
      | _     => none
    match res >>= (fun nx => finishRcxRestore decArr nx endIdx savedRcx) with
    | some nx => return some nx
    | none => throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} invalid or unguarded 32-bit div/mod sequence for {repr sb}"
  | .alu64Imm op dst imm =>
    let some xd := sbpfGuestReg? dst.toNat | throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} invalid dst r{dst.toNat}"
    let (xi0, savedRcx) :=
      if xi < endIdx && decArr[xi]!.2.1 == .store64 .rbp .rcx (-48) then (xi + 1, true)
      else (xi, false)
    match op with
    | .div | .mod =>
      let isMod := op == .mod
      let d : UInt64 := if ver.enablePqr then imm.toUInt32.toUInt64 else sext32To64 imm
      if d == 0 then
        if xi0 < endIdx && (decArr[xi0]!.2.1 == .movImm32 .rcx 0 || decArr[xi0]!.2.1 == .xorRR32 .rcx .rcx) then
          if let some nx := matchUdiv64Core eh decArr (xi0 + 1) endIdx xd isMod >>= (fun n => finishRcxRestore decArr n endIdx savedRcx) then
            return some nx
        throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} div/mod by 0 immediate missing trap guard"
      else if d == 1 then
        if isMod then
          if xi < endIdx && decArr[xi]!.2.1 == .xorRR32 xd xd then return some (xi + 1)
          throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} umod64 by 1 expected xor {repr xd}, {repr xd}"
        else
          return some xi
      else
        if let some sh := pow2Log? d.toNat then
          if !isMod && xi < endIdx && decArr[xi]!.2.1 == .shrImm64 xd sh.toUInt8 then
            return some (xi + 1)
          if isMod && d.toNat - 1 ≤ 2147483647 && xi < endIdx &&
             decArr[xi]!.2.1 == .andImm64 xd (Int32.ofInt ((d.toNat - 1 : Nat) : Int)) then
            return some (xi + 1)
        if xi0 + 5 ≤ endIdx then
          let i0 := decArr[xi0]!.2.1
          let i1 := decArr[xi0 + 1]!.2.1
          let i2 := decArr[xi0 + 2]!.2.1
          let i3 := decArr[xi0 + 3]!.2.1
          let i4 := decArr[xi0 + 4]!.2.1
          let resReg := if isMod then X64.Reg.rdx else X64.Reg.rax
          let loadOk := match i0 with
            | .movImm64 .rcx v => v == d
            | .movImm32 .rcx v => v.toUInt64 == d
            | _ => false
          if loadOk && i1 == .movRR64 .rax xd && i2 == .xorRR32 .rdx .rdx &&
             i3 == .div64 .rcx && i4 == .movRR64 xd resReg then
            if let some nx := finishRcxRestore decArr (xi0 + 5) endIdx savedRcx then
              return some nx
        throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} invalid udiv64/umod64 imm={d.toNat}"
    | .sdiv | .smod =>
      let isMod := op == .smod
      if imm == 0 || imm == -1 then
        if xi0 < endIdx && decArr[xi0]!.2.1 == .movImm64 .rcx (sext32To64 imm) then
          if let some nx := matchSdiv64Core eh decArr (xi0 + 1) endIdx xd isMod >>= (fun n => finishRcxRestore decArr n endIdx savedRcx) then
            return some nx
        throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} sdiv64/smod64 imm={imm.toInt} missing trap guard"
      else if imm == 1 then
        if isMod then
          if xi < endIdx && decArr[xi]!.2.1 == .xorRR32 xd xd then return some (xi + 1)
          throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} smod64 by 1 expected xor {repr xd}, {repr xd}"
        else
          return some xi
      else
        if xi0 + 5 ≤ endIdx then
          let i0 := decArr[xi0]!.2.1
          let i1 := decArr[xi0 + 1]!.2.1
          let i2 := decArr[xi0 + 2]!.2.1
          let i3 := decArr[xi0 + 3]!.2.1
          let i4 := decArr[xi0 + 4]!.2.1
          let resReg := if isMod then X64.Reg.rdx else X64.Reg.rax
          let loadOk := match i0 with
            | .movImm64 .rcx v => v == sext32To64 imm
            | .movImm32 .rcx v => v.toUInt64 == sext32To64 imm
            | _ => false
          if loadOk && i1 == .movRR64 .rax xd && i2 == .cqo &&
             i3 == .idiv64 .rcx && i4 == .movRR64 xd resReg then
            if let some nx := finishRcxRestore decArr (xi0 + 5) endIdx savedRcx then
              return some nx
        throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} invalid sdiv64/smod64 imm={imm.toInt}"
    | _ => return none
  | .alu32Imm op dst imm =>
    let some xd := sbpfGuestReg? dst.toNat | throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} invalid dst r{dst.toNat}"
    let (xi0, savedRcx) :=
      if xi < endIdx && decArr[xi]!.2.1 == .store64 .rbp .rcx (-48) then (xi + 1, true)
      else (xi, false)
    match op with
    | .div | .mod =>
      let isMod := op == .mod
      let d32 : UInt32 := imm.toUInt32
      if d32 == 0 then
        if xi0 < endIdx && (decArr[xi0]!.2.1 == .movImm32 .rcx 0 || decArr[xi0]!.2.1 == .xorRR32 .rcx .rcx) then
          if let some nx := matchUdiv32Core eh decArr (xi0 + 1) endIdx xd isMod >>= (fun n => finishRcxRestore decArr n endIdx savedRcx) then
            return some nx
        throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} udiv32/umod32 by 0 missing trap guard"
      else if d32 == 1 then
        if isMod then
          if xi < endIdx && decArr[xi]!.2.1 == .xorRR32 xd xd then return some (xi + 1)
          throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} umod32 by 1 expected xor"
        else
          if xi < endIdx && decArr[xi]!.2.1 == .movRR32 xd xd then return some (xi + 1)
          throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} udiv32 by 1 expected mov32"
      else
        if let some sh := pow2Log? d32.toNat then
          if !isMod && xi < endIdx && decArr[xi]!.2.1 == .shrImm32 xd sh.toUInt8 then
            return some (xi + 1)
          if isMod && xi < endIdx &&
             decArr[xi]!.2.1 == .andImm32 xd (Int32.ofUInt32 (d32 - 1)) then
            return some (xi + 1)
        if xi0 + 5 ≤ endIdx then
          let i0 := decArr[xi0]!.2.1
          let i1 := decArr[xi0 + 1]!.2.1
          let i2 := decArr[xi0 + 2]!.2.1
          let i3 := decArr[xi0 + 3]!.2.1
          let i4 := decArr[xi0 + 4]!.2.1
          let resReg := if isMod then X64.Reg.rdx else X64.Reg.rax
          if i0 == .movImm32 .rcx d32 && i1 == .movRR32 .rax xd && i2 == .xorRR32 .rdx .rdx &&
             i3 == .div32 .rcx && i4 == .movRR32 xd resReg then
            if let some nx := finishRcxRestore decArr (xi0 + 5) endIdx savedRcx then
              return some nx
        throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} invalid udiv32/umod32 imm={d32.toNat}"
    | .sdiv | .smod =>
      let isMod := op == .smod
      if imm == 0 || imm == -1 then
        if xi0 < endIdx && decArr[xi0]!.2.1 == .movImm32 .rcx imm.toUInt32 then
          if let some nx := matchSdiv32Core eh decArr (xi0 + 1) endIdx xd isMod >>= (fun n => finishRcxRestore decArr n endIdx savedRcx) then
            return some nx
        throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} sdiv32/smod32 imm={imm.toInt} missing trap guard"
      else if imm == 1 then
        if isMod then
          if xi < endIdx && decArr[xi]!.2.1 == .xorRR32 xd xd then return some (xi + 1)
          throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} smod32 by 1 expected xor"
        else
          if xi < endIdx && decArr[xi]!.2.1 == .movRR32 xd xd then return some (xi + 1)
          throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} sdiv32 by 1 expected mov32"
      else
        if xi0 + 5 ≤ endIdx then
          let i0 := decArr[xi0]!.2.1
          let i1 := decArr[xi0 + 1]!.2.1
          let i2 := decArr[xi0 + 2]!.2.1
          let i3 := decArr[xi0 + 3]!.2.1
          let i4 := decArr[xi0 + 4]!.2.1
          let resReg := if isMod then X64.Reg.rdx else X64.Reg.rax
          if i0 == .movImm32 .rcx imm.toUInt32 && i1 == .movRR32 .rax xd && i2 == .cdq &&
             i3 == .idiv32 .rcx && i4 == .movRR32 xd resReg then
            if let some nx := finishRcxRestore decArr (xi0 + 5) endIdx savedRcx then
              return some nx
        throw s!"ERR_DIVMOD: block[{blkIdx}] bo={bo} sp={sp} off={errPos} invalid sdiv32/smod32 imm={imm.toInt}"
    | _ => return none
  | _ => return none

/-- Match extended ALU instructions (`endian`, `hor64`, reg-shifts, `uhmul`/`shmul`)
    starting at `xi`. Returns `some nextXi` on exact match. -/
def matchExtAluInsn (sb : Sbpf.Insn) (decArr : Array DecItem) (xi endIdx : Nat) : Option Nat :=
  match sb with
  | .endian k dst =>
    match sbpfGuestReg? dst.toNat with
    | none => none
    | some xd =>
      match k with
      | .le16 => if xi < endIdx && decArr[xi]!.2.1 == .andImm64 xd 0xFFFF then some (xi + 1) else none
      | .le32 => if xi < endIdx && decArr[xi]!.2.1 == .movRR32 xd xd then some (xi + 1) else none
      | .le64 => some xi
      | .be16 =>
        if xi + 1 < endIdx && decArr[xi]!.2.1 == .andImm64 xd 0xFFFF &&
           decArr[xi + 1]!.2.1 == .rol16Imm xd 8 then some (xi + 2) else none
      | .be32 => if xi < endIdx && decArr[xi]!.2.1 == .bswap32 xd then some (xi + 1) else none
      | .be64 => if xi < endIdx && decArr[xi]!.2.1 == .bswap64 xd then some (xi + 1) else none
  | .alu64Imm .hor64 dst imm =>
    match sbpfGuestReg? dst.toNat with
    | none => none
    | some xd =>
      if xi + 1 < endIdx &&
         decArr[xi]!.2.1 == .movImm64 .rax (imm.toUInt32.toUInt64 <<< 32) &&
         decArr[xi + 1]!.2.1 == .orRR64 xd .rax then some (xi + 2) else none
  | .alu64Reg op dst src =>
    match sbpfGuestReg? dst.toNat with
    | none => none
    | some xd =>
      match op with
      | .lsh | .rsh | .arsh =>
        match matchLoadSrcIntoRcx decArr xi endIdx src.toNat false with
        | none => none
        | some (k, savedRcx) =>
          if k < endIdx then
            let ok := match op, decArr[k]!.2.1 with
              | .lsh, .shlCl64 d => d == xd
              | .rsh, .shrCl64 d => d == xd
              | .arsh, .sarCl64 d => d == xd
              | _, _ => false
            if ok then finishRcxRestore decArr (k + 1) endIdx savedRcx else none
          else none
      | .uhmul | .shmul =>
        if src.toNat == 10 then none
        else
          match sbpfGuestReg? src.toNat with
          | none => none
          | some xs =>
            if xi + 2 < endIdx && decArr[xi]!.2.1 == .movRR64 .rax xd &&
               decArr[xi + 2]!.2.1 == .movRR64 xd .rdx then
              let ok := match op, decArr[xi + 1]!.2.1 with
                | .uhmul, .mul64 r => r == xs
                | .shmul, .imul64 r => r == xs
                | _, _ => false
              if ok then some (xi + 3) else none
            else none
      | _ => none
  | .alu32Reg op dst src =>
    match sbpfGuestReg? dst.toNat with
    | none => none
    | some xd =>
      match op with
      | .lsh | .rsh | .arsh =>
        match matchLoadSrcIntoRcx decArr xi endIdx src.toNat false with
        | none => none
        | some (k, savedRcx) =>
          if k < endIdx then
            let ok := match op, decArr[k]!.2.1 with
              | .lsh, .shlCl32 d => d == xd
              | .rsh, .shrCl32 d => d == xd
              | .arsh, .sarCl32 d => d == xd
              | _, _ => false
            if ok then finishRcxRestore decArr (k + 1) endIdx savedRcx else none
          else none
      | _ => none
  | .alu64Imm op dst imm =>
    match sbpfGuestReg? dst.toNat with
    | none => none
    | some xd =>
      let (xi0, savedRcx) :=
        if xi < endIdx && decArr[xi]!.2.1 == .store64 .rbp .rcx (-48) then (xi + 1, true)
        else (xi, false)
      match op with
      | .uhmul =>
        if xi0 + 3 < endIdx && decArr[xi0]!.2.1 == .movRR64 .rax xd &&
           decArr[xi0 + 1]!.2.1 == .movImm32 .rcx imm.toUInt32 &&
           decArr[xi0 + 2]!.2.1 == .mul64 .rcx && decArr[xi0 + 3]!.2.1 == .movRR64 xd .rdx then
          finishRcxRestore decArr (xi0 + 4) endIdx savedRcx
        else none
      | .shmul =>
        if xi0 + 3 < endIdx && decArr[xi0]!.2.1 == .movRR64 .rax xd &&
           decArr[xi0 + 1]!.2.1 == .movImm64 .rcx (sext32To64 imm) &&
           decArr[xi0 + 2]!.2.1 == .imul64 .rcx && decArr[xi0 + 3]!.2.1 == .movRR64 xd .rdx then
          finishRcxRestore decArr (xi0 + 4) endIdx savedRcx
        else none
      | _ => none
  | _ => none

/-- Strip optional trailing `jmpRel32` transferring to `expectedNextPc` (if present at `endIdx - 1`).
    Also returns whether the code is known to go on at `expectedNextPc`, by this jump or behind `endIdx`.
    Throws `ERR_CFG_TARGET` if the trailing `jmpRel32` targets the wrong sBPF PC! -/
private def stripTrailingTransfer (blkIdx bo sp : Nat) (decArr : Array DecItem)
    (bodyStart endIdx expectedNextPc : Nat)
    (lookupPcAtOff : Nat → Option Nat) (startsAt : Nat → Nat → Bool) : Except String (Nat × Bool) := do
  if endIdx == 0 then return (0, false)
  let (jOff, ji, jLen) := decArr[endIdx - 1]!
  if jOff ≥ bodyStart then
    match ji with
    | .jmpRel32 rel =>
      let tgt : Int := (jOff + jLen : Int) + rel.toInt
      if tgt < 0 then
        throw s!"ERR_CFG_TARGET: block[{blkIdx}] bo={bo} sp={sp} off={jOff} trailing jmp target={tgt} < 0"
      if let some tpc := lookupPcAtOff tgt.toNat then
        if tpc != expectedNextPc && !startsAt expectedNextPc tgt.toNat then
          throw s!"ERR_CFG_TARGET: block[{blkIdx}] bo={bo} sp={sp} off={jOff} post-call jmp targets sp={tpc}, expected next_pc={expectedNextPc}"
      return (endIdx - 1, startsAt expectedNextPc tgt.toNat)
    | _ => return (endIdx, startsAt expectedNextPc (jOff + jLen))
  else
    return (endIdx, false)

/-- What the program calls. -/
inductive CallGoal where
  /-- The function at `pc`. `emptyCost`: the instructions it runs if it does nothing: 1 for only an `exit`, 3 if it calls
      such a function and returns. -/
  | function (pc : Nat) (emptyCost : Option Nat)
  /-- The system call with this hash. -/
  | system (hash : UInt32)
  /-- The program does not say it in a way that this validator reads. -/
  | unknown
  deriving BEq

/-- Validate a trailing **Syscall** sequence ending at `tEnd` (`movabs rax, payload; mov ecx, lastPc;
    call LBL_SYSCALL_HELPER`), returning the prefix end index `bodyEndIdx` and whether `rax` has the hash of `goal`.
    Code for an engine that puts the address of the system call there is matched, but not known to be right.
    Throws `ERR_SYSCALL_ABI` if `ecx != lastPc` or the `call` does not target `LBL_SYSCALL_HELPER`! -/
private def matchSyscallTerm (blkIdx bo sp lastPc : Nat) (goal : CallGoal) (eh : ExtHelperOffsets)
    (decArr : Array DecItem) (bodyStart tEnd : Nat) : Except String (Option (Nat × Bool)) := do
  if tEnd < 3 then return none
  let (cOff, ci, cLen) := decArr[tEnd - 1]!
  let (pOff, pi, _) := decArr[tEnd - 2]!
  let (mOff, mi, _) := decArr[tEnd - 3]!
  if mOff < bodyStart then return none
  let isRaxPayload : ProdInsn → Bool
    | .movImm64 .rax _ | .movImm32 .rax _ | .xorRR32 .rax .rax => true
    | _ => false
  let isGoal : Bool := match goal, mi with
    | .system hash, .movImm64 .rax v => v == hash.toUInt64
    | .system hash, .movImm32 .rax v => v == hash
    | .system hash, .xorRR32 .rax .rax => hash == 0
    | _, _ => false
  match pi, ci with
  | .movImm32 .rcx passedPc, .callRel32 rel
  | .movImm32 .rdx passedPc, .callRel32 rel =>
    if !isRaxPayload mi then
      if eh.syscall != 0 && callTargetsHelper cOff cLen rel eh.syscall then
        throw s!"ERR_SYSCALL_ABI: block[{blkIdx}] bo={bo} sp={sp} off={cOff} call to LBL_SYSCALL_HELPER missing rax payload setup"
      return none
    if !callTargetsHelper cOff cLen rel eh.syscall then
      throw s!"ERR_SYSCALL_ABI: block[{blkIdx}] bo={bo} sp={sp} off={cOff} syscall call target {(cOff + cLen : Int) + rel.toInt} != LBL_SYSCALL_HELPER ({eh.syscall})"
    if passedPc.toNat != lastPc then
      throw s!"ERR_SYSCALL_ABI: block[{blkIdx}] bo={bo} sp={sp} off={pOff} syscall passed pc={passedPc.toNat} != expected pc={lastPc}"
    return some (tEnd - 3, isGoal)
  | .xorRR32 .rcx .rcx, .callRel32 rel
  | .xorRR32 .rdx .rdx, .callRel32 rel =>
    if !isRaxPayload mi then
      if eh.syscall != 0 && callTargetsHelper cOff cLen rel eh.syscall then
        throw s!"ERR_SYSCALL_ABI: block[{blkIdx}] bo={bo} sp={sp} off={cOff} call to LBL_SYSCALL_HELPER missing rax payload setup"
      return none
    if !callTargetsHelper cOff cLen rel eh.syscall then
      throw s!"ERR_SYSCALL_ABI: block[{blkIdx}] bo={bo} sp={sp} off={cOff} syscall call target {(cOff + cLen : Int) + rel.toInt} != LBL_SYSCALL_HELPER ({eh.syscall})"
    if lastPc != 0 then
      throw s!"ERR_SYSCALL_ABI: block[{blkIdx}] bo={bo} sp={sp} off={pOff} syscall passed pc=0 != expected pc={lastPc}"
    return some (tEnd - 3, isGoal)
  | _, .callRel32 rel =>
    if eh.syscall != 0 && callTargetsHelper cOff cLen rel eh.syscall then
      throw s!"ERR_SYSCALL_ABI: block[{blkIdx}] bo={bo} sp={sp} off={cOff} call to LBL_SYSCALL_HELPER missing mov edx/ecx, {lastPc} setup"
    return none
  | _, _ => return none

/-- Validate a trailing **Internal Call** sequence ending at `tEnd` (`lastPc` with the
    target `goal`). Also returns whether the code is known to call that target:
    - Pattern A: inline noop/thunk (`lea rcx, [r15+limit]; cmp [r15+3376], rcx; jae cold; sub [r15], 1|3; js cold`)
    - Pattern B: wrapper-side fast call (`mov eax, lastPc+1; call targetPc`)
    - Pattern C: push-frame call (`mov eax, lastPc+1; call LBL_PUSH_*; call targetPc`)
    - Pattern D: out-of-bounds/unsupported trap (`mov eax, lastPc; jmp LBL_TRAP_*`)
    Throws `ERR_CALL_RETPC` or `ERR_CALL_TARGET` on mismatch! -/
private def matchInternalCallTerm (blkIdx bo sp lastPc : Nat) (goal : CallGoal)
    (eh : ExtHelperOffsets) (decArr : Array DecItem) (bodyStart tEnd : Nat)
    (lookupPcAtOff : Nat → Option Nat) (startsAt : Nat → Nat → Bool) :
    Except String (Option (Nat × Bool)) := do
  let reaches (off : Nat) : Bool := match goal with
    | .function pc _ => startsAt pc off
    | _ => false
  -- What stands for the call of a function that does nothing. One that calls another needs room for one more frame.
  let isNoop (thresh cuCost : Int32) : Bool := match goal with
    | .function _ (some 1) => cuCost == 1 && thresh == 0
    | .function _ (some 3) => cuCost == 3 && thresh == -48
    | _ => false
  -- Pattern A (Pass 25A): 4-insn inline noop/thunk (`cmp [r15+3376], 0|-48; jge cold; sub [r15], 1|3; js cold`)
  if tEnd ≥ 4 then
    let (o0, i0, _) := decArr[tEnd - 4]!
    if o0 ≥ bodyStart then
      match i0, decArr[tEnd - 3]!.2.1, decArr[tEnd - 2]!.2.1, decArr[tEnd - 1]!.2.1 with
      | .cmpMemImm64 .r15 3376 thresh, .jccRel32 .ge _,
        .subMemImm64 .r15 0 cuCost, .jccRel32 .s _ =>
        if (thresh == 0 || thresh == -48) && (cuCost == 1 || cuCost == 3) then
          return some (tEnd - 4, isNoop thresh cuCost)
      | _, _, _, _ => pure ()
  -- Pattern A (legacy): inline noop/thunk fast path (5 insns)
  if tEnd ≥ 5 then
    let (o0, i0, _) := decArr[tEnd - 5]!
    if o0 ≥ bodyStart then
      match i0, decArr[tEnd - 4]!.2.1, decArr[tEnd - 3]!.2.1, decArr[tEnd - 2]!.2.1, decArr[tEnd - 1]!.2.1 with
      | .leaDisp64 .rcx .r15 _, .cmpMemRR64 .r15 3376 .rcx, .jccRel32 .ae _,
        .subMemImm64 .r15 0 cuCost, .jccRel32 .s _ =>
        if cuCost == 1 || cuCost == 3 then
          return some (tEnd - 5, false)
      | _, _, _, _, _ => pure ()
  -- Pattern C: `mov eax, (lastPc+1)` OR `movabs rax, (lastPc+1) | FRAME_TAG`; `call LBL_PUSH_*; call targetPc` (3 insns)
  if tEnd ≥ 3 then
    let (mOff, mi, _) := decArr[tEnd - 3]!
    let (pOff, pi, pLen) := decArr[tEnd - 2]!
    let (cOff, ci, cLen) := decArr[tEnd - 1]!
    if mOff ≥ bodyStart then
      let pushSetup? : Option (Nat × UInt64 × Int32 × Int32) :=
        match mi, pi, ci with
        | .movImm32 .rax retPc, .callRel32 pushRel, .callRel32 tgtRel =>
          some (retPc.toNat, 0, pushRel, tgtRel)
        | .movImm64 .rax taggedRet, .callRel32 pushRel, .callRel32 tgtRel =>
          some ((taggedRet &&& 0xFFFFFFFF).toNat, taggedRet &&& 0xFFFFFFFF00000000, pushRel, tgtRel)
        | _, _, _ => none
      if let some (retPcNat, tagBits, pushRel, tgtRel) := pushSetup? then
        if callTargetsAnyPushHelper pOff pLen pushRel eh then
          if retPcNat != lastPc + 1 then
            throw s!"ERR_CALL_RETPC: block[{blkIdx}] bo={bo} sp={sp} off={mOff} internal call pushed return_pc={retPcNat} != expected {lastPc + 1}"
          -- Pass 20B: if `movabs rax, retPc | tag` is used, verify the high-bit tag matches the shrink-wrapped push helper!
          if tagBits != 0 then
            let pushTgt : Int := (pOff + pLen : Int) + pushRel.toInt
            let expTag : UInt64 :=
              if eh.pushLeaf != 0 && pushTgt == (eh.pushLeaf : Int) then (0x8000000000000000 : UInt64)
              else if eh.pushNoR69 != 0 && pushTgt == (eh.pushNoR69 : Int) then (0x4000000000000000 : UInt64)
              else if eh.pushR6Only != 0 && pushTgt == (eh.pushR6Only : Int) then (0x2000000000000000 : UInt64)
              else if eh.pushR6Stack != 0 && pushTgt == (eh.pushR6Stack : Int) then (0x1000000000000000 : UInt64)
              else if eh.pushR6R7 != 0 && pushTgt == (eh.pushR6R7 : Int) then (0x0800000000000000 : UInt64)
              else if eh.pushR6R7R8 != 0 && pushTgt == (eh.pushR6R7R8 : Int) then (0x0400000000000000 : UInt64)
              else 0
            if expTag != 0 && tagBits != expTag then
              throw s!"ERR_CALL_RETPC: block[{blkIdx}] bo={bo} sp={sp} off={mOff} internal call tag 0x{Nat.toDigits 16 tagBits.toNat |> String.ofList} != expected 0x{Nat.toDigits 16 expTag.toNat |> String.ofList}"
          let tgtByte : Int := (cOff + cLen : Int) + tgtRel.toInt
          if tgtByte < 0 then
            throw s!"ERR_CALL_TARGET: block[{blkIdx}] bo={bo} sp={sp} off={cOff} negative call target {tgtByte}"
          if let .function expTgt _ := goal then
            if let some actualPc := lookupPcAtOff tgtByte.toNat then
              if !reaches tgtByte.toNat then
                throw s!"ERR_CALL_TARGET: block[{blkIdx}] bo={bo} sp={sp} off={cOff} call targets pc={actualPc} != expected pc={expTgt}"
          return some (tEnd - 3, reaches tgtByte.toNat)
  -- Pattern B: wrapper fast call `mov eax, (lastPc+1); call targetPc` (2 insns)
  -- or max_call_depth==1 `mov eax, (lastPc+1); call LBL_PUSH_*` (2 insns)
  if tEnd ≥ 2 then
    let (mOff, mi, _) := decArr[tEnd - 2]!
    let (cOff, ci, cLen) := decArr[tEnd - 1]!
    if mOff ≥ bodyStart then
      match mi, ci with
      | .movImm32 .rax retPc, .callRel32 tgtRel =>
        if retPc.toNat != lastPc + 1 then
          throw s!"ERR_CALL_RETPC: block[{blkIdx}] bo={bo} sp={sp} off={mOff} fast call pushed return_pc={retPc.toNat} != expected {lastPc + 1}"
        let tgtByte : Int := (cOff + cLen : Int) + tgtRel.toInt
        if tgtByte < 0 then
          throw s!"ERR_CALL_TARGET: block[{blkIdx}] bo={bo} sp={sp} off={cOff} negative call target {tgtByte}"
        if !callTargetsAnyPushHelper cOff cLen tgtRel eh then
          if let .function expTgt _ := goal then
            if let some actualPc := lookupPcAtOff tgtByte.toNat then
              if !reaches tgtByte.toNat then
                throw s!"ERR_CALL_TARGET: block[{blkIdx}] bo={bo} sp={sp} off={cOff} fast call targets pc={actualPc} != expected pc={expTgt}"
        return some (tEnd - 2, reaches tgtByte.toNat)
      | .movImm32 .rax trapPc, .jmpRel32 trapRel =>
        if (eh.trapCallOutside != 0 && callTargetsHelper cOff cLen trapRel eh.trapCallOutside) ||
           (eh.trapUnsupported != 0 && callTargetsHelper cOff cLen trapRel eh.trapUnsupported) then
          if trapPc.toNat == lastPc then return some (tEnd - 2, false)
      | _, _ => pure ()
  -- Pattern C-trap: `mov eax, lastPc+1; call LBL_PUSH_*; mov eax, lastPc; jmp LBL_TRAP_CALL_OUTSIDE` (4 insns)
  if tEnd ≥ 4 then
    let (o0, i0, _) := decArr[tEnd - 4]!
    let (o1, i1, l1) := decArr[tEnd - 3]!
    let (_, i2, _) := decArr[tEnd - 2]!
    let (o3, i3, l3) := decArr[tEnd - 1]!
    if o0 ≥ bodyStart then
      match i0, i1, i2, i3 with
      | .movImm32 .rax retPc, .callRel32 pushRel, .movImm32 .rax _, .jmpRel32 trapRel =>
        if retPc.toNat == lastPc + 1 && callTargetsAnyPushHelper o1 l1 pushRel eh &&
           (eh.trapCallOutside == 0 || callTargetsHelper o3 l3 trapRel eh.trapCallOutside) then
          return some (tEnd - 4, false)
      | _, _, _, _ => pure ()
  return none

/-- Validate a trailing **CALL_REG (`0x8d`)** sequence ending at `tEnd`:
    `[optional load64 rcx, [rbp-48] + subRegMem64 rcx, [r15+...]];
     store64 [r15 + 3352], xr; mov eax, (lastPc+1); (callRel32|jmpRel32) LBL_CALL_REG_HELPER`. -/
private def matchCallRegTerm (blkIdx bo sp lastPc : Nat) (reg : Sbpf.Reg)
    (eh : ExtHelperOffsets) (decArr : Array DecItem) (bodyStart tEnd : Nat) :
    Except String (Option Nat) := do
  if tEnd < 3 then return none
  let (cOff, ci, cLen) := decArr[tEnd - 1]!
  let (mOff, mi, _) := decArr[tEnd - 2]!
  let (sOff, si, _) := decArr[tEnd - 3]!
  if sOff < bodyStart then return none
  let callRel? : Option Int32 := match ci with
    | .callRel32 r | .jmpRel32 r => some r
    | _ => none
  let some rel := callRel? | return none
  if !callTargetsHelper cOff cLen rel eh.callReg then
    throw s!"ERR_CALL_REG: block[{blkIdx}] bo={bo} sp={sp} off={cOff} callx target {(cOff + cLen : Int) + rel.toInt} != LBL_CALL_REG_HELPER ({eh.callReg})"
  match mi with
  | .movImm32 .rax retPc =>
    if retPc.toNat != lastPc + 1 then
      throw s!"ERR_CALL_RETPC: block[{blkIdx}] bo={bo} sp={sp} off={mOff} callx pushed return_pc={retPc.toNat} != expected {lastPc + 1}"
  | _ =>
    throw s!"ERR_CALL_REG: block[{blkIdx}] bo={bo} sp={sp} off={mOff} callx missing mov eax, {lastPc + 1}"
  match si with
  | .store64 .r15 xr 3352 =>
    if reg.toNat == 10 then
      if xr != .rcx && xr != .rdx then
        throw s!"ERR_CALL_REG: block[{blkIdx}] bo={bo} sp={sp} off={sOff} callx r10 expected store of rdx/rcx, got {repr xr}"
      let mut startIdx := tEnd - 3
      if startIdx > 0 && decArr[startIdx - 1]!.1 ≥ bodyStart then
        match decArr[startIdx - 1]!.2.1 with
        | .subRegMem64 r .r15 _ => if r == xr then startIdx := startIdx - 1
        | _ => pure ()
      if startIdx > 0 && decArr[startIdx - 1]!.1 ≥ bodyStart &&
         (decArr[startIdx - 1]!.2.1 == .load64 xr .rbp (-48) ||
          (xr == .rdx && decArr[startIdx - 1]!.2.1 == .movRR64 .rdx .rcx)) then
        startIdx := startIdx - 1
      return some startIdx
    else
      match sbpfGuestReg? reg.toNat with
      | some expXr =>
        if xr != expXr then
          throw s!"ERR_CALL_REG: block[{blkIdx}] bo={bo} sp={sp} off={sOff} callx r{reg.toNat} expected {repr expXr}, got {repr xr}"
        return some (tEnd - 3)
      | none =>
        throw s!"ERR_CALL_REG: block[{blkIdx}] bo={bo} sp={sp} off={sOff} callx invalid register r{reg.toNat}"
  | _ =>
    throw s!"ERR_CALL_REG: block[{blkIdx}] bo={bo} sp={sp} off={sOff} callx missing store64 [r15+3352], xr ({repr si})"

/-- Validate a trailing **EXIT (`0x95` / v3 `0x9d`)** epilogue ending at `endIdx` across
    ALL 6 `sbpf_jit.rs` protocols (`PureLeaf`, `R6Only`, `NoR69`, `R6Stack`, `R6R7`, `Full`).
    Throws `ERR_EXIT_EPILOGUE` if a `jmpRel32` targets the wrong helper or passes wrong `pc`! -/
def validateExitEpilogue (blkIdx bo sp lastPc stackFrameSize : Nat) (ver : Sbpf.Version)
    (eh : ExtHelperOffsets) (decArr : Array DecItem) (bodyStart endIdx : Nat) :
    Except String (Option (Nat × FrameProtocol)) := do
  if endIdx == 0 then return none
  let (eOff, ei, eLen) := decArr[endIdx - 1]!
  if eOff < bodyStart then return none
  match ei with
  | .ret =>
    let mut k := endIdx - 1
    let mut hasR10Sub := false
    let mut hasR13Load := false
    let mut hasR12Load := false
    let mut hasRbxLoad := false
    let mut hasFpSub := false
    let mut hasFpLoad := false
    if k > 0 && decArr[k - 1]!.1 ≥ bodyStart then
      match decArr[k - 1]!.2.1 with
      | .subMemImm64 .rbp (-48) fs | .subImm64 .rcx fs =>
        if !ver.manualStackFrameBump && fs.toInt == (stackFrameSize : Int) then
          hasR10Sub := true; k := k - 1
      | _ => pure ()
    if k > 0 && decArr[k - 1]!.1 ≥ bodyStart &&
        (decArr[k - 1]!.2.1 == .load64 .r13 .rcx (-32) ||
         match decArr[k - 1]!.2.1 with | .loadSib64 .r13 .r15 .rcx _ | .loadSib64 .r13 .r15 .rdx _ => true | _ => false) then
      hasR13Load := true; k := k - 1
    if k > 0 && decArr[k - 1]!.1 ≥ bodyStart &&
        (decArr[k - 1]!.2.1 == .load64 .r12 .rcx (-40) ||
         match decArr[k - 1]!.2.1 with | .loadSib64 .r12 .r15 .rcx _ | .loadSib64 .r12 .r15 .rdx _ => true | _ => false) then
      hasR12Load := true; k := k - 1
    if k > 0 && decArr[k - 1]!.1 ≥ bodyStart &&
        (decArr[k - 1]!.2.1 == .load64 .rbx .rcx (-48) ||
         match decArr[k - 1]!.2.1 with | .loadSib64 .rbx .r15 .rcx _ | .loadSib64 .rbx .r15 .rdx _ => true | _ => false) then
      hasRbxLoad := true; k := k - 1
    if k > 0 && decArr[k - 1]!.1 ≥ bodyStart && decArr[k - 1]!.2.1 == .subMemImm64 .r15 3376 48 then
      hasFpSub := true; k := k - 1
    if k > 0 && decArr[k - 1]!.1 ≥ bodyStart &&
        (decArr[k - 1]!.2.1 == .load64 .rcx .r15 3376 || decArr[k - 1]!.2.1 == .load64 .rdx .r15 3376) then
      hasFpLoad := true; k := k - 1
    let proto : FrameProtocol :=
      if hasR13Load then .r6r7r8
      else if hasR12Load then .r6r7
      else if hasRbxLoad && hasR10Sub then .r6Stack
      else if hasRbxLoad then .r6Only
      else if hasR10Sub then .noR69
      else if hasFpSub then .pureLeaf
      else .pureLeafZeroPush
    if (hasR13Load || hasR12Load || hasRbxLoad) && !(hasFpSub && hasFpLoad) then
      throw s!"ERR_EXIT_EPILOGUE: block[{blkIdx}] bo={bo} sp={sp} off={eOff} callee-saved restore missing frames_ptr pop"
    return some (k, proto)
  | .jmpRel32 rel =>
    if eh.exitInternal != 0 && callTargetsHelper eOff eLen rel eh.exitInternal then
      return some (endIdx - 1, .fullInternal)
    if eh.exit == 0 || callTargetsHelper eOff eLen rel eh.exit then
      if endIdx ≥ 2 && decArr[endIdx - 2]!.1 ≥ bodyStart then
        match decArr[endIdx - 2]!.2.1 with
        | .movImm32 .rax exitPc =>
          if exitPc.toNat != lastPc then
            throw s!"ERR_EXIT_EPILOGUE: block[{blkIdx}] bo={bo} sp={sp} off={decArr[endIdx - 2]!.1} exit passed pc={exitPc.toNat} != expected {lastPc}"
          return some (endIdx - 2, .fullRootCheck)
        | .xorRR32 .rax .rax =>
          if lastPc != 0 then
            throw s!"ERR_EXIT_EPILOGUE: block[{blkIdx}] bo={bo} sp={sp} off={decArr[endIdx - 2]!.1} exit passed pc=0 != expected {lastPc}"
          return some (endIdx - 2, .fullRootCheck)
        | _ =>
          if eh.exit == 0 then return some (endIdx - 1, .fullInternal)
          throw s!"ERR_EXIT_EPILOGUE: block[{blkIdx}] bo={bo} sp={sp} off={eOff} jmp LBL_EXIT_HELPER missing mov eax, {lastPc}"
      else if eh.exit == 0 then
        return some (endIdx - 1, .fullInternal)
      else
        throw s!"ERR_EXIT_EPILOGUE: block[{blkIdx}] bo={bo} sp={sp} off={eOff} jmp LBL_EXIT_HELPER missing mov eax, {lastPc}"
    throw s!"ERR_EXIT_EPILOGUE: block[{blkIdx}] bo={bo} sp={sp} off={eOff} exit jmp target {(eOff + eLen : Int) + rel.toInt} != exit/exit_internal"
  | _ => return none

/-- Classification of a semantically validated call / syscall / exit terminator. -/
inductive ValidatedTermKind where
  | internalCall
  | syscall
  | callReg
  | exit (proto : FrameProtocol)
  deriving Repr, BEq, DecidableEq

/-- Compute the end index (exclusive) of the hot straight-line body inside `decArr`,
    stopping immediately AFTER the first unconditional terminator (`.jmpRel32` / `.ret`)
    at or after `bodyStart`. This excludes any trailing cold stubs placed between
    `hotBlockEnd` and the next block entry offset. -/
private def hotTermEndIdx (decArr : Array DecItem) (bodyStart : Nat) : Nat := Id.run do
  for k in [:decArr.size] do
    let (kOff, ki, kLen) := decArr[k]!
    if kOff ≥ bodyStart then
      match ki with
      | .ret => return k + 1
      | .jmpRel32 rel =>
        let nextOff := kOff + kLen
        let mut isInlineSideExit := false
        -- Cold-block inline `Jcc +1` diamond stub: `jmp +4; add qword [r15], remK; <rest of block>`
        if rel.toInt > 0 && k + 2 < decArr.size then
          if (nextOff : Int) + rel.toInt == (decArr[k + 2]!.1 : Int) then
            match decArr[k + 1]!.2.1 with
            | .addMemImm64 .r15 0 remK =>
              if remK.toInt > 0 then isInlineSideExit := true
            | _ => pure ()
        if !isInlineSideExit && k + 1 < decArr.size then
          for j in [:k] do
            let (jOff, ji, jLen) := decArr[j]!
            if jOff ≥ bodyStart && j + 1 < k then
              let jTgt? : Option Int :=
                match ji with
                | .jccRel32 _ r => some ((jOff + jLen : Int) + r.toInt)
                | _ => none
              match jTgt? with
              | some jt =>
                if jt == (nextOff : Int) then
                  match decArr[j + 1]!.2.1 with
                  | .addMemImm64 .r15 0 remK =>
                    if remK.toInt > 0 then
                      isInlineSideExit := true
                  | _ => pure ()
              | none => pure ()
        if !isInlineSideExit then
          return k + 1
      | _ => pure ()
  return decArr.size

/-- Unified certified terminator validator for `.callImm`, `.callSyscall`, `.callReg`, `.exit`.
    Returns `some (prefixEndIdx, termKind)` when the trailing terminator is semantically
    certified, and whether the code is known to do what `goal` says and to go on behind it; throws a specific `ERR_CALL_*` / `ERR_SYSCALL_ABI` / `ERR_EXIT_EPILOGUE`
    error on any ABI, return-PC, target, or epilogue violation! -/
def validateCallSyscallExitTerm (blkIdx bo sp lastPc expectedFtPc stackFrameSize : Nat)
    (ver : Sbpf.Version) (eh : ExtHelperOffsets) (termInsn : Sbpf.Insn)
    (decArr : Array DecItem) (bodyStart : Nat)
    (goal : CallGoal) (lookupPcAtOff : Nat → Option Nat) (startsAt : Nat → Nat → Bool) :
    Except String (Option (Nat × ValidatedTermKind × Bool)) := do
  let n := hotTermEndIdx decArr bodyStart
  match termInsn with
  | .exit =>
    match ← validateExitEpilogue blkIdx bo sp lastPc stackFrameSize ver eh decArr bodyStart n with
    | some (pEnd, proto) => return some (pEnd, .exit proto, true)
    | none => return none
  | .callImm _ =>
    let (tEnd, goesOn) ← stripTrailingTransfer blkIdx bo sp decArr bodyStart n expectedFtPc lookupPcAtOff startsAt
    match ← matchInternalCallTerm blkIdx bo sp lastPc goal eh decArr bodyStart tEnd lookupPcAtOff startsAt with
    | some (pEnd, known) => return some (pEnd, .internalCall, known && goesOn)
    | none => return none
  | .callSyscall _ =>
    let (tEnd, goesOn) ← stripTrailingTransfer blkIdx bo sp decArr bodyStart n expectedFtPc lookupPcAtOff startsAt
    match ← matchSyscallTerm blkIdx bo sp lastPc goal eh decArr bodyStart tEnd with
    | some (pEnd, known) => return some (pEnd, .syscall, known && goesOn)
    | none =>
      if ver.staticSyscalls then
        -- In sBPF V3+, `src == 0` MUST be an external syscall (never an internal call).
        throw s!"ERR_SYSCALL_ABI: block[{blkIdx}] bo={bo} sp={sp} staticSyscalls v3 syscall did not emit LBL_SYSCALL_HELPER sequence"
      else
        -- In sBPF V0..V2, `0x85 src=0` may be a relocated internal function call.
        match ← matchInternalCallTerm blkIdx bo sp lastPc goal eh decArr bodyStart tEnd lookupPcAtOff startsAt with
        | some (pEnd, known) => return some (pEnd, .internalCall, known && goesOn)
        | none => return none
  | .callReg r =>
    let (tEnd, goesOn) ← stripTrailingTransfer blkIdx bo sp decArr bodyStart n expectedFtPc lookupPcAtOff startsAt
    match ← matchCallRegTerm blkIdx bo sp lastPc r eh decArr bodyStart tEnd with
    | some pEnd => return some (pEnd, .callReg, goesOn)
    | none => return none
  | _ => return none

/-- **Round 20 Theorem 2 (`r20_tagged_retpc_store64_and_trap_strip_exact`):**
    Soundness of Pass 20B single-store tagged `return_pc` in all 6 shrink-wrapped push helpers:
    For any 32-bit return PC `retPc = faultPc + 1` (`faultPc + 1 < 2^32`) and high-bit shrink-wrap
    tag bit `tagBit ∈ {58, 59, 60, 61, 62, 63}`, packing `tagged = retPc ||| (1 <<< tagBit)` into
    a single `Store64(Rdx, Rax, 40)` preserves BOTH:
    1. Low 32-bit zero-extension (`MovRR32(Rax, Rax)` in `depth_trap`) recovers exact `retPc`, so
       `retPc - 1 = faultPc`!
    2. Upper-bit tag extraction (`tagged &&& 0xFC00000000000000`) recovers exact `1 <<< tagBit`! -/
theorem r20_tagged_retpc_store64_and_trap_strip_exact
    (faultPc : Nat) (hPc : faultPc + 1 < 2 ^ 32)
    (tagBit : Nat) (hTag : tagBit = 58 ∨ tagBit = 59 ∨ tagBit = 60 ∨ tagBit = 61 ∨ tagBit = 62 ∨ tagBit = 63) :
    let retPc : UInt64 := UInt64.ofNat (faultPc + 1)
    let tag : UInt64 := (1 : UInt64) <<< UInt64.ofNat tagBit
    let tagged : UInt64 := retPc ||| tag
    let stripped : UInt64 := UInt64.ofNat (tagged.toUInt32.toNat)
    stripped = retPc ∧
    (stripped - 1).toNat = faultPc ∧
    (tagged &&& 0xFC00000000000000) = tag := by
  have hRetLt : (UInt64.ofNat (faultPc + 1)).toNat = faultPc + 1 := by
    change (faultPc + 1) % 2 ^ 64 = faultPc + 1; omega
  have hAux : ∀ (tag : UInt64),
      tag.toNat % 2 ^ 32 = 0 →
      (tag &&& 0xFC00000000000000) = tag →
      let retPc : UInt64 := UInt64.ofNat (faultPc + 1)
      let tagged : UInt64 := retPc ||| tag
      let stripped : UInt64 := UInt64.ofNat (tagged.toUInt32.toNat)
      stripped = retPc ∧
      (stripped - 1).toNat = faultPc ∧
      (tagged &&& 0xFC00000000000000) = tag := by
    intro tag hTagLo hTagMask
    dsimp only
    have hStripNat : ((UInt64.ofNat (faultPc + 1) ||| tag).toUInt32).toNat = faultPc + 1 := by
      change ((UInt64.ofNat (faultPc + 1)).toNat ||| tag.toNat) % 2 ^ 32 = faultPc + 1
      rw [hRetLt, Nat.or_mod_two_pow, hTagLo, Nat.or_zero, Nat.mod_eq_of_lt hPc]
    have hStrip : UInt64.ofNat (((UInt64.ofNat (faultPc + 1) ||| tag).toUInt32).toNat) =
        UInt64.ofNat (faultPc + 1) := by
      rw [hStripNat]
    refine ⟨hStrip, ?_, ?_⟩
    · rw [hStrip]
      have h1 : (1 : UInt64).toNat = 1 := rfl
      rw [UInt64.toNat_sub, hRetLt, h1]
      omega
    · have hMVal : (0xFC00000000000000 : UInt64).toNat = 0xFC00000000000000 := rfl
      have hRetBitZero : ∀ i, ((faultPc + 1).testBit i && (0xFC00000000000000 : Nat).testBit i) = false := by
        intro i
        by_cases hi : i < 32
        · have hM0 : (0xFC00000000000000 : Nat) % 2 ^ 32 = 0 := by decide
          have hBit : (0xFC00000000000000 : Nat).testBit i = false := by
            have h0 : ((0xFC00000000000000 : Nat) % 2 ^ 32).testBit i = false := by
              rw [hM0]; simp
            rw [Nat.testBit_mod_two_pow] at h0
            simpa [hi] using h0
          simp [hBit]
        · have hR0 : (faultPc + 1).testBit i = false :=
            Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hPc (Nat.pow_le_pow_right (by omega) (by omega)))
          simp [hR0]
      apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
      apply Nat.eq_of_testBit_eq
      intro i
      change (((UInt64.ofNat (faultPc + 1)).toNat ||| tag.toNat) &&& (0xFC00000000000000 : UInt64).toNat).testBit i = tag.toNat.testBit i
      have hTagBit : (tag.toNat &&& (0xFC00000000000000 : UInt64).toNat).testBit i = tag.toNat.testBit i := by
        exact congrArg (fun x : UInt64 => x.toNat.testBit i) hTagMask
      rw [Nat.testBit_and, Nat.testBit_or, hRetLt, hMVal]
      rw [Nat.testBit_and, hMVal] at hTagBit
      have hRb := hRetBitZero i
      cases hM : (0xFC00000000000000 : Nat).testBit i <;>
        cases hT : tag.toNat.testBit i <;>
        cases hR : (faultPc + 1).testBit i <;>
        simp_all
  rcases hTag with rfl | rfl | rfl | rfl | rfl | rfl <;>
    exact hAux _ (by decide) (by decide)

end LeanSvmJit.DivCallSyscallProofs
