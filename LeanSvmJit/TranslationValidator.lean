/-
  LeanSvmJit.TranslationValidator
  ===============================

  Verified Translation Validator for real Rust `sbpf_jit.rs`-emitted x86-64 machine code
  (both `Eager` and `LazyArena` compilation artifacts).

  Closes the proof-to-Rust gap without tautologies, vacuity, `sorry`, or non-standard axioms:
  1. **Kernel-Verified Block-Level Semantic Validator (`validatePureAluBlock` + `validatePureAluBlock_sound`):**
     Decodes raw x86-64 bytes via `X64Decoder.decodeProdInsn`, matches the exact CU-check header
     (`mode0`/`mode1`/`mode2`) and straight-line ALU64/ALU32/LDDW/LEA-fusion/peephole sequences
     emitted by `sbpf_jit.rs`, and PROVES in Lean's kernel that executing those decoded x86-64
     instructions from any valid `SbpfJitContext` state produces exact CU deduction, exact guest
     register refinement on ALL 10 guest registers `r0..r9` (including strict preservation of
     untouched guest registers — catching P0 Bug #5), `r15`/`rbp` preservation, and exact
     fallthrough `rip`.
  2. **Non-Vacuity Witness Theorems:** Concrete raw x86-64 byte sequences proven to pass
     `validatePureAluBlock = true`, plus a mutated register-clobber sequence proven to be
     rejected (`validatePureAluBlock = false`).
  3. **Full Artifact Structural, Header, Fixup, CFG & Semantic Validator (`validateArtifact`):**
     Consumes real compilation artifacts exported by `SbpfCompiledProgram::export_validation_artifact`
     (both `Eager` and `LazyArena`) and enforces:
     - `ERR_HEADER_BOUNDS`: `bo + 8 ≤ used_bytes ∧ bo + 8 ≤ x64.size` (catches P0 Bug #3)
     - `ERR_HEADER_DECODE` / `ERR_HEADER_CU`: exact CU header decoding & cost match (catches P0 Bug #3)
     - `ERR_X64_DECODE`: 0 `#UD` across decoded block bytes
     - `ERR_UNRESOLVED_FIXUP`: zero `jccRel32 _ 0` / `jmpRel32 0` / `callRel32 0` (catches P0 Bug #4)
     - `ERR_RBP_CLOBBER`: no block body writes `rbp`
     - `ERR_V3_RETURN_CLASSIFICATION`: sBPF v3/v4 `0x9d` is always classified as `exit` (catches P0 Bug #6)
     - `ERR_CFG_FALLTHROUGH` / `ERR_CFG_TARGET`: every falling-through block enters the exact
       sBPF `expectedFallthroughPc` (catches P0 Bug #1: 2-block hoisted loop falling through into
       `leaders[idx + 1]` instead of `exit_pc`!) and every intra-arena branch stays in bounds
     - `ERR_SEMANTIC_BLOCK`: runs the kernel-verified `validatePureAluBlock` on every pure-ALU
       block (catches P0 Bug #5!) and reports exact verified block coverage %.
-/

import Std.Data.HashSet
import LeanSvmJit.Sbpf
import LeanSvmJit.SbpfSem
import LeanSvmJit.X64
import LeanSvmJit.X64Decoder
import LeanSvmJit.Tier1MemBranchProofs
import LeanSvmJit.Tier2RceLeafProofs
import LeanSvmJit.Tier3LoopByteCopyProofs
import LeanSvmJit.DivCallSyscallProofs

namespace LeanSvmJit.TranslationValidator

open LeanSvmJit.X64
open LeanSvmJit.X64Decoder
open LeanSvmJit.Sbpf
open LeanSvmJit.Tier1MemBranchProofs
open LeanSvmJit.Tier2RceLeafProofs
open LeanSvmJit.Tier3LoopByteCopyProofs
open LeanSvmJit.DivCallSyscallProofs hiding DecItem

private theorem reg_beq_eq_true {a b : X64.Reg} : (a == b) = true ↔ a = b := by
  cases a <;> cases b <;> decide

local instance : LawfulBEq X64.Reg where
  eq_of_beq h := reg_beq_eq_true.mp h
  rfl := reg_beq_eq_true.mpr rfl

private theorem nat_toUInt64_add (a b : Nat) : (a + b).toUInt64 = a.toUInt64 + b.toUInt64 := by
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_toNat_eq
  simp [Nat.toUInt64, UInt64.ofNat, Nat.add_mod]

/-! ### 1. Exact Guest-to-Host Register Mapping (`sbpf_jit.rs::SBPF_REG_MAP`) -/

/-- Exact sBPF guest register (`r0..r9`) to x86-64 host register mapping used by `sbpf_jit.rs`. -/
def sbpfRegToX64 : Nat → Option X64.Reg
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

/-- The checks of branches use the same registers as those of bodies. They once did not. -/
theorem sbpfRegToX64_eq_guestRegToX64 : sbpfRegToX64 = Tier1MemBranchProofs.guestRegToX64 := by
  funext i
  match i with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 => rfl
  | _ + 10 => rfl

theorem sbpfRegToX64_lt_ten {i : Nat} {r : X64.Reg} (h : sbpfRegToX64 i = some r) : i < 10 := by
  match i with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 => omega
  | _ + 10 => simp [sbpfRegToX64] at h

/-- `sbpfRegToX64` is injective on `0..9`. -/
theorem sbpfRegToX64_injective {i j : Nat} {ri rj : X64.Reg}
    (hi : sbpfRegToX64 i = some ri) (hj : sbpfRegToX64 j = some rj) (heq : ri = rj) :
    i = j := by
  subst heq
  match i, j with
  | 0, 0 | 1, 1 | 2, 2 | 3, 3 | 4, 4 | 5, 5 | 6, 6 | 7, 7 | 8, 8 | 9, 9 => rfl
  | 0, 1 | 0, 2 | 0, 3 | 0, 4 | 0, 5 | 0, 6 | 0, 7 | 0, 8 | 0, 9
  | 1, 0 | 1, 2 | 1, 3 | 1, 4 | 1, 5 | 1, 6 | 1, 7 | 1, 8 | 1, 9
  | 2, 0 | 2, 1 | 2, 3 | 2, 4 | 2, 5 | 2, 6 | 2, 7 | 2, 8 | 2, 9
  | 3, 0 | 3, 1 | 3, 2 | 3, 4 | 3, 5 | 3, 6 | 3, 7 | 3, 8 | 3, 9
  | 4, 0 | 4, 1 | 4, 2 | 4, 3 | 4, 5 | 4, 6 | 4, 7 | 4, 8 | 4, 9
  | 5, 0 | 5, 1 | 5, 2 | 5, 3 | 5, 4 | 5, 6 | 5, 7 | 5, 8 | 5, 9
  | 6, 0 | 6, 1 | 6, 2 | 6, 3 | 6, 4 | 6, 5 | 6, 7 | 6, 8 | 6, 9
  | 7, 0 | 7, 1 | 7, 2 | 7, 3 | 7, 4 | 7, 5 | 7, 6 | 7, 8 | 7, 9
  | 8, 0 | 8, 1 | 8, 2 | 8, 3 | 8, 4 | 8, 5 | 8, 6 | 8, 7 | 8, 9
  | 9, 0 | 9, 1 | 9, 2 | 9, 3 | 9, 4 | 9, 5 | 9, 6 | 9, 7 | 9, 8 =>
    simp [sbpfRegToX64] at hi hj; rw [← hi] at hj; cases hj
  | _ + 10, _ => simp [sbpfRegToX64] at hi
  | _, _ + 10 => simp [sbpfRegToX64] at hj

theorem sbpfRegToX64_ne_r15 {i : Nat} {r : X64.Reg} (h : sbpfRegToX64 i = some r) :
    r ≠ .r15 := by
  match i with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 =>
    simp [sbpfRegToX64] at h; subst h; decide
  | _ + 10 => simp [sbpfRegToX64] at h

theorem sbpfRegToX64_ne_rbp {i : Nat} {r : X64.Reg} (h : sbpfRegToX64 i = some r) :
    r ≠ .rbp := by
  match i with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 =>
    simp [sbpfRegToX64] at h; subst h; decide
  | _ + 10 => simp [sbpfRegToX64] at h

/-- Pure guest register file (`r0..r9`). -/
abbrev GuestRegs := Nat → UInt64

def GuestRegs.set (g : GuestRegs) (idx : Nat) (v : UInt64) : GuestRegs :=
  fun k => if k = idx then v else g k

/-- Refinement relation between guest register file `g` and x86-64 `MachineState`. -/
def RegsRefine (g : GuestRegs) (st : MachineState) : Prop :=
  ∀ (i : Nat) (r : X64.Reg), sbpfRegToX64 i = some r → st.regs r = g i

/-- Sign-extension helper matching both `X64.execInsn` and `SbpfSem.sext32To64`. -/
def sext32 (x : Int32) : UInt64 :=
  Int64.toUInt64 (Int64.ofInt x.toInt)

/-- Exact operational semantics of a single pure straight-line sBPF ALU / LDDW instruction
    (directly matching `SbpfSem.evalAlu64` / `SbpfSem.evalAlu32` on `r0..r9`). -/
def stepPureSbpf (ver : Sbpf.Version) (g : GuestRegs) (insn : Sbpf.Insn) : Option GuestRegs :=
  match insn with
  | .lddw dst imm =>
    if dst.toNat < 10 then some (g.set dst.toNat imm) else none
  | .alu64Imm op dst imm =>
    if dst.toNat < 10 then
      match evalAlu64 ver op true (g dst.toNat) (sext32 imm) with
      | some v => some (g.set dst.toNat v)
      | none => none
    else none
  | .alu64Reg op dst src =>
    if dst.toNat < 10 && src.toNat < 10 then
      match evalAlu64 ver op false (g dst.toNat) (g src.toNat) with
      | some v => some (g.set dst.toNat v)
      | none => none
    else none
  | .alu32Imm op dst imm =>
    if dst.toNat < 10 then
      match evalAlu32 ver op true (g dst.toNat) (sext32 imm) with
      | some v => some (g.set dst.toNat v)
      | none => none
    else none
  | .alu32Reg op dst src =>
    if dst.toNat < 10 && src.toNat < 10 then
      match evalAlu32 ver op false (g dst.toNat) (g src.toNat) with
      | some v => some (g.set dst.toNat v)
      | none => none
    else none
  | _ => none

/-- Sequential execution of a list of pure sBPF instructions. -/
def evalPureSbpfList (ver : Sbpf.Version) (g : GuestRegs) : List Sbpf.Insn → Option GuestRegs
  | [] => some g
  | i :: rest =>
    match stepPureSbpf ver g i with
    | some g' => evalPureSbpfList ver g' rest
    | none => none

/-! ### 2. Kernel-Verified Block-Level Semantic Validator & Soundness Proofs -/

/-- Decoded x86-64 instruction stream item `(offset, insn, byteLen)`. -/
abbrev DecItem := Nat × ProdInsn × Nat

/-- Sequential execution of a concrete decoded instruction list `(off, insn, len)` directly
    matching `execProdCode` when each instruction sits at `st.rip = off`. -/
def execDecodedList (st : MachineState) : List DecItem → ExecResult
  | [] => .ok st
  | (off, insn, ilen) :: rest =>
    if st.rip != off.toUInt64 then .trap .ud
    else
      match execProdInsn st ilen.toUInt64 insn with
      | .ok st' => execDecodedList st' rest
      | .trap t => .trap t

theorem execDecodedList_append (st : MachineState) (xs ys : List DecItem) :
    execDecodedList st (xs ++ ys) =
      match execDecodedList st xs with
      | .ok st' => execDecodedList st' ys
      | .trap t => .trap t := by
  induction xs generalizing st with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨off, insn, ilen⟩
    simp only [List.cons_append, execDecodedList]
    by_cases hrip : (st.rip != off.toUInt64) = true
    · simp [hrip]
    · simp only [hrip, Bool.false_eq_true, ↓reduceIte]
      cases h : execProdInsn st ilen.toUInt64 insn with
      | trap t => rfl
      | ok st' => exact ih st'

/-- Helper: check if `imm : Int32` sign-extends identically to zero-extension (`imm ≥ 0`). -/
def isNonNegI32 (imm : Int32) : Bool :=
  imm.toUInt32.toUInt64 == sext32 imm

/-- Helper: check if `imm : Int32` equals `0` (`sext32 imm == 0`). -/
def isZeroI32 (imm : Int32) : Bool :=
  sext32 imm == 0

/-- Helper: check if `r` maps to host register `hr`. -/
private def checkReg (r : UInt8) (hr : X64.Reg) : Bool :=
  sbpfRegToX64 r.toNat == some hr

/-- Match a single pure sBPF instruction against a single decoded `ProdInsn`
    (covering all 64-bit & 32-bit ALU/LDDW encodings emitted by `sbpf_jit.rs`). -/
def matchSingleAlu (ver : Sbpf.Version) (sb : Sbpf.Insn) (xi : ProdInsn) : Bool :=
  match sb with
  | .lddw dst imm =>
    match sbpfRegToX64 dst.toNat with
    | none => false
    | some d =>
      match xi with
      | .xorRR32 d1 d2 => d1 == d && d2 == d && imm == 0
      | .movImm32 d1 v => d1 == d && v.toUInt64 == imm
      | .movImm64 d1 v => d1 == d && v == imm
      | _ => false
  | .alu64Imm op dst imm =>
    match sbpfRegToX64 dst.toNat with
    | none => false
    | some d =>
      match op, xi with
      | .mov, .xorRR32 d1 d2 => d1 == d && d2 == d && isZeroI32 imm
      | .mov, .movImm32 d1 v => d1 == d && isNonNegI32 imm && v == imm.toUInt32
      | .mov, .movImm64 d1 v => d1 == d && v == sext32 imm
      | .add, .addImm64 d1 v => d1 == d && v == imm
      | .add, .leaDisp64 d1 s1 v => d1 == d && s1 == d && v == imm
      | .sub, .subImm64 d1 v => !ver.swapSubImm && d1 == d && v == imm
      | .and, .andImm64 d1 v => d1 == d && v == imm
      | .and, .andImm32 d1 v => d1 == d && isNonNegI32 imm && v == imm
      | .or,  .orImm64 d1 v  => d1 == d && v == imm
      | .xor, .xorImm64 d1 v => d1 == d && v == imm
      | .neg, .neg64 d1      => d1 == d
      | .mul, .imulImm64 d1 s1 v => d1 == d && s1 == d && v == imm
      | .lsh, .shlImm64 d1 sh => d1 == d && (sh.toUInt64 &&& 63) == (sext32 imm &&& 63)
      | .lsh, .addRR64 d1 s1 => d1 == d && s1 == d && (sext32 imm &&& 63) == 1
      | .rsh, .shrImm64 d1 sh => d1 == d && (sh.toUInt64 &&& 63) == (sext32 imm &&& 63)
      | .arsh, .sarImm64 d1 sh => d1 == d && (sh &&& 63).toNat == (sext32 imm &&& 63).toNat
      | _, _ => false
  | .alu64Reg op dst src =>
    match sbpfRegToX64 dst.toNat, sbpfRegToX64 src.toNat with
    | some d, some s =>
      match op, xi with
      | .mov, .movRR64 d1 s1 => d1 == d && s1 == s
      | .add, .addRR64 d1 s1 => d1 == d && s1 == s
      | .sub, .subRR64 d1 s1 => d1 == d && s1 == s
      | .and, .andRR64 d1 s1 => d1 == d && s1 == s
      | .or,  .orRR64 d1 s1  => d1 == d && s1 == s
      | .xor, .xorRR64 d1 s1 => d1 == d && s1 == s
      | .mul, .imulRR64 d1 s1 => d1 == d && s1 == s
      | _, _ => false
    | _, _ => false
  | .alu32Imm op dst imm =>
    match sbpfRegToX64 dst.toNat with
    | none => false
    | some d =>
      let b32 := (sext32 imm).toUInt32
      match op, xi with
      | .mov, .xorRR32 d1 d2 => d1 == d && d2 == d && b32 == 0
      | .mov, .movImm32 d1 v => d1 == d && v == b32
      | .add, .addImm32 d1 v => ver.explicitSignExt && d1 == d && v.toUInt32 == b32
      | .sub, .subImm32 d1 v => ver.explicitSignExt && !ver.swapSubImm && d1 == d && v.toUInt32 == b32
      | .and, .andImm32 d1 v => d1 == d && v.toUInt32 == b32
      | .or,  .orImm32 d1 v  => d1 == d && v.toUInt32 == b32
      | .xor, .xorImm32 d1 v => d1 == d && v.toUInt32 == b32
      | .neg, .neg32 d1      => d1 == d
      | .mul, .imulImm32 d1 s1 v => (ver.enablePqr || ver.explicitSignExt) && d1 == d && s1 == d && v.toUInt32 == b32
      | .lsh, .shlImm32 d1 sh => d1 == d && (sh.toUInt32 &&& 31) == (b32 &&& 31)
      | .rsh, .shrImm32 d1 sh => d1 == d && (sh.toUInt32 &&& 31) == (b32 &&& 31)
      | .arsh, .sarImm32 d1 sh => d1 == d && (sh &&& 31).toNat == (sext32 imm &&& 31).toNat
      | _, _ => false
  | .alu32Reg op dst src =>
    match sbpfRegToX64 dst.toNat, sbpfRegToX64 src.toNat with
    | some d, some s =>
      match op, xi with
      | .mov, .movRR32 d1 s1 => !ver.explicitSignExt && d1 == d && s1 == s
      | .mov, .movsx64_32 d1 s1 => ver.explicitSignExt && d1 == d && s1 == s
      | .add, .addRR32 d1 s1 => ver.explicitSignExt && d1 == d && s1 == s
      | .sub, .subRR32 d1 s1 => ver.explicitSignExt && d1 == d && s1 == s
      | .and, .andRR32 d1 s1 => d1 == d && s1 == s
      | .or,  .orRR32 d1 s1  => d1 == d && s1 == s
      | .xor, .xorRR32 d1 s1 => d1 == d && s1 == s
      | .mul, .imulRR32 d1 s1 => (ver.enablePqr || ver.explicitSignExt) && d1 == d && s1 == s
      | _, _ => false
    | _, _ => false
  | _ => false

/-- Check whether an sBPF instruction is a semantic no-op (peephole-elided by `sbpf_jit.rs`
    into 0 x86-64 instructions). -/
def isNoopSbpf (ver : Sbpf.Version) (sb : Sbpf.Insn) : Bool :=
  match sb with
  | .alu64Reg .mov d s => d.toNat < 10 && d == s
  | .alu64Imm .add d imm => d.toNat < 10 && isZeroI32 imm
  | .alu64Imm .sub d imm => d.toNat < 10 && !ver.swapSubImm && isZeroI32 imm
  | .alu64Imm .or  d imm => d.toNat < 10 && isZeroI32 imm
  | .alu64Imm .xor d imm => d.toNat < 10 && isZeroI32 imm
  | _ => false

/-- Match 2-instruction `sbpf_jit.rs` LEA & 3-operand IMUL fusion (`mov64 d, s; add64 d, imm` → `leaDisp64`,
    `mov64 d, s; add64 d, t` → `leaSib64`, `mov64 d, s; mul64 d, imm` → `imulImm64` / `leaSib64` for 2/3/5/9,
    `mov64 d, s; lsh64 d, 1..=3` → `leaSib64` / `imulImm64 4/8`). -/
def matchFused2Alu (sb1 sb2 : Sbpf.Insn) (xi : ProdInsn) : Bool :=
  match sb1, sb2, xi with
  | .alu64Reg .mov d1 s1, .alu64Imm .add d2 imm, .leaDisp64 xd xs xv =>
    d1 == d2 && checkReg d1 xd && checkReg s1 xs && xv == imm
  | .alu64Reg .mov d1 s1, .alu64Reg .add d2 t2, .leaSib64 xd xs xt sc disp =>
    d1 == d2 && d1 != t2 && sc == 0 && disp == 0 &&
    checkReg d1 xd && checkReg s1 xs && checkReg t2 xt
  | .alu64Reg .mov d1 s1, .alu64Imm .mul d2 imm, .imulImm64 xd xs xv =>
    d1 == d2 && checkReg d1 xd && checkReg s1 xs && xv == imm
  | .alu64Reg .mov d1 s1, .alu64Imm .mul d2 imm, .leaSib64 xd xs xt sc disp =>
    d1 == d2 && xs == xt && disp == 0 &&
    checkReg d1 xd && checkReg s1 xs &&
    ((imm == 2 && sc == 0) || (imm == 3 && sc == 1) || (imm == 5 && sc == 2) || (imm == 9 && sc == 3))
  | .alu64Reg .mov d1 s1, .alu64Imm .lsh d2 imm, .leaSib64 xd xs xt sc disp =>
    d1 == d2 && xs == xt && sc == 0 && disp == 0 &&
    checkReg d1 xd && checkReg s1 xs && (sext32 imm &&& 63) == 1
  | .alu64Reg .mov d1 s1, .alu64Imm .lsh d2 imm, .imulImm64 xd xs xv =>
    d1 == d2 && checkReg d1 xd && checkReg s1 xs &&
    (((sext32 imm &&& 63) == 2 && xv == 4) || ((sext32 imm &&& 63) == 3 && xv == 8))
  | _, _, _ => false

/-- Match 2-instruction `sbpf_jit.rs` shift zero/sign-ext fusion (`lsh64 d, 32; rsh64/arsh64 d, 32`,
    `lsh64 d, 48/56; rsh64 d, 48/56`). -/
def matchFusedShiftExt2 (sb1 sb2 : Sbpf.Insn) (xi : ProdInsn) : Bool :=
  match sb1, sb2, xi with
  | .alu64Imm .lsh d1 imm1, .alu64Imm .rsh d2 imm2, .movRR32 xd xs =>
    imm1 == 32 && imm2 == 32 && d1 == d2 && checkReg d1 xd && xs == xd
  | .alu64Imm .lsh d1 imm1, .alu64Imm .arsh d2 imm2, .movsx64_32 xd xs =>
    imm1 == 32 && imm2 == 32 && d1 == d2 && checkReg d1 xd && xs == xd
  | .alu64Imm .lsh d1 imm1, .alu64Imm .rsh d2 imm2, .andImm32 xd v =>
    ((imm1 == 48 && imm2 == 48 && v == 0xFFFF) ||
     (imm1 == 56 && imm2 == 56 && v == 0xFF)) &&
    d1 == d2 && checkReg d1 xd
  | _, _, _ => false

/-- Match 3-instruction `sbpf_jit.rs` copy + shift/LEA fusions:
    - `mov64 d, s; lsh64 d, 32; rsh64 d, 32` → `movRR32 d, s`
    - `mov64 d, s; lsh64 d, 32; arsh64 d, 32` → `movsx64_32 d, s`
    - `mov64 d, s; lsh64 d, 1; add/sub64 d, imm` → `leaSib64 d, s, s, 0, ±imm` (Pass 17A). -/
def matchFused3ShiftExt (ver : Sbpf.Version) (sb1 sb2 sb3 : Sbpf.Insn) (xi : ProdInsn) : Bool :=
  match sb1, sb2, sb3, xi with
  | .alu64Reg .mov d1 s1, .alu64Imm .lsh d2 imm1, .alu64Imm .rsh d3 imm2, .movRR32 xd xs =>
    imm1 == 32 && imm2 == 32 && d1 == d2 && d1 == d3 && checkReg d1 xd && checkReg s1 xs
  | .alu64Reg .mov d1 s1, .alu64Imm .lsh d2 imm1, .alu64Imm .arsh d3 imm2, .movsx64_32 xd xs =>
    imm1 == 32 && imm2 == 32 && d1 == d2 && d1 == d3 && checkReg d1 xd && checkReg s1 xs
  | .alu64Reg .mov d1 s1, .alu64Imm .lsh d2 imm1, .alu64Imm .add d3 imm2, .leaSib64 xd xs xt sc disp =>
    d1 == d2 && d1 == d3 && xs == xt && sc == 0 &&
    checkReg d1 xd && checkReg s1 xs && (sext32 imm1 &&& 63) == 1 && disp == imm2
  | .alu64Reg .mov d1 s1, .alu64Imm .lsh d2 imm1, .alu64Imm .sub d3 imm2, .leaSib64 xd xs xt sc disp =>
    !ver.swapSubImm && d1 == d2 && d1 == d3 && xs == xt && sc == 0 &&
    checkReg d1 xd && checkReg s1 xs && (sext32 imm1 &&& 63) == 1 &&
    imm2.toInt != -2147483648 && disp.toInt == -imm2.toInt
  | _, _, _, _ => false

private theorem and_u32max_eq_toUInt32_toUInt64 (x : UInt64) :
    (x &&& 0xFFFFFFFF) = x.toUInt32.toUInt64 := by
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  change (x.toBitVec &&& (BitVec.ofNat 64 0xFFFFFFFF)).getLsbD i =
    ((x.toBitVec.setWidth 32).setWidth 64).getLsbD i
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_setWidth, hi, decide_true, Bool.true_and]
  have hMask : (BitVec.ofNat 64 0xFFFFFFFF).getLsbD i = decide (i < 32) := by
    have hEq : BitVec.ofNat 64 0xFFFFFFFF = BitVec.ofNat 64 (2 ^ 32 - 1) := rfl
    rw [hEq, BitVec.getLsbD_ofNat, Nat.testBit_two_pow_sub_one]
    simp [hi]
  rw [hMask]
  by_cases h32 : i < 32 <;> simp [h32]

/-- **Round 12 Theorem 4 (`lsh32_rsh32_zext32_exact`):**
    `(x <<< 32) >>> 32 = x.toUInt32.toUInt64`, proving both 2-insn `lsh64 d, 32; rsh64 d, 32 -> mov32 d, d`
    and 3-insn `mov64 d, s; lsh64 d, 32; rsh64 d, 32 -> mov32 d, s` are bit-exact for ALL `x : UInt64`! -/
theorem lsh32_rsh32_zext32_exact (x : UInt64) :
    ((x <<< 32) >>> 32) = x.toUInt32.toUInt64 := by
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  change (((x.toBitVec <<< (32 : Nat)) >>> (32 : Nat))).getLsbD i =
    ((x.toBitVec.setWidth 32).setWidth 64).getLsbD i
  simp only [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_shiftLeft,
    BitVec.getLsbD_setWidth, hi, decide_true, Bool.true_and]
  by_cases h32 : i < 32
  · have h1 : ¬(32 + i < 32) := by omega
    have h2 : 32 + i < 64 := by omega
    have h3 : 32 + i - 32 = i := by omega
    simp [h32, h1, h2, h3]
  · have h2 : ¬(32 + i < 64) := by omega
    simp [h32, h2]

/-- **Theorem (`lsh32_arsh32_sext32_exact`):**
    `arsh64 (x <<< 32) 32 = sext32 (Int32.ofUInt32 x.toUInt32)`, proving both
    `lsh64 d, 32; arsh64 d, 32 -> movsxd d, d` and `mov64 d, s; lsh64 d, 32; arsh64 d, 32 -> movsxd d, s`
    are bit-exact for ALL `x : UInt64`! -/
theorem lsh32_arsh32_sext32_exact (x : UInt64) :
    arsh64 (x <<< 32) 32 = sext32 (Int32.ofUInt32 x.toUInt32) := by
  have hSe : sext32 (Int32.ofUInt32 x.toUInt32) =
      UInt64.ofBitVec (BitVec.signExtend 64 x.toUInt32.toBitVec) := by
    apply UInt64.eq_of_toBitVec_eq
    rfl
  rw [hSe]
  unfold arsh64
  have hSh : ((32 : UInt64) &&& 63).toNat = 32 := by decide
  have hGt : decide ((32 : Nat) > 0) = true := by decide
  have hSub : (64 - 32 : Nat).toUInt64 = (32 : UInt64) := rfl
  simp only [hSh, hGt, Bool.and_true, hSub]
  have hBit63 : ((x <<< 32) &&& 0x8000000000000000).toBitVec.getLsbD 63 = x.toBitVec.getLsbD 31 := by
    simp [UInt64.toBitVec_and, UInt64.toBitVec_shiftLeft]
  have hSignBit : (((x <<< 32) &&& 0x8000000000000000) != 0) = x.toBitVec.getLsbD 31 := by
    cases h31 : x.toBitVec.getLsbD 31 with
    | false =>
      have hZero : ((x <<< 32) &&& 0x8000000000000000) = 0 := by
        apply UInt64.eq_of_toBitVec_eq
        apply BitVec.eq_of_getLsbD_eq
        intro i hi
        by_cases h63 : i = 63
        · subst h63; exact hBit63.trans h31
        · simp only [UInt64.toBitVec_and, UInt64.toBitVec_shiftLeft, UInt64.toBitVec_ofNat,
            BitVec.getLsbD_and, BitVec.getLsbD_zero]
          have hBit : (BitVec.ofNat 64 0x8000000000000000).getLsbD i = false := by
            have hEq : BitVec.ofNat 64 0x8000000000000000 = BitVec.ofNat 64 (2 ^ 63) := rfl
            rw [hEq, BitVec.getLsbD_ofNat]
            have : (2 ^ 63 : Nat).testBit i = false := Nat.testBit_two_pow_of_ne (Ne.symm h63)
            simp [this]
          simp [hBit]
      simp [hZero]
    | true =>
      have hNe : ((x <<< 32) &&& 0x8000000000000000) ≠ 0 := by
        intro hEq
        have hGet := congrArg (fun u : UInt64 => u.toBitVec.getLsbD 63) hEq
        rw [hBit63, h31] at hGet
        simp at hGet
      simp [hNe]
  rw [hSignBit]
  cases h31 : x.toBitVec.getLsbD 31 with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    have h31e : x.toBitVec[31] = false := by simpa [BitVec.getLsbD_eq_getElem] using h31
    apply UInt64.eq_of_toBitVec_eq
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    change (((x.toBitVec <<< (32 : Nat)) >>> (32 : Nat))).getLsbD i =
      (BitVec.signExtend 64 (x.toBitVec.setWidth 32)).getLsbD i
    rw [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_signExtend]
    simp only [hi, decide_true, Bool.true_and]
    by_cases hlt : i < 32
    · have h1 : ¬(32 + i < 32) := by omega
      have h2 : 32 + i < 64 := by omega
      have h3 : 32 + i - 32 = i := by omega
      simp [hlt, h1, h2, h3]
    · have h2 : ¬(32 + i < 64) := by omega
      have hMsb : (x.toBitVec.setWidth 32).msb = false := by
        rw [BitVec.msb_eq_getLsbD_last]
        simpa using h31e
      simp [hlt, h2, hMsb]
  | true =>
    simp only [↓reduceIte]
    have h31e : x.toBitVec[31] = true := by simpa [BitVec.getLsbD_eq_getElem] using h31
    apply UInt64.eq_of_toBitVec_eq
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    change (((x.toBitVec <<< (32 : Nat)) >>> (32 : Nat)) ||| ((BitVec.ofNat 64 0xFFFFFFFFFFFFFFFF) <<< (32 : Nat))).getLsbD i =
      (BitVec.signExtend 64 (x.toBitVec.setWidth 32)).getLsbD i
    rw [BitVec.getLsbD_or, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_shiftLeft,
        BitVec.getLsbD_shiftLeft, BitVec.getLsbD_signExtend]
    simp only [hi, decide_true, Bool.true_and]
    by_cases hlt : i < 32
    · have h1 : ¬(32 + i < 32) := by omega
      have h2 : 32 + i < 64 := by omega
      have h3 : 32 + i - 32 = i := by omega
      simp [hlt, h1, h2, h3]
    · have h2 : ¬(32 + i < 64) := by omega
      have hMask : (BitVec.ofNat 64 0xFFFFFFFFFFFFFFFF).getLsbD (i - 32) = true := by
        have hLt : i - 32 < 64 := by omega
        have : BitVec.ofNat 64 0xFFFFFFFFFFFFFFFF = BitVec.allOnes 64 := rfl
        rw [this, BitVec.getLsbD_allOnes]; simp [hLt]
      have hMsb : (x.toBitVec.setWidth 32).msb = true := by
        rw [BitVec.msb_eq_getLsbD_last]
        simpa using h31e
      simp [hlt, h2, hMask, hMsb]

/-- **Theorem (`lsh48_rsh48_and16_exact`):**
    `((x <<< 48) >>> 48) = (x.toUInt32 &&& 0xFFFF).toUInt64`, proving
    `lsh64 d, 48; rsh64 d, 48 -> and32 d, 0xFFFF` is bit-exact for ALL `x : UInt64`! -/
theorem lsh48_rsh48_and16_exact (x : UInt64) :
    ((x <<< 48) >>> 48) = (x.toUInt32 &&& 0xFFFF).toUInt64 := by
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  change (((x.toBitVec <<< (48 : Nat)) >>> (48 : Nat))).getLsbD i =
    (((x.toBitVec.setWidth 32) &&& (BitVec.ofNat 32 0xFFFF)).setWidth 64).getLsbD i
  simp only [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_shiftLeft,
    BitVec.getLsbD_setWidth, BitVec.getLsbD_and, hi, decide_true, Bool.true_and]
  have hMask : (BitVec.ofNat 32 0xFFFF).getLsbD i = decide (i < 16) := by
    have hEq : BitVec.ofNat 32 0xFFFF = BitVec.ofNat 32 (2 ^ 16 - 1) := rfl
    rw [hEq, BitVec.getLsbD_ofNat, Nat.testBit_two_pow_sub_one]
    by_cases h16 : i < 16
    · have h32 : i < 32 := by omega
      simp [h16, h32]
    · simp [h16]
  by_cases h16 : i < 16
  · have h32 : i < 32 := by omega
    have h1 : ¬(48 + i < 48) := by omega
    have h2 : 48 + i < 64 := by omega
    have h3 : 48 + i - 48 = i := by omega
    simp [hMask, h16, h32, h1, h2, h3]
  · have h2 : ¬(48 + i < 64) := by omega
    simp [hMask, h16, h2]

/-- **Theorem (`lsh56_rsh56_and8_exact`):**
    `((x <<< 56) >>> 56) = (x.toUInt32 &&& 0xFF).toUInt64`, proving
    `lsh64 d, 56; rsh64 d, 56 -> and32 d, 0xFF` is bit-exact for ALL `x : UInt64`! -/
theorem lsh56_rsh56_and8_exact (x : UInt64) :
    ((x <<< 56) >>> 56) = (x.toUInt32 &&& 0xFF).toUInt64 := by
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  change (((x.toBitVec <<< (56 : Nat)) >>> (56 : Nat))).getLsbD i =
    (((x.toBitVec.setWidth 32) &&& (BitVec.ofNat 32 0xFF)).setWidth 64).getLsbD i
  simp only [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_shiftLeft,
    BitVec.getLsbD_setWidth, BitVec.getLsbD_and, hi, decide_true, Bool.true_and]
  have hMask : (BitVec.ofNat 32 0xFF).getLsbD i = decide (i < 8) := by
    have hEq : BitVec.ofNat 32 0xFF = BitVec.ofNat 32 (2 ^ 8 - 1) := rfl
    rw [hEq, BitVec.getLsbD_ofNat, Nat.testBit_two_pow_sub_one]
    by_cases h8 : i < 8
    · have h32 : i < 32 := by omega
      simp [h8, h32]
    · simp [h8]
  by_cases h8 : i < 8
  · have h32 : i < 32 := by omega
    have h1 : ¬(56 + i < 56) := by omega
    have h2 : 56 + i < 64 := by omega
    have h3 : 56 + i - 56 = i := by omega
    simp [hMask, h8, h32, h1, h2, h3]
  · have h2 : ¬(56 + i < 64) := by omega
    simp [hMask, h8, h2]

private theorem sext32_neg_add_eq_sub (x : UInt64) (imm disp : Int32)
    (hDisp : disp.toInt = -imm.toInt) :
    x + sext32 disp = x - sext32 imm := by
  have hNeg : sext32 disp = 0 - sext32 imm := by
    apply UInt64.eq_of_toBitVec_eq
    apply BitVec.eq_of_toNat_eq
    have h1 : (sext32 disp).toBitVec = BitVec.ofInt 64 disp.toInt := by
      simp only [sext32]; rfl
    have h2 : (sext32 imm).toBitVec = BitVec.ofInt 64 imm.toInt := by
      simp only [sext32]; rfl
    have hSub : (0 - sext32 imm).toBitVec = - (sext32 imm).toBitVec := by
      change (0 : BitVec 64) - (sext32 imm).toBitVec = -(sext32 imm).toBitVec
      simp
    rw [hSub, h1, h2, hDisp, BitVec.ofInt_neg]
  rw [hNeg]
  apply UInt64.eq_of_toBitVec_eq
  change x.toBitVec + ((0 : BitVec 64) - (sext32 imm).toBitVec) = x.toBitVec - (sext32 imm).toBitVec
  simp [BitVec.sub_eq_add_neg]

/-- Match 2-instruction V0/V1/V3 sign-extended ALU32 (`add32`/`sub32`/`mul32` → `alu32_x64; movsx64_32`). -/
def matchSextAlu32Pair (ver : Sbpf.Version) (sb : Sbpf.Insn) (x1 x2 : ProdInsn) : Bool :=
  if ver.explicitSignExt then false
  else
    match sb, x2 with
    | .alu32Imm op dst imm, .movsx64_32 d2 s2 =>
      let b32 := (sext32 imm).toUInt32
      match sbpfRegToX64 dst.toNat with
      | none => false
      | some d =>
        d2 == d && s2 == d &&
        match op, x1 with
        | .add, .addImm32 d1 v => d1 == d && v.toUInt32 == b32
        | .sub, .subImm32 d1 v => !ver.swapSubImm && d1 == d && v.toUInt32 == b32
        | .mul, .imulImm32 d1 s1 v => !ver.enablePqr && d1 == d && s1 == d && v.toUInt32 == b32
        | _, _ => false
    | .alu32Reg op dst src, .movsx64_32 d2 s2 =>
      match sbpfRegToX64 dst.toNat, sbpfRegToX64 src.toNat with
      | some d, some s =>
        d2 == d && s2 == d &&
        match op, x1 with
        | .add, .addRR32 d1 s1 => d1 == d && s1 == s
        | .sub, .subRR32 d1 s1 => d1 == d && s1 == s
        | .mul, .imulRR32 d1 s1 => !ver.enablePqr && d1 == d && s1 == s
        | _, _ => false
      | _, _ => false
    | _, _ => false

/-- Executable kernel-verified body validator matching `sbpfInsns` against decoded x86-64 items
    `xItems` from `curOff` to `endOff`. Returns `true` ONLY when every sBPF instruction is
    accounted for with exact semantics AND no other guest register (`r0..r9`), `r15`, or `rbp`
    is ever clobbered! -/
def validatePureAluBody (ver : Sbpf.Version) :
    Nat → Nat → List Sbpf.Insn → List DecItem → Bool
  | curOff, endOff, [], [] => curOff == endOff
  | _, _, [], _ :: _ => false
  | curOff, endOff, sb :: sRest, xItems =>
    let fused3 :=
      match sRest, xItems with
      | sb2 :: sb3 :: sRest3, (off, xi, ilen) :: xRest =>
        off == curOff && matchFused3ShiftExt ver sb sb2 sb3 xi &&
        validatePureAluBody ver (curOff + ilen) endOff sRest3 xRest
      | _, _ => false
    if fused3 then true
    else
      let fused2 :=
        match sRest, xItems with
        | sb2 :: sRest2, (off, xi, ilen) :: xRest =>
          off == curOff && (matchFused2Alu sb sb2 xi || matchFusedShiftExt2 sb sb2 xi) &&
          validatePureAluBody ver (curOff + ilen) endOff sRest2 xRest
        | _, _ => false
      if fused2 then true
      else
        let single1 :=
          match xItems with
          | (off, xi, ilen) :: xRest =>
            off == curOff && matchSingleAlu ver sb xi &&
            validatePureAluBody ver (curOff + ilen) endOff sRest xRest
          | [] => false
        if single1 then true
        else
          let pair2 :=
            match xItems with
            | (off1, x1, len1) :: (off2, x2, len2) :: xRest =>
              off1 == curOff && off2 == curOff + len1 &&
              matchSextAlu32Pair ver sb x1 x2 &&
              validatePureAluBody ver (curOff + len1 + len2) endOff sRest xRest
            | _ => false
          if pair2 then true
          else
            isNoopSbpf ver sb && validatePureAluBody ver curOff endOff sRest xItems

/-- Full block validator for a pure-ALU basic block:
    1. Decodes the CU-check header at `bo` (`mode0`, `mode1`, or `mode2`) and verifies
       `hdr.cuCost == cuCost`.
    2. Decodes `[bo + hdr.headerLen, endOff)` into `bodyItems` with zero `#UD`.
    3. Verifies `validatePureAluBody ver (bo + hdr.headerLen) endOff sbpfInsns bodyItems`. -/
def validatePureAluBlock (ver : Sbpf.Version) (cuCost : Int32) (sbpfInsns : List Sbpf.Insn)
    (code : ByteArray) (bo endOff : Nat) : Bool :=
  match decodeCuHeader code bo with
  | none => false
  | some hdr =>
    if hdr.cuCost != cuCost then false
    else
      let bodyStart := bo + hdr.headerLen
      if bodyStart > endOff || endOff > code.size then false
      else
        match decodeRange code bodyStart endOff with
        | none => false
        | some arr => validatePureAluBody ver bodyStart endOff sbpfInsns arr.toList

-- ============================================================================
-- Bit-Exact Helper Lemmas for Kernel Soundness Proof (0 `sorry`, standard axioms)
-- ============================================================================

private theorem regsRefine_setReg {g : GuestRegs} {st : MachineState}
    {dst : Nat} {d : X64.Reg} {v : UInt64}
    (hRef : RegsRefine g st) (hMap : sbpfRegToX64 dst = some d) :
    RegsRefine (g.set dst v) (st.setReg d v) := by
  intro i r hri
  unfold MachineState.setReg GuestRegs.set
  by_cases hEq : r = d
  · subst hEq
    have hid : i = dst := sbpfRegToX64_injective hri hMap rfl
    subst hid
    simp
  · have hne : i ≠ dst := by
      intro h; subst h; rw [hri] at hMap; cases hMap; exact hEq rfl
    have hBeq : (r == d) = false := beq_eq_false_iff_ne.mpr hEq
    simp [hBeq, hne, hRef i r hri]

private theorem setReg_preserves_r15 {st : MachineState} {dst : Nat} {d : X64.Reg} {v : UInt64}
    (hMap : sbpfRegToX64 dst = some d) :
    (st.setReg d v).regs .r15 = st.regs .r15 := by
  have hBeq : (X64.Reg.r15 == d) = false := beq_eq_false_iff_ne.mpr (Ne.symm (sbpfRegToX64_ne_r15 hMap))
  unfold MachineState.setReg
  dsimp only
  simp [hBeq]

private theorem setReg_preserves_rbp {st : MachineState} {dst : Nat} {d : X64.Reg} {v : UInt64}
    (hMap : sbpfRegToX64 dst = some d) :
    (st.setReg d v).regs .rbp = st.regs .rbp := by
  have hBeq : (X64.Reg.rbp == d) = false := beq_eq_false_iff_ne.mpr (Ne.symm (sbpfRegToX64_ne_rbp hMap))
  unfold MachineState.setReg
  dsimp only
  simp [hBeq]

private theorem xor32_self_zero (x : UInt32) : (x ^^^ x).toUInt64 = 0 := by
  have h : x ^^^ x = 0 := by
    apply UInt32.eq_of_toBitVec_eq
    simp
  rw [h]; rfl

private theorem and32_toUInt64_eq (x : UInt64) (m : UInt32) :
    (x.toUInt32 &&& m).toUInt64 = x &&& m.toUInt64 := by
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_toNat_eq
  simp only [UInt64.toBitVec_and, UInt32.toBitVec_toUInt64, BitVec.toNat_and,
             BitVec.toNat_setWidth, UInt32.toBitVec_and, UInt64.toBitVec_toUInt32]
  have hm : m.toBitVec.toNat < 2 ^ 32 := m.toBitVec.isLt
  have hlt : (x.toBitVec.toNat % 2 ^ 32 &&& m.toBitVec.toNat) < 2 ^ 32 :=
    Nat.lt_of_le_of_lt Nat.and_le_right hm
  have hlt64 : (x.toBitVec.toNat % 2 ^ 32 &&& m.toBitVec.toNat) < 2 ^ 64 := by omega
  have hm64 : m.toBitVec.toNat < 2 ^ 64 := by omega
  rw [Nat.mod_eq_of_lt hlt64, Nat.mod_eq_of_lt hm64]
  have hmod : (x.toBitVec.toNat &&& m.toBitVec.toNat) % 2 ^ 32 =
      (x.toBitVec.toNat % 2 ^ 32 &&& m.toBitVec.toNat % 2 ^ 32) := by
    rw [Nat.and_mod_two_pow]
  have hAndLt : (x.toBitVec.toNat &&& m.toBitVec.toNat) < 2 ^ 32 :=
    Nat.lt_of_le_of_lt Nat.and_le_right hm
  rw [Nat.mod_eq_of_lt hAndLt, Nat.mod_eq_of_lt hm] at hmod
  exact hmod.symm

private theorem zext32_eq_toUInt32_toUInt64 (x : UInt64) :
    (x &&& 0xFFFFFFFF) = x.toUInt32.toUInt64 := by
  have h := and32_toUInt64_eq x 0xFFFFFFFF
  have hff : x.toUInt32 &&& 0xFFFFFFFF = x.toUInt32 := by
    apply UInt32.eq_of_toBitVec_eq
    apply BitVec.eq_of_toNat_eq
    simp only [UInt32.toBitVec_and, BitVec.toNat_and]
    have hx : x.toUInt32.toBitVec.toNat < 2 ^ 32 := x.toUInt32.toBitVec.isLt
    have hpow : (0xFFFFFFFF : UInt32).toBitVec.toNat = 2 ^ 32 - 1 := by decide
    rw [hpow, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hx]
  rw [hff] at h
  exact h.symm

private theorem toUInt64_toUInt32_eq (x : UInt32) : x.toUInt64.toUInt32 = x := by
  apply UInt32.eq_of_toBitVec_eq
  apply BitVec.eq_of_toNat_eq
  simp only [UInt64.toBitVec_toUInt32, UInt32.toBitVec_toUInt64, BitVec.toNat_setWidth]
  have hx : x.toBitVec.toNat < 2 ^ 32 := x.toBitVec.isLt
  have hx64 : x.toBitVec.toNat < 2 ^ 64 := by omega
  rw [Nat.mod_eq_of_lt hx64, Nat.mod_eq_of_lt hx]

private theorem add_zero_u64 (x : UInt64) : x + 0 = x := by
  apply UInt64.eq_of_toBitVec_eq; simp
private theorem sub_zero_u64 (x : UInt64) : x - 0 = x := by
  apply UInt64.eq_of_toBitVec_eq; simp
private theorem or_zero_u64 (x : UInt64) : x ||| 0 = x := by
  apply UInt64.eq_of_toBitVec_eq; simp
private theorem xor_zero_u64 (x : UInt64) : x ^^^ 0 = x := by
  apply UInt64.eq_of_toBitVec_eq; simp
private theorem shl_zero_u64 (x : UInt64) : x <<< 0 = x := by
  apply UInt64.eq_of_toBitVec_eq; simp
private theorem add_self_eq_shl_one_u64 (x : UInt64) : x + x = x <<< 1 := by
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_toNat_eq
  simp [BitVec.toNat_add, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
  omega
private theorem set_self_eq (g : GuestRegs) (idx : Nat) : g.set idx (g idx) = g := by
  funext k; unfold GuestRegs.set; by_cases h : k = idx <;> simp [h]

-- ============================================================================
-- Step-Level Soundness Lemmas
-- ============================================================================

private theorem isNoopSbpf_sound {ver : Sbpf.Version} {sb : Sbpf.Insn} {g : GuestRegs}
    (h : isNoopSbpf ver sb = true) :
    stepPureSbpf ver g sb = some g := by
  unfold isNoopSbpf at h
  cases sb with
  | alu64Reg op d s =>
    cases op <;> simp at h
    rcases h with ⟨hd, rfl⟩
    simp [stepPureSbpf, evalAlu64, hd, set_self_eq]
  | alu64Imm op d imm =>
    cases op <;> simp [isZeroI32] at h
    · rcases h with ⟨hd, hz⟩
      simp [stepPureSbpf, evalAlu64, hd, hz, set_self_eq]
    · rcases h with ⟨⟨hd, hns⟩, hz⟩
      simp [stepPureSbpf, evalAlu64, hd, hns, hz, set_self_eq]
    · rcases h with ⟨hd, hz⟩
      simp [stepPureSbpf, evalAlu64, hd, hz, set_self_eq]
    · rcases h with ⟨hd, hz⟩
      simp [stepPureSbpf, evalAlu64, hd, hz, set_self_eq]
  | _ => simp at h

private theorem matchSingleAlu_sound {ver : Sbpf.Version} {sb : Sbpf.Insn} {xi : ProdInsn}
    {g : GuestRegs} {st : MachineState} {ilen : UInt64}
    (hMatch : matchSingleAlu ver sb xi = true)
    (hRef : RegsRefine g st) :
    ∃ g' st',
      stepPureSbpf ver g sb = some g' ∧
      execProdInsn st ilen xi = .ok st' ∧
      RegsRefine g' st' ∧
      st'.mem = st.mem ∧
      st'.regs .r15 = st.regs .r15 ∧
      st'.regs .rbp = st.regs .rbp ∧
      st'.rip = st.rip + ilen := by
  cases sb with
  | lddw dst imm =>
    unfold matchSingleAlu at hMatch
    cases hMap : sbpfRegToX64 dst.toNat with
    | none => simp [hMap] at hMatch
    | some d =>
      simp only [hMap] at hMatch
      have hLt := sbpfRegToX64_lt_ten hMap
      cases xi <;> simp [beq_iff_eq] at hMatch
      · -- movImm64
        rcases hMatch with ⟨rfl, hv⟩
        refine ⟨g.set dst.toNat imm, _, by simp [stepPureSbpf, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      · -- movImm32
        rcases hMatch with ⟨rfl, hv⟩
        refine ⟨g.set dst.toNat imm, _, by simp [stepPureSbpf, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      · -- xorRR32 d d (imm == 0)
        rcases hMatch with ⟨⟨rfl, rfl⟩, rfl⟩
        refine ⟨g.set dst.toNat 0, _, by simp [stepPureSbpf, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · dsimp only
          rw [xor32_self_zero]
          exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap

  | alu64Imm op dst imm =>
    unfold matchSingleAlu at hMatch
    cases hMap : sbpfRegToX64 dst.toNat with
    | none => simp [hMap] at hMatch
    | some d =>
      simp only [hMap] at hMatch
      have hLt := sbpfRegToX64_lt_ten hMap
      have hGd : st.regs d = g dst.toNat := hRef dst.toNat d hMap
      cases op <;> cases xi <;> simp [beq_iff_eq] at hMatch
      -- add: addImm64
      · rcases hMatch with ⟨rfl, hv⟩
        refine ⟨g.set dst.toNat (g dst.toNat + sext32 imm), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv, hGd]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- add: leaDisp64 d d imm
      · rcases hMatch with ⟨⟨rfl, rfl⟩, hv⟩
        refine ⟨g.set dst.toNat (g dst.toNat + sext32 imm), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv, hGd]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- sub: subImm64 (!swapSubImm)
      · rcases hMatch with ⟨⟨hns, rfl⟩, hv⟩
        refine ⟨g.set dst.toNat (g dst.toNat - sext32 imm), _,
                by simp [stepPureSbpf, evalAlu64, hLt, hns], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv, hGd]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- mul: imulImm64 d d imm
      · rcases hMatch with ⟨⟨rfl, rfl⟩, hv⟩
        refine ⟨g.set dst.toNat (g dst.toNat * sext32 imm), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv, hGd]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- or: orImm64
      · rcases hMatch with ⟨rfl, hv⟩
        refine ⟨g.set dst.toNat (g dst.toNat ||| sext32 imm), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv, hGd]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- and: andImm64
      · rcases hMatch with ⟨rfl, hv⟩
        refine ⟨g.set dst.toNat (g dst.toNat &&& sext32 imm), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv, hGd]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- and: andImm32 (non-neg imm)
      · rcases hMatch with ⟨⟨rfl, hnn⟩, hv⟩
        unfold isNonNegI32 at hnn
        have hEq : imm.toUInt32.toUInt64 = sext32 imm := beq_iff_eq.mp hnn
        refine ⟨g.set dst.toNat (g dst.toNat &&& sext32 imm), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv, and32_toUInt64_eq, hGd, hEq]
          exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- lsh: addRR64 d d (`lsh64 d, 1` peephole!)
      · rcases hMatch with ⟨⟨rfl, rfl⟩, h1⟩
        refine ⟨g.set dst.toNat (g dst.toNat <<< (sext32 imm &&& 63)), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · dsimp only [X64.execInsn]; rw [hGd, h1, add_self_eq_shl_one_u64]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- lsh: shlImm64
      · rcases hMatch with ⟨rfl, hsh⟩
        refine ⟨g.set dst.toNat (g dst.toNat <<< (sext32 imm &&& 63)), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hGd, hsh]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- rsh: shrImm64
      · rcases hMatch with ⟨rfl, hsh⟩
        refine ⟨g.set dst.toNat (g dst.toNat >>> (sext32 imm &&& 63)), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hGd, hsh]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- neg: neg64
      · subst hMatch
        refine ⟨g.set dst.toNat (0 - g dst.toNat), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hGd]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- xor: xorImm64
      · rcases hMatch with ⟨rfl, hv⟩
        refine ⟨g.set dst.toNat (g dst.toNat ^^^ sext32 imm), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv, hGd]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- mov: movImm64
      · rcases hMatch with ⟨rfl, hv⟩
        refine ⟨g.set dst.toNat (sext32 imm), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- mov: movImm32 (non-neg imm)
      · rcases hMatch with ⟨⟨rfl, hnn⟩, hv⟩
        unfold isNonNegI32 at hnn
        have hEq : imm.toUInt32.toUInt64 = sext32 imm := beq_iff_eq.mp hnn
        refine ⟨g.set dst.toNat (sext32 imm), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv, hEq]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- mov: xorRR32 d d (imm == 0)
      · rcases hMatch with ⟨⟨rfl, rfl⟩, hz⟩
        unfold isZeroI32 at hz
        have hEq : sext32 imm = 0 := beq_iff_eq.mp hz
        refine ⟨g.set dst.toNat (sext32 imm), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [xor32_self_zero, hEq]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- arsh: sarImm64
      · rename_i sh
        rcases hMatch with ⟨rfl, hsh⟩
        refine ⟨g.set dst.toNat (arsh64 (g dst.toNat) (sext32 imm)), _,
                by simp [stepPureSbpf, evalAlu64, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · simp only [arsh64, hGd]
          have hsh' : (sext32 imm &&& 63).toNat = (sh &&& 63).toNat := hsh.symm
          rw [hsh']
          exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap

  | alu64Reg op dst src =>
    unfold matchSingleAlu at hMatch
    cases hMapD : sbpfRegToX64 dst.toNat with
    | none => simp [hMapD] at hMatch
    | some d =>
      cases hMapS : sbpfRegToX64 src.toNat with
      | none => simp [hMapD, hMapS] at hMatch
      | some s =>
        simp only [hMapD, hMapS] at hMatch
        have hLtD := sbpfRegToX64_lt_ten hMapD
        have hLtS := sbpfRegToX64_lt_ten hMapS
        have hGd : st.regs d = g dst.toNat := hRef dst.toNat d hMapD
        have hGs : st.regs s = g src.toNat := hRef src.toNat s hMapS
        cases op <;> cases xi <;> simp [beq_iff_eq] at hMatch
        · rcases hMatch with ⟨rfl, rfl⟩
          refine ⟨g.set dst.toNat (g dst.toNat + g src.toNat), _,
                  by simp [stepPureSbpf, evalAlu64, hLtD, hLtS], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · dsimp only [X64.execInsn]; rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        · rcases hMatch with ⟨rfl, rfl⟩
          refine ⟨g.set dst.toNat (g dst.toNat - g src.toNat), _,
                  by simp [stepPureSbpf, evalAlu64, hLtD, hLtS], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · dsimp only [X64.execInsn]; rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        · rcases hMatch with ⟨rfl, rfl⟩
          refine ⟨g.set dst.toNat (g dst.toNat * g src.toNat), _,
                  by simp [stepPureSbpf, evalAlu64, hLtD, hLtS], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        · rcases hMatch with ⟨rfl, rfl⟩
          refine ⟨g.set dst.toNat (g dst.toNat ||| g src.toNat), _,
                  by simp [stepPureSbpf, evalAlu64, hLtD, hLtS], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · dsimp only [X64.execInsn]; rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        · rcases hMatch with ⟨rfl, rfl⟩
          refine ⟨g.set dst.toNat (g dst.toNat &&& g src.toNat), _,
                  by simp [stepPureSbpf, evalAlu64, hLtD, hLtS], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · dsimp only [X64.execInsn]; rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        · rcases hMatch with ⟨rfl, rfl⟩
          refine ⟨g.set dst.toNat (g dst.toNat ^^^ g src.toNat), _,
                  by simp [stepPureSbpf, evalAlu64, hLtD, hLtS], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · dsimp only [X64.execInsn]; rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        · rcases hMatch with ⟨rfl, rfl⟩
          refine ⟨g.set dst.toNat (g src.toNat), _,
                  by simp [stepPureSbpf, evalAlu64, hLtD, hLtS], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · rw [hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD

  | alu32Imm op dst imm =>
    unfold matchSingleAlu at hMatch
    cases hMap : sbpfRegToX64 dst.toNat with
    | none => simp [hMap] at hMatch
    | some d =>
      simp only [hMap] at hMatch
      have hLt := sbpfRegToX64_lt_ten hMap
      have hGd : st.regs d = g dst.toNat := hRef dst.toNat d hMap
      cases op <;> cases xi <;> simp [beq_iff_eq] at hMatch
      -- add: addImm32 (explicitSignExt)
      · rcases hMatch with ⟨⟨hExt, rfl⟩, hv⟩
        refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 + (sext32 imm).toUInt32).toUInt64, _,
                by simp [stepPureSbpf, evalAlu32, hLt, hExt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · dsimp only [X64.execInsn]; rw [hGd, hv]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- sub: subImm32 (explicitSignExt && !swapSubImm)
      · rcases hMatch with ⟨⟨⟨hExt, hns⟩, rfl⟩, hv⟩
        refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 - (sext32 imm).toUInt32).toUInt64, _,
                by simp [stepPureSbpf, evalAlu32, hLt, hExt, hns], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · dsimp only [X64.execInsn]; rw [hGd, hv]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- mul: imulImm32 (enablePqr || explicitSignExt)
      · rcases hMatch with ⟨⟨⟨hCond, rfl⟩, rfl⟩, hv⟩
        have hStep : stepPureSbpf ver g (.alu32Imm .mul dst imm) =
            some (g.set dst.toNat ((g dst.toNat).toUInt32 * (sext32 imm).toUInt32).toUInt64) := by
          rcases hCond with hPqr | hExt
          · simp [stepPureSbpf, evalAlu32, hLt, hPqr]
          · cases hP : ver.enablePqr <;> simp [stepPureSbpf, evalAlu32, hLt, hP, hExt]
        refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 * (sext32 imm).toUInt32).toUInt64, _,
                hStep, rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hGd, hv]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- or: orImm32 (always zero-extends!)
      · rcases hMatch with ⟨rfl, hv⟩
        refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 ||| (sext32 imm).toUInt32).toUInt64, _,
                by simp [stepPureSbpf, evalAlu32, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · dsimp only [X64.execInsn]; rw [hGd, hv]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- and: andImm32 (always zero-extends!)
      · rcases hMatch with ⟨rfl, hv⟩
        refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 &&& (sext32 imm).toUInt32).toUInt64, _,
                by simp [stepPureSbpf, evalAlu32, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · dsimp only [X64.execInsn]; rw [hGd, hv]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- lsh: shlImm32 (always zero-extends!)
      · rcases hMatch with ⟨rfl, hsh⟩
        refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 <<< ((sext32 imm).toUInt32 &&& 31)).toUInt64, _,
                by simp [stepPureSbpf, evalAlu32, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hGd, hsh]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- rsh: shrImm32 (always zero-extends!)
      · rcases hMatch with ⟨rfl, hsh⟩
        refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 >>> ((sext32 imm).toUInt32 &&& 31)).toUInt64, _,
                by simp [stepPureSbpf, evalAlu32, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hGd, hsh]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- neg: neg32 (always zero-extends!)
      · subst hMatch
        refine ⟨g.set dst.toNat (0 - (g dst.toNat).toUInt32).toUInt64, _,
                by simp [stepPureSbpf, evalAlu32, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hGd]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- xor: xorImm32 (always zero-extends!)
      · rcases hMatch with ⟨rfl, hv⟩
        refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 ^^^ (sext32 imm).toUInt32).toUInt64, _,
                by simp [stepPureSbpf, evalAlu32, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · dsimp only [X64.execInsn]; rw [hGd, hv]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- mov: movImm32 (always zero-extends!)
      · rcases hMatch with ⟨rfl, hv⟩
        refine ⟨g.set dst.toNat (sext32 imm).toUInt32.toUInt64, _,
                by simp [stepPureSbpf, evalAlu32, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [hv]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- mov: xorRR32 d d (b32 == 0)
      · rcases hMatch with ⟨⟨rfl, rfl⟩, hz⟩
        refine ⟨g.set dst.toNat 0, _,
                by simp [stepPureSbpf, evalAlu32, hLt, hz], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · rw [xor32_self_zero]; exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap
      -- arsh: sarImm32 (always zero-extends!)
      · rename_i sh
        rcases hMatch with ⟨rfl, hsh⟩
        refine ⟨g.set dst.toNat (arsh32 (g dst.toNat) (sext32 imm)), _,
                by simp [stepPureSbpf, evalAlu32, hLt], rfl, ?_, rfl, ?_, ?_, rfl⟩
        · simp only [arsh32, hGd]
          have hsh' : (sext32 imm &&& 31).toNat = (sh &&& 31).toNat := hsh.symm
          rw [hsh']
          exact regsRefine_setReg hRef hMap
        · exact setReg_preserves_r15 hMap
        · exact setReg_preserves_rbp hMap

  | alu32Reg op dst src =>
    unfold matchSingleAlu at hMatch
    cases hMapD : sbpfRegToX64 dst.toNat with
    | none => simp [hMapD] at hMatch
    | some d =>
      cases hMapS : sbpfRegToX64 src.toNat with
      | none => simp [hMapD, hMapS] at hMatch
      | some s =>
        simp only [hMapD, hMapS] at hMatch
        have hLtD := sbpfRegToX64_lt_ten hMapD
        have hLtS := sbpfRegToX64_lt_ten hMapS
        have hGd : st.regs d = g dst.toNat := hRef dst.toNat d hMapD
        have hGs : st.regs s = g src.toNat := hRef src.toNat s hMapS
        cases op <;> cases xi <;> simp [beq_iff_eq] at hMatch
        · rcases hMatch with ⟨⟨hExt, rfl⟩, rfl⟩
          refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 + (g src.toNat).toUInt32).toUInt64, _,
                  by simp [stepPureSbpf, evalAlu32, hLtD, hLtS, hExt], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · dsimp only [X64.execInsn]; rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        · rcases hMatch with ⟨⟨hExt, rfl⟩, rfl⟩
          refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 - (g src.toNat).toUInt32).toUInt64, _,
                  by simp [stepPureSbpf, evalAlu32, hLtD, hLtS, hExt], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · dsimp only [X64.execInsn]; rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        · rcases hMatch with ⟨⟨hCond, rfl⟩, rfl⟩
          have hStep : stepPureSbpf ver g (.alu32Reg .mul dst src) =
              some (g.set dst.toNat ((g dst.toNat).toUInt32 * (g src.toNat).toUInt32).toUInt64) := by
            rcases hCond with hPqr | hExt
            · simp [stepPureSbpf, evalAlu32, hLtD, hLtS, hPqr]
            · cases hP : ver.enablePqr <;> simp [stepPureSbpf, evalAlu32, hLtD, hLtS, hP, hExt]
          refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 * (g src.toNat).toUInt32).toUInt64, _,
                  hStep, rfl, ?_, rfl, ?_, ?_, rfl⟩
          · rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        · rcases hMatch with ⟨rfl, rfl⟩
          refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 ||| (g src.toNat).toUInt32).toUInt64, _,
                  by simp [stepPureSbpf, evalAlu32, hLtD, hLtS], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · dsimp only [X64.execInsn]; rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        · rcases hMatch with ⟨rfl, rfl⟩
          refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 &&& (g src.toNat).toUInt32).toUInt64, _,
                  by simp [stepPureSbpf, evalAlu32, hLtD, hLtS], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · dsimp only [X64.execInsn]; rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        · rcases hMatch with ⟨rfl, rfl⟩
          refine ⟨g.set dst.toNat ((g dst.toNat).toUInt32 ^^^ (g src.toNat).toUInt32).toUInt64, _,
                  by simp [stepPureSbpf, evalAlu32, hLtD, hLtS], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · dsimp only [X64.execInsn]; rw [hGd, hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        -- mov32 reg: movRR32 (!explicitSignExt -> zero-extends!)
        · rcases hMatch with ⟨⟨hNoExt, rfl⟩, rfl⟩
          refine ⟨g.set dst.toNat (g src.toNat).toUInt32.toUInt64, _,
                  by simp [stepPureSbpf, evalAlu32, hLtD, hLtS, hNoExt], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · rw [hGs, zext32_eq_toUInt32_toUInt64]
            exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
        -- mov32 reg: movsx64_32 (explicitSignExt -> sign-extends!)
        · rcases hMatch with ⟨⟨hExt, rfl⟩, rfl⟩
          refine ⟨g.set dst.toNat (sext32 (Int32.ofUInt32 (g src.toNat).toUInt32)), _,
                  by simp [stepPureSbpf, evalAlu32, hLtD, hLtS, hExt, sext32, sext32To64], rfl, ?_, rfl, ?_, ?_, rfl⟩
          · rw [hGs]; exact regsRefine_setReg hRef hMapD
          · exact setReg_preserves_r15 hMapD
          · exact setReg_preserves_rbp hMapD
  | _ => simp [matchSingleAlu] at hMatch

private theorem matchFused2Alu_sound {ver : Sbpf.Version} {sb1 sb2 : Sbpf.Insn} {xi : ProdInsn}
    {g : GuestRegs} {st : MachineState} {ilen : UInt64}
    (hMatch : matchFused2Alu sb1 sb2 xi = true)
    (hRef : RegsRefine g st) :
    ∃ g1 g2 st',
      stepPureSbpf ver g sb1 = some g1 ∧
      stepPureSbpf ver g1 sb2 = some g2 ∧
      execProdInsn st ilen xi = .ok st' ∧
      RegsRefine g2 st' ∧
      st'.mem = st.mem ∧
      st'.regs .r15 = st.regs .r15 ∧
      st'.regs .rbp = st.regs .rbp ∧
      st'.rip = st.rip + ilen := by
  unfold matchFused2Alu at hMatch
  cases sb1 with
  | alu64Reg op1 d1 s1 =>
    cases op1 with
    | mov =>
      cases sb2 with
      | alu64Imm op2 d2 imm =>
        cases op2 with
        | add =>
          cases xi with
          | leaDisp64 xd xs xv =>
            simp only [Bool.and_eq_true, beq_iff_eq, checkReg] at hMatch
            rcases hMatch with ⟨⟨⟨rfl, hMapD⟩, hMapS⟩, hv⟩
            have hLtD := sbpfRegToX64_lt_ten hMapD
            have hLtS := sbpfRegToX64_lt_ten hMapS
            have hGs : st.regs xs = g s1.toNat := hRef s1.toNat xs hMapS
            let g1 := g.set d1.toNat (g s1.toNat)
            let g2 := g1.set d1.toNat (g1 d1.toNat + sext32 imm)
            have hg2Eq : g2 = g.set d1.toNat (g s1.toNat + sext32 imm) := by
              funext k
              simp only [g2, g1, GuestRegs.set]
              by_cases hk : k = d1.toNat <;> simp [hk]
            refine ⟨g1, g2, _, by simp [stepPureSbpf, evalAlu64, hLtD, hLtS, g1],
                    by simp [stepPureSbpf, evalAlu64, hLtD, g2], rfl, ?_, rfl, ?_, ?_, rfl⟩
            · rw [hg2Eq, hv, hGs]; exact regsRefine_setReg hRef hMapD
            · exact setReg_preserves_r15 hMapD
            · exact setReg_preserves_rbp hMapD
          | _ => cases hMatch
        | mul =>
          cases xi with
          | imulImm64 xd xs xv =>
            simp only [Bool.and_eq_true, beq_iff_eq, checkReg] at hMatch
            rcases hMatch with ⟨⟨⟨rfl, hMapD⟩, hMapS⟩, hv⟩
            have hLtD := sbpfRegToX64_lt_ten hMapD
            have hLtS := sbpfRegToX64_lt_ten hMapS
            have hGs : st.regs xs = g s1.toNat := hRef s1.toNat xs hMapS
            let g1 := g.set d1.toNat (g s1.toNat)
            let g2 := g1.set d1.toNat (g1 d1.toNat * sext32 imm)
            have hg2Eq : g2 = g.set d1.toNat (g s1.toNat * sext32 imm) := by
              funext k
              simp only [g2, g1, GuestRegs.set]
              by_cases hk : k = d1.toNat <;> simp [hk]
            refine ⟨g1, g2, _, by simp [stepPureSbpf, evalAlu64, hLtD, hLtS, g1],
                    by simp [stepPureSbpf, evalAlu64, hLtD, g2], rfl, ?_, rfl, ?_, ?_, rfl⟩
            · rw [hg2Eq, hv, hGs]; exact regsRefine_setReg hRef hMapD
            · exact setReg_preserves_r15 hMapD
            · exact setReg_preserves_rbp hMapD
          | leaSib64 xd xs xt sc disp =>
            simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, checkReg] at hMatch
            rcases hMatch with ⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hMapD⟩, hMapS⟩, hCase⟩
            have hLtD := sbpfRegToX64_lt_ten hMapD
            have hLtS := sbpfRegToX64_lt_ten hMapS
            have hGs : st.regs xs = g s1.toNat := hRef s1.toNat xs hMapS
            let g1 := g.set d1.toNat (g s1.toNat)
            let g2 := g1.set d1.toNat (g1 d1.toNat * sext32 imm)
            have hg2Eq : g2 = g.set d1.toNat (g s1.toNat * sext32 imm) := by
              funext k
              simp only [g2, g1, GuestRegs.set]
              by_cases hk : k = d1.toNat <;> simp [hk]
            have hMulEq : g s1.toNat + (g s1.toNat <<< (sc &&& 3).toUInt64) + 0 = g s1.toNat * sext32 imm := by
              have hBase : ∀ (x : UInt64) (sh : Nat) (k : Nat),
                  sh < 4 → k = 1 + 2 ^ sh →
                  x + (x <<< UInt64.ofNat sh) + 0 = x * UInt64.ofNat k := by
                intro x sh k hsh hk
                rw [add_zero_u64]
                apply UInt64.eq_of_toBitVec_eq
                apply BitVec.eq_of_toNat_eq
                have hShMod : ((UInt64.ofNat sh).toBitVec % 64).toNat = sh := by
                  show (sh % 2 ^ 64) % 64 = sh; omega
                have hShVal : (x <<< UInt64.ofNat sh).toNat = (x.toNat * 2 ^ sh) % 2 ^ 64 := by
                  show ((x.toBitVec <<< ((UInt64.ofNat sh).toBitVec % 64).toNat).toNat) = _
                  rw [hShMod, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
                  rfl
                show (x.toNat + (x <<< UInt64.ofNat sh).toNat) % 2 ^ 64 =
                     (x.toNat * (k % 2 ^ 64)) % 2 ^ 64
                rw [hShVal, Nat.add_mod_mod]
                have hkLt : k < 2 ^ 64 := by
                  have : 2 ^ sh ≤ 8 := by
                    match sh with | 0 | 1 | 2 | 3 => decide
                  omega
                rw [Nat.mod_eq_of_lt hkLt, hk, Nat.mul_add, Nat.mul_one]
              rcases hCase with (((⟨rfl, rfl⟩ | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩) | ⟨rfl, rfl⟩)
              · exact hBase (g s1.toNat) 0 2 (by omega) (by decide)
              · exact hBase (g s1.toNat) 1 3 (by omega) (by decide)
              · exact hBase (g s1.toNat) 2 5 (by omega) (by decide)
              · exact hBase (g s1.toNat) 3 9 (by omega) (by decide)
            refine ⟨g1, g2, _, by simp [stepPureSbpf, evalAlu64, hLtD, hLtS, g1],
                    by simp [stepPureSbpf, evalAlu64, hLtD, g2], rfl, ?_, rfl, ?_, ?_, rfl⟩
            · simp only [hg2Eq, hGs]
              change RegsRefine (g.set d1.toNat (g s1.toNat * sext32 imm))
                { (st.setReg xd (g s1.toNat + (g s1.toNat <<< (sc &&& 3).toUInt64) + 0)) with rip := st.rip + ilen }
              rw [hMulEq]
              exact regsRefine_setReg hRef hMapD
            · exact setReg_preserves_r15 hMapD
            · exact setReg_preserves_rbp hMapD
          | _ => cases hMatch
        | lsh =>
          cases xi with
          | leaSib64 xd xs xt sc disp =>
            simp only [Bool.and_eq_true, beq_iff_eq, checkReg] at hMatch
            rcases hMatch with ⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, hMapD⟩, hMapS⟩, hSh1⟩
            have hLtD := sbpfRegToX64_lt_ten hMapD
            have hLtS := sbpfRegToX64_lt_ten hMapS
            have hGs : st.regs xs = g s1.toNat := hRef s1.toNat xs hMapS
            let g1 := g.set d1.toNat (g s1.toNat)
            let g2 := g1.set d1.toNat (g1 d1.toNat <<< (sext32 imm &&& 63))
            have hg2Eq : g2 = g.set d1.toNat (g s1.toNat <<< 1) := by
              funext k
              simp only [g2, g1, GuestRegs.set, hSh1]
              by_cases hk : k = d1.toNat <;> simp [hk]
            refine ⟨g1, g2, _, by simp [stepPureSbpf, evalAlu64, hLtD, hLtS, g1],
                    by simp [stepPureSbpf, evalAlu64, hLtD, g2], rfl, ?_, rfl, ?_, ?_, rfl⟩
            · simp only [hg2Eq, hGs]
              change RegsRefine (g.set d1.toNat (g s1.toNat <<< 1))
                { (st.setReg xd (g s1.toNat + (g s1.toNat <<< 0) + 0)) with rip := st.rip + ilen }
              rw [shl_zero_u64, add_zero_u64, add_self_eq_shl_one_u64]
              exact regsRefine_setReg hRef hMapD
            · exact setReg_preserves_r15 hMapD
            · exact setReg_preserves_rbp hMapD
          | imulImm64 xd xs xv =>
            simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, checkReg] at hMatch
            rcases hMatch with ⟨⟨⟨rfl, hMapD⟩, hMapS⟩, hCase⟩
            have hLtD := sbpfRegToX64_lt_ten hMapD
            have hLtS := sbpfRegToX64_lt_ten hMapS
            have hGs : st.regs xs = g s1.toNat := hRef s1.toNat xs hMapS
            let g1 := g.set d1.toNat (g s1.toNat)
            let g2 := g1.set d1.toNat (g1 d1.toNat <<< (sext32 imm &&& 63))
            have hMulSh : ∀ (x : UInt64) (sh : Nat) (k : Nat),
                sh < 4 → k = 2 ^ sh → x * UInt64.ofNat k = x <<< UInt64.ofNat sh := by
              intro x sh k hsh hk
              apply UInt64.eq_of_toBitVec_eq
              apply BitVec.eq_of_toNat_eq
              have hShMod : ((UInt64.ofNat sh).toBitVec % 64).toNat = sh := by
                show (sh % 2 ^ 64) % 64 = sh; omega
              have hShVal : (x <<< UInt64.ofNat sh).toNat = (x.toNat * 2 ^ sh) % 2 ^ 64 := by
                show ((x.toBitVec <<< ((UInt64.ofNat sh).toBitVec % 64).toNat).toNat) = _
                rw [hShMod, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
                rfl
              have hkLt : k < 2 ^ 64 := by
                have : 2 ^ sh ≤ 8 := by
                  match sh with | 0 | 1 | 2 | 3 => decide
                omega
              show (x.toNat * (k % 2 ^ 64)) % 2 ^ 64 = (x <<< UInt64.ofNat sh).toNat
              rw [hShVal, Nat.mod_eq_of_lt hkLt, hk]
            have hEqVal : g s1.toNat * sext32 xv = g s1.toNat <<< (sext32 imm &&& 63) := by
              rcases hCase with ⟨hSh2, rfl⟩ | ⟨hSh3, rfl⟩
              · rw [hSh2]; exact hMulSh (g s1.toNat) 2 4 (by omega) (by decide)
              · rw [hSh3]; exact hMulSh (g s1.toNat) 3 8 (by omega) (by decide)
            have hg2Eq : g2 = g.set d1.toNat (g s1.toNat <<< (sext32 imm &&& 63)) := by
              funext k
              simp only [g2, g1, GuestRegs.set]
              by_cases hk : k = d1.toNat <;> simp [hk]
            refine ⟨g1, g2, _, by simp [stepPureSbpf, evalAlu64, hLtD, hLtS, g1],
                    by simp [stepPureSbpf, evalAlu64, hLtD, g2], rfl, ?_, rfl, ?_, ?_, rfl⟩
            · simp only [hg2Eq, hGs]
              change RegsRefine (g.set d1.toNat (g s1.toNat <<< (sext32 imm &&& 63)))
                { (st.setReg xd (g s1.toNat * sext32 xv)) with rip := st.rip + ilen }
              rw [hEqVal]
              exact regsRefine_setReg hRef hMapD
            · exact setReg_preserves_r15 hMapD
            · exact setReg_preserves_rbp hMapD
          | _ => cases hMatch
        | _ => cases hMatch
      | alu64Reg op2 d2 t2 =>
        cases op2 with
        | add =>
          cases xi with
          | leaSib64 xd xs xt sc disp =>
            simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, checkReg] at hMatch
            rcases hMatch with ⟨⟨⟨⟨⟨⟨rfl, hne⟩, rfl⟩, rfl⟩, hMapD⟩, hMapS⟩, hMapT⟩
            have hLtD := sbpfRegToX64_lt_ten hMapD
            have hLtS := sbpfRegToX64_lt_ten hMapS
            have hLtT := sbpfRegToX64_lt_ten hMapT
            have hGs : st.regs xs = g s1.toNat := hRef s1.toNat xs hMapS
            have hGt : st.regs xt = g t2.toNat := hRef t2.toNat xt hMapT
            have hNeNat : t2.toNat ≠ d1.toNat := by
              intro heq; apply hne
              exact UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq heq.symm)
            let g1 := g.set d1.toNat (g s1.toNat)
            let g2 := g1.set d1.toNat (g1 d1.toNat + g1 t2.toNat)
            have hg2Eq : g2 = g.set d1.toNat (g s1.toNat + g t2.toNat) := by
              funext k
              simp only [g2, g1, GuestRegs.set, hNeNat, ↓reduceIte]
              by_cases hk : k = d1.toNat <;> simp [hk]
            refine ⟨g1, g2, _, by simp [stepPureSbpf, evalAlu64, hLtD, hLtS, g1],
                    by simp [stepPureSbpf, evalAlu64, hLtD, hLtT, g2], rfl, ?_, rfl, ?_, ?_, rfl⟩
            · simp only [hg2Eq, hGs, hGt]
              change RegsRefine (g.set d1.toNat (g s1.toNat + g t2.toNat))
                { (st.setReg xd (g s1.toNat + (g t2.toNat <<< 0) + 0)) with rip := st.rip + ilen }
              rw [shl_zero_u64, add_zero_u64]
              exact regsRefine_setReg hRef hMapD
            · exact setReg_preserves_r15 hMapD
            · exact setReg_preserves_rbp hMapD
          | _ => cases hMatch
        | _ => cases hMatch
      | _ => cases hMatch
    | _ => cases hMatch
  | _ => cases hMatch

private theorem matchFusedShiftExt2_sound {ver : Sbpf.Version} {sb1 sb2 : Sbpf.Insn}
    {xi : ProdInsn} {g : GuestRegs} {st : MachineState} {ilen : UInt64}
    (hMatch : matchFusedShiftExt2 sb1 sb2 xi = true)
    (hRef : RegsRefine g st) :
    ∃ g1 g2 st',
      stepPureSbpf ver g sb1 = some g1 ∧
      stepPureSbpf ver g1 sb2 = some g2 ∧
      execProdInsn st ilen xi = .ok st' ∧
      RegsRefine g2 st' ∧
      st'.mem = st.mem ∧
      st'.regs .r15 = st.regs .r15 ∧
      st'.regs .rbp = st.regs .rbp ∧
      st'.rip = st.rip + ilen := by
  unfold matchFusedShiftExt2 at hMatch
  cases sb1 with
  | alu64Imm op1 d1 imm1 =>
    cases op1 with
    | lsh =>
      cases sb2 with
      | alu64Imm op2 d2 imm2 =>
        cases op2 with
        | rsh =>
          cases xi with
          | movRR32 xd xs =>
            simp only [Bool.and_eq_true, beq_iff_eq, checkReg] at hMatch
            rcases hMatch with ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hMapD⟩, rfl⟩
            have hLtD := sbpfRegToX64_lt_ten hMapD
            have hGd : st.regs xs = g d1.toNat := hRef d1.toNat xs hMapD
            have hSh32 : sext32 (32 : Int32) &&& 63 = (32 : UInt64) := by decide
            let g1 := g.set d1.toNat (g d1.toNat <<< 32)
            let g2 := g1.set d1.toNat (g1 d1.toNat >>> 32)
            have hg2Eq : g2 = g.set d1.toNat ((g d1.toNat <<< 32) >>> 32) := by
              funext k; simp only [g2, g1, GuestRegs.set]; by_cases hk : k = d1.toNat <;> simp [hk]
            refine ⟨g1, g2, _,
              by simp [stepPureSbpf, evalAlu64, hLtD, hSh32, g1],
              by simp [stepPureSbpf, evalAlu64, hLtD, hSh32, g2],
              rfl, ?_, rfl, ?_, ?_, rfl⟩
            · simp only [hg2Eq, hGd, lsh32_rsh32_zext32_exact, and_u32max_eq_toUInt32_toUInt64]
              exact regsRefine_setReg hRef hMapD
            · exact setReg_preserves_r15 hMapD
            · exact setReg_preserves_rbp hMapD
          | andImm32 xd v =>
            simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, checkReg] at hMatch
            rcases hMatch with ⟨⟨hCase, rfl⟩, hMapD⟩
            have hLtD := sbpfRegToX64_lt_ten hMapD
            have hGd : st.regs xd = g d1.toNat := hRef d1.toNat xd hMapD
            rcases hCase with ⟨⟨rfl, rfl⟩, rfl⟩ | ⟨⟨rfl, rfl⟩, rfl⟩
            · have hSh48 : sext32 (48 : Int32) &&& 63 = (48 : UInt64) := by decide
              let g1 := g.set d1.toNat (g d1.toNat <<< 48)
              let g2 := g1.set d1.toNat (g1 d1.toNat >>> 48)
              have hg2Eq : g2 = g.set d1.toNat ((g d1.toNat <<< 48) >>> 48) := by
                funext k; simp only [g2, g1, GuestRegs.set]; by_cases hk : k = d1.toNat <;> simp [hk]
              refine ⟨g1, g2, _,
                by simp [stepPureSbpf, evalAlu64, hLtD, hSh48, g1],
                by simp [stepPureSbpf, evalAlu64, hLtD, hSh48, g2],
                rfl, ?_, rfl, ?_, ?_, rfl⟩
              · simp only [hg2Eq, hGd, lsh48_rsh48_and16_exact]
                exact regsRefine_setReg hRef hMapD
              · exact setReg_preserves_r15 hMapD
              · exact setReg_preserves_rbp hMapD
            · have hSh56 : sext32 (56 : Int32) &&& 63 = (56 : UInt64) := by decide
              let g1 := g.set d1.toNat (g d1.toNat <<< 56)
              let g2 := g1.set d1.toNat (g1 d1.toNat >>> 56)
              have hg2Eq : g2 = g.set d1.toNat ((g d1.toNat <<< 56) >>> 56) := by
                funext k; simp only [g2, g1, GuestRegs.set]; by_cases hk : k = d1.toNat <;> simp [hk]
              refine ⟨g1, g2, _,
                by simp [stepPureSbpf, evalAlu64, hLtD, hSh56, g1],
                by simp [stepPureSbpf, evalAlu64, hLtD, hSh56, g2],
                rfl, ?_, rfl, ?_, ?_, rfl⟩
              · simp only [hg2Eq, hGd, lsh56_rsh56_and8_exact]
                exact regsRefine_setReg hRef hMapD
              · exact setReg_preserves_r15 hMapD
              · exact setReg_preserves_rbp hMapD
          | _ => cases hMatch
        | arsh =>
          cases xi with
          | movsx64_32 xd xs =>
            simp only [Bool.and_eq_true, beq_iff_eq, checkReg] at hMatch
            rcases hMatch with ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hMapD⟩, rfl⟩
            have hLtD := sbpfRegToX64_lt_ten hMapD
            have hGd : st.regs xs = g d1.toNat := hRef d1.toNat xs hMapD
            have hSh32 : sext32 (32 : Int32) &&& 63 = (32 : UInt64) := by decide
            have hSext32 : sext32 (32 : Int32) = (32 : UInt64) := by decide
            let g1 := g.set d1.toNat (g d1.toNat <<< 32)
            let g2 := g1.set d1.toNat (arsh64 (g1 d1.toNat) 32)
            have hg2Eq : g2 = g.set d1.toNat (arsh64 (g d1.toNat <<< 32) 32) := by
              funext k; simp only [g2, g1, GuestRegs.set]; by_cases hk : k = d1.toNat <;> simp [hk]
            refine ⟨g1, g2, _,
              by simp [stepPureSbpf, evalAlu64, hLtD, hSh32, g1],
              by simp [stepPureSbpf, evalAlu64, hLtD, hSext32, g2],
              rfl, ?_, rfl, ?_, ?_, rfl⟩
            · simp only [hg2Eq, hGd, lsh32_arsh32_sext32_exact, sext32]
              exact regsRefine_setReg hRef hMapD
            · exact setReg_preserves_r15 hMapD
            · exact setReg_preserves_rbp hMapD
          | _ => cases hMatch
        | _ => cases hMatch
      | _ => cases hMatch
    | _ => cases hMatch
  | _ => cases hMatch

private theorem matchFused3ShiftExt_sound {ver : Sbpf.Version} {sb1 sb2 sb3 : Sbpf.Insn}
    {xi : ProdInsn} {g : GuestRegs} {st : MachineState} {ilen : UInt64}
    (hMatch : matchFused3ShiftExt ver sb1 sb2 sb3 xi = true)
    (hRef : RegsRefine g st) :
    ∃ g1 g2 g3 st',
      stepPureSbpf ver g sb1 = some g1 ∧
      stepPureSbpf ver g1 sb2 = some g2 ∧
      stepPureSbpf ver g2 sb3 = some g3 ∧
      execProdInsn st ilen xi = .ok st' ∧
      RegsRefine g3 st' ∧
      st'.mem = st.mem ∧
      st'.regs .r15 = st.regs .r15 ∧
      st'.regs .rbp = st.regs .rbp ∧
      st'.rip = st.rip + ilen := by
  unfold matchFused3ShiftExt at hMatch
  cases sb1 with
  | alu64Reg op1 d1 s1 =>
    cases op1 with
    | mov =>
      cases sb2 with
      | alu64Imm op2 d2 imm1 =>
        cases op2 with
        | lsh =>
          cases sb3 with
          | alu64Imm op3 d3 imm2 =>
            cases op3 with
            | rsh =>
              cases xi with
              | movRR32 xd xs =>
                simp only [Bool.and_eq_true, beq_iff_eq, checkReg] at hMatch
                rcases hMatch with ⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, hMapD⟩, hMapS⟩
                have hLtD := sbpfRegToX64_lt_ten hMapD
                have hLtS := sbpfRegToX64_lt_ten hMapS
                have hGs : st.regs xs = g s1.toNat := hRef s1.toNat xs hMapS
                have hSh32 : sext32 (32 : Int32) &&& 63 = (32 : UInt64) := by decide
                let g1 := g.set d1.toNat (g s1.toNat)
                let g2 := g1.set d1.toNat (g1 d1.toNat <<< 32)
                let g3 := g2.set d1.toNat (g2 d1.toNat >>> 32)
                have hg3Eq : g3 = g.set d1.toNat ((g s1.toNat <<< 32) >>> 32) := by
                  funext k; simp only [g3, g2, g1, GuestRegs.set]; by_cases hk : k = d1.toNat <;> simp [hk]
                refine ⟨g1, g2, g3, _,
                  by simp [stepPureSbpf, evalAlu64, hLtD, hLtS, g1],
                  by simp [stepPureSbpf, evalAlu64, hLtD, hSh32, g2],
                  by simp [stepPureSbpf, evalAlu64, hLtD, hSh32, g3],
                  rfl, ?_, rfl, ?_, ?_, rfl⟩
                · simp only [hg3Eq, hGs, lsh32_rsh32_zext32_exact, and_u32max_eq_toUInt32_toUInt64]
                  exact regsRefine_setReg hRef hMapD
                · exact setReg_preserves_r15 hMapD
                · exact setReg_preserves_rbp hMapD
              | _ => cases hMatch
            | arsh =>
              cases xi with
              | movsx64_32 xd xs =>
                simp only [Bool.and_eq_true, beq_iff_eq, checkReg] at hMatch
                rcases hMatch with ⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, hMapD⟩, hMapS⟩
                have hLtD := sbpfRegToX64_lt_ten hMapD
                have hLtS := sbpfRegToX64_lt_ten hMapS
                have hGs : st.regs xs = g s1.toNat := hRef s1.toNat xs hMapS
                have hSh32 : sext32 (32 : Int32) &&& 63 = (32 : UInt64) := by decide
                have hSext32 : sext32 (32 : Int32) = (32 : UInt64) := by decide
                let g1 := g.set d1.toNat (g s1.toNat)
                let g2 := g1.set d1.toNat (g1 d1.toNat <<< 32)
                let g3 := g2.set d1.toNat (arsh64 (g2 d1.toNat) 32)
                have hg3Eq : g3 = g.set d1.toNat (arsh64 (g s1.toNat <<< 32) 32) := by
                  funext k; simp only [g3, g2, g1, GuestRegs.set]; by_cases hk : k = d1.toNat <;> simp [hk]
                refine ⟨g1, g2, g3, _,
                  by simp [stepPureSbpf, evalAlu64, hLtD, hLtS, g1],
                  by simp [stepPureSbpf, evalAlu64, hLtD, hSh32, g2],
                  by simp [stepPureSbpf, evalAlu64, hLtD, hSext32, g3],
                  rfl, ?_, rfl, ?_, ?_, rfl⟩
                · simp only [hg3Eq, hGs, lsh32_arsh32_sext32_exact, sext32]
                  exact regsRefine_setReg hRef hMapD
                · exact setReg_preserves_r15 hMapD
                · exact setReg_preserves_rbp hMapD
              | _ => cases hMatch
            | add =>
              cases xi with
              | leaSib64 xd xs xt sc disp =>
                simp only [Bool.and_eq_true, beq_iff_eq, checkReg] at hMatch
                rcases hMatch with ⟨⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, hMapD⟩, hMapS⟩, hSh1⟩, rfl⟩
                have hLtD := sbpfRegToX64_lt_ten hMapD
                have hLtS := sbpfRegToX64_lt_ten hMapS
                have hGs : st.regs xs = g s1.toNat := hRef s1.toNat xs hMapS
                let g1 := g.set d1.toNat (g s1.toNat)
                let g2 := g1.set d1.toNat (g1 d1.toNat <<< (sext32 imm1 &&& 63))
                let g3 := g2.set d1.toNat (g2 d1.toNat + sext32 disp)
                have hg3Eq : g3 = g.set d1.toNat ((g s1.toNat <<< 1) + sext32 disp) := by
                  funext k; simp only [g3, g2, g1, GuestRegs.set, hSh1]; by_cases hk : k = d1.toNat <;> simp [hk]
                refine ⟨g1, g2, g3, _,
                  by simp [stepPureSbpf, evalAlu64, hLtD, hLtS, g1],
                  by simp [stepPureSbpf, evalAlu64, hLtD, g2],
                  by simp [stepPureSbpf, evalAlu64, hLtD, g3],
                  rfl, ?_, rfl, ?_, ?_, rfl⟩
                · simp only [hg3Eq, hGs]
                  change RegsRefine (g.set d1.toNat ((g s1.toNat <<< 1) + sext32 disp))
                    { (st.setReg xd (g s1.toNat + (g s1.toNat <<< 0) + sext32 disp)) with rip := st.rip + ilen }
                  rw [shl_zero_u64, add_self_eq_shl_one_u64]
                  exact regsRefine_setReg hRef hMapD
                · exact setReg_preserves_r15 hMapD
                · exact setReg_preserves_rbp hMapD
              | _ => cases hMatch
            | sub =>
              cases xi with
              | leaSib64 xd xs xt sc disp =>
                simp only [Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq, bne_iff_ne, checkReg] at hMatch
                rcases hMatch with ⟨⟨⟨⟨⟨⟨⟨⟨⟨hNoSwap, rfl⟩, rfl⟩, rfl⟩, rfl⟩, hMapD⟩, hMapS⟩, hSh1⟩, _hNeMin⟩, hDisp⟩
                have hLtD := sbpfRegToX64_lt_ten hMapD
                have hLtS := sbpfRegToX64_lt_ten hMapS
                have hGs : st.regs xs = g s1.toNat := hRef s1.toNat xs hMapS
                let g1 := g.set d1.toNat (g s1.toNat)
                let g2 := g1.set d1.toNat (g1 d1.toNat <<< (sext32 imm1 &&& 63))
                let g3 := g2.set d1.toNat (g2 d1.toNat - sext32 imm2)
                have hg3Eq : g3 = g.set d1.toNat ((g s1.toNat <<< 1) - sext32 imm2) := by
                  funext k; simp only [g3, g2, g1, GuestRegs.set, hSh1]; by_cases hk : k = d1.toNat <;> simp [hk]
                refine ⟨g1, g2, g3, _,
                  by simp [stepPureSbpf, evalAlu64, hLtD, hLtS, g1],
                  by simp [stepPureSbpf, evalAlu64, hLtD, g2],
                  by simp [stepPureSbpf, evalAlu64, hLtD, hNoSwap, g3],
                  rfl, ?_, rfl, ?_, ?_, rfl⟩
                · simp only [hg3Eq, hGs]
                  change RegsRefine (g.set d1.toNat ((g s1.toNat <<< 1) - sext32 imm2))
                    { (st.setReg xd (g s1.toNat + (g s1.toNat <<< 0) + sext32 disp)) with rip := st.rip + ilen }
                  rw [shl_zero_u64, add_self_eq_shl_one_u64, sext32_neg_add_eq_sub _ imm2 disp hDisp]
                  exact regsRefine_setReg hRef hMapD
                · exact setReg_preserves_r15 hMapD
                · exact setReg_preserves_rbp hMapD
              | _ => cases hMatch
            | _ => cases hMatch
          | _ => cases hMatch
        | _ => cases hMatch
      | _ => cases hMatch
    | _ => cases hMatch
  | _ => cases hMatch

private theorem matchSextAlu32Pair_sound {ver : Sbpf.Version} {sb : Sbpf.Insn}
    {x1 x2 : ProdInsn} {g : GuestRegs} {st : MachineState} {len1 len2 : UInt64}
    (hMatch : matchSextAlu32Pair ver sb x1 x2 = true)
    (hRef : RegsRefine g st) :
    ∃ g' st1 st2,
      stepPureSbpf ver g sb = some g' ∧
      execProdInsn st len1 x1 = .ok st1 ∧
      execProdInsn st1 len2 x2 = .ok st2 ∧
      RegsRefine g' st2 ∧
      st2.mem = st.mem ∧
      st2.regs .r15 = st.regs .r15 ∧
      st2.regs .rbp = st.regs .rbp ∧
      st1.rip = st.rip + len1 ∧
      st2.rip = st.rip + len1 + len2 := by
  unfold matchSextAlu32Pair at hMatch
  cases hExt : ver.explicitSignExt with
  | true => simp [hExt] at hMatch
  | false =>
    simp only [hExt] at hMatch
    have finishPair (dst : UInt8) (d : X64.Reg) (r32 : UInt32) (fl : Flags)
        (hMap : sbpfRegToX64 dst.toNat = some d) :
        let st1 : MachineState := { st.setReg d r32.toUInt64 with flags := fl, rip := st.rip + len1 }
        let st2 : MachineState := { st1.setReg d (sext32 (Int32.ofUInt32 (st1.regs d).toUInt32)) with rip := st1.rip + len2 }
        RegsRefine (g.set dst.toNat (sext32 (Int32.ofUInt32 r32))) st2 ∧
        st2.mem = st.mem ∧
        st2.regs .r15 = st.regs .r15 ∧
        st2.regs .rbp = st.regs .rbp ∧
        st1.rip = st.rip + len1 ∧
        st2.rip = st.rip + len1 + len2 := by
      intro st1 st2
      have hst1d : (st1.regs d).toUInt32 = r32 := by
        simp [st1, MachineState.setReg]
      have hSet2 : st1.setReg d (sext32 (Int32.ofUInt32 r32)) =
          { st.setReg d (sext32 (Int32.ofUInt32 r32)) with flags := fl, rip := st.rip + len1 } := by
        cases st
        simp only [st1, MachineState.setReg]
        congr 1
        funext r
        by_cases h : r = d
        · subst h; simp
        · have hb : (r == d) = false := beq_eq_false_iff_ne.mpr h
          simp [hb]
      refine ⟨?_, rfl, ?_, ?_, rfl, rfl⟩
      · dsimp only [st2]
        rw [hst1d, hSet2]
        exact regsRefine_setReg hRef hMap
      · dsimp only [st2]
        rw [hst1d, hSet2]
        exact setReg_preserves_r15 hMap
      · dsimp only [st2]
        rw [hst1d, hSet2]
        exact setReg_preserves_rbp hMap
    cases sb <;> cases x2 <;> simp at hMatch
    · -- alu32Imm + movsx64_32
      rename_i op dst imm d2 s2
      cases hMap : sbpfRegToX64 dst.toNat with
      | none => simp [hMap] at hMatch
      | some d =>
        simp only [hMap, Bool.and_eq_true, beq_iff_eq] at hMatch
        have hLt := sbpfRegToX64_lt_ten hMap
        have hGd : st.regs d = g dst.toNat := hRef dst.toNat d hMap
        rcases hMatch with ⟨⟨hd2, hs2⟩, hX1⟩
        subst d2; subst s2
        cases op <;> cases x1 <;> simp [beq_iff_eq] at hX1
        · rename_i d1 v
          rcases hX1 with ⟨hd1, hv⟩; subst d1
          have hf := finishPair dst d ((g dst.toNat).toUInt32 + (sext32 imm).toUInt32)
            (addFlags32 (g dst.toNat).toUInt32 (sext32 imm).toUInt32) hMap
          refine ⟨_, _, _, by simp [stepPureSbpf, evalAlu32, hLt, hExt]; rfl,
                  by dsimp [execProdInsn, X64.execInsn]; rw [hGd, hv], rfl, hf⟩
        · rename_i d1 v
          rcases hX1 with ⟨⟨hns, hd1⟩, hv⟩; subst d1
          have hf := finishPair dst d ((g dst.toNat).toUInt32 - (sext32 imm).toUInt32)
            (subFlags32 (g dst.toNat).toUInt32 (sext32 imm).toUInt32) hMap
          refine ⟨_, _, _, by simp [stepPureSbpf, evalAlu32, hLt, hExt, hns]; rfl,
                  by dsimp [execProdInsn, X64.execInsn]; rw [hGd, hv], rfl, hf⟩
        · rename_i d1 s1 v
          rcases hX1 with ⟨⟨⟨hNoPqr, hd1⟩, hs1⟩, hv⟩; subst d1; subst s1
          have hf := finishPair dst d ((g dst.toNat).toUInt32 * (sext32 imm).toUInt32) st.flags hMap
          refine ⟨_, _, _, by simp [stepPureSbpf, evalAlu32, hLt, hExt, hNoPqr]; rfl,
                  by dsimp [execProdInsn]; rw [hGd, hv]; rfl, rfl, hf⟩
    · -- alu32Reg + movsx64_32
      rename_i op dst src d2 s2
      cases hMapD : sbpfRegToX64 dst.toNat with
      | none => simp [hMapD] at hMatch
      | some d =>
        cases hMapS : sbpfRegToX64 src.toNat with
        | none => simp [hMapD, hMapS] at hMatch
        | some s =>
          simp only [hMapD, hMapS, Bool.and_eq_true, beq_iff_eq] at hMatch
          have hLtD := sbpfRegToX64_lt_ten hMapD
          have hLtS := sbpfRegToX64_lt_ten hMapS
          have hGd : st.regs d = g dst.toNat := hRef dst.toNat d hMapD
          have hGs : st.regs s = g src.toNat := hRef src.toNat s hMapS
          rcases hMatch with ⟨⟨hd2, hs2⟩, hX1⟩
          subst d2; subst s2
          cases op <;> cases x1 <;> simp [beq_iff_eq] at hX1
          · rename_i d1 s1
            rcases hX1 with ⟨hd1, hs1⟩; subst d1; subst s1
            have hf := finishPair dst d ((g dst.toNat).toUInt32 + (g src.toNat).toUInt32)
              (addFlags32 (g dst.toNat).toUInt32 (g src.toNat).toUInt32) hMapD
            refine ⟨_, _, _, by simp [stepPureSbpf, evalAlu32, hLtD, hLtS, hExt]; rfl,
                    by dsimp [execProdInsn, X64.execInsn]; rw [hGd, hGs], rfl, hf⟩
          · rename_i d1 s1
            rcases hX1 with ⟨hd1, hs1⟩; subst d1; subst s1
            have hf := finishPair dst d ((g dst.toNat).toUInt32 - (g src.toNat).toUInt32)
              (subFlags32 (g dst.toNat).toUInt32 (g src.toNat).toUInt32) hMapD
            refine ⟨_, _, _, by simp [stepPureSbpf, evalAlu32, hLtD, hLtS, hExt]; rfl,
                    by dsimp [execProdInsn, X64.execInsn]; rw [hGd, hGs], rfl, hf⟩
          · rename_i d1 s1
            rcases hX1 with ⟨⟨hNoPqr, hd1⟩, hs1⟩; subst d1; subst s1
            have hf := finishPair dst d ((g dst.toNat).toUInt32 * (g src.toNat).toUInt32) st.flags hMapD
            refine ⟨_, _, _, by simp [stepPureSbpf, evalAlu32, hLtD, hLtS, hExt, hNoPqr]; rfl,
                    by dsimp [execProdInsn, X64.execInsn]; rw [hGd, hGs]; rfl, rfl, hf⟩

-- ============================================================================
-- Main Kernel-Verified Body & Block Soundness Theorems
-- ============================================================================

/-- **Theorem (`validatePureAluBody_sound`):**
    Whenever `validatePureAluBody ver curOff endOff sbpfInsns xItems = true`, executing the
    decoded x86-64 instructions `xItems` starting from any `st` satisfying `RegsRefine g st`
    and `st.rip = curOff`:
    1. Terminates cleanly (`.ok st'`) with ZERO hardware traps;
    2. Computes the EXACT sBPF register state `evalPureSbpfList ver g sbpfInsns = some g'`
       on ALL 10 guest registers `r0..r9` (including strict preservation of untouched guest regs!);
    3. Leaves `st.mem`, `r15`, and `rbp` completely untouched;
    4. Lands at exact `st'.rip = endOff.toUInt64`! -/
theorem validatePureAluBody_sound (ver : Sbpf.Version)
    (sbpfInsns : List Sbpf.Insn) :
    ∀ (curOff endOff : Nat) (xItems : List DecItem) (g : GuestRegs) (st : MachineState),
      validatePureAluBody ver curOff endOff sbpfInsns xItems = true →
      RegsRefine g st →
      st.rip = curOff.toUInt64 →
      ∃ g' st',
        evalPureSbpfList ver g sbpfInsns = some g' ∧
        execDecodedList st xItems = .ok st' ∧
        RegsRefine g' st' ∧
        st'.mem = st.mem ∧
        st'.regs .r15 = st.regs .r15 ∧
        st'.regs .rbp = st.regs .rbp ∧
        st'.rip = endOff.toUInt64 := by
  have hMain : ∀ (n : Nat) (sbpfInsns : List Sbpf.Insn), sbpfInsns.length ≤ n →
      ∀ (curOff endOff : Nat) (xItems : List DecItem) (g : GuestRegs) (st : MachineState),
        validatePureAluBody ver curOff endOff sbpfInsns xItems = true →
        RegsRefine g st →
        st.rip = curOff.toUInt64 →
        ∃ g' st',
          evalPureSbpfList ver g sbpfInsns = some g' ∧
          execDecodedList st xItems = .ok st' ∧
          RegsRefine g' st' ∧
          st'.mem = st.mem ∧
          st'.regs .r15 = st.regs .r15 ∧
          st'.regs .rbp = st.regs .rbp ∧
          st'.rip = endOff.toUInt64 := by
    intro n
    induction n with
    | zero =>
      intro sbpfInsns hLen curOff endOff xItems g st hVal hRef hRip
      cases sbpfInsns with
      | nil =>
        cases xItems with
        | nil =>
          simp only [validatePureAluBody, beq_iff_eq] at hVal
          subst hVal
          exact ⟨g, st, rfl, rfl, hRef, rfl, rfl, rfl, hRip⟩
        | cons _ _ => simp [validatePureAluBody] at hVal
      | cons _ _ => simp at hLen
    | succ n ih =>
      intro sbpfInsns hLen curOff endOff xItems g st hVal hRef hRip
      cases sbpfInsns with
      | nil =>
        cases xItems with
        | nil =>
          simp only [validatePureAluBody, beq_iff_eq] at hVal
          subst hVal
          exact ⟨g, st, rfl, rfl, hRef, rfl, rfl, rfl, hRip⟩
        | cons _ _ => simp [validatePureAluBody] at hVal
      | cons sb sRest =>
        unfold validatePureAluBody at hVal
        dsimp only at hVal
        cases hFused3 :
            (match sRest, xItems with
             | sb2 :: sb3 :: sRest3, (off, xi, ilen) :: xRest =>
               off == curOff && matchFused3ShiftExt ver sb sb2 sb3 xi &&
               validatePureAluBody ver (curOff + ilen) endOff sRest3 xRest
             | _, _ => false) with
        | true =>
          cases sRest with
          | nil => simp at hFused3
          | cons sb2 sTail2 =>
            cases sTail2 with
            | nil => simp at hFused3
            | cons sb3 sRest3 =>
              cases xItems with
              | nil => simp at hFused3
              | cons hd xRest =>
                rcases hd with ⟨off, xi, ilen⟩
                simp only [Bool.and_eq_true, beq_iff_eq] at hFused3
                rcases hFused3 with ⟨⟨rfl, hM3⟩, hTail⟩
                have ⟨g1, g2, g3, st1, hs1, hs2, hs3, hx1, hRef1, hMem1, hr15, hrbp, hrip1⟩ :=
                  matchFused3ShiftExt_sound (ver := ver) (ilen := ilen.toUInt64) hM3 hRef
                have hRip1 : st1.rip = (off + ilen).toUInt64 := by
                  rw [hrip1, hRip, nat_toUInt64_add]
                have ⟨g', st', hEvalRest, hExecRest, hRef', hMem', hr15', hrbp', hrip'⟩ :=
                  ih sRest3 (by simp at hLen; omega) (off + ilen) endOff xRest g3 st1 hTail hRef1 hRip1
                refine ⟨g', st', ?_, ?_, hRef', hMem'.trans hMem1, hr15'.trans hr15, hrbp'.trans hrbp, hrip'⟩
                · simp [evalPureSbpfList, hs1, hs2, hs3, hEvalRest]
                · simp [execDecodedList, hRip, hx1, hExecRest]
        | false =>
          rw [hFused3] at hVal
          simp only [Bool.false_eq_true, ↓reduceIte] at hVal
          cases hFused :
              (match sRest, xItems with
               | sb2 :: sRest2, (off, xi, ilen) :: xRest =>
                 off == curOff && (matchFused2Alu sb sb2 xi || matchFusedShiftExt2 sb sb2 xi) &&
                 validatePureAluBody ver (curOff + ilen) endOff sRest2 xRest
               | _, _ => false) with
          | true =>
            cases sRest with
            | nil => simp at hFused
            | cons sb2 sRest2 =>
              cases xItems with
              | nil => simp at hFused
              | cons hd xRest =>
                rcases hd with ⟨off, xi, ilen⟩
                simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hFused
                rcases hFused with ⟨⟨rfl, hM2 | hM2s⟩, hTail⟩
                · have ⟨g1, g2, st1, hs1, hs2, hx1, hRef1, hMem1, hr15, hrbp, hrip1⟩ :=
                    matchFused2Alu_sound (ver := ver) (ilen := ilen.toUInt64) hM2 hRef
                  have hRip1 : st1.rip = (off + ilen).toUInt64 := by
                    rw [hrip1, hRip, nat_toUInt64_add]
                  have ⟨g', st', hEvalRest, hExecRest, hRef', hMem', hr15', hrbp', hrip'⟩ :=
                    ih sRest2 (by simp at hLen; omega) (off + ilen) endOff xRest g2 st1 hTail hRef1 hRip1
                  refine ⟨g', st', ?_, ?_, hRef', hMem'.trans hMem1, hr15'.trans hr15, hrbp'.trans hrbp, hrip'⟩
                  · simp [evalPureSbpfList, hs1, hs2, hEvalRest]
                  · simp [execDecodedList, hRip, hx1, hExecRest]
                · have ⟨g1, g2, st1, hs1, hs2, hx1, hRef1, hMem1, hr15, hrbp, hrip1⟩ :=
                    matchFusedShiftExt2_sound (ver := ver) (ilen := ilen.toUInt64) hM2s hRef
                  have hRip1 : st1.rip = (off + ilen).toUInt64 := by
                    rw [hrip1, hRip, nat_toUInt64_add]
                  have ⟨g', st', hEvalRest, hExecRest, hRef', hMem', hr15', hrbp', hrip'⟩ :=
                    ih sRest2 (by simp at hLen; omega) (off + ilen) endOff xRest g2 st1 hTail hRef1 hRip1
                  refine ⟨g', st', ?_, ?_, hRef', hMem'.trans hMem1, hr15'.trans hr15, hrbp'.trans hrbp, hrip'⟩
                  · simp [evalPureSbpfList, hs1, hs2, hEvalRest]
                  · simp [execDecodedList, hRip, hx1, hExecRest]
          | false =>
            rw [hFused] at hVal
            simp only [Bool.false_eq_true, ↓reduceIte] at hVal
            cases hSingle :
                (match xItems with
                 | (off, xi, ilen) :: xRest =>
                   off == curOff && matchSingleAlu ver sb xi &&
                   validatePureAluBody ver (curOff + ilen) endOff sRest xRest
                 | [] => false) with
            | true =>
              cases xItems with
              | nil => simp at hSingle
              | cons hd xRest =>
                rcases hd with ⟨off, xi, ilen⟩
                simp only [Bool.and_eq_true, beq_iff_eq] at hSingle
                rcases hSingle with ⟨⟨rfl, hM1⟩, hTail⟩
                have ⟨g1, st1, hs1, hx1, hRef1, hMem1, hr15, hrbp, hrip1⟩ :=
                  matchSingleAlu_sound (ver := ver) (ilen := ilen.toUInt64) hM1 hRef
                have hRip1 : st1.rip = (off + ilen).toUInt64 := by
                  rw [hrip1, hRip, nat_toUInt64_add]
                have ⟨g', st', hEvalRest, hExecRest, hRef', hMem', hr15', hrbp', hrip'⟩ :=
                  ih sRest (by simp at hLen; omega) (off + ilen) endOff xRest g1 st1 hTail hRef1 hRip1
                refine ⟨g', st', ?_, ?_, hRef', hMem'.trans hMem1, hr15'.trans hr15, hrbp'.trans hrbp, hrip'⟩
                · simp [evalPureSbpfList, hs1, hEvalRest]
                · simp [execDecodedList, hRip, hx1, hExecRest]
            | false =>
              rw [hSingle] at hVal
              simp only [Bool.false_eq_true, ↓reduceIte] at hVal
              cases hPair :
                  (match xItems with
                   | (off1, x1, len1) :: (off2, x2, len2) :: xRest =>
                     off1 == curOff && off2 == curOff + len1 &&
                     matchSextAlu32Pair ver sb x1 x2 &&
                     validatePureAluBody ver (curOff + len1 + len2) endOff sRest xRest
                   | _ => false) with
              | true =>
                cases xItems with
                | nil => simp at hPair
                | cons hd1 xTail1 =>
                  cases xTail1 with
                  | nil => simp at hPair
                  | cons hd2 xRest =>
                    rcases hd1 with ⟨off1, x1, len1⟩
                    rcases hd2 with ⟨off2, x2, len2⟩
                    simp only [Bool.and_eq_true, beq_iff_eq] at hPair
                    rcases hPair with ⟨⟨⟨rfl, rfl⟩, hMP⟩, hTail⟩
                    have ⟨g1, st1, st2, hs1, hx1, hx2, hRef2, hMem2, hr15, hrbp, hrip1, hrip2⟩ :=
                      matchSextAlu32Pair_sound (ver := ver) (len1 := len1.toUInt64) (len2 := len2.toUInt64) hMP hRef
                    have hRip1 : st1.rip = (off1 + len1).toUInt64 := by
                      rw [hrip1, hRip, nat_toUInt64_add]
                    have hRip2 : st2.rip = (off1 + len1 + len2).toUInt64 := by
                      rw [hrip2, hRip, nat_toUInt64_add, nat_toUInt64_add]
                    have ⟨g', st', hEvalRest, hExecRest, hRef', hMem', hr15', hrbp', hrip'⟩ :=
                      ih sRest (by simp at hLen; omega) (off1 + len1 + len2) endOff xRest g1 st2 hTail hRef2 hRip2
                    refine ⟨g', st', ?_, ?_, hRef', hMem'.trans hMem2, hr15'.trans hr15, hrbp'.trans hrbp, hrip'⟩
                    · simp [evalPureSbpfList, hs1, hEvalRest]
                    · simp [execDecodedList, hRip, hx1, hRip1, hx2, hExecRest]
              | false =>
                rw [hPair] at hVal
                simp only [Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at hVal
                rcases hVal with ⟨hNoop, hTail⟩
                have hs1 := isNoopSbpf_sound (g := g) hNoop
                have ⟨g', st', hEvalRest, hExecRest, hRef', hMem', hr15', hrbp', hrip'⟩ :=
                  ih sRest (by simp at hLen; omega) curOff endOff xItems g st hTail hRef hRip
                refine ⟨g', st', ?_, hExecRest, hRef', hMem', hr15', hrbp', hrip'⟩
                simp [evalPureSbpfList, hs1, hEvalRest]
  exact hMain sbpfInsns.length sbpfInsns (Nat.le_refl _)

/-- Exact decoded x86-64 instruction list for the CU-check header (fast non-OOC path):
    - `mode1` (10B): `[(bo, subMemImm64 .r15 0 k, 4), (bo+4, jccRel32 .s coldRel, 6)]`
    - `mode2` (13B): `[(bo, subMemImm64 .r15 0 k, 7), (bo+7, jccRel32 .s coldRel, 6)]`
    - `mode0` (14B): `[(bo, subMemImm64 .r15 0 k, 7), (bo+7, jccRel32 .ns 5, 2)]` (jumps over 5B `call` to `bo+14`!) -/
def cuHeaderFastPathItems (bo : Nat) : CuHeaderMode → List DecItem
  | .mode1 k rel => [(bo, .subMemImm64 .r15 0 k, 4), (bo + 4, .jccRel32 .s rel, 6)]
  | .mode2 k rel => [(bo, .subMemImm64 .r15 0 k, 7), (bo + 7, .jccRel32 .s rel, 6)]
  | .mode0 k _   => [(bo, .subMemImm64 .r15 0 k, 7), (bo + 7, .jccRel32 .ns 5, 2)]

/-- Soundness of executing the CU-check header on the non-OOC fast path (`sf = false`, i.e.,
    the updated CU value `oldCu - sext32 k` has sign bit 0). -/
theorem cuHeaderFastPath_sound (bo : Nat) (hdr : CuHeaderMode) (st : MachineState)
    (oldCu : UInt64) (m1 : HostMem)
    (hRip : st.rip = bo.toUInt64)
    (hRead : st.mem.readN (st.regs .r15) 8 = some oldCu)
    (hWrite : st.mem.writeN (st.regs .r15) (oldCu - sext32 hdr.cuCost) 8 = some m1)
    (hNotNeg : ((oldCu - sext32 hdr.cuCost) &&& 0x8000000000000000) == 0) :
    ∃ st1,
      execDecodedList st (cuHeaderFastPathItems bo hdr) = .ok st1 ∧
      st1.mem = m1 ∧
      st1.regs = st.regs ∧
      st1.rip = (bo + hdr.headerLen).toUInt64 := by
  have hSext0 : sext32 0 = 0 := rfl
  have hAddr : st.regs .r15 + sext32 0 = st.regs .r15 := by rw [hSext0, add_zero_u64]
  have hSfFalse : (subFlags64 oldCu (sext32 hdr.cuCost)).sf = false := by
    unfold subFlags64
    dsimp only
    have hZero : (oldCu - sext32 hdr.cuCost) &&& 0x8000000000000000 = 0 := beq_iff_eq.mp hNotNeg
    rw [hZero]; rfl
  cases hdr with
  | mode1 k rel =>
    let st1 : MachineState := { st with
      mem := m1
      flags := subFlags64 oldCu (sext32 k)
      rip := (bo.toUInt64 + (4 : Nat).toUInt64) + (6 : Nat).toUInt64 }
    refine ⟨st1, ?_, rfl, rfl, ?_⟩
    · simp only [cuHeaderFastPathItems, execDecodedList, hRip, bne_self_eq_false,
                 execProdInsn, X64.execInsn, CuHeaderMode.cuCost] at hRead hWrite hSfFalse ⊢
      rw [show (Int64.toUInt64 (Int64.ofInt (0 : Int32).toInt)) = 0 from rfl, add_zero_u64,
          hRead, show Int64.toUInt64 (Int64.ofInt k.toInt) = sext32 k from rfl]
      dsimp only
      rw [hWrite]
      have hRip4 : (bo.toUInt64 + (4 : Nat).toUInt64 != (bo + 4).toUInt64) = false := by
        rw [nat_toUInt64_add]; simp
      simp only [hRip4, Bool.false_eq_true, ↓reduceIte, evalCond, hSfFalse]
      rfl
    · simp only [st1, CuHeaderMode.headerLen, nat_toUInt64_add]
      rw [UInt64.add_assoc]; rfl
  | mode2 k rel =>
    let st1 : MachineState := { st with
      mem := m1
      flags := subFlags64 oldCu (sext32 k)
      rip := (bo.toUInt64 + (7 : Nat).toUInt64) + (6 : Nat).toUInt64 }
    refine ⟨st1, ?_, rfl, rfl, ?_⟩
    · simp only [cuHeaderFastPathItems, execDecodedList, hRip, bne_self_eq_false,
                 execProdInsn, X64.execInsn, CuHeaderMode.cuCost] at hRead hWrite hSfFalse ⊢
      rw [show (Int64.toUInt64 (Int64.ofInt (0 : Int32).toInt)) = 0 from rfl, add_zero_u64,
          hRead, show Int64.toUInt64 (Int64.ofInt k.toInt) = sext32 k from rfl]
      dsimp only
      rw [hWrite]
      have hRip7 : (bo.toUInt64 + (7 : Nat).toUInt64 != (bo + 7).toUInt64) = false := by
        rw [nat_toUInt64_add]; simp
      simp only [hRip7, Bool.false_eq_true, ↓reduceIte, evalCond, hSfFalse]
      rfl
    · simp only [st1, CuHeaderMode.headerLen, nat_toUInt64_add]
      rw [UInt64.add_assoc]; rfl
  | mode0 k rel =>
    let st1 : MachineState := { st with
      mem := m1
      flags := subFlags64 oldCu (sext32 k)
      rip := ((bo.toUInt64 + (7 : Nat).toUInt64) + (2 : Nat).toUInt64) +
             Int64.toUInt64 (Int64.ofInt (5 : Int32).toInt) }
    refine ⟨st1, ?_, rfl, rfl, ?_⟩
    · simp only [cuHeaderFastPathItems, execDecodedList, hRip, bne_self_eq_false,
                 execProdInsn, X64.execInsn, CuHeaderMode.cuCost] at hRead hWrite hSfFalse ⊢
      rw [show (Int64.toUInt64 (Int64.ofInt (0 : Int32).toInt)) = 0 from rfl, add_zero_u64,
          hRead, show Int64.toUInt64 (Int64.ofInt k.toInt) = sext32 k from rfl]
      dsimp only
      rw [hWrite]
      have hRip7 : (bo.toUInt64 + (7 : Nat).toUInt64 != (bo + 7).toUInt64) = false := by
        rw [nat_toUInt64_add]; simp
      simp only [hRip7, Bool.false_eq_true, ↓reduceIte, evalCond, hSfFalse, Bool.not_false]
      rfl
    · simp only [st1, CuHeaderMode.headerLen, nat_toUInt64_add]
      rw [UInt64.add_assoc, UInt64.add_assoc]; rfl

/-- **Main Kernel-Verified End-to-End Block Soundness Theorem (`validatePureAluBlock_sound`):**
    If `validatePureAluBlock ver cuCost sbpfInsns code bo endOff = true`, then there exist
    decoded header `hdr` (with `hdr.cuCost = cuCost`) and decoded body `bodyItems`
    (from `decodeRange code (bo + hdr.headerLen) endOff`) such that for ANY initial guest
    register file `g` and ANY host `MachineState` `st` refining `g` at `st.rip = bo` with
    sufficient CU (`(oldCu - sext32 cuCost) &&& 0x8000000000000000 == 0`):
    executing the decoded CU header followed by the decoded x86-64 body succeeds with:
    1. Exact CU deduction written to `[r15]`: `st'.mem = m1` (where `m1` has `oldCu - sext32 cuCost` at `[r15]`),
    2. Exact sBPF operational semantics on ALL 10 guest registers `r0..r9` (including strict preservation
       of every untouched guest register — proving P0 Bug #5 is impossible on validated blocks!),
    3. Exact preservation of `r15` (context pointer) and `rbp` (host frame pointer),
    4. Exact fallthrough `st'.rip = endOff.toUInt64`! -/
theorem validatePureAluBlock_sound (ver : Sbpf.Version) (cuCost : Int32)
    (sbpfInsns : List Sbpf.Insn) (code : ByteArray) (bo endOff : Nat)
    (hVal : validatePureAluBlock ver cuCost sbpfInsns code bo endOff = true) :
    ∃ hdr bodyArr,
      decodeCuHeader code bo = some hdr ∧
      hdr.cuCost = cuCost ∧
      decodeRange code (bo + hdr.headerLen) endOff = some bodyArr ∧
      ∀ (g : GuestRegs) (st : MachineState) (oldCu : UInt64) (m1 : HostMem),
        RegsRefine g st →
        st.rip = bo.toUInt64 →
        st.mem.readN (st.regs .r15) 8 = some oldCu →
        st.mem.writeN (st.regs .r15) (oldCu - sext32 cuCost) 8 = some m1 →
        ((oldCu - sext32 cuCost) &&& 0x8000000000000000) == 0 →
        ∃ g' st',
          evalPureSbpfList ver g sbpfInsns = some g' ∧
          execDecodedList st (cuHeaderFastPathItems bo hdr ++ bodyArr.toList) = .ok st' ∧
          RegsRefine g' st' ∧
          st'.mem = m1 ∧
          st'.regs .r15 = st.regs .r15 ∧
          st'.regs .rbp = st.regs .rbp ∧
          st'.rip = endOff.toUInt64 := by
  unfold validatePureAluBlock at hVal
  cases hHdr : decodeCuHeader code bo with
  | none => simp [hHdr] at hVal
  | some hdr =>
    simp only [hHdr] at hVal
    cases hCu : (hdr.cuCost != cuCost) with
    | true => simp [hCu] at hVal
    | false =>
      simp only [hCu, Bool.false_eq_true, ↓reduceIte] at hVal
      have hCuEq : hdr.cuCost = cuCost := by
        simp only [bne_eq_false_iff_eq] at hCu; exact hCu
      cases hBnd : (bo + hdr.headerLen > endOff || endOff > code.size) with
      | true => simp [hBnd] at hVal
      | false =>
        simp only [hBnd, Bool.false_eq_true, ↓reduceIte] at hVal
        cases hDec : decodeRange code (bo + hdr.headerLen) endOff with
        | none => simp [hDec] at hVal
        | some bodyArr =>
          simp only [hDec] at hVal
          refine ⟨hdr, bodyArr, rfl, hCuEq, hDec, ?_⟩
          intro g st oldCu m1 hRef hRip hRead hWrite hNotNeg
          have hW' : st.mem.writeN (st.regs .r15) (oldCu - sext32 hdr.cuCost) 8 = some m1 := by
            rw [hCuEq]; exact hWrite
          have hNN' : ((oldCu - sext32 hdr.cuCost) &&& 0x8000000000000000) == 0 := by
            rw [hCuEq]; exact hNotNeg
          have ⟨st1, hExecHdr, hMem1, hRegs1, hRip1⟩ :=
            cuHeaderFastPath_sound bo hdr st oldCu m1 hRip hRead hW' hNN'
          have hRef1 : RegsRefine g st1 := by
            intro i r hri; rw [hRegs1]; exact hRef i r hri
          have ⟨g', st', hEval, hExecBody, hRef', hMem', hr15', hrbp', hRip'⟩ :=
            validatePureAluBody_sound ver sbpfInsns (bo + hdr.headerLen) endOff bodyArr.toList g st1
              hVal hRef1 hRip1
          refine ⟨g', st', hEval, ?_, hRef', hMem'.trans hMem1, ?_, ?_, hRip'⟩
          · rw [execDecodedList_append, hExecHdr]; exact hExecBody
          · rw [hr15', hRegs1]
          · rw [hrbp', hRegs1]

/-! ### 3. Concrete Non-Vacuity Witnesses (Proven by Kernel Reduction!) -/

/-- Witness 1: Real `sbpf_jit.rs` `mode 1` block (`mov64 r0, 0; add64 r0, r1`) encoded into exact
    x86-64 bytes: `49 83 2F 02 0F 88 20 00 00 00` (CU header k=2, coldRel=+32) +
    `45 31 C0` (`xor r8d, r8d`) + `49 01 F8` (`add r8, rdi`). -/
theorem witness_alu_block_valid :
    let code := ByteArray.mk #[
      0x49, 0x83, 0x2F, 0x02, 0x0F, 0x88, 0x20, 0x00, 0x00, 0x00, -- sub [r15], 2; js +32
      0x45, 0x31, 0xC0,                                           -- xor r8d, r8d (`mov64 r0, 0`)
      0x49, 0x01, 0xF8                                            -- add r8, rdi  (`add64 r0, r1`)
    ]
    let sbpf : List Sbpf.Insn := [.alu64Imm .mov 0 0, .alu64Reg .add 0 1]
    validatePureAluBlock .v0 2 sbpf code 0 16 = true := by
  decide

/-- Witness 2: Real `sbpf_jit.rs` fused LEA block (`mov64 r0, r1; add64 r0, 16` → `lea r8, [rdi+16]`). -/
theorem witness_lea_fusion_block_valid :
    let code := ByteArray.mk #[
      0x49, 0x83, 0x2F, 0x02, 0x0F, 0x88, 0x10, 0x00, 0x00, 0x00, -- sub [r15], 2; js +16
      0x4C, 0x8D, 0x47, 0x10                                      -- lea r8, [rdi + 16]
    ]
    let sbpf : List Sbpf.Insn := [.alu64Reg .mov 0 1, .alu64Imm .add 0 16]
    validatePureAluBlock .v0 2 sbpf code 0 14 = true := by
  decide

/-- Witness 3 (Negative / Bug #5 Catch): Mutating Witness 1 to clobber untouched guest register
    `r2` (`rsi`) via `xor esi, esi` (`31 F6`) is STRICTLY REJECTED (`= false`)! -/
theorem witness_clobber_rejected :
    let badCode := ByteArray.mk #[
      0x49, 0x83, 0x2F, 0x02, 0x0F, 0x88, 0x20, 0x00, 0x00, 0x00,
      0x45, 0x31, 0xC0,
      0x49, 0x01, 0xF8,
      0x31, 0xF6                                                  -- clobber `rsi` (`r2`)!
    ]
    let sbpf : List Sbpf.Insn := [.alu64Imm .mov 0 0, .alu64Reg .add 0 1]
    validatePureAluBlock .v0 2 sbpf badCode 0 18 = false := by
  decide

/-! ### 4. Full Rust Artifact Parser & Structural/Header/Fixup/CFG/Semantic Validator -/

/-- A compiled block descriptor exported from `sbpf_jit.rs` (`block_entries`). -/
structure ArtifactBlock where
  byteOff : Nat
  startPc : Nat
  insnCount : Nat
  deriving Repr, BEq, DecidableEq, Inhabited

/-- A lazy batch span `(batchStart, batchHotEnd, batchTotalEnd)` exported from `LazySbpfArena`. -/
structure BatchSpan where
  batchStart : Nat
  batchHotEnd : Nat
  batchTotalEnd : Nat
  deriving Repr, BEq, DecidableEq, Inhabited

/-- A parsed compilation artifact exported by `SbpfCompiledProgram::export_validation_artifact`. -/
structure CompiledArtifact where
  version : Sbpf.Version
  rawVersion : Nat
  isLazy : Bool
  usedBytes : Nat
  codeBytes : Nat
  hotLen : Nat
  numSlots : Nat
  stackFrameSize : Nat := 4096
  maxCallDepth : Nat := 64
  helperOffs : HelperOffsets := {}
  sbpfText : ByteArray
  x64Code : ByteArray
  blocks : Array ArtifactBlock
  batchSpans : Array BatchSpan
  pcOffsets : Array (Nat × Nat)
  helpers : Array (String × Nat)

/-- Machine-readable validation summary returned on PASS (with honest per-tier coverage breakdown). -/
structure ValidationReport where
  mode : String
  version : Nat
  blocksTotal : Nat
  insnsTotal : Nat
  pureAluBlocks : Nat
  semanticVerifiedBlocks : Nat
  tier1MemBranchEligible : Nat := 0
  tier1MemBranchVerified : Nat := 0
  tier2RceBlocks : Nat := 0
  tier2RceVerified : Nat := 0
  tier2PureLeafBlocks : Nat := 0
  tier2PureLeafVerified : Nat := 0
  tier3LoopsTotal : Nat := 0
  tier3LoopsVerified : Nat := 0
  tier3ByteCopyVerified : Nat := 0
  divModVerifiedBlocks : Nat := 0
  callVerifiedBlocks : Nat := 0
  syscallVerifiedBlocks : Nat := 0
  callRegVerifiedBlocks : Nat := 0
  exitVerifiedBlocks : Nat := 0
  anyTierVerifiedBlocks : Nat := 0
  /-- Honest count of blocks that passed structural/safety/CFG/CU checks only (not semantically
      certified by any tier checker). Rejected fail-closed by `validateArtifactStrict`! -/
  structurallyOnlyBlocks : Nat := 0
  deriving Repr

private def hexDigit? (c : Char) : Option UInt8 :=
  if '0' ≤ c && c ≤ '9' then some (c.toNat - '0'.toNat).toUInt8
  else if 'a' ≤ c && c ≤ 'f' then some (c.toNat - 'a'.toNat + 10).toUInt8
  else if 'A' ≤ c && c ≤ 'F' then some (c.toNat - 'A'.toNat + 10).toUInt8
  else none

def decodeHex (s : String) : Option ByteArray := Id.run do
  let cs := s.trimAscii.toString.toList.toArray
  if cs.size % 2 != 0 then return none
  let mut out := ByteArray.emptyWithCapacity (cs.size / 2)
  let mut i := 0
  while i < cs.size do
    match hexDigit? cs[i]!, hexDigit? cs[i + 1]! with
    | some hi, some lo => out := out.push ((hi <<< 4) ||| lo)
    | _, _ => return none
    i := i + 2
  return some out

private def parseNatPair (s : String) : Option (Nat × Nat) :=
  match s.splitOn "," with
  | [a, b] => do
    let na ← a.trimAscii.toString.toNat?
    let nb ← b.trimAscii.toString.toNat?
    return (na, nb)
  | _ => none

private def parseBlockLine (s : String) : Option ArtifactBlock :=
  match s.splitOn "," with
  | [a, b, c] => do
    let bo ← a.trimAscii.toString.toNat?
    let sp ← b.trimAscii.toString.toNat?
    let ic ← c.trimAscii.toString.toNat?
    return { byteOff := bo, startPc := sp, insnCount := ic }
  | _ => none

private def versionOfNat (v : Nat) : Option Sbpf.Version :=
  match v with
  | 0 => some .v0
  | 1 => some .v1
  | 2 => some .v2
  | 3 | 4 => some .v3
  | _ => none

/-- Parse a line-oriented compilation artifact emitted by `export_validation_artifact`. -/
def parseArtifact (content : String) : Except String CompiledArtifact := do
  let mut rawVer : Option Nat := none
  let mut isLazy : Option Bool := none
  let mut usedBytes : Nat := 0
  let mut codeBytes : Nat := 0
  let mut hotLen : Nat := 0
  let mut numSlots : Nat := 0
  let mut stackFrameSize : Nat := 4096
  let mut maxCallDepth : Nat := 64
  let mut helperOffs : HelperOffsets := {}
  let mut sbpfHex : String := ""
  let mut x64Hex : String := ""
  let mut blocks : Array ArtifactBlock := #[]
  let mut batchSpans : Array BatchSpan := #[]
  let mut pcOffsets : Array (Nat × Nat) := #[]
  let mut helpers : Array (String × Nat) := #[]
  for rawLine in content.splitOn "\n" do
    let line := rawLine.trimAscii.toString
    if line.isEmpty || line.startsWith "#" then
      continue
    match line.splitOn "=" with
    | [k, v] =>
      let key := k.trimAscii.toString
      let val := v.trimAscii.toString
      if key == "version" then
        let some n := val.toNat? | throw s!"ERR_PARSE: bad version '{val}'"
        rawVer := some n
      else if key == "mode" then
        if val == "eager" then isLazy := some false
        else if val == "lazy" then isLazy := some true
        else throw s!"ERR_PARSE: unknown mode '{val}'"
      else if key == "used_bytes" then
        let some n := val.toNat? | throw s!"ERR_PARSE: bad used_bytes '{val}'"
        usedBytes := n
      else if key == "code_bytes" then
        let some n := val.toNat? | throw s!"ERR_PARSE: bad code_bytes '{val}'"
        codeBytes := n
      else if key == "hot_len" then
        let some n := val.toNat? | throw s!"ERR_PARSE: bad hot_len '{val}'"
        hotLen := n
      else if key == "num_slots" then
        let some n := val.toNat? | throw s!"ERR_PARSE: bad num_slots '{val}'"
        numSlots := n
      else if key == "stack_frame_size" then
        let some n := val.toNat? | throw s!"ERR_PARSE: bad stack_frame_size '{val}'"
        stackFrameSize := n
      else if key == "max_call_depth" then
        let some n := val.toNat? | throw s!"ERR_PARSE: bad max_call_depth '{val}'"
        maxCallDepth := n
      else if key == "helpers" then
        let parts := val.splitOn ","
        if parts.length == 10 then
          let nums := parts.filterMap (fun s => s.trimAscii.toString.toNat?)
          if nums.length == 10 then
            let arr := nums.toArray
            helperOffs := {
              memR1 := arr[0]!, memR2 := arr[1]!, memR4 := arr[2]!, memR8 := arr[3]!,
              memW1 := arr[4]!, memW2 := arr[5]!, memW4 := arr[6]!, memW8 := arr[7]!,
              rceR  := arr[8]!, rceW  := arr[9]!
            }
      else if key == "sbpf_hex" then
        sbpfHex := val
      else if key == "x64_hex" then
        x64Hex := val
      else if key == "block" then
        let some b := parseBlockLine val | throw s!"ERR_PARSE: bad block '{val}'"
        blocks := blocks.push b
      else if key == "batch_span" then
        let some b := parseBlockLine val | throw s!"ERR_PARSE: bad batch_span '{val}'"
        batchSpans := batchSpans.push { batchStart := b.byteOff, batchHotEnd := b.startPc, batchTotalEnd := b.insnCount }
      else if key == "pc_off" then
        let some p := parseNatPair val | throw s!"ERR_PARSE: bad pc_off '{val}'"
        pcOffsets := pcOffsets.push p
      else if key == "helper" then
        match val.splitOn "," with
        | [name, offStr] =>
          let some off := offStr.trimAscii.toString.toNat? | throw s!"ERR_PARSE: bad helper '{val}'"
          helpers := helpers.push (name, off)
        | _ => throw s!"ERR_PARSE: bad helper '{val}'"
      else
        pure ()
    | _ =>
      throw s!"ERR_PARSE: malformed line '{line}'"
  let some rv := rawVer | throw "ERR_PARSE: missing version"
  let some ver := versionOfNat rv | throw s!"ERR_PARSE: unsupported version {rv}"
  let some lazyFlag := isLazy | throw "ERR_PARSE: missing mode"
  let some sbpfText := decodeHex sbpfHex | throw "ERR_PARSE: invalid sbpf_hex"
  let some x64Code := decodeHex x64Hex | throw "ERR_PARSE: invalid x64_hex"
  if usedBytes == 0 then usedBytes := x64Code.size
  if codeBytes == 0 then codeBytes := x64Code.size
  if hotLen == 0 then hotLen := usedBytes
  if numSlots == 0 then numSlots := sbpfText.size / 8
  return {
    version := ver, rawVersion := rv, isLazy := lazyFlag,
    usedBytes, codeBytes, hotLen, numSlots,
    stackFrameSize, maxCallDepth, helperOffs,
    sbpfText, x64Code, blocks, batchSpans, pcOffsets, helpers
  }

/-- Whether a decoded x86-64 `ProdInsn` writes to `rbp`. -/
private def writesRbp : ProdInsn → Bool
  | .movRR64 d _ | .movRR32 d _ | .movImm64 d _ | .movImm32 d _ | .movsx64_32 d _
  | .addRR64 d _ | .addRR32 d _ | .addImm64 d _ | .addImm32 d _
  | .subRR64 d _ | .subRR32 d _ | .subImm64 d _ | .subImm32 d _
  | .andRR64 d _ | .andRR32 d _ | .andImm64 d _ | .andImm32 d _
  | .orRR64 d _  | .orRR32 d _  | .orImm64 d _  | .orImm32 d _
  | .xorRR64 d _ | .xorRR32 d _ | .xorImm64 d _ | .xorImm32 d _
  | .neg64 d | .neg32 d | .imulRR64 d _ | .imulRR32 d _ | .bsr64 d _ | .cmove64 d _ | .imulImm64 d _ _ | .imulImm32 d _ _
  | .shlImm64 d _ | .shrImm64 d _ | .sarImm64 d _ | .shlCl64 d | .shrCl64 d | .sarCl64 d
  | .shlImm32 d _ | .shrImm32 d _ | .sarImm32 d _ | .shlCl32 d | .shrCl32 d | .sarCl32 d
  | .rol16Imm d _ | .rol64Imm d _ | .ror64Imm d _ | .rol32Imm d _ | .ror32Imm d _
  | .bswap32 d | .bswap64 d
  | .load64 d _ _ | .load32 d _ _ | .load32s d _ _ | .load16z d _ _ | .load8z d _ _
  | .loadSib64 d _ _ _ | .loadSib32 d _ _ _ | .loadSib16z d _ _ _ | .loadSib8z d _ _ _
  | .leaRip d _ | .leaDisp64 d _ _ | .leaSib64 d _ _ _ _
  | .popReg d => d == .rbp
  | _ => false

/-- Whether a decoded x86-64 `ProdInsn` is an unconditional control transfer (cannot fall through). -/
private def isUncondX64Term : ProdInsn → Bool
  | .jmpRel32 _ | .jmpReg _ | .ret => true
  | _ => false

/-- Check if an x86-64 instruction is a pure flag-setting comparison (`cmp`/`test`, no register writes). -/
private def isFlagOnlyCmp : ProdInsn → Bool
  | .cmpRR64 _ _ | .cmpRR32 _ _ | .cmpImm64 _ _ | .cmpImm32 _ _
  | .testRR64 _ _ | .testRR32 _ _ | .testImm64 _ _ | .testImm32 _ _ => true
  | _ => false

/-- Check if an sBPF instruction is a trailing block terminator whose preceding prefix
    can be cleanly verified alongside the certified terminator validator. -/
private def isPureTrailingTerm : Sbpf.Insn → Bool
  | .ja _ | .exit | .callImm _ | .callSyscall _ | .callReg _
  | .jcc64Imm _ _ _ _ | .jcc64Reg _ _ _ _ | .jcc32Imm _ _ _ _ | .jcc32Reg _ _ _ _ => true
  | _ => false

/-- Check whether offset `bo` lies in a hot code region (Eager `[0, hotLen)` or Lazy `[batchStart, batchHotEnd)`). -/
private def isHotBlockOff (art : CompiledArtifact) (bo : Nat) : Bool := Id.run do
  if !art.isLazy then
    return bo < art.hotLen
  if art.batchSpans.isEmpty then
    return true
  for sp in art.batchSpans do
    if sp.batchStart ≤ bo && bo < sp.batchHotEnd then
      return true
  return false

/-- Check whether an x86-64 instruction only loads scratch `rax` (e.g. `mov eax, next_pc` before
    `jmp LBL_EXIT_HELPER`, never touching guest regs `r0..r9`, `r15`, or `rbp`). -/
private def isScratchRaxLoad : ProdInsn → Bool
  | .movImm32 .rax _ | .movImm64 .rax _ | .xorRR32 .rax .rax => true
  | _ => false

/-- Decode `count` consecutive sBPF instructions starting at `startPc`, returning
    `(decodedInsns, endPc)` where `endPc` is the sBPF PC immediately after the last instruction. -/
private def decodeSbpfBlock (ver : Sbpf.Version) (text : ByteArray) (numSlots startPc count : Nat) :
    Option (Array (Nat × UInt8 × Sbpf.Insn) × Nat) := Id.run do
  let mut out : Array (Nat × UInt8 × Sbpf.Insn) := #[]
  let mut pc := startPc
  let mut rem := count
  while rem > 0 do
    if pc >= numSlots then return none
    let some raw := readRawWord text pc | return none
    -- In sBPF V0..V2 (`!ver.staticSyscalls`), `0x85` encodes a 32-bit Murmur3 symbol hash
    -- in `imm` regardless of `src ∈ {0, 1}` (resolved to either syscall or internal call).
    if !ver.staticSyscalls && raw.opc == 0x85 then
      out := out.push (pc, raw.opc, .callSyscall raw.imm)
      pc := pc + 1
      rem := rem - 1
    else
      match Sbpf.decodeAt ver text pc with
      | .error _ => return none
      | .ok insn =>
        -- Pass 9F (`Ja`-to-tiny-`exit` / `Ja -> Ja` epilogue folding): when an unconditional `ja off`
        -- occurs strictly BEFORE the end of the `ic`-instruction trace (`rem > 1`), follow `pc + 1 + off`
        -- directly and omit the folded 0-byte `ja` from the emitted body list while keeping its 1 CU!
        match insn with
        | .ja off =>
          if rem > 1 then
            let tgt : Int := (pc : Int) + 1 + off.toInt
            if tgt < 0 || tgt.toNat >= numSlots then return none
            pc := tgt.toNat
            rem := rem - 1
            continue
          else
            out := out.push (pc, raw.opc, insn)
            pc := pc + insn.slots
            rem := rem - 1
        | _ =>
          out := out.push (pc, raw.opc, insn)
          pc := pc + insn.slots
          rem := rem - 1
  return some (out, pc)

/-- Check if an sBPF instruction is pure ALU/LDDW (eligible for kernel-verified semantic check). -/
private def isPureAluSbpfInsn : Sbpf.Insn → Bool
  | .lddw dst _ => dst.toNat < 10
  | .alu64Imm op dst _ =>
    dst.toNat < 10 &&
    match op with
    | .add | .sub | .mul | .or | .and | .lsh | .rsh | .neg | .xor | .mov | .arsh => true
    | _ => false
  | .alu64Reg op dst src =>
    dst.toNat < 10 && src.toNat < 10 &&
    match op with
    | .add | .sub | .mul | .or | .and | .xor | .mov => true
    | _ => false
  | .alu32Imm op dst _ =>
    dst.toNat < 10 &&
    match op with
    | .add | .sub | .mul | .or | .and | .lsh | .rsh | .neg | .xor | .mov | .arsh => true
    | _ => false
  | .alu32Reg op dst src =>
    dst.toNat < 10 && src.toNat < 10 &&
    match op with
    | .add | .sub | .mul | .or | .and | .xor | .mov => true
    | _ => false
  | _ => false

/-- Check if a block starts with a recognized `PureLeafFast` / `PureLeafSuperblock` wrapper
    (`lea rcx, [r15+limit]; cmp [r15+frames_ptr], rcx; jae cold; sub [r15], k; js cold`) or
    (`mov rdx, [r15+frames_ptr]; lea rcx, [r15+limit]; cmp rdx, rcx; jae cold; sub [r15], k; js cold`)
    or loop preheader, returning `some k` when valid. -/
private def decodeWrapperCuCost (insns : Array DecItem) : Option Int32 :=
  -- PureLeafFast: leaDisp64 rcx r15 _, cmpMemRR64 r15 _ rcx, jccRel32 ae rel, subMemImm64 r15 0 k, jccRel32 s rel2
  if insns.size ≥ 5 then
    match insns[0]!.2.1, insns[1]!.2.1, insns[2]!.2.1, insns[3]!.2.1, insns[4]!.2.1 with
    | .leaDisp64 .rcx .r15 _, .cmpMemRR64 .r15 _ .rcx, .jccRel32 .ae r1,
      .subMemImm64 .r15 0 k, .jccRel32 .s r2 =>
      if r1 != 0 && r2 != 0 then some k else none
    | _, _, _, _, _ =>
      if insns.size ≥ 6 then
        match insns[0]!.2.1, insns[1]!.2.1, insns[2]!.2.1, insns[3]!.2.1, insns[4]!.2.1, insns[5]!.2.1 with
        | .load64 .rdx .r15 _, .leaDisp64 .rcx .r15 _, .cmpRR64 .rdx .rcx, .jccRel32 .ae r1,
          .subMemImm64 .r15 0 k, .jccRel32 .s r2 =>
          if r1 != 0 && r2 != 0 then some k else none
        | _, _, _, _, _, _ => none
      else none
  else none

/-- Check whether `insns` contains a recognized `subMemImm64 .r15 0 k` inside a loop-hoisted
    or specialized wrapper block. -/
private def findAnyCuSub (insns : Array DecItem) : Option Int32 := Id.run do
  let limit := min insns.size 12
  for i in [:limit] do
    match insns[i]!.2.1 with
    | .subMemImm64 .r15 0 k => return some k
    | _ => pure ()
  return none

/-- Find the smallest offset `> bo` and `≤ regionEnd` among `sortedOffs` (binary search, O(log N)). -/
private def nextOffsetAfter (sortedOffs : Array Nat) (bo regionEnd : Nat) : Nat := Id.run do
  let mut lo : Nat := 0
  let mut hi : Nat := sortedOffs.size
  while lo < hi do
    let mid := (lo + hi) / 2
    if sortedOffs[mid]! ≤ bo then
      lo := mid + 1
    else
      hi := mid
  if lo < sortedOffs.size then
    let cand := sortedOffs[lo]!
    if cand ≤ regionEnd then return cand
  return regionEnd

/-- Binary search check whether `sortedOffs` contains `target`. -/
private def sortedContains (sortedOffs : Array Nat) (target : Nat) : Bool := Id.run do
  let mut lo : Nat := 0
  let mut hi : Nat := sortedOffs.size
  while lo < hi do
    let mid := (lo + hi) / 2
    let v := sortedOffs[mid]!
    if v == target then return true
    else if v < target then lo := mid + 1
    else hi := mid
  return false

/-- Compute the end byte offset of block `idx` in a sorted `blocks` array, respecting `hotLen`,
    lazy `batchSpans`, and all published block / `pc_off` entry boundaries (so e.g. a hoisted
    loop hot entry at `pc_off` immediately following `block[i]` cleanly bounds `block[i]`!). -/
private def blockEndOffset (art : CompiledArtifact) (sortedEntryOffs : Array Nat) (bo : Nat) : Nat :=
  let regionEnd := Id.run do
    if art.isLazy && !art.batchSpans.isEmpty then
      for sp in art.batchSpans do
        if sp.batchStart ≤ bo && bo < sp.batchHotEnd then
          return sp.batchHotEnd
        if sp.batchHotEnd ≤ bo && bo < sp.batchTotalEnd then
          return sp.batchTotalEnd
      return art.usedBytes
    else if !art.isLazy && bo < art.hotLen then
      return art.hotLen
    else
      return art.usedBytes
  nextOffsetAfter sortedEntryOffs bo regionEnd

/-- Look up the sBPF `start_pc` associated with an exact byte offset `off` (checking `sortedBlocks`
    first, then `pcOffsets` for loop hot entries that emit `block_entries` on their cold path). -/
private def lookupStartPcAtOff (sortedBlocks : Array ArtifactBlock) (pcOffsets : Array (Nat × Nat))
    (off : Nat) : Option Nat := Id.run do
  let mut lo : Nat := 0
  let mut hi : Nat := sortedBlocks.size
  while lo < hi do
    let mid := (lo + hi) / 2
    let v := sortedBlocks[mid]!.byteOff
    if v == off then return some sortedBlocks[mid]!.startPc
    else if v < off then lo := mid + 1
    else hi := mid
  for (pc, poff) in pcOffsets do
    if poff == off then return some pc
  return none

/-- Extract `(baseReg, disp, width, isStore)` for any base+disp load/store `ProdInsn`. -/
private def memAccessMeta : ProdInsn → Option (X64.Reg × Int32 × MemWidth × Bool)
  | .load8z _ b d          => some (b, d, .b1, false)
  | .load16z _ b d         => some (b, d, .b2, false)
  | .load32 _ b d          => some (b, d, .b4, false)
  | .load32s _ b d         => some (b, d, .b4, false)
  | .load64 _ b d          => some (b, d, .b8, false)
  | .store8 b _ d          => some (b, d, .b1, true)
  | .store16 b _ d         => some (b, d, .b2, true)
  | .store32 b _ d         => some (b, d, .b4, true)
  | .store64 b _ d         => some (b, d, .b8, true)
  | .storeMemImm8 b d _    => some (b, d, .b1, true)
  | .storeMemImm16 b d _   => some (b, d, .b2, true)
  | .storeMemImm32 b d _   => some (b, d, .b4, true)
  | .storeMemImm64 b d _   => some (b, d, .b8, true)
  | _ => none

/-- Identify whether a `callRel32` target offset is one of the 8 `LBL_MEM_{R,W}{1,2,4,8}` helpers. -/
private def classifyMemHelper (h : HelperOffsets) (tgt : Int) : Option (Bool × MemWidth) :=
  if tgt ≤ 0 then none
  else
    let t := tgt.toNat
    if h.memR1 > 0 && t == h.memR1 then some (false, .b1)
    else if h.memR2 > 0 && t == h.memR2 then some (false, .b2)
    else if h.memR4 > 0 && t == h.memR4 then some (false, .b4)
    else if h.memR8 > 0 && t == h.memR8 then some (false, .b8)
    else if h.memW1 > 0 && t == h.memW1 then some (true, .b1)
    else if h.memW2 > 0 && t == h.memW2 then some (true, .b2)
    else if h.memW4 > 0 && t == h.memW4 then some (true, .b4)
    else if h.memW8 > 0 && t == h.memW8 then some (true, .b8)
    else none

/-- Extract the register written by a `ProdInsn` (if any), for untouched-guest-reg & RCE tracking. -/
private def prodWrittenReg? : ProdInsn → Option X64.Reg
  | .movRR64 d _ | .movRR32 d _ | .movImm64 d _ | .movImm32 d _ | .movsx64_32 d _
  | .addRR64 d _ | .addRR32 d _ | .addImm64 d _ | .addImm32 d _
  | .subRR64 d _ | .subRR32 d _ | .subImm64 d _ | .subImm32 d _
  | .andRR64 d _ | .andRR32 d _ | .andImm64 d _ | .andImm32 d _
  | .orRR64 d _  | .orRR32 d _  | .orImm64 d _  | .orImm32 d _
  | .xorRR64 d _ | .xorRR32 d _ | .xorImm64 d _ | .xorImm32 d _
  | .neg64 d | .neg32 d | .imulRR64 d _ | .imulRR32 d _ | .bsr64 d _ | .cmove64 d _ | .imulImm64 d _ _ | .imulImm32 d _ _
  | .shlImm64 d _ | .shrImm64 d _ | .sarImm64 d _ | .shlCl64 d | .shrCl64 d | .sarCl64 d
  | .shlImm32 d _ | .shrImm32 d _ | .sarImm32 d _ | .shlCl32 d | .shrCl32 d | .sarCl32 d
  | .rol16Imm d _ | .rol64Imm d _ | .ror64Imm d _ | .rol32Imm d _ | .ror32Imm d _
  | .bswap32 d | .bswap64 d
  | .load64 d _ _ | .load32 d _ _ | .load32s d _ _ | .load16z d _ _ | .load8z d _ _
  | .loadSib64 d _ _ _ | .loadSib32 d _ _ _ | .loadSib16z d _ _ _ | .loadSib8z d _ _ _
  | .leaRip d _ | .leaDisp64 d _ _ | .leaSib64 d _ _ _ _
  | .addRegMem64 d _ _ | .addRegMemSib64 d _ _ _
  | .subRegMem64 d _ _ | .subRegMemSib64 d _ _ _
  | .popReg d => some d
  | _ => none

/-- Exact call-site displacement on `[rax + disp]` after `call LBL_MEM_{R,W}{w}` (Pass 19B):
    `emit_mem_resolve_fast_hot` preserves `rcx` and returns `host_ptr + (w - 1)` in `rax`,
    so the call site accesses `[rax - (w - 1)]` (`0` for `b1`, `-1` for `b2`, `-3` for `b4`, `-7` for `b8`). -/
private def memHelperDisp (w : MemWidth) : Int32 :=
  Int32.ofInt (1 - (w.bytes.toNat : Int))

/-- **Tier 1 Check:** After EVERY `call LBL_MEM_{R,W}{w}` in a block, verify that the immediately
    following access on `[rax]` matches the EXACT direction (`isStore`), width (`w`), and offset (`1 - w`)!
    Catches wrong width (`load16z` after `LBL_MEM_R4`), wrong offset (`[rax + 4]`), or read/write mismatch. -/
private def checkMemHelperCallSites (blkIdx bo sp : Nat) (h : HelperOffsets)
    (decArr : Array DecItem) : Except String Nat := do
  let mut memCallsVerified : Nat := 0
  for k in [:decArr.size] do
    let (ioff, xi, ilen) := decArr[k]!
    match xi with
    | .callRel32 rel =>
      let tgt : Int := (ioff + ilen : Int) + rel.toInt
      if let some (isStore, w) := classifyMemHelper h tgt then
        let mut nextIdx := k + 1
        if isStore && nextIdx < decArr.size then
          match decArr[nextIdx]!.2.1 with
          | .load64 .rcx .rbp (-48) =>
            nextIdx := nextIdx + 1
            if nextIdx < decArr.size then
              match decArr[nextIdx]!.2.1 with
              | .subRegMem64 .rcx .r15 _ | .addRegMem64 .rcx .r15 _ => nextIdx := nextIdx + 1
              | _ => pure ()
          | _ => pure ()
        if nextIdx ≥ decArr.size then
          throw s!"ERR_TIER1_MEM: block[{blkIdx}] bo={bo} sp={sp} call LBL_MEM at off={ioff} missing following [rax] access"
        let (aOff, aInsn, _) := decArr[nextIdx]!
        let expDisp := memHelperDisp w
        match memAccessMeta aInsn with
        | some (.rax, disp, aw, aIsStore) =>
          if aIsStore != isStore || aw != w || disp != expDisp then
            throw s!"ERR_TIER1_MEM: block[{blkIdx}] bo={bo} sp={sp} off={aOff} after LBL_MEM({isStore},{repr w}) got ({aIsStore},{repr aw},disp={disp.toInt}) ({repr aInsn})"
          memCallsVerified := memCallsVerified + 1
        | _ =>
          throw s!"ERR_TIER1_MEM: block[{blkIdx}] bo={bo} sp={sp} off={aOff} after LBL_MEM expected [rax+{expDisp.toInt}] access, got {repr aInsn}"
    | _ => pure ()
  return memCallsVerified

/-- **Tier 1 Check:** Validate the trailing sBPF `Jcc` comparison + conditional branch polarity
    using the kernel-verified `validateJccSequence` (`Tier1MemBranchProofs.validateJccSequence_sound`)!
    Throws `ERR_TIER1_BRANCH` on ANY wrong condition code (e.g. `ja` → `jae` or `jg`, wrong sign/polarity)! -/
private def checkTier1JccTerminator (blkIdx bo sp blkEnd : Nat)
    (sbpfArr : Array (Nat × UInt8 × Sbpf.Insn))
    (expectedFtPc : Nat) (termBranchTgt : Option Nat)
    (decArr : Array DecItem) (bodyStart : Nat)
    (sortedBlocks : Array ArtifactBlock) (pcOffsets : Array (Nat × Nat)) : Except String Bool := do
  if sbpfArr.isEmpty then return false
  let lastSbpf := sbpfArr[sbpfArr.size - 1]!.2.2
  let jccInfo? : Option (Bool × JmpCond × Sbpf.Reg × Option Sbpf.Reg × Int32) :=
    match lastSbpf with
    | .jcc64Imm c d _ imm => some (false, c, d, none, imm)
    | .jcc64Reg c d s _   => some (false, c, d, some s, 0)
    | .jcc32Imm c d _ imm => some (true,  c, d, none, imm)
    | .jcc32Reg c d s _   => some (true,  c, d, some s, 0)
    | _ => none
  let some (is32, cond, dst, rhsReg?, imm) := jccInfo? | return false
  let nSb := sbpfArr.size
  if nSb ≥ 4 then
    let prev1 := sbpfArr[nSb - 2]!.2.2
    let prev2 := sbpfArr[nSb - 3]!.2.2
    match prev1, prev2 with
    | .alu64Imm .mov _ 0, .jcc64Imm _ _ 1 _ | .alu64Imm .mov _ 0, .jcc64Reg _ _ _ 1
    | .alu64Imm .mov _ 0, .jcc32Imm _ _ 1 _ | .alu64Imm .mov _ 0, .jcc32Reg _ _ _ 1
    | .alu64Imm .and _ 1, .alu64Imm .mov _ 0 => return false
    | _, _ => pure ()
  let mut endIdx := decArr.size
  for k in [:decArr.size] do
    let (kOff, ki, _) := decArr[k]!
    if kOff ≥ bodyStart then
      match ki with
      | .jmpRel32 _ | .ret =>
        endIdx := k
        break
      | _ => pure ()
  if endIdx == 0 then return false
  let (jOff, jInsn, jLen) := decArr[endIdx - 1]!
  if jOff < bodyStart then return false
  let .jccRel32 emittedCond jRel := jInsn | return false
  let ftPc? :=
    if endIdx < decArr.size then
      match decArr[endIdx]! with
      | (tOff, .jmpRel32 tRel, tLen) =>
        let tInt : Int := (tOff + tLen : Int) + tRel.toInt
        if tInt ≥ 0 then lookupStartPcAtOff sortedBlocks pcOffsets tInt.toNat else none
      | _ => lookupStartPcAtOff sortedBlocks pcOffsets blkEnd
    else
      lookupStartPcAtOff sortedBlocks pcOffsets blkEnd
  let jTgtInt : Int := (jOff + jLen : Int) + jRel.toInt
  let jTgtPc? := if jTgtInt ≥ 0 then lookupStartPcAtOff sortedBlocks pcOffsets jTgtInt.toNat else none
  let inverted : Bool :=
    termBranchTgt.isSome && ftPc? == termBranchTgt && termBranchTgt != some expectedFtPc &&
    (jTgtPc? == some expectedFtPc || jTgtPc?.isNone)
  let cmpInsns : List ProdInsn :=
    if endIdx ≥ 2 then
      let (cOff, ci, _) := decArr[endIdx - 2]!
      if cOff ≥ bodyStart && isFlagOnlyCmp ci then [ci] else []
    else []
  if validateJccSequence is32 cond dst rhsReg? imm cmpInsns emittedCond inverted true then
    return true
  let expectedCond := if inverted then invertCond (mapJmpCond cond) else mapJmpCond cond
  if !cmpInsns.isEmpty && validateJccSequence is32 cond dst rhsReg? imm cmpInsns expectedCond inverted false then
    throw s!"ERR_TIER1_BRANCH: block[{blkIdx}] bo={bo} sp={sp} off={jOff} jcc condition mismatch: emitted {repr emittedCond}, expected {repr expectedCond} (sbpf={repr cond}, inverted={inverted})"
  return false

/-- Whether `insn` puts the address that a load or store asks a `LBL_MEM_*` helper for, `base + off`, into `rax`. -/
private def isMemAddr (base : Sbpf.Reg) (off : Int16) (insn : ProdInsn) : Bool :=
  match sbpfRegToX64 base.toNat, insn with
  | some xb, .movRR64 .rax b => b == xb && off == 0
  | some xb, .leaDisp64 .rax b d => b == xb && d.toInt == off.toInt
  | _, _ => false

/-- Whether a block that ends in a conditional jump compares what sBPF compares and goes where sBPF goes, both ways.
    `startsAt pc off`: the code of `pc` starts at `off`. Flags left by the instruction before, without a compare of
    their own, are not accepted: nothing checks that they are the right ones. -/
private def jccEndMatches (lastSbpf : Sbpf.Insn) (takenPc? : Option Nat) (nextPc blkEnd bodyStart : Nat)
    (decArr : Array DecItem) (startsAt : Nat → Nat → Bool) : Bool := Id.run do
  let some taken := takenPc? | return false
  let (is32, cond, dst, rhs?, imm) ← match lastSbpf with
    | .jcc64Imm c d _ imm => pure (false, c, d, none, imm)
    | .jcc64Reg c d s _   => pure (false, c, d, some s, 0)
    | .jcc32Imm c d _ imm => pure (true,  c, d, none, imm)
    | .jcc32Reg c d s _   => pure (true,  c, d, some s, 0)
    | _ => return false
  let goal (off len : Nat) (rel : Int32) : Nat := ((off + len : Int) + rel.toInt).toNat
  let n := decArr.size
  let (j, elseOff) := match decArr[n - 1]! with
    | (off, .jmpRel32 rel, len) => (n - 1, goal off len rel)
    | _ => (n, blkEnd)
  if j < 2 then return false
  let (jOff, .jccRel32 emitted rel, jLen) := decArr[j - 1]! | return false
  let (cOff, cmp, _) := decArr[j - 2]!
  if cOff < bodyStart || !isFlagOnlyCmp cmp then return false
  let jumpOff := goal jOff jLen rel
  return (startsAt taken jumpOff && startsAt nextPc elseOff &&
      validateJccSequence is32 cond dst rhs? imm [cmp] emitted false false) ||
    (startsAt nextPc jumpOff && startsAt taken elseOff &&
      validateJccSequence is32 cond dst rhs? imm [cmp] emitted true false)

/-- **Tier 1 Symbolic ALU + Div/Mod + Extended ALU + Memory + Branch/Call/Syscall/Exit Block Validator:**
    Symbolically validates hot blocks containing `ldx`/`stx`/`stImm` (stack-fast `r10`-relative,
    `last_mem_rax` cached, and direct-mapped `LBL_MEM_*`) + ALU/LDDW/LEA + Div/Mod (`#DE`-guarded
    & strength-reduced) + Extended ALU (`endian`, `hor64`, reg-shifts, `uhmul`/`shmul`) +
    optional trailing `JA`/`EXIT`/`Jcc`/`CALL_IMM`/`SYSCALL`/`CALL_REG`. Enforces strict
    untouched-guest-register non-clobber AND exact stack-fast offset/width & div/mod guard checks! -/
private def validateTier1MemBlock (ver : Sbpf.Version) (stackFrameSize : Nat)
    (h : HelperOffsets) (eh : ExtHelperOffsets) (blkIdx bo sp : Nat)
    (sbpfArr : Array (Nat × UInt8 × Sbpf.Insn))
    (callTermOpt : Option (Nat × ValidatedTermKind))
    (decArr : Array DecItem) (bodyStart : Nat) : Except String (Bool × Bool × Bool) := do
  let nSb := sbpfArr.size
  if nSb == 0 then return (false, false, false)
  let hasTrailingTerm := isPureTrailingTerm sbpfArr[nSb - 1]!.2.2
  let bodyLen := if hasTrailingTerm then nSb - 1 else nSb
  let mut hasMemOrExt := false
  let mut hasDivMod := false
  let mut eligible := true
  for idx in [:bodyLen] do
    let insn := sbpfArr[idx]!.2.2
    match insn with
    | .ldx _ d s _ =>
      if d.toNat < 10 && s.toNat ≤ 10 then hasMemOrExt := true else eligible := false
    | .stx _ d s _ =>
      if d.toNat ≤ 10 && s.toNat ≤ 10 then hasMemOrExt := true else eligible := false
    | .stImm _ d _ _ =>
      if d.toNat ≤ 10 then hasMemOrExt := true else eligible := false
    | .alu64Reg op d 10 =>
      if d.toNat < 10 &&
         (match op with | .add | .sub | .mul | .or | .and | .xor | .mov => true | _ => false) then
        hasMemOrExt := true
      else eligible := false
    | _ =>
      if isDivModSbpfInsn insn then
        hasMemOrExt := true; hasDivMod := true
      else if isExtAluSbpfInsn insn then
        hasMemOrExt := true
      else if !isPureAluSbpfInsn insn then
        eligible := false
  if !eligible || !hasMemOrExt then return (false, false, false)
  for k in [:decArr.size] do
    if (matchRceCheckPreamble h.rceR h.rceW decArr k eh.rceSpecHelpers eh.rceConstR eh.rceConstW).isSome then
      return (false, false, false)

  let mut endIdx := decArr.size
  let mut jccOk := true
  if hasTrailingTerm && endIdx > 0 then
    match callTermOpt with
    | some (pEnd, _) =>
      endIdx := pEnd
    | none =>
      let mut termWasRet := false
      for k in [:decArr.size] do
        let (kOff, ki, _) := decArr[k]!
        if kOff ≥ bodyStart then
          match ki with
          | .jmpRel32 _ => endIdx := k; break
          | .ret => endIdx := k; termWasRet := true; break
          | _ => pure ()
      match sbpfArr[nSb - 1]!.2.2 with
      | .exit =>
        if termWasRet then
          while endIdx > 0 do
            let (mOff, mi, _) := decArr[endIdx - 1]!
            let isEp := match mi with
              | .subMemImm64 .rbp (-48) _ | .subImm64 .rcx _ | .load64 .r13 .rcx (-32)
              | .load64 .r12 .rcx (-40) | .load64 .rbx .rcx (-48)
              | .loadSib64 .r13 .r15 .rcx _ | .loadSib64 .r12 .r15 .rcx _
              | .loadSib64 .rbx .r15 .rcx _ | .loadSib64 .r13 .r15 .rdx _
              | .loadSib64 .r12 .r15 .rdx _ | .loadSib64 .rbx .r15 .rdx _
              | .subMemImm64 .r15 3376 48
              | .load64 .rcx .r15 3376 | .load64 .rdx .r15 3376 => true
              | _ => false
            if mOff ≥ bodyStart && isEp then endIdx := endIdx - 1
            else break
        else
          let (mOff, mi, _) := decArr[endIdx - 1]!
          if mOff ≥ bodyStart && isScratchRaxLoad mi then endIdx := endIdx - 1
      | .jcc64Imm _ _ _ _ | .jcc64Reg _ _ _ _ | .jcc32Imm _ _ _ _ | .jcc32Reg _ _ _ _ =>
        match decArr[endIdx - 1]! with
        | (jOff, .jccRel32 _ _, _) =>
          if jOff ≥ bodyStart then
            endIdx := endIdx - 1
            if endIdx > 0 then
              let (cOff, ci, _) := decArr[endIdx - 1]!
              if cOff ≥ bodyStart && isFlagOnlyCmp ci then
                endIdx := endIdx - 1
                if endIdx > 0 then
                  let (mOff, mi, _) := decArr[endIdx - 1]!
                  if mOff ≥ bodyStart && isScratchRaxLoad mi then
                    endIdx := endIdx - 1
        | _ => jccOk := false
      | .callImm _ | .callSyscall _ | .callReg _ =>
        jccOk := false
      | _ => pure ()

  let mut xi : Nat := 0
  while xi < endIdx && decArr[xi]!.1 < bodyStart do
    xi := xi + 1

  -- Enforce strict untouched-guest-register non-clobber across the block!
  let mut allowedDsts : Array X64.Reg := #[]
  for idx in [:bodyLen] do
    let dOpt : Option Nat :=
      match sbpfArr[idx]!.2.2 with
      | .lddw d _ | .alu64Imm _ d _ | .alu64Reg _ d _ | .alu32Imm _ d _ | .alu32Reg _ d _
      | .endian _ d | .ldx _ d _ _ => some d.toNat
      | _ => none
    if let some dn := dOpt then
      if let some xr := sbpfRegToX64 dn then
        allowedDsts := allowedDsts.push xr
  for k in [xi : endIdx] do
    let (ioff, insn, _) := decArr[k]!
    if let some wr := prodWrittenReg? insn then
      let isGuest := (List.range 10).any (fun r => sbpfRegToX64 r == some wr)
      if isGuest && !allowedDsts.contains wr then
        throw s!"ERR_SEMANTIC_BLOCK: block[{blkIdx}] bo={bo} sp={sp} off={ioff} memory block clobbers untouched guest register {repr wr} ({repr insn})"

  let mut stackOff : Array (Option Int) := Array.replicate 11 none
  stackOff := stackOff.set! 10 (some 0)
  let hostR10Bias : Int := if ver.manualStackFrameBump then 0 else 128
  let mut lastMem : Option (Nat × Int16 × MemWidth × Bool) := none
  let mut si : Nat := 0
  let mut ok := jccOk
  while ok && si < bodyLen do
    let sb := sbpfArr[si]!.2.2
    let stackFastOff? (baseReg : Nat) (off : Int16) (w : MemWidth) : Option Int32 :=
      if baseReg < 11 then
        match stackOff[baseReg]! with
        | some boff =>
          let tot := boff + off.toInt
          if -(stackFrameSize : Int) ≤ tot && tot + (w.bytes.toNat : Int) ≤ 0 then
            some (Int32.ofInt (tot + hostR10Bias))
          else none
        | none => none
      else none
    match sb with
    | .ldx w dst src off =>
      let some xd := sbpfRegToX64 dst.toNat | ok := false; break
      if let some tot := stackFastOff? src.toNat off w then
        if xi < endIdx && decArr[xi]!.2.1 == .load64 .rcx .rbp (-48) then
          xi := xi + 1
        if xi < endIdx && isExactLoad w xd .rcx tot decArr[xi]!.2.1 then
          xi := xi + 1
        else
          if xi < endIdx then
            let (mOff, mInsn, _) := decArr[xi]!
            match memAccessMeta mInsn with
            | some (.rcx, disp, aw, false) =>
              throw s!"ERR_TIER1_MEM: block[{blkIdx}] bo={bo} sp={sp} off={mOff} stack-fast ldx expected ({repr w}, disp={tot.toInt}), got ({repr aw}, disp={disp.toInt}) ({repr mInsn})"
            | _ => pure ()
          ok := false
        stackOff := stackOff.set! dst.toNat none
        if let some (cb, _, _, _) := lastMem then
          if cb == dst.toNat then lastMem := none
      else if match lastMem with
              | some (cb, co, cw, _) => cb == src.toNat && co == off && w.bytes ≤ cw.bytes
              | none => false then
        let cwDisp := match lastMem with | some (_, _, cw, _) => memHelperDisp cw | none => 0
        if xi < endIdx && (isExactLoad w xd .rax cwDisp decArr[xi]!.2.1 || isExactLoad w xd .rax 0 decArr[xi]!.2.1) then
          xi := xi + 1
        else
          ok := false
        stackOff := stackOff.set! dst.toNat none
        if dst == src then lastMem := none
      else
        let mut foundCall := false
        let scanLim := min endIdx (xi + 6)
        let expDisp := memHelperDisp w
        for k in [xi : scanLim] do
          let (cOff, cInsn, cLen) := decArr[k]!
          match cInsn with
          | .callRel32 rel =>
            let tgt : Int := (cOff + cLen : Int) + rel.toInt
            if k == xi + 1 && isMemAddr src off decArr[xi]!.2.1 && tgt == (h.memHelper false w : Int) then
              if k + 1 < endIdx && isExactLoad w xd .rax expDisp decArr[k + 1]!.2.1 then
                xi := k + 2
                foundCall := true
                break
          | _ => pure ()
        if !foundCall then ok := false
        stackOff := stackOff.set! dst.toNat none
        lastMem := if dst == src then none else some (src.toNat, off, w, false)
      si := si + 1
    | .stx w dst src off =>
      if let some tot := stackFastOff? dst.toNat off w then
        if src.toNat == 10 then
          if xi < endIdx && (decArr[xi]!.2.1 == .load64 .rax .rbp (-48) || decArr[xi]!.2.1 == .leaDisp64 .rax .rcx (Int32.ofInt hostR10Bias)) then xi := xi + 1
          if xi < endIdx && decArr[xi]!.2.1 == .leaDisp64 .rax .rax (Int32.ofInt hostR10Bias) then xi := xi + 1
          if xi < endIdx then
            match decArr[xi]!.2.1 with
            | .subRegMem64 .rax .r15 _ | .addRegMem64 .rax .r15 _ => xi := xi + 1
            | _ => pure ()
          lastMem := none
        if xi < endIdx && decArr[xi]!.2.1 == .load64 .rcx .rbp (-48) then
          xi := xi + 1
        let xs? := if src.toNat == 10 then some X64.Reg.rax else sbpfRegToX64 src.toNat
        match xs? with
        | some xs =>
          if xi < endIdx && isExactStoreReg w .rcx xs tot decArr[xi]!.2.1 then
            xi := xi + 1
          else
            if xi < endIdx then
              let (mOff, mInsn, _) := decArr[xi]!
              match memAccessMeta mInsn with
              | some (.rcx, disp, aw, true) =>
                throw s!"ERR_TIER1_MEM: block[{blkIdx}] bo={bo} sp={sp} off={mOff} stack-fast stx expected ({repr w}, disp={tot.toInt}), got ({repr aw}, disp={disp.toInt}) ({repr mInsn})"
              | _ => pure ()
            ok := false
        | none => ok := false
      else if match lastMem with
              | some (cb, co, cw, cwr) => cb == dst.toNat && co == off && w.bytes ≤ cw.bytes && cwr
              | none => false then
        if src.toNat == 10 then
          if xi < endIdx && decArr[xi]!.2.1 == .load64 .rcx .rbp (-48) then xi := xi + 1
          if xi < endIdx then
            match decArr[xi]!.2.1 with
            | .subRegMem64 .rcx .r15 _ | .addRegMem64 .rcx .r15 _ => xi := xi + 1
            | _ => pure ()
        let xs? := if src.toNat == 10 then some X64.Reg.rcx else sbpfRegToX64 src.toNat
        let cwDisp := match lastMem with | some (_, _, cw, _) => memHelperDisp cw | none => 0
        match xs? with
        | some xs =>
          if xi < endIdx && (isExactStoreReg w .rax xs cwDisp decArr[xi]!.2.1 || isExactStoreReg w .rax xs 0 decArr[xi]!.2.1) then xi := xi + 1
          else ok := false
        | none => ok := false
      else
        let mut foundCall := false
        let scanLim := min endIdx (xi + 6)
        let expDisp := memHelperDisp w
        for k in [xi : scanLim] do
          let (cOff, cInsn, cLen) := decArr[k]!
          match cInsn with
          | .callRel32 rel =>
            let tgt : Int := (cOff + cLen : Int) + rel.toInt
            if k == xi + 1 && isMemAddr dst off decArr[xi]!.2.1 && tgt == (h.memHelper true w : Int) then
              let mut sk := k + 1
              let mut xs? := if src.toNat == 10 then some X64.Reg.rcx else sbpfRegToX64 src.toNat
              if src.toNat == 10 then
                if sk < endIdx && (decArr[sk]!.2.1 == .movRR64 .rdx .rcx || decArr[sk]!.2.1 == .load64 .rdx .rbp (-48) || decArr[sk]!.2.1 == .leaDisp64 .rdx .rcx (Int32.ofInt hostR10Bias)) then
                  xs? := some X64.Reg.rdx
                  sk := sk + 1
                  if sk < endIdx && decArr[sk]!.2.1 == .leaDisp64 .rdx .rdx (Int32.ofInt hostR10Bias) then sk := sk + 1
                else if sk < endIdx && decArr[sk]!.2.1 == .load64 .rcx .rbp (-48) then
                  sk := sk + 1
                if sk < endIdx then
                  match decArr[sk]!.2.1 with
                  | .subRegMem64 .rcx .r15 _ | .addRegMem64 .rcx .r15 _
                  | .subRegMem64 .rdx .r15 _ | .addRegMem64 .rdx .r15 _ => sk := sk + 1
                  | _ => pure ()
              match xs? with
              | some xs =>
                if sk < endIdx && isExactStoreReg w .rax xs expDisp decArr[sk]!.2.1 then
                  xi := sk + 1
                  foundCall := true
                  break
              | none => pure ()
          | _ => pure ()
        if !foundCall then ok := false
        lastMem := some (dst.toNat, off, w, true)
      si := si + 1
    | .stImm w dst off imm =>
      if let some tot := stackFastOff? dst.toNat off w then
        if xi < endIdx && decArr[xi]!.2.1 == .load64 .rcx .rbp (-48) then
          xi := xi + 1
        if xi < endIdx && isExactStoreImm w .rcx tot imm decArr[xi]!.2.1 then
          xi := xi + 1
        else
          if xi < endIdx then
            let (mOff, mInsn, _) := decArr[xi]!
            match memAccessMeta mInsn with
            | some (.rcx, disp, aw, true) =>
              -- Pass 45C: `emit_stimm` may reuse a live guest register holding `sext32 imm`
              -- (`store{8,16,32,64} rcx rK tot`) with identical `(w, disp = tot)`. Only flag
              -- `ERR_TIER1_MEM` on actual width or displacement mismatch!
              if aw != w || disp != tot then
                throw s!"ERR_TIER1_MEM: block[{blkIdx}] bo={bo} sp={sp} off={mOff} stack-fast stImm expected ({repr w}, disp={tot.toInt}), got ({repr aw}, disp={disp.toInt}) ({repr mInsn})"
              else
                ok := false -- the register is not known to hold `imm`
            | _ => ok := false
          else
            ok := false
      else if match lastMem with
              | some (cb, co, cw, cwr) => cb == dst.toNat && co == off && w.bytes ≤ cw.bytes && cwr
              | none => false then
        let cwDisp := match lastMem with | some (_, _, cw, _) => memHelperDisp cw | none => 0
        if xi < endIdx && (isExactStoreImm w .rax cwDisp imm decArr[xi]!.2.1 || isExactStoreImm w .rax 0 imm decArr[xi]!.2.1) then xi := xi + 1
        else ok := false
      else
        let mut foundCall := false
        let scanLim := min endIdx (xi + 6)
        let expDisp := memHelperDisp w
        for k in [xi : scanLim] do
          let (cOff, cInsn, cLen) := decArr[k]!
          match cInsn with
          | .callRel32 rel =>
            let tgt : Int := (cOff + cLen : Int) + rel.toInt
            if k == xi + 1 && isMemAddr dst off decArr[xi]!.2.1 && tgt == (h.memHelper true w : Int) then
              if k + 1 < endIdx && isExactStoreImm w .rax expDisp imm decArr[k + 1]!.2.1 then
                xi := k + 2
                foundCall := true
                break
          | _ => pure ()
        if !foundCall then ok := false
        lastMem := some (dst.toNat, off, w, true)
      si := si + 1
    | _ =>
      let mut matched := false
      match sb with
      | .alu64Reg .mov d 10 =>
        if let some xd := sbpfRegToX64 d.toNat then
          -- Determine whether `mov d, r10` is fused with an immediately following `add/sub d, imm`
          let fusedImmOpt : Option (Int × Nat) :=
            if si + 1 < bodyLen then
              match sbpfArr[si + 1]!.2.2 with
              | .alu64Imm .add d2 imm => if d2 == d then some (imm.toInt, 2) else none
              | .alu64Imm .sub d2 imm =>
                if d2 == d && !ver.swapSubImm && imm.toInt ≠ -2147483648 then some (-imm.toInt, 2) else none
              | _ => none
            else none
          let targetOff : Int := match fusedImmOpt with | some (t, _) => t | none => 0
          let targetConsume : Nat := match fusedImmOpt with | some (_, c) => c | none => 1
          -- Pass 17B: 3-insn stack-array indexing fusion `mov64 d, r10; add/sub64 d, imm; add64 d, b`!
          if !matched && targetConsume == 2 && si + 2 < bodyLen && xi < endIdx then
            match sbpfArr[si + 2]!.2.2 with
            | .alu64Reg .add d3 b3 =>
              if d3 == d && b3 != d && b3.toNat < 10 then
                if let some xb := sbpfRegToX64 b3.toNat then
                  -- Reused stack reg: 1-insn `lea xd, [xk + xb + delta]`
                  match decArr[xi]!.2.1 with
                  | .leaSib64 xd2 xk xb2 0 delta =>
                    if xd2 == xd && xb2 == xb then
                      for k in [:10] do
                        if sbpfRegToX64 k == some xk then
                          if let some offK := stackOff[k]! then
                            if offK + delta.toInt == targetOff then
                              xi := xi + 1
                              stackOff := stackOff.set! d.toNat none
                              if let some (cb, _, _, _) := lastMem then
                                if cb == d.toNat then lastMem := none
                              si := si + 3
                              matched := true
                              break
                  | _ => pure ()
                  -- Standard `host_r10` path: `[load64 rcx/xd, rbp, -48]; lea xd, [rcx/xd + xb + targetOff]; [sub xd, [r15+bias]]`
                  if !matched then
                    let mut k := xi
                    let mut baseReg := X64.Reg.rcx
                    if k < endIdx && decArr[k]!.2.1 == .load64 .rcx .rbp (-48) then
                      k := k + 1
                    else if k < endIdx && decArr[k]!.2.1 == .load64 xd .rbp (-48) then
                      k := k + 1
                      baseReg := xd
                    if k < endIdx then
                      match decArr[k]!.2.1 with
                      | .leaSib64 xd2 br xb2 0 disp2 =>
                        if xd2 == xd && br == baseReg && xb2 == xb && (disp2.toInt == targetOff + hostR10Bias || disp2.toInt == targetOff) then
                          k := k + 1
                          if k < endIdx then
                            match decArr[k]!.2.1 with
                            | .subRegMem64 xd3 .r15 _ => if xd3 == xd then k := k + 1
                            | _ => pure ()
                          xi := k
                          stackOff := stackOff.set! d.toNat none
                          if let some (cb, _, _, _) := lastMem then
                            if cb == d.toNat then lastMem := none
                          si := si + 3
                          matched := true
                      | _ => pure ()
            | _ => pure ()
          -- Pass 16D: 1-insn register reuse `lea xd, [xk + delta]` / `mov xd, xk` from known `stackOff[k]`!
          if !matched && xi < endIdx then
            match decArr[xi]!.2.1 with
            | .leaDisp64 xd2 xk delta =>
              if xd2 == xd then
                for k in [:10] do
                  if sbpfRegToX64 k == some xk then
                    if let some offK := stackOff[k]! then
                      if offK + delta.toInt == targetOff then
                        xi := xi + 1
                        stackOff := stackOff.set! d.toNat (some targetOff)
                        if let some (cb, _, _, _) := lastMem then
                          if cb == d.toNat then lastMem := none
                        si := si + targetConsume
                        matched := true
                        break
            | .movRR64 xd2 xk =>
              if xd2 == xd then
                for k in [:10] do
                  if sbpfRegToX64 k == some xk then
                    if let some offK := stackOff[k]! then
                      if offK == targetOff then
                        xi := xi + 1
                        stackOff := stackOff.set! d.toNat (some targetOff)
                        if let some (cb, _, _, _) := lastMem then
                          if cb == d.toNat then lastMem := none
                        si := si + targetConsume
                        matched := true
                        break
            | _ => pure ()
          -- Pass 16D: 0-insn self-reuse when `stackOff[d]` ALREADY equals `targetOff`!
          if !matched && stackOff[d.toNat]! == some targetOff then
            si := si + targetConsume
            matched := true
          -- Fused `try_emit_lea_fusion` on `r10`: `[load64 rcx rbp -48]; leaDisp64 xd rcx targetOff; [subRegMem64 xd r15 _]`
          if !matched && targetConsume == 2 && xi < endIdx then
            let mut k := xi
            if k < endIdx && decArr[k]!.2.1 == .load64 .rcx .rbp (-48) then
              k := k + 1
            if k < endIdx then
              match decArr[k]!.2.1 with
              | .leaDisp64 xd2 .rcx disp2 =>
                if xd2 == xd && (disp2.toInt == targetOff + hostR10Bias || disp2.toInt == targetOff) then
                  k := k + 1
                  if k < endIdx then
                    match decArr[k]!.2.1 with
                    | .subRegMem64 xd3 .r15 _ => if xd3 == xd then k := k + 1
                    | _ => pure ()
                  xi := k
                  stackOff := stackOff.set! d.toNat (some targetOff)
                  if let some (cb, _, _, _) := lastMem then
                    if cb == d.toNat then lastMem := none
                  si := si + 2
                  matched := true
              | _ => pure ()
          if !matched && xi < endIdx && (decArr[xi]!.2.1 == .load64 xd .rbp (-48) || decArr[xi]!.2.1 == .movRR64 xd .rcx || decArr[xi]!.2.1 == .leaDisp64 xd .rcx (Int32.ofInt hostR10Bias)) then
            let mut k := xi + 1
            if k < endIdx then
              match decArr[k]!.2.1 with
              | .leaDisp64 xd2 xd3 disp2 =>
                if targetConsume == 2 && xd2 == xd && xd3 == xd && (disp2.toInt == targetOff + hostR10Bias || disp2.toInt == targetOff) then
                  k := k + 1
                  if k < endIdx then
                    match decArr[k]!.2.1 with
                    | .subRegMem64 xd4 .r15 _ => if xd4 == xd then k := k + 1
                    | _ => pure ()
                  xi := k
                  stackOff := stackOff.set! d.toNat (some targetOff)
                  if let some (cb, _, _, _) := lastMem then
                    if cb == d.toNat then lastMem := none
                  si := si + 2
                  matched := true
              | _ => pure ()
            if !matched then
              if k < endIdx then
                match decArr[k]!.2.1 with
                | .subRegMem64 xd2 .r15 _ => if xd2 == xd then k := k + 1
                | _ => pure ()
              if si + 1 < bodyLen then
                match sbpfArr[si + 1]!.2.2 with
                | .alu64Imm .add d2 imm =>
                  if d2 == d && k < endIdx then
                    match decArr[k]!.2.1 with
                    | .addImm64 xd3 i2 =>
                      if xd3 == xd && i2 == imm then
                        xi := k + 1
                        stackOff := stackOff.set! d.toNat (some imm.toInt)
                        if let some (cb, _, _, _) := lastMem then
                          if cb == d.toNat then lastMem := none
                        si := si + 2
                        matched := true
                    | _ => pure ()
                | _ => pure ()
              if !matched then
                xi := k
                stackOff := stackOff.set! d.toNat (some 0)
                if let some (cb, _, _, _) := lastMem then
                  if cb == d.toNat then lastMem := none
                si := si + 1
                matched := true
      | .alu64Imm .mov rx imm | .alu32Imm .mov rx imm =>
        -- Pass 16E-2: dead-temp `mov rTmp, imm; stx [r10-off], rTmp` -> 1-insn `StoreMemImm`!
        if si + 1 < bodyLen && rx.toNat < 10 then
          match sbpfArr[si + 1]!.2.2 with
          | .stx w dst s1 off =>
            if s1 == rx && dst != rx then
              if let some tot := stackFastOff? dst.toNat off w then
                let mut k := xi
                if k < endIdx && decArr[k]!.2.1 == .load64 .rcx .rbp (-48) then
                  k := k + 1
                if k < endIdx && (isExactStoreImm w .rcx tot imm decArr[k]!.2.1
                    || match memAccessMeta decArr[k]!.2.1 with
                       | some (.rcx, disp, aw, true) => aw == w && disp == tot
                       | _ => false) then
                  xi := k + 1
                  stackOff := stackOff.set! rx.toNat none
                  if let some (cb, _, _, _) := lastMem then
                    if cb == rx.toNat then lastMem := none
                  si := si + 2
                  matched := true
          | _ => pure ()
      | _ => pure ()
      if !matched && si + 2 < bodyLen && xi < endIdx then
        let sb2 := sbpfArr[si + 1]!.2.2
        let sb3 := sbpfArr[si + 2]!.2.2
        if matchFused3ShiftExt ver sb sb2 sb3 decArr[xi]!.2.1 then
          match sb with
          | .alu64Reg .mov d _ =>
            if d.toNat < 10 then
              stackOff := stackOff.set! d.toNat none
              if let some (cb, _, _, _) := lastMem then if cb == d.toNat then lastMem := none
          | _ => pure ()
          xi := xi + 1; si := si + 3; matched := true
      if !matched && si + 1 < bodyLen && xi < endIdx then
        let sb2 := sbpfArr[si + 1]!.2.2
        if matchFusedShiftExt2 sb sb2 decArr[xi]!.2.1 then
          match sb with
          | .alu64Imm .lsh d _ =>
            if d.toNat < 10 then
              stackOff := stackOff.set! d.toNat none
              if let some (cb, _, _, _) := lastMem then if cb == d.toNat then lastMem := none
          | _ => pure ()
          xi := xi + 1; si := si + 2; matched := true
      if !matched && si + 1 < bodyLen && xi < endIdx then
        let sb2 := sbpfArr[si + 1]!.2.2
        if matchFused2Alu sb sb2 decArr[xi]!.2.1 then
          match sb, sb2 with
          | .alu64Reg .mov d s, .alu64Imm .add _ imm =>
            if d.toNat < 10 then
              let newOff := if s.toNat < 11 then (stackOff[s.toNat]!).map (· + imm.toInt) else none
              stackOff := stackOff.set! d.toNat newOff
              if let some (cb, _, _, _) := lastMem then if cb == d.toNat then lastMem := none
          | .alu64Reg .mov d _, _ =>
            if d.toNat < 10 then
              stackOff := stackOff.set! d.toNat none
              if let some (cb, _, _, _) := lastMem then if cb == d.toNat then lastMem := none
          | _, _ => pure ()
          xi := xi + 1; si := si + 2; matched := true
      if !matched && xi + 1 < endIdx then
        if matchSextAlu32Pair ver sb decArr[xi]!.2.1 decArr[xi + 1]!.2.1 then
          let dOpt := match sb with | .alu32Imm _ d _ | .alu32Reg _ d _ => some d.toNat | _ => none
          if let some d := dOpt then
            if d < 10 then
              stackOff := stackOff.set! d none
              if let some (cb, _, _, _) := lastMem then if cb == d then lastMem := none
          xi := xi + 2; si := si + 1; matched := true
      -- 0-byte nop-elided ALU operations (`add/sub/or/xor/lsh/rsh/arsh d, 0`, `mul d, 1`, `mov64 d, d`):
      if !matched then
        let isNopElided : Bool :=
          match sb with
          | .alu64Imm .add _ 0 | .alu64Imm .sub _ 0 | .alu64Imm .or _ 0 | .alu64Imm .xor _ 0
          | .alu64Imm .lsh _ 0 | .alu64Imm .rsh _ 0 | .alu64Imm .arsh _ 0 | .alu64Imm .mul _ 1 => true
          | .alu64Reg .mov d s => d == s && d.toNat < 10
          | _ => false
        if isNopElided then
          si := si + 1; matched := true
      if !matched then
        match sb with
        | .alu64Reg op d 10 =>
          if let some xd := sbpfRegToX64 d.toNat then
            let mut k := xi
            let mut srcR := X64.Reg.rcx
            if k < endIdx && decArr[k]!.2.1 == .load64 .rcx .rbp (-48) then k := k + 1
            else if k < endIdx && decArr[k]!.2.1 == .leaDisp64 .rdx .rcx (Int32.ofInt hostR10Bias) then
              k := k + 1
              srcR := .rdx
            else if k < endIdx && decArr[k]!.2.1 == .load64 .rdx .rbp (-48) then
              k := k + 1
              srcR := .rdx
              if k < endIdx && decArr[k]!.2.1 == .leaDisp64 .rdx .rdx (Int32.ofInt hostR10Bias) then
                k := k + 1
            if k < endIdx then
              match decArr[k]!.2.1 with
              | .subRegMem64 r2 .r15 _ => if r2 == srcR then k := k + 1
              | _ => pure ()
            if k < endIdx then
              let opOk := match op, decArr[k]!.2.1 with
                | .add, .addRR64 d2 s2 => d2 == xd && s2 == srcR
                | .sub, .subRR64 d2 s2 => d2 == xd && s2 == srcR
                | .or,  .orRR64  d2 s2 => d2 == xd && s2 == srcR
                | .and, .andRR64 d2 s2 => d2 == xd && s2 == srcR
                | .xor, .xorRR64 d2 s2 => d2 == xd && s2 == srcR
                | .mul, .imulRR64 d2 s2 => d2 == xd && s2 == srcR
                | _, _ => false
              if opOk then
                stackOff := stackOff.set! d.toNat none
                if let some (cb, _, _, _) := lastMem then if cb == d.toNat then lastMem := none
                xi := k + 1; si := si + 1; matched := true
        | _ => pure ()
      if !matched && isDivModSbpfInsn sb then
        if let some nx ← validateDivModInsn blkIdx bo sp ver eh sb decArr xi endIdx then
          let dOpt := match sb with
            | .alu64Imm _ d _ | .alu64Reg _ d _ | .alu32Imm _ d _ | .alu32Reg _ d _ => some d.toNat
            | _ => none
          if let some d := dOpt then
            if d < 10 then
              stackOff := stackOff.set! d none
              if let some (cb, _, _, _) := lastMem then if cb == d then lastMem := none
          xi := nx; si := si + 1; matched := true
      if !matched && isExtAluSbpfInsn sb then
        if let some nx := matchExtAluInsn sb decArr xi endIdx then
          let dOpt := match sb with
            | .endian _ d | .alu64Imm _ d _ | .alu64Reg _ d _ | .alu32Imm _ d _ | .alu32Reg _ d _ => some d.toNat
            | _ => none
          if let some d := dOpt then
            if d < 10 then
              stackOff := stackOff.set! d none
              if let some (cb, _, _, _) := lastMem then if cb == d then lastMem := none
          xi := nx; si := si + 1; matched := true
      if !matched && xi < endIdx then
        if matchSingleAlu ver sb decArr[xi]!.2.1 then
          match sb with
          | .alu64Reg .mov d s =>
            if d.toNat < 10 then
              stackOff := stackOff.set! d.toNat (if s.toNat < 11 then stackOff[s.toNat]! else none)
              if let some (cb, _, _, _) := lastMem then if cb == d.toNat then lastMem := none
          | .alu64Imm .add d imm =>
            if d.toNat < 10 then
              stackOff := stackOff.set! d.toNat ((stackOff[d.toNat]!).map (· + imm.toInt))
              if let some (cb, _, _, _) := lastMem then if cb == d.toNat then lastMem := none
          | .lddw d _ | .alu64Imm _ d _ | .alu64Reg _ d _ | .alu32Imm _ d _ | .alu32Reg _ d _ =>
            if d.toNat < 10 then
              stackOff := stackOff.set! d.toNat none
              if let some (cb, _, _, _) := lastMem then if cb == d.toNat then lastMem := none
          | _ => pure ()
          xi := xi + 1; si := si + 1; matched := true
      if !matched then ok := false
  return (true, ok && xi == endIdx, hasDivMod)

/-- **Tier 2 Check:** Validate EVERY hoisted RCE range-check window inside a block!
    Supports 1-base RCE (`rax`) and 2-base RCE (`push rax` ... `pop rdx`).
    Throws `ERR_TIER2_RCE` on ANY unguarded `[rax+disp]` / `[rdx+disp]` access whose
    `disp < 0` OR `disp + width > span` (off-by-one `max_off` too small!) OR any store
    inside a read-only `LBL_RCE_RESOLVE_R` window (missing CoW write check!). -/
private def checkBlockRceWindows (blkIdx bo sp usedBytes : Nat) (h : HelperOffsets)
    (eh : ExtHelperOffsets) (decArr : Array DecItem) : Except String Bool := do
  if h.rceR == 0 && h.rceW == 0 && eh.rceSpecHelpers.isEmpty && eh.rceConstR == 0 && eh.rceConstW == 0 then return false
  let mut foundRce := false
  let mut k : Nat := 0
  -- `(span, bias, isWrite)`: `bias = 0` for generic `LBL_RCE_RESOLVE_{R,W}`, `bias = -K` for `LBL_RCE_{R,W}_K` & `LBL_RCE_RESOLVE_CONST_{R,W}`!
  let mut activeRax : Option (Nat × Int × Bool) := none
  let mut activeRdx : Option (Nat × Int × Bool) := none
  let mut pushedRax : Option (Nat × Int × Bool) := none
  let mut savedRcx  : Option (Nat × Int × Bool) := none
  let mut bypassDepth : Nat := 0
  while k < decArr.size do
    let (ioff, xi, _) := decArr[k]!
    if let some (_, _, span, bias, isW, slowTgt, nextK) :=
        matchRceCheckPreamble h.rceR h.rceW decArr k eh.rceSpecHelpers eh.rceConstR eh.rceConstW then
      if span == 0 then
        throw s!"ERR_TIER2_RCE: block[{blkIdx}] bo={bo} sp={sp} off={ioff} RCE check has span=0"
      if slowTgt ≥ usedBytes then
        throw s!"ERR_TIER2_RCE: block[{blkIdx}] bo={bo} sp={sp} off={ioff} RCE slow target {slowTgt} >= used_bytes={usedBytes}"
      foundRce := true
      -- Generic `LBL_RCE_RESOLVE_{R,W}` (`bias == 0`) clobbers `Rcx`; specialized (`bias < 0`) preserves `Rcx`!
      if bias == 0 then savedRcx := none
      activeRax := some (span, bias, isW)
      k := nextK
      continue
    match xi with
    | .pushReg .rax =>
      if activeRax.isSome then
        pushedRax := activeRax
        bypassDepth := bypassDepth + 1
        activeRax := none
    | .popReg .rdx =>
      if pushedRax.isSome then
        activeRdx := pushedRax
        pushedRax := none
        if bypassDepth > 0 then bypassDepth := bypassDepth - 1
    | .popReg .rax =>
      if pushedRax.isSome then
        activeRax := pushedRax
        pushedRax := none
        if bypassDepth > 0 then bypassDepth := bypassDepth - 1
    | .movRR64 .rcx .rax =>
      if activeRax.isSome then
        savedRcx := activeRax
        activeRax := none
      else
        savedRcx := none
    | .movRR64 .rdx .rcx =>
      if savedRcx.isSome then
        activeRdx := savedRcx
        savedRcx := none
      else
        activeRdx := none
    | .callRel32 _ | .callReg _ | .callMem64 _ _ | .jmpRel32 _ | .ret =>
      activeRax := none
      savedRcx := none
      if bypassDepth == 0 then activeRdx := none
    | _ =>
      if let some (base, disp, w, isStore) := memAccessMeta xi then
        if base == .rax then
          if let some (span, bias, isW) := activeRax then
            let effDisp : Int := disp.toInt - bias
            if effDisp < 0 || effDisp + (w.bytes.toNat : Int) > (span : Int) then
              throw s!"ERR_TIER2_RCE: block[{blkIdx}] bo={bo} sp={sp} off={ioff} unguarded [rax+{disp.toInt}] (eff={effDisp}) width={w.bytes.toNat} exceeds RCE span={span} ({repr xi})"
            if isStore && !isW then
              throw s!"ERR_TIER2_RCE: block[{blkIdx}] bo={bo} sp={sp} off={ioff} store to [rax+{disp.toInt}] inside read-only RCE_RESOLVE_R window ({repr xi})"
        else if base == .rdx then
          if let some (span2, bias2, isW2) := activeRdx then
            let effDisp2 : Int := disp.toInt - bias2
            if effDisp2 < 0 || effDisp2 + (w.bytes.toNat : Int) > (span2 : Int) then
              throw s!"ERR_TIER2_RCE: block[{blkIdx}] bo={bo} sp={sp} off={ioff} unguarded [rdx+{disp.toInt}] (eff={effDisp2}) width={w.bytes.toNat} exceeds RCE2 span={span2} ({repr xi})"
            if isStore && !isW2 then
              throw s!"ERR_TIER2_RCE: block[{blkIdx}] bo={bo} sp={sp} off={ioff} store to [rdx+{disp.toInt}] inside read-only RCE_RESOLVE_R window ({repr xi})"
      if let some wr := prodWrittenReg? xi then
        if wr == .rax then activeRax := none
        if wr == .rdx then activeRdx := none
        if wr == .rcx then savedRcx := none
    k := k + 1
  return foundRce

/-- Where the function starts that the instruction at `pc` calls. Before sBPF v3, `parse_elf` marks calls of the
    program's own functions with source register 1. -/
private def calledPc (art : CompiledArtifact) (pc : Nat) : Option Nat :=
  match Sbpf.decodeAt art.version art.sbpfText pc with
  | .ok (.callImm tgt) => some tgt
  | .ok (.callSyscall imm) =>
    if (readRawWord art.sbpfText pc).any (·.src == 1) then
      let tgt : Int := (pc : Int) + 1 + imm.toInt32.toInt
      if tgt ≥ 0 && tgt.toNat < art.numSlots then some tgt.toNat else none
    else none
  | _ => none

/-- Full Verified Translation Validator entry point on a parsed `CompiledArtifact`!
    Enforces ALL structural + Tier 1 (Memory & Branches/Fusions) + Tier 2 (RCE & `PureLeafSuperblock`)
    + Tier 3 (Hoisted Memory Loops & `ByteCopyPlan`) checks across real Rust-emitted x86-64 bytes! -/
def validateArtifact (art : CompiledArtifact) : Except String ValidationReport := do
  if art.usedBytes > art.x64Code.size then
    throw s!"ERR_HEADER_BOUNDS: used_bytes={art.usedBytes} > x64_code_len={art.x64Code.size}"
  if art.blocks.isEmpty then
    return {
      mode := if art.isLazy then "lazy" else "eager",
      version := art.rawVersion,
      blocksTotal := 0, insnsTotal := 0, pureAluBlocks := 0, semanticVerifiedBlocks := 0
    }

  let sortedBlocks := art.blocks.qsort (fun a b => a.byteOff < b.byteOff)
  let sortedBlockOffs := sortedBlocks.map (·.byteOff)
  -- Where the code of an instruction starts. Several instructions can start at one place, and one at several.
  let starts : Std.HashSet (Nat × Nat) :=
    art.pcOffsets.foldl (fun set p => if p.2 > 0 then set.insert p else set)
      (sortedBlocks.foldl (fun set b => set.insert (b.startPc, b.byteOff)) ∅)
  let startsAt (pc off : Nat) : Bool := starts.contains (pc, off)

  let mut entryOffs : Array Nat := Array.emptyWithCapacity (sortedBlocks.size + art.pcOffsets.size)
  for blk in sortedBlocks do
    entryOffs := entryOffs.push blk.byteOff
  for (pc, off) in art.pcOffsets do
    if off > 0 && off ≥ art.usedBytes then
      throw s!"ERR_HEADER_BOUNDS: pc_off pc={pc} off={off} >= used_bytes={art.usedBytes}"
    if off > 0 then
      entryOffs := entryOffs.push off
  let sortedEntryOffs := entryOffs.qsort (· < ·)

  let mut totalInsns : Nat := 0
  let mut pureAluBlocks : Nat := 0
  let mut semanticVerified : Nat := 0
  let mut tier1MemBranchEligible : Nat := 0
  let mut tier1MemBranchVerified : Nat := 0
  let mut tier2RceBlocks : Nat := 0
  let mut tier2RceVerified : Nat := 0
  let mut tier2PureLeafBlocks : Nat := 0
  let mut tier2PureLeafVerified : Nat := 0
  let mut divModVerified : Nat := 0
  let mut callVerified : Nat := 0
  let mut syscallVerified : Nat := 0
  let mut callRegVerified : Nat := 0
  let mut exitVerified : Nat := 0
  let mut anyTierVerified : Nat := 0
  let mut structurallyOnly : Nat := 0
  let eh := parseExtHelpers art.helpers

  for i in [:sortedBlocks.size] do
    let blk := sortedBlocks[i]!
    let bo := blk.byteOff
    let sp := blk.startPc
    let ic := blk.insnCount
    let mut blkSemanticallyVerified := false

    if bo + 8 > art.usedBytes || bo + 8 > art.x64Code.size then
      throw s!"ERR_HEADER_BOUNDS: block[{i}] bo={bo} sp={sp} ic={ic} exceeds used_bytes={art.usedBytes} (code={art.x64Code.size})"

    let blkEnd := blockEndOffset art sortedEntryOffs bo
    if blkEnd ≤ bo || blkEnd > art.usedBytes then
      throw s!"ERR_HEADER_BOUNDS: block[{i}] invalid span [{bo}, {blkEnd}) (used_bytes={art.usedBytes})"

    let some decArr := decodeRange art.x64Code bo blkEnd
      | throw s!"ERR_X64_DECODE: block[{i}] bo={bo}..{blkEnd} sp={sp} ic={ic} contains invalid x86-64 opcode (#UD)"
    if decArr.isEmpty then
      throw s!"ERR_X64_DECODE: block[{i}] bo={bo}..{blkEnd} decoded 0 instructions"
    totalInsns := totalInsns + decArr.size

    let cuHdrOpt := if ic == 0 then none else decodeCuHeader art.x64Code bo
    if ic != 0 then
      match cuHdrOpt with
      | some hdr =>
        if hdr.cuCost.toInt != (ic : Int) then
          throw s!"ERR_HEADER_CU: block[{i}] bo={bo} sp={sp} header cuCost={hdr.cuCost.toInt} != block_entries ic={ic}"
      | none =>
        if let some plHdr := matchPureLeafSuperblockHeader art.maxCallDepth decArr then
          tier2PureLeafBlocks := tier2PureLeafBlocks + 1
          let coldFirst? :=
            if plHdr.oocColdOff < art.x64Code.size then
              (decodeProdInsn art.x64Code plHdr.oocColdOff).map Prod.fst
            else none
          if !validatePureLeafSuperblock art.maxCallDepth ic decArr coldFirst? then
            throw s!"ERR_TIER2_PURE_LEAF: block[{i}] bo={bo} sp={sp} ic={ic} PureLeafSuperblock failed sb_k={plHdr.sbK.toInt} or cold OOC CU restore check (ooc_cold={plHdr.oocColdOff})"
          tier2PureLeafVerified := tier2PureLeafVerified + 1
        else
          match decodeWrapperCuCost decArr with
          | some wk =>
            if wk.toInt != (ic : Int) then
              throw s!"ERR_HEADER_CU: block[{i}] wrapper bo={bo} sp={sp} cuCost={wk.toInt} != ic={ic}"
          | none =>
            match findAnyCuSub decArr with
            | some k =>
              if k.toInt ≤ 0 then
                throw s!"ERR_HEADER_CU: block[{i}] bo={bo} sp={sp} non-positive CU sub {k.toInt}"
            | none =>
              throw s!"ERR_HEADER_DECODE: block[{i}] bo={bo} sp={sp} ic={ic} missing valid CU header"

    let sbpfBlockOpt :=
      if ic > 0 && sp < art.numSlots then
        decodeSbpfBlock art.version art.sbpfText art.numSlots sp ic
      else none
    let termBranchTgt : Option Nat :=
      match sbpfBlockOpt with
      | some (sbpfArr, _) =>
        if sbpfArr.isEmpty then none
        else
          let (lastPc, _, lastSbpf) := sbpfArr[sbpfArr.size - 1]!
          match lastSbpf with
          | .ja off | .jcc64Imm _ _ off _ | .jcc64Reg _ _ _ off
          | .jcc32Imm _ _ off _ | .jcc32Reg _ _ _ off =>
            let tgt : Int := (lastPc : Int) + 1 + off.toInt
            if tgt ≥ 0 then some tgt.toNat else none
          | _ => none
      | none => none
    let termCallTgt : Option Nat := sbpfBlockOpt.bind fun (sbpfArr, _) => sbpfArr.back?.bind fun (pc, _, _) => calledPc art pc

    for (ioff, xi, ilen) in decArr do
      let nextOff := ioff + ilen
      let badFixup :=
        match xi with
        | .jccRel32 _ rel =>
          rel == 0 && !(nextOff == blkEnd && termBranchTgt.isSome &&
            lookupStartPcAtOff sortedBlocks art.pcOffsets nextOff == termBranchTgt)
        | .callRel32 rel =>
          rel == 0 && !(nextOff == blkEnd && termCallTgt.isSome &&
            lookupStartPcAtOff sortedBlocks art.pcOffsets nextOff == termCallTgt)
        | .jmpRel32 rel =>
          rel == 0 && !(nextOff == blkEnd && sortedContains sortedEntryOffs nextOff)
        | _ => false
      if badFixup then
        throw s!"ERR_UNRESOLVED_FIXUP: block[{i}] bo={bo} sp={sp} insn at off={ioff} has rel32==0 ({repr xi})"
      if writesRbp xi then
        throw s!"ERR_RBP_CLOBBER: block[{i}] bo={bo} sp={sp} insn at off={ioff} writes rbp ({repr xi})"
      match xi with
      | .jmpRel32 rel | .jccRel32 _ rel =>
        let tgt : Int := (nextOff : Int) + rel.toInt
        if tgt < 0 || tgt > (art.x64Code.size : Int) then
          throw s!"ERR_CFG_TARGET: block[{i}] bo={bo} sp={sp} branch at off={ioff} target={tgt} outside [0, {art.x64Code.size}]"
      | _ => pure ()

    -- Tier 1: Direct-mapped `LBL_MEM_{R,W}{1,2,4,8}` call-site width/offset/direction check!
    let _ ← checkMemHelperCallSites i bo sp art.helperOffs decArr

    -- Tier 2: RCE hoisted range-check window bounds & CoW write check across ALL blocks (hot & cold-split)!
    let hadRce ← checkBlockRceWindows i bo sp art.usedBytes art.helperOffs eh decArr
    if hadRce then
      tier2RceBlocks := tier2RceBlocks + 1
      tier2RceVerified := tier2RceVerified + 1

    match sbpfBlockOpt with
    | none => pure ()
    | some (sbpfArr, expectedFtPc) =>
        if art.rawVersion ≥ 3 then
          for (spc, rawOpc, insn) in sbpfArr do
            if rawOpc == 0x9d then
              if insn != .exit then
                throw s!"ERR_V3_RETURN_CLASSIFICATION: block[{i}] pc={spc} opcode 0x9d not decoded as exit"
              if spc + 1 < expectedFtPc then
                throw s!"ERR_V3_RETURN_CLASSIFICATION: block[{i}] sp={sp} continues past v3 0x9d return at pc={spc}"

        let lastX64 := decArr[decArr.size - 1]!.2.1
        if isHotBlockOff art bo && !isUncondX64Term lastX64 then
          if let some nextSp := lookupStartPcAtOff sortedBlocks art.pcOffsets blkEnd then
            let lastSbpf := sbpfArr[sbpfArr.size - 1]!.2.2
            match lastSbpf with
            | .exit =>
              throw s!"ERR_CFG_FALLTHROUGH: block[{i}] bo={bo} sp={sp} ic={ic} ends in exit but x86-64 falls through to off={blkEnd} sp={nextSp}"
            | .ja _ =>
              if termBranchTgt != some nextSp then
                throw s!"ERR_CFG_FALLTHROUGH: block[{i}] bo={bo} sp={sp} ic={ic} ends in {repr lastSbpf} (target {termBranchTgt}) but x86-64 falls through to off={blkEnd} sp={nextSp}"
            | .jcc64Imm _ _ _ _ | .jcc64Reg _ _ _ _ | .jcc32Imm _ _ _ _ | .jcc32Reg _ _ _ _ =>
              if nextSp != expectedFtPc && termBranchTgt != some nextSp then
                throw s!"ERR_CFG_FALLTHROUGH: block[{i}] bo={bo} sp={sp} ic={ic} falls through to off={blkEnd} sp={nextSp}, expected sp={expectedFtPc} or branch target {termBranchTgt}"
            | _ =>
              if nextSp != expectedFtPc then
                throw s!"ERR_CFG_FALLTHROUGH: block[{i}] bo={bo} sp={sp} ic={ic} falls through to off={blkEnd} sp={nextSp}, expected sp={expectedFtPc}"

        if let some hdr := cuHdrOpt then
            let bodyStart := bo + hdr.headerLen
            let _ ← checkTier1JccTerminator i bo sp blkEnd sbpfArr expectedFtPc termBranchTgt decArr bodyStart sortedBlocks art.pcOffsets
            let nSbpf := sbpfArr.size
            -- Semantic terminator certification for CALL_IMM / SYSCALL / CALL_REG / EXIT (v3 0x9d)!
            let callGoal : CallGoal :=
              let isExit (pc : Nat) : Bool := match Sbpf.decodeAt art.version art.sbpfText pc with | .ok .exit => true | _ => false
              match termCallTgt, sbpfArr.back? with
              | some pc, _ =>
                .function pc (if isExit pc then some 1
                  else if (calledPc art pc).any isExit && isExit (pc + 1) then some 3 else none)
              | none, some (pc, _, .callSyscall imm) =>
                if (readRawWord art.sbpfText pc).any (·.src == 0) then .system imm else .unknown
              | _, _ => .unknown
            let callOpt ←
              if nSbpf ≥ 1 then
                let (lastPc, _, lastSbpf) := sbpfArr[nSbpf - 1]!
                match lastSbpf with
                | .callImm _ | .callSyscall _ | .callReg _ | .exit =>
                  validateCallSyscallExitTerm i bo sp lastPc expectedFtPc art.stackFrameSize art.version eh lastSbpf decArr bodyStart callGoal (lookupStartPcAtOff sortedBlocks art.pcOffsets) startsAt
                | _ => pure none
              else pure none
            let callTermOpt := callOpt.map fun (pEnd, kind, _) => (pEnd, kind)
            if let some (_, tKind, true) := callOpt then
              match tKind with
              | .internalCall => callVerified := callVerified + 1
              | .syscall      => syscallVerified := syscallVerified + 1
              | .callReg      => callRegVerified := callRegVerified + 1
              | .exit _       => exitVerified := exitVerified + 1
            -- How the block ends has to match as well, whatever its body is.
            let (endOff, endInsn, endLen) := decArr[decArr.size - 1]!
            let goesOn (pc : Nat) : Bool :=
              match endInsn with
              | .jmpRel32 rel => startsAt pc ((endOff + endLen : Int) + rel.toInt).toNat
              | _ => !isUncondX64Term endInsn && startsAt pc blkEnd
            let lastSbpf := sbpfArr[nSbpf - 1]!.2.2
            let endOk : Bool :=
              match lastSbpf with
              | .callImm _ | .callSyscall _ | .callReg _ | .exit => callOpt.any (·.2.2)
              | .jcc64Imm _ _ _ _ | .jcc64Reg _ _ _ _ | .jcc32Imm _ _ _ _ | .jcc32Reg _ _ _ _ =>
                jccEndMatches lastSbpf termBranchTgt expectedFtPc blkEnd bodyStart decArr startsAt
              | .ja _ => termBranchTgt.any goesOn
              | _ => goesOn expectedFtPc
            let allPure := sbpfArr.all (fun (_, _, insn) => isPureAluSbpfInsn insn)
            let hasPureTrailingTerm :=
              nSbpf ≥ 1 &&
              isPureTrailingTerm sbpfArr[nSbpf - 1]!.2.2 &&
              (sbpfArr.extract 0 (nSbpf - 1)).all (fun (_, _, insn) => isPureAluSbpfInsn insn)
            if allPure || hasPureTrailingTerm then
              pureAluBlocks := pureAluBlocks + 1
              let pureSbpfList : List Sbpf.Insn :=
                if allPure then sbpfArr.toList.map (fun (_, _, insn) => insn)
                else (sbpfArr.extract 0 (nSbpf - 1)).toList.map (fun (_, _, insn) => insn)
              let mut bodyEnd := blkEnd
              let mut endIdx := decArr.size
              let mut termOk := true
              if !allPure then
                match callTermOpt with
                | some (pEnd, _) =>
                  endIdx := pEnd
                  bodyEnd := if pEnd < decArr.size then decArr[pEnd]!.1 else blkEnd
                | none =>
                  let mut termWasRet := false
                  for k in [:decArr.size] do
                    let (kOff, ki, _) := decArr[k]!
                    if kOff ≥ bodyStart then
                      match ki with
                      | .jmpRel32 _ => bodyEnd := kOff; endIdx := k; break
                      | .ret => bodyEnd := kOff; endIdx := k; termWasRet := true; break
                      | _ => pure ()
                  if endIdx > 0 then
                    match sbpfArr[nSbpf - 1]!.2.2 with
                    | .exit =>
                      if termWasRet then
                        while endIdx > 0 do
                          let (mOff, mi, _) := decArr[endIdx - 1]!
                          let isEpilogue : Bool :=
                            match mi with
                            | .subMemImm64 .rbp (-48) _ | .subImm64 .rcx _ => true
                            | .load64 .r13 .rcx (-32) | .loadSib64 .r13 .r15 .rcx _ | .loadSib64 .r13 .r15 .rdx _ => true
                            | .load64 .r12 .rcx (-40) | .loadSib64 .r12 .r15 .rcx _ | .loadSib64 .r12 .r15 .rdx _ => true
                            | .load64 .rbx .rcx (-48) | .loadSib64 .rbx .r15 .rcx _ | .loadSib64 .rbx .r15 .rdx _ => true
                            | .subMemImm64 .r15 3376 48 => true
                            | .load64 .rcx .r15 3376 | .load64 .rdx .r15 3376 => true
                            | _ => false
                          if mOff ≥ bodyStart && isEpilogue then
                            bodyEnd := mOff; endIdx := endIdx - 1
                          else break
                      else
                        match decArr[endIdx - 1]! with
                        | (mOff, mi, _) =>
                          if mOff ≥ bodyStart && isScratchRaxLoad mi then
                            bodyEnd := mOff; endIdx := endIdx - 1
                    | .jcc64Imm _ _ _ _ | .jcc64Reg _ _ _ _ | .jcc32Imm _ _ _ _ | .jcc32Reg _ _ _ _ =>
                      match decArr[endIdx - 1]! with
                      | (jOff, .jccRel32 _ _, _) =>
                        if jOff ≥ bodyStart then
                          bodyEnd := jOff; endIdx := endIdx - 1
                          if endIdx > 0 then
                            match decArr[endIdx - 1]! with
                            | (cOff, ci, _) =>
                              if cOff ≥ bodyStart && isFlagOnlyCmp ci then
                                bodyEnd := cOff; endIdx := endIdx - 1
                                if endIdx > 0 then
                                  match decArr[endIdx - 1]! with
                                  | (mOff, mi, _) =>
                                    if mOff ≥ bodyStart && isScratchRaxLoad mi then
                                      bodyEnd := mOff; endIdx := endIdx - 1
                      | _ => pure ()
                    | .callImm _ | .callSyscall _ | .callReg _ =>
                      termOk := false
                    | _ => pure ()
              if termOk && validatePureAluBlock art.version (Int32.ofInt (ic : Int)) pureSbpfList art.x64Code bo bodyEnd then
                semanticVerified := semanticVerified + 1
                blkSemanticallyVerified := endOk
              else
                let mut allowedDsts : Array X64.Reg := #[]
                for si in pureSbpfList do
                  let dOpt : Option Nat :=
                    match si with
                    | .lddw d _ | .alu64Imm _ d _ | .alu64Reg _ d _ | .alu32Imm _ d _ | .alu32Reg _ d _ => some d.toNat
                    | _ => none
                  if let some dn := dOpt then
                    if let some xr := sbpfRegToX64 dn then
                      allowedDsts := allowedDsts.push xr
                for (ioff, xi, _) in decArr do
                  if ioff ≥ bodyStart && ioff < bodyEnd then
                    if let some wr := prodWrittenReg? xi then
                      let isGuest := (List.range 10).any (fun k => sbpfRegToX64 k == some wr)
                      if isGuest && !allowedDsts.contains wr then
                        throw s!"ERR_SEMANTIC_BLOCK: block[{i}] bo={bo} sp={sp} off={ioff} clobbers untouched guest register {repr wr} ({repr xi})"
            else
              let (elig, memOk, hadDiv) ← validateTier1MemBlock art.version art.stackFrameSize art.helperOffs eh i bo sp sbpfArr callTermOpt decArr bodyStart
              if elig then
                tier1MemBranchEligible := tier1MemBranchEligible + 1
                if memOk && endOk then
                  tier1MemBranchVerified := tier1MemBranchVerified + 1
                  if hadDiv then divModVerified := divModVerified + 1
                  blkSemanticallyVerified := true
    if blkSemanticallyVerified then
      anyTierVerified := anyTierVerified + 1
    else
      structurallyOnly := structurallyOnly + 1

  -- Tier 3: Validate EVERY Hoisted Memory Loop Preheader & `ByteCopyPlan`!
  -- Includes BOTH standard loop preheaders (in `art.pcOffsets` outside `sortedBlockOffs`) AND
  -- Pass 25B fallthrough-only `preheader_zero_mask` loop preheaders (`blk.insnCount == 0` markers)!
  let mut tier3LoopsTotal : Nat := 0
  let mut tier3LoopsVerified : Nat := 0
  let mut tier3ByteCopyVerified : Nat := 0
  let mut loopCandidates : Array (Nat × Nat) := #[]
  for (lpc, loff) in art.pcOffsets do
    if loff > 0 && loff < art.usedBytes && !sortedContains sortedBlockOffs loff then
      loopCandidates := loopCandidates.push (lpc, loff)
  for blk in sortedBlocks do
    if blk.insnCount == 0 && blk.byteOff > 0 && blk.byteOff < art.usedBytes then
      loopCandidates := loopCandidates.push (blk.startPc, blk.byteOff)
  for (lpc, loff) in loopCandidates do
    if true then
      let loopEnd := blockEndOffset art sortedEntryOffs loff
      if loopEnd > loff && loopEnd ≤ art.usedBytes then
        let some loopDec := decodeRange art.x64Code loff loopEnd
          | throw s!"ERR_X64_DECODE: hoisted loop pc={lpc} off={loff}..{loopEnd} contains invalid x86-64 opcode (#UD)"
        let hasBackJcc := loopDec.any (fun (_, xi, _) => match xi with | .jccRel32 _ rel => rel.toInt < 0 | _ => false)
        if hasBackJcc then
          tier3LoopsTotal := tier3LoopsTotal + 1
          for (ioff, xi, ilen) in loopDec do
            if writesRbp xi then
              throw s!"ERR_RBP_CLOBBER: hoisted loop pc={lpc} off={ioff} writes rbp ({repr xi})"
            match xi with
            | .jccRel32 _ rel | .callRel32 rel =>
              if rel == 0 then
                throw s!"ERR_UNRESOLVED_FIXUP: hoisted loop pc={lpc} off={ioff} has rel32==0 ({repr xi})"
            | .jmpRel32 rel =>
              if rel == 0 && !sortedContains sortedEntryOffs (ioff + ilen) then
                throw s!"ERR_UNRESOLVED_FIXUP: hoisted loop pc={lpc} off={ioff} has rel32==0 ({repr xi})"
            | _ => pure ()
          let (expExit?, isQwordBody) : Option Nat × Bool := Id.run do
            for blk in sortedBlocks do
              if blk.startPc == lpc && blk.insnCount > 0 then
                if let some (arr, ftPc) := decodeSbpfBlock art.version art.sbpfText art.numSlots lpc blk.insnCount then
                  if !arr.isEmpty then
                    let hasLd8 := arr.any (fun (_, _, x) => match x with | .ldx .b8 _ _ _ => true | _ => false)
                    let hasSt8 := arr.any (fun (_, _, x) => match x with | .stx .b8 _ _ _ => true | _ => false)
                    let hasB1 := arr.any (fun (_, _, x) => match x with | .ldx .b1 _ _ _ | .stx .b1 _ _ _ => true | _ => false)
                    let qw := hasLd8 && hasSt8 && !hasB1
                    let (lastPc, _, lastSb) := arr[arr.size - 1]!
                    match lastSb with
                    | .jcc64Imm _ _ o16 _ | .jcc64Reg _ _ _ o16 | .jcc32Imm _ _ o16 _ | .jcc32Reg _ _ _ o16 =>
                      let bt : Int := (lastPc : Int) + 1 + o16.toInt
                      if bt == (lpc : Int) then return (some ftPc, qw)
                      else return (none, qw)
                    | _ => return (none, qw)
            return (none, false)
          let res := validateHoistedLoop loff loopEnd loopDec expExit? (lookupStartPcAtOff sortedBlocks art.pcOffsets) isQwordBody
          if !res.valid then
            throw s!"{res.errMsg} (hoisted loop pc={lpc} off={loff}..{loopEnd})"
          tier3LoopsVerified := tier3LoopsVerified + 1
          if res.hasByteCopy then
            tier3ByteCopyVerified := tier3ByteCopyVerified + 1

  return {
    mode := if art.isLazy then "lazy" else "eager",
    version := art.rawVersion,
    blocksTotal := sortedBlocks.size,
    insnsTotal := totalInsns,
    pureAluBlocks := pureAluBlocks,
    semanticVerifiedBlocks := semanticVerified,
    tier1MemBranchEligible := tier1MemBranchEligible,
    tier1MemBranchVerified := tier1MemBranchVerified,
    tier2RceBlocks := tier2RceBlocks,
    tier2RceVerified := tier2RceVerified,
    tier2PureLeafBlocks := tier2PureLeafBlocks,
    tier2PureLeafVerified := tier2PureLeafVerified,
    tier3LoopsTotal := tier3LoopsTotal,
    tier3LoopsVerified := tier3LoopsVerified,
    tier3ByteCopyVerified := tier3ByteCopyVerified,
    divModVerifiedBlocks := divModVerified,
    callVerifiedBlocks := callVerified,
    syscallVerifiedBlocks := syscallVerified,
    callRegVerifiedBlocks := callRegVerified,
    exitVerifiedBlocks := exitVerified,
    anyTierVerifiedBlocks := anyTierVerified,
    structurallyOnlyBlocks := structurallyOnly
  }

/-- **Fail-Closed Strict Semantic Artifact Validator (`validateArtifactStrict`):**
    Runs `validateArtifact art` and strictly REJECTS any artifact with even a single
    structurally-only (unverified) block OR any pure-ALU block that failed the kernel-verified
    `validatePureAluBlock` checker! -/
def validateArtifactStrict (art : CompiledArtifact) : Except String ValidationReport := do
  let rep ← validateArtifact art
  if rep.semanticVerifiedBlocks < rep.pureAluBlocks then
    throw s!"ERR_STRICT_SEMANTIC: {rep.pureAluBlocks - rep.semanticVerifiedBlocks} pure-ALU blocks failed kernel-verified validatePureAluBlock"
  if rep.structurallyOnlyBlocks > 0 then
    throw s!"ERR_STRICT_SEMANTIC: {rep.structurallyOnlyBlocks}/{rep.blocksTotal} blocks passed structural checks only (not semantically certified)"
  return rep

end LeanSvmJit.TranslationValidator
