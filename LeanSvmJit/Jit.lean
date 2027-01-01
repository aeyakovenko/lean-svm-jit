/-
  LeanSvmJit.Jit
  Verified single-pass O(N) Eager AND compositional On-the-Fly Lazy Basic-Block
  sBPF v0..v3 → native x86-64 JIT compiler (zero external dependencies).

  Architecture:
  - 0-spill 16-register allocation: all 11 sBPF registers live permanently in x86-64 registers:
      r0→r8, r1→rdi, r2→rsi, r3→r9, r4→r10, r5→r11,
      r6→rbx, r7→r12, r8→r13, r9→r14, r10→rbp
    with `r15 = ctx: *mut JitContext`, `rsp = 16B-aligned host stack`, and `rax/rcx/rdx` scratch.
  - Inline 4-region overflow-proof memory bounds checking (no guard-page SIGSEGV UB).
  - Inline `div`/`idiv` zero & signed `INT_MIN / -1` traps (zero `#DE` / SIGFPE).
  - Shadow call stack in `ctx.frames[0..63]` (zero `#SS` / ROP).
  - Exact basic-block CU metering (`sub qword [r15 + 0], k; jl ooc_trap`).
  - Mirrors `crates/lean-svm-jit/src/jit.rs` bit-for-bit.
-/

import Std.Data.HashMap
import LeanSvmJit.Sbpf
import LeanSvmJit.SbpfSem
import LeanSvmJit.X64

namespace LeanSvmJit.Jit

open LeanSvmJit.Sbpf
open LeanSvmJit.X64

/-! ### Shared `JitContext` ABI Constants (Offsets from `r15`) -/

def CTX_CU_OFF         : Int32 := 0
def CTX_EXIT_CODE_OFF  : Int32 := 8
def CTX_CALL_DEPTH_OFF : Int32 := 12
def CTX_NEXT_PC_OFF    : Int32 := 16
def CTX_SYSCALL_OFF    : Int32 := 24
def CTX_TRAMPOLINE_OFF : Int32 := 32
def CTX_CALLX_TBL_OFF  : Int32 := 40
def CTX_NUM_SLOTS_OFF  : Int32 := 48
def CTX_REGS_OFF       : Int32 := 56    -- 11 * 8 = 88 bytes (`56..144`)
def CTX_REGIONS_OFF    : Int32 := 144   -- 4 * 32 = 128 bytes (`144..272`)
def CTX_FRAMES_OFF     : Int32 := 272   -- 64 * 48 = 3072 bytes (`272..3344`)

def REGION_STRIDE      : Int32 := 32    -- +0 vaddr, +8 len, +16 host_ptr, +24 writable
def FRAME_STRIDE       : Int32 := 48    -- +0 r6, +8 r7, +16 r8, +24 r9, +32 r10, +40 return_pc
def MAX_CALL_DEPTH     : Int32 := 64

/-- Sentinel `exit_code` written by On-the-Fly basic-block exits when returning `ctx.next_pc`
    to the lazy JIT dispatcher (`0xFFFFFFFF`). -/
def EXIT_CODE_CONTINUE : Int32 := -1

/-- Zero-spill mapping from sBPF register `0..10` to native x86-64 register. -/
def mapReg (r : Sbpf.Reg) : X64.Reg :=
  match r.toNat with
  | 0  => .r8
  | 1  => .rdi
  | 2  => .rsi
  | 3  => .r9
  | 4  => .r10
  | 5  => .r11
  | 6  => .rbx
  | 7  => .r12
  | 8  => .r13
  | 9  => .r14
  | _  => .rbp  -- r10

/-- All 11 sBPF registers in index order. -/
def allGuestRegs : List (Nat × X64.Reg) :=
  [ (0, .r8), (1, .rdi), (2, .rsi), (3, .r9), (4, .r10), (5, .r11),
    (6, .rbx), (7, .r12), (8, .r13), (9, .r14), (10, .rbp) ]

/-- Labelled x86-64 IR for clean, exact 2-pass local/global branch resolution. -/
inductive JitItem where
  | insn    (i : X64.Insn)
  | label   (id : Nat)
  | jmpLbl  (id : Nat)
  | jccLbl  (cc : X64.Cond) (id : Nat)
  deriving Repr, BEq, DecidableEq

/-- Reserved global label IDs shared by every compiled unit. -/
def LBL_EPILOGUE         : Nat := 0   -- saves regs to ctx, pops callee-saved, `ret`
def LBL_EPILOGUE_NOSTORE : Nat := 1   -- skips saving regs (already in ctx), pops, `ret`
def LBL_TRAP_OOC         : Nat := 2   -- exit_code = 1
def LBL_TRAP_DIV         : Nat := 3   -- exit_code = 2
def LBL_TRAP_ACCESS      : Nat := 4   -- exit_code = 3
def LBL_TRAP_DEPTH       : Nat := 5   -- exit_code = 4
def LBL_TRAP_CALLX       : Nat := 6   -- exit_code = 5
def LBL_TRAP_OVERRUN     : Nat := 7   -- exit_code = 6
def LBL_BLOCK_BASE       : Nat := 16  -- block `pc` has label `LBL_BLOCK_BASE + pc`
def LBL_LOCAL_BASE       : Nat := 1000000 -- internal sub-instruction local labels

/-- Compilation mode: Eager (whole-program native CFG) or On-the-Fly (single basic block). -/
inductive JitMode where
  | eager
  | onTheFly
  deriving Repr, BEq, DecidableEq

/-- Emitter state for constructing `List JitItem` with fresh local label IDs. -/
structure EmitState where
  items      : Array JitItem := #[]
  nextLbl    : Nat := LBL_LOCAL_BASE
  blkStartPc : Nat := 0
  deriving Inhabited

def EmitState.emit (s : EmitState) (i : X64.Insn) : EmitState :=
  { s with items := s.items.push (.insn i) }

def EmitState.emitAll (s : EmitState) (is : List X64.Insn) : EmitState :=
  is.foldl EmitState.emit s

def EmitState.emitLabel (s : EmitState) (id : Nat) : EmitState :=
  { s with items := s.items.push (.label id) }

def EmitState.emitJmp (s : EmitState) (id : Nat) : EmitState :=
  { s with items := s.items.push (.jmpLbl id) }

def EmitState.emitJcc (s : EmitState) (cc : X64.Cond) (id : Nat) : EmitState :=
  { s with items := s.items.push (.jccLbl cc id) }

def EmitState.freshLabel (s : EmitState) : Nat × EmitState :=
  (s.nextLbl, { s with nextLbl := s.nextLbl + 1 })

/-! ### Prologue, Epilogue & Shared Trap Stubs -/

def emitLoadGuestRegs (s : EmitState) : EmitState :=
  allGuestRegs.foldl (fun acc (idx, xr) =>
    acc.emit (.load64 xr .r15 (CTX_REGS_OFF + Int32.ofInt (idx * 8)))) s

def emitStoreGuestRegs (s : EmitState) : EmitState :=
  allGuestRegs.foldl (fun acc (idx, xr) =>
    acc.emit (.store64 .r15 xr (CTX_REGS_OFF + Int32.ofInt (idx * 8)))) s

/-- Standard System V AMD64 entry prologue with canonical frame pointer (`push rbp; mov rbp, rsp`):
    - establishes `[rbp + 0] = saved caller rbp`, `[rbp + 8] = return address`
    - saves `rbp, rbx, r12..r15` + `rax` (7 pushes + 8B retaddr = 64B → 16-byte aligned `rsp`!)
    - moves `rdi` (`ctx`) into immutable `r15`
    - loads all 11 sBPF registers from `ctx.regs`. -/
def emitPrologue (s : EmitState) : EmitState :=
  let s := s.emitAll
    [ .pushReg .rbp
    , .movRR64 .rbp .rsp
    , .pushReg .rbx
    , .pushReg .r12
    , .pushReg .r13
    , .pushReg .r14
    , .pushReg .r15
    , .pushReg .rax
    , .movRR64 .r15 .rdi ]
  emitLoadGuestRegs s

/-- Shared exit epilogue + all 6 deterministic trap stubs (zero hardware exceptions). -/
def emitEpilogueAndTraps (s : EmitState) : EmitState :=
  let s := s.emitLabel LBL_EPILOGUE
  let s := emitStoreGuestRegs s
  let s := s.emitLabel LBL_EPILOGUE_NOSTORE
  let s := s.emitAll
    [ .popReg .rax
    , .popReg .r15
    , .popReg .r14
    , .popReg .r13
    , .popReg .r12
    , .popReg .rbx
    , .popReg .rbp
    , .ret ]
  let emitTrap (s : EmitState) (lbl : Nat) (code : ExitCode) : EmitState :=
    (s.emitLabel lbl)
      |>.emit (.storeMemImm32 .r15 CTX_EXIT_CODE_OFF (Int32.ofUInt32 code.toUInt32))
      |>.emitJmp LBL_EPILOGUE
  let s := emitTrap s LBL_TRAP_OOC     .outOfCompute
  let s := emitTrap s LBL_TRAP_DIV     .divByZeroOrOverflow
  let s := emitTrap s LBL_TRAP_ACCESS  .accessViolation
  let s := emitTrap s LBL_TRAP_DEPTH   .callDepthExceeded
  let s := emitTrap s LBL_TRAP_CALLX   .invalidCallTarget
  emitTrap s LBL_TRAP_OVERRUN .executionOverrun

/-! ### Inline Verified Memory Bounds Check (Zero Guard-Page SIGSEGV) -/

/-- Emit inline 4-region bounds check for a guest memory access.
    Expects guest `vaddr` in `rax`. On success, computes safe `host_addr` in `rcx` and executes
    `accessInsn` (which reads/writes `[rcx + 0]`). On failure, jumps cleanly to `LBL_TRAP_ACCESS`. -/
def emitCheckedMemAccess (s : EmitState) (isStore : Bool) (w : MemWidth)
    (accessInsn : X64.Insn) : EmitState :=
  let (doneLbl, s) := s.freshLabel
  let widthI32 : Int32 := Int32.ofInt w.bytes.toNat
  -- Stores check writable regions 0 (stack), 1 (input), 2 (heap). Loads also check 3 (rodata).
  let regionIndices : List Nat := if isStore then [0, 1, 2] else [0, 1, 2, 3]
  let s := regionIndices.foldl (fun acc rIdx =>
    let (nextLbl, acc) := acc.freshLabel
    let rOff : Int32 := CTX_REGIONS_OFF + Int32.ofInt (rIdx * REGION_STRIDE.toInt)
    let acc := acc.emitAll
      [ .load64 .rcx .r15 rOff           -- rcx = region.vaddr
      , .movRR64 .rdx .rax               -- rdx = guest_vaddr
      , .subRR64 .rdx .rcx ]             -- rdx = off = guest_vaddr - region.vaddr (CF=1 iff underflow)
    let acc := acc.emitJcc .b nextLbl    -- if guest_vaddr < region.vaddr -> try next region
    let acc := acc.emitAll
      [ .load64 .rcx .r15 (rOff + 8)     -- rcx = region.len
      , .cmpImm64 .rcx widthI32 ]        -- compare len vs width
    let acc := acc.emitJcc .b nextLbl    -- if len < width -> try next region
    let acc := acc.emitAll
      [ .subImm64 .rcx widthI32          -- rcx = len - width (no underflow!)
      , .cmpRR64 .rdx .rcx ]             -- compare off vs (len - width)
    let acc := acc.emitJcc .a nextLbl    -- if off > len - width -> try next region
    let acc :=
      if isStore then
        let acc := acc.emitAll
          [ .load64 .rcx .r15 (rOff + 24) -- rcx = region.writable
          , .testRR64 .rcx .rcx ]
        acc.emitJcc .e nextLbl            -- if writable == 0 -> reject RO write
      else acc
    let acc := acc.emitAll
      [ .load64 .rcx .r15 (rOff + 16)    -- rcx = region.host_ptr
      , .addRR64 .rcx .rdx               -- rcx = host_ptr + off (PROVEN IN BOUNDS!)
      , accessInsn ]
    (acc.emitJmp doneLbl).emitLabel nextLbl
  ) s
  (s.emitJmp LBL_TRAP_ACCESS).emitLabel doneLbl

/-! ### Inline Verified Division / Modulo Guards (Zero `#DE` / SIGFPE) -/

/-- Guarded 64-bit unsigned `div` / `mod`: `dst = dst / rcx` or `dst % rcx`.
    Checks `rcx == 0` BEFORE `div64` so hardware `#DE` is mathematically impossible. -/
def emitUdiv64 (s : EmitState) (dst : X64.Reg) (isMod : Bool) : EmitState :=
  let s := s.emit (.testRR64 .rcx .rcx)
  let s := s.emitJcc .e LBL_TRAP_DIV
  s.emitAll
    [ .movRR64 .rax dst
    , .xorRR32 .rdx .rdx
    , .div64 .rcx
    , .movRR64 dst (if isMod then .rdx else .rax) ]

/-- Guarded 32-bit unsigned `div` / `mod`: `dst = (u32)dst / (u32)rcx` or `%`, zero-extended. -/
def emitUdiv32 (s : EmitState) (dst : X64.Reg) (isMod : Bool) : EmitState :=
  let s := s.emit (.testRR32 .rcx .rcx)
  let s := s.emitJcc .e LBL_TRAP_DIV
  s.emitAll
    [ .movRR32 .rax dst
    , .xorRR32 .rdx .rdx
    , .div32 .rcx
    , .movRR32 dst (if isMod then .rdx else .rax) ]

/-- Guarded 64-bit signed `sdiv` / `smod`: checks BOTH `rcx == 0` AND `(dst == INT64_MIN && rcx == -1)`. -/
def emitSdiv64 (s : EmitState) (dst : X64.Reg) (isMod : Bool) : EmitState :=
  let (doDivLbl, s) := s.freshLabel
  let s := s.emit (.testRR64 .rcx .rcx)
  let s := s.emitJcc .e LBL_TRAP_DIV
  let s := s.emit (.cmpImm64 .rcx (-1))
  let s := s.emitJcc .ne doDivLbl
  let s := s.emitAll
    [ .movImm64 .rdx 0x8000000000000000
    , .cmpRR64 dst .rdx ]
  let s := s.emitJcc .e LBL_TRAP_DIV
  let s := s.emitLabel doDivLbl
  s.emitAll
    [ .movRR64 .rax dst
    , .cqo
    , .idiv64 .rcx
    , .movRR64 dst (if isMod then .rdx else .rax) ]

/-- Guarded 32-bit signed `sdiv` / `smod`: checks BOTH `ecx == 0` AND `(dst32 == INT32_MIN && ecx == -1)`. -/
def emitSdiv32 (s : EmitState) (dst : X64.Reg) (isMod : Bool) : EmitState :=
  let (doDivLbl, s) := s.freshLabel
  let s := s.emit (.testRR32 .rcx .rcx)
  let s := s.emitJcc .e LBL_TRAP_DIV
  let s := s.emit (.cmpImm32 .rcx (-1))
  let s := s.emitJcc .ne doDivLbl
  let s := s.emit (.cmpImm32 dst (-2147483648))
  let s := s.emitJcc .e LBL_TRAP_DIV
  let s := s.emitLabel doDivLbl
  s.emitAll
    [ .movRR32 .rax dst
    , .cdq
    , .idiv32 .rcx
    , .movRR32 dst (if isMod then .rdx else .rax) ]

/-! ### Branch Condition Mapping -/

def mapJmpCond : JmpCond → X64.Cond
  | .eq  => .e
  | .ne  => .ne
  | .gt  => .a
  | .ge  => .ae
  | .lt  => .b
  | .le  => .be
  | .sgt => .g
  | .sge => .ge
  | .slt => .l
  | .sle => .le
  | .set => .ne -- paired with `test`

/-- Emit a transfer to target sBPF PC `tgtPc`:
    - In `eager` mode: direct `jmp LBL_BLOCK_BASE + tgtPc`.
    - In `onTheFly` mode:
      - Self-loop (`tgtPc == s.blkStartPc`): direct `jmp LBL_BLOCK_BASE + tgtPc` (0 overhead!).
      - Cross-block: fast-path block-chaining table lookup (`ctx.callx_table[tgtPc]`) → direct
        native `jmp rax` with ZERO epilogue/prologue/host roundtrip once compiled; on cold miss,
        writes `ctx.next_pc = tgtPc`, `ctx.exit_code = EXIT_CODE_CONTINUE`, and exits to lazy JIT. -/
def emitTransferToPc (mode : JitMode) (s : EmitState) (tgtPc : Nat) : EmitState :=
  match mode with
  | .eager => s.emitJmp (LBL_BLOCK_BASE + tgtPc)
  | .onTheFly =>
    if tgtPc == s.blkStartPc then
      s.emitJmp (LBL_BLOCK_BASE + tgtPc)
    else
      let (missLbl, s) := s.freshLabel
      let s := s.emitAll
        [ .load64 .rcx .r15 CTX_CALLX_TBL_OFF
        , .testRR64 .rcx .rcx ]
      let s := s.emitJcc .e missLbl
      let s :=
        if tgtPc * 8 ≤ 0x7FFFFFFF then
          s.emit (.load64 .rax .rcx (Int32.ofInt (tgtPc * 8)))
        else
          s.emitAll
            [ .movImm64 .rax (UInt64.ofNat (tgtPc * 8))
            , .addRR64 .rcx .rax
            , .load64 .rax .rcx 0 ]
      let s := s.emit (.testRR64 .rax .rax)
      let s := s.emitJcc .e missLbl
      let s := s.emit (.jmpReg .rax)
      let s := s.emitLabel missLbl
      (s.emitAll
        [ .movImm64 .rax (UInt64.ofNat tgtPc)
        , .store64 .r15 .rax CTX_NEXT_PC_OFF
        , .storeMemImm32 .r15 CTX_EXIT_CODE_OFF EXIT_CODE_CONTINUE ]).emitJmp LBL_EPILOGUE

/-- Emit pushing a call frame onto `ctx.frames[call_depth]` and updating `r10` (if fixed frames). -/
def emitPushCallFrame (ver : Version) (s : EmitState) (retPc : Nat) : EmitState :=
  let bump : Int32 :=
    if ver.manualStackFrameBump then 0
    else 4096
  -- Check call_depth + 1 >= MAX_CALL_DEPTH (i.e., call_depth >= 63)
  let s := s.emitAll
    [ .load32 .rcx .r15 CTX_CALL_DEPTH_OFF
    , .cmpImm32 .rcx (MAX_CALL_DEPTH - 1) ]
  let s := s.emitJcc .ae LBL_TRAP_DEPTH
  -- Compute frame base = r15 + CTX_FRAMES_OFF + call_depth * 48
  let s := s.emitAll
    [ .movRR64 .rdx .rcx
    , .addImm32 .rdx 1
    , .store32 .r15 .rdx CTX_CALL_DEPTH_OFF
    , .movImm32 .rdx 48
    , .imulRR64 .rcx .rdx
    , .addRR64 .rcx .r15
    , .store64 .rcx .rbx (CTX_FRAMES_OFF + 0)
    , .store64 .rcx .r12 (CTX_FRAMES_OFF + 8)
    , .store64 .rcx .r13 (CTX_FRAMES_OFF + 16)
    , .store64 .rcx .r14 (CTX_FRAMES_OFF + 24)
    , .store64 .rcx .rbp (CTX_FRAMES_OFF + 32)
    , .movImm64 .rdx (UInt64.ofNat retPc)
    , .store64 .rcx .rdx (CTX_FRAMES_OFF + 40) ]
  if bump != 0 then s.emit (.addImm64 .rbp bump) else s

/-! ### Single sBPF Instruction → x86-64 Lowering (Shared by Eager & On-the-Fly Modes!) -/

def compileInsn (ver : Version) (mode : JitMode) (pc : Nat) (insn : Sbpf.Insn)
    (s : EmitState) : EmitState :=
  let nextPc := pc + insn.slots
  match insn with
  | .alu64Imm op dst imm =>
    let xd := mapReg dst
    match op with
    | .add => s.emit (.addImm64 xd imm)
    | .sub =>
      if ver.swapSubImm then
        s.emitAll [ .movImm64 .rax (sext32To64 imm), .subRR64 .rax xd, .movRR64 xd .rax ]
      else
        s.emit (.subImm64 xd imm)
    | .mul => s.emitAll [ .movImm64 .rax (sext32To64 imm), .imulRR64 xd .rax ]
    | .div =>
      let d := if ver.enablePqr then zext32 (sext32To64 imm) else sext32To64 imm
      emitUdiv64 (s.emit (.movImm64 .rcx d)) xd false
    | .mod =>
      let d := if ver.enablePqr then zext32 (sext32To64 imm) else sext32To64 imm
      emitUdiv64 (s.emit (.movImm64 .rcx d)) xd true
    | .sdiv => emitSdiv64 (s.emit (.movImm64 .rcx (sext32To64 imm))) xd false
    | .smod => emitSdiv64 (s.emit (.movImm64 .rcx (sext32To64 imm))) xd true
    | .or   => s.emit (.orImm64 xd imm)
    | .and  => s.emit (.andImm64 xd imm)
    | .xor  => s.emit (.xorImm64 xd imm)
    | .mov  => s.emit (.movImm64 xd (sext32To64 imm))
    | .neg  => s.emit (.neg64 xd)
    | .lsh  => s.emit (.shlImm64 xd (imm.toUInt32 &&& 63).toUInt8)
    | .rsh  => s.emit (.shrImm64 xd (imm.toUInt32 &&& 63).toUInt8)
    | .arsh => s.emit (.sarImm64 xd (imm.toUInt32 &&& 63).toUInt8)
    | .uhmul =>
      s.emitAll
        [ .movRR64 .rax xd
        , .movImm32 .rcx imm.toUInt32
        , .mul64 .rcx
        , .movRR64 xd .rdx ]
    | .shmul =>
      s.emitAll
        [ .movRR64 .rax xd
        , .movImm64 .rcx (sext32To64 imm)
        , .imul64 .rcx
        , .movRR64 xd .rdx ]
    | .hor64 =>
      let hi : UInt64 := imm.toUInt32.toUInt64 <<< 32
      s.emitAll [ .movImm64 .rax hi, .orRR64 xd .rax ]
  | .alu64Reg op dst src =>
    let xd := mapReg dst
    let xs := mapReg src
    match op with
    | .add  => s.emit (.addRR64 xd xs)
    | .sub  => s.emit (.subRR64 xd xs)
    | .mul  => s.emit (.imulRR64 xd xs)
    | .div  => emitUdiv64 (s.emit (.movRR64 .rcx xs)) xd false
    | .mod  => emitUdiv64 (s.emit (.movRR64 .rcx xs)) xd true
    | .sdiv => emitSdiv64 (s.emit (.movRR64 .rcx xs)) xd false
    | .smod => emitSdiv64 (s.emit (.movRR64 .rcx xs)) xd true
    | .or   => s.emit (.orRR64 xd xs)
    | .and  => s.emit (.andRR64 xd xs)
    | .xor  => s.emit (.xorRR64 xd xs)
    | .mov  => s.emit (.movRR64 xd xs)
    | .neg  => s.emit (.neg64 xd)
    | .lsh  => s.emitAll [ .movRR64 .rcx xs, .shlCl64 xd ]
    | .rsh  => s.emitAll [ .movRR64 .rcx xs, .shrCl64 xd ]
    | .arsh => s.emitAll [ .movRR64 .rcx xs, .sarCl64 xd ]
    | .uhmul => s.emitAll [ .movRR64 .rax xd, .mul64 xs, .movRR64 xd .rdx ]
    | .shmul => s.emitAll [ .movRR64 .rax xd, .imul64 xs, .movRR64 xd .rdx ]
    | .hor64 => s
  | .alu32Imm op dst imm =>
    let xd := mapReg dst
    let maybeSext (s : EmitState) : EmitState :=
      if ver.explicitSignExt then s else s.emit (.movsx64_32 xd xd)
    match op with
    | .add => maybeSext (s.emit (.addImm32 xd imm))
    | .sub =>
      if ver.swapSubImm then
        maybeSext (s.emitAll [ .movImm32 .rax imm.toUInt32, .subRR32 .rax xd, .movRR32 xd .rax ])
      else
        maybeSext (s.emit (.subImm32 xd imm))
    | .mul =>
      let s := s.emitAll [ .movImm32 .rax imm.toUInt32, .imulRR32 xd .rax ]
      if ver.enablePqr then s else maybeSext s
    | .div  => emitUdiv32 (s.emit (.movImm32 .rcx imm.toUInt32)) xd false
    | .mod  => emitUdiv32 (s.emit (.movImm32 .rcx imm.toUInt32)) xd true
    | .sdiv => emitSdiv32 (s.emit (.movImm32 .rcx imm.toUInt32)) xd false
    | .smod => emitSdiv32 (s.emit (.movImm32 .rcx imm.toUInt32)) xd true
    | .or   => s.emit (.orImm32 xd imm)
    | .and  => s.emit (.andImm32 xd imm)
    | .xor  => s.emit (.xorImm32 xd imm)
    | .mov  => s.emit (.movImm32 xd imm.toUInt32)
    | .neg  => s.emit (.neg32 xd)
    | .lsh  => s.emit (.shlImm32 xd (imm.toUInt32 &&& 31).toUInt8)
    | .rsh  => s.emit (.shrImm32 xd (imm.toUInt32 &&& 31).toUInt8)
    | .arsh => s.emit (.sarImm32 xd (imm.toUInt32 &&& 31).toUInt8)
    | .uhmul | .shmul | .hor64 => s
  | .alu32Reg op dst src =>
    let xd := mapReg dst
    let xs := mapReg src
    let maybeSext (s : EmitState) : EmitState :=
      if ver.explicitSignExt then s else s.emit (.movsx64_32 xd xd)
    match op with
    | .add  => maybeSext (s.emit (.addRR32 xd xs))
    | .sub  => maybeSext (s.emit (.subRR32 xd xs))
    | .mul  =>
      let s := s.emit (.imulRR32 xd xs)
      if ver.enablePqr then s else maybeSext s
    | .div  => emitUdiv32 (s.emit (.movRR32 .rcx xs)) xd false
    | .mod  => emitUdiv32 (s.emit (.movRR32 .rcx xs)) xd true
    | .sdiv => emitSdiv32 (s.emit (.movRR32 .rcx xs)) xd false
    | .smod => emitSdiv32 (s.emit (.movRR32 .rcx xs)) xd true
    | .or   => s.emit (.orRR32 xd xs)
    | .and  => s.emit (.andRR32 xd xs)
    | .xor  => s.emit (.xorRR32 xd xs)
    | .mov  =>
      if ver.explicitSignExt then s.emit (.movsx64_32 xd xs) else s.emit (.movRR32 xd xs)
    | .neg  => s.emit (.neg32 xd)
    | .lsh  => s.emitAll [ .movRR32 .rcx xs, .shlCl32 xd ]
    | .rsh  => s.emitAll [ .movRR32 .rcx xs, .shrCl32 xd ]
    | .arsh => s.emitAll [ .movRR32 .rcx xs, .sarCl32 xd ]
    | .uhmul | .shmul | .hor64 => s
  | .endian k dst =>
    let xd := mapReg dst
    match k with
    | .le16 => s.emit (.andImm64 xd 0xFFFF)
    | .le32 => s.emit (.movRR32 xd xd)
    | .le64 => s
    | .be16 => s.emitAll [ .andImm64 xd 0xFFFF, .rol16Imm xd 8 ]
    | .be32 => s.emit (.bswap32 xd)
    | .be64 => s.emit (.bswap64 xd)
  | .lddw dst imm =>
    s.emit (.movImm64 (mapReg dst) imm)
  | .ldx w dst src off =>
    let xd := mapReg dst
    let xs := mapReg src
    let s := s.emit (.movRR64 .rax xs)
    let s := if off != 0 then s.emit (.addImm64 .rax (Int32.ofInt off.toInt)) else s
    let loadInsn : X64.Insn := match w with
      | .b1 => .load8z  xd .rcx 0
      | .b2 => .load16z xd .rcx 0
      | .b4 => .load32  xd .rcx 0
      | .b8 => .load64  xd .rcx 0
    emitCheckedMemAccess s false w loadInsn
  | .stx w dst src off =>
    let xd := mapReg dst
    let xs := mapReg src
    let s := s.emit (.movRR64 .rax xd)
    let s := if off != 0 then s.emit (.addImm64 .rax (Int32.ofInt off.toInt)) else s
    let storeInsn : X64.Insn := match w with
      | .b1 => .store8  .rcx xs 0
      | .b2 => .store16 .rcx xs 0
      | .b4 => .store32 .rcx xs 0
      | .b8 => .store64 .rcx xs 0
    emitCheckedMemAccess s true w storeInsn
  | .stImm _ _ _ _ =>
    -- Handled by `compileInsnFull` via `emitCheckedMemAccessList`.
    s
  | .ja off =>
    emitTransferToPc mode s (jumpTargetPc pc off)
  | .jcc64Imm cond dst off imm =>
    let xd := mapReg dst
    let tgt := jumpTargetPc pc off
    let s := match cond with
      | .set => s.emit (.testImm64 xd imm)
      | _    => s.emit (.cmpImm64 xd imm)
    match mode with
    | .eager => s.emitJcc (mapJmpCond cond) (LBL_BLOCK_BASE + tgt)
    | .onTheFly =>
      if tgt == s.blkStartPc then
        let s := s.emitJcc (mapJmpCond cond) (LBL_BLOCK_BASE + tgt)
        emitTransferToPc .onTheFly s nextPc
      else
        let (takenLbl, s) := s.freshLabel
        let s := s.emitJcc (mapJmpCond cond) takenLbl
        let s := emitTransferToPc .onTheFly s nextPc
        emitTransferToPc .onTheFly (s.emitLabel takenLbl) tgt
  | .jcc64Reg cond dst src off =>
    let xd := mapReg dst
    let xs := mapReg src
    let tgt := jumpTargetPc pc off
    let s := match cond with
      | .set => s.emit (.testRR64 xd xs)
      | _    => s.emit (.cmpRR64 xd xs)
    match mode with
    | .eager => s.emitJcc (mapJmpCond cond) (LBL_BLOCK_BASE + tgt)
    | .onTheFly =>
      if tgt == s.blkStartPc then
        let s := s.emitJcc (mapJmpCond cond) (LBL_BLOCK_BASE + tgt)
        emitTransferToPc .onTheFly s nextPc
      else
        let (takenLbl, s) := s.freshLabel
        let s := s.emitJcc (mapJmpCond cond) takenLbl
        let s := emitTransferToPc .onTheFly s nextPc
        emitTransferToPc .onTheFly (s.emitLabel takenLbl) tgt
  | .jcc32Imm cond dst off imm =>
    let xd := mapReg dst
    let tgt := jumpTargetPc pc off
    let s := match cond with
      | .set => s.emit (.testImm32 xd imm)
      | _    => s.emit (.cmpImm32 xd imm)
    match mode with
    | .eager => s.emitJcc (mapJmpCond cond) (LBL_BLOCK_BASE + tgt)
    | .onTheFly =>
      if tgt == s.blkStartPc then
        let s := s.emitJcc (mapJmpCond cond) (LBL_BLOCK_BASE + tgt)
        emitTransferToPc .onTheFly s nextPc
      else
        let (takenLbl, s) := s.freshLabel
        let s := s.emitJcc (mapJmpCond cond) takenLbl
        let s := emitTransferToPc .onTheFly s nextPc
        emitTransferToPc .onTheFly (s.emitLabel takenLbl) tgt
  | .jcc32Reg cond dst src off =>
    let xd := mapReg dst
    let xs := mapReg src
    let tgt := jumpTargetPc pc off
    let s := match cond with
      | .set => s.emit (.testRR32 xd xs)
      | _    => s.emit (.cmpRR32 xd xs)
    match mode with
    | .eager => s.emitJcc (mapJmpCond cond) (LBL_BLOCK_BASE + tgt)
    | .onTheFly =>
      if tgt == s.blkStartPc then
        let s := s.emitJcc (mapJmpCond cond) (LBL_BLOCK_BASE + tgt)
        emitTransferToPc .onTheFly s nextPc
      else
        let (takenLbl, s) := s.freshLabel
        let s := s.emitJcc (mapJmpCond cond) takenLbl
        let s := emitTransferToPc .onTheFly s nextPc
        emitTransferToPc .onTheFly (s.emitLabel takenLbl) tgt
  | .callImm tgtPc =>
    let s := emitPushCallFrame ver s nextPc
    emitTransferToPc mode s tgtPc
  | .callSyscall hash =>
    let s := emitStoreGuestRegs s
    let s := s.emitAll
      [ .movImm64 .rax hash.toUInt64
      , .store64 .r15 .rax CTX_SYSCALL_OFF
      , .movImm64 .rax (UInt64.ofNat nextPc)
      , .store64 .r15 .rax CTX_NEXT_PC_OFF
      , .movRR64 .rbp .rsp
      , .addImm64 .rbp 48
      , .movRR64 .rdi .r15
      , .load64 .rax .r15 CTX_TRAMPOLINE_OFF
      , .callReg .rax
      , .testRR32 .rax .rax ]
    let s := s.emitJcc .ne LBL_EPILOGUE_NOSTORE
    let s := emitLoadGuestRegs s
    match mode with
    | .eager => s
    | .onTheFly => emitTransferToPc .onTheFly s nextPc
  | .callReg r =>
    let xr := mapReg r
    -- Validate vaddr >= 0x100000000, aligned to 8, slot < num_slots, and target valid
    let s := s.emitAll
      [ .movRR64 .rax xr
      , .movImm64 .rcx 0x100000000
      , .subRR64 .rax .rcx ]
    let s := s.emitJcc .b LBL_TRAP_CALLX
    let s := s.emit (.testImm64 .rax 7)
    let s := s.emitJcc .ne LBL_TRAP_CALLX
    let s := s.emitAll
      [ .shrImm64 .rax 3
      , .load64 .rcx .r15 CTX_NUM_SLOTS_OFF
      , .cmpRR64 .rax .rcx ]
    let s := s.emitJcc .ae LBL_TRAP_CALLX
    -- Save target slot in `ctx.next_pc` temporarily before `emitPushCallFrame` uses `rcx/rdx`
    let s := s.emit (.store64 .r15 .rax CTX_NEXT_PC_OFF)
    let s := emitPushCallFrame ver s nextPc
    match mode with
    | .eager =>
      -- Load `native_addr = ctx.callx_table[slot]`; 0 means invalid/LDDW-mid target!
      let s := s.emitAll
        [ .load64 .rax .r15 CTX_NEXT_PC_OFF
        , .shlImm64 .rax 3
        , .load64 .rcx .r15 CTX_CALLX_TBL_OFF
        , .addRR64 .rcx .rax
        , .load64 .rax .rcx 0
        , .testRR64 .rax .rax ]
      let s := s.emitJcc .e LBL_TRAP_CALLX
      s.emit (.jmpReg .rax)
    | .onTheFly =>
      let (missLbl, s) := s.freshLabel
      let s := s.emitAll
        [ .load64 .rcx .r15 CTX_CALLX_TBL_OFF
        , .testRR64 .rcx .rcx ]
      let s := s.emitJcc .e missLbl
      let s := s.emitAll
        [ .load64 .rax .r15 CTX_NEXT_PC_OFF
        , .shlImm64 .rax 3
        , .addRR64 .rcx .rax
        , .load64 .rax .rcx 0
        , .testRR64 .rax .rax ]
      let s := s.emitJcc .e missLbl
      let s := s.emit (.jmpReg .rax)
      let s := s.emitLabel missLbl
      (s.emit (.storeMemImm32 .r15 CTX_EXIT_CODE_OFF EXIT_CODE_CONTINUE)).emitJmp LBL_EPILOGUE
  | .exit =>
    let (popFrameLbl, s) := s.freshLabel
    let s := s.emitAll
      [ .load32 .rcx .r15 CTX_CALL_DEPTH_OFF
      , .testRR32 .rcx .rcx ]
    let s := s.emitJcc .ne popFrameLbl
    -- Top-level exit: exit_code = 0 (`ok`), jump to epilogue
    let s := (s.emit (.storeMemImm32 .r15 CTX_EXIT_CODE_OFF 0)).emitJmp LBL_EPILOGUE
    -- Nested exit: decrement `call_depth`, restore `r6..r10`, jump to `return_pc`
    let s := s.emitLabel popFrameLbl
    let s := s.emitAll
      [ .subImm32 .rcx 1
      , .store32 .r15 .rcx CTX_CALL_DEPTH_OFF
      , .movImm32 .rdx 48
      , .imulRR64 .rcx .rdx
      , .addRR64 .rcx .r15
      , .load64 .rbx .rcx (CTX_FRAMES_OFF + 0)
      , .load64 .r12 .rcx (CTX_FRAMES_OFF + 8)
      , .load64 .r13 .rcx (CTX_FRAMES_OFF + 16)
      , .load64 .r14 .rcx (CTX_FRAMES_OFF + 24)
      , .load64 .rbp .rcx (CTX_FRAMES_OFF + 32)
      , .load64 .rax .rcx (CTX_FRAMES_OFF + 40) ] -- rax = return_pc
    match mode with
    | .eager =>
      let s := s.emitAll
        [ .load64 .rcx .r15 CTX_NUM_SLOTS_OFF
        , .cmpRR64 .rax .rcx ]
      let s := s.emitJcc .ae LBL_TRAP_OVERRUN
      let s := s.emitAll
        [ .shlImm64 .rax 3
        , .load64 .rcx .r15 CTX_CALLX_TBL_OFF
        , .addRR64 .rcx .rax
        , .load64 .rax .rcx 0
        , .testRR64 .rax .rax ]
      let s := s.emitJcc .e LBL_TRAP_OVERRUN
      s.emit (.jmpReg .rax)
    | .onTheFly =>
      let (missLbl, s) := s.freshLabel
      let s := s.emitAll
        [ .load64 .rcx .r15 CTX_NUM_SLOTS_OFF
        , .cmpRR64 .rax .rcx ]
      let s := s.emitJcc .ae LBL_TRAP_OVERRUN
      let s := s.emitAll
        [ .load64 .rcx .r15 CTX_CALLX_TBL_OFF
        , .testRR64 .rcx .rcx ]
      let s := s.emitJcc .e missLbl
      let s := s.emitAll
        [ .movRR64 .rdx .rax
        , .shlImm64 .rdx 3
        , .addRR64 .rcx .rdx
        , .load64 .rdx .rcx 0
        , .testRR64 .rdx .rdx ]
      let s := s.emitJcc .e missLbl
      let s := s.emit (.jmpReg .rdx)
      let s := s.emitLabel missLbl
      (s.emitAll
        [ .store64 .r15 .rax CTX_NEXT_PC_OFF
        , .storeMemImm32 .r15 CTX_EXIT_CODE_OFF EXIT_CODE_CONTINUE ]).emitJmp LBL_EPILOGUE

/-- Variant of `emitCheckedMemAccess` executing a sequence of x86-64 instructions upon bounds hit
    (used by `stImm` to materialize the 64-bit immediate in `rax` after `rcx = host_addr`). -/
def emitCheckedMemAccessList (s : EmitState) (isStore : Bool) (w : MemWidth)
    (body : List X64.Insn) : EmitState :=
  let (doneLbl, s) := s.freshLabel
  let widthI32 : Int32 := Int32.ofInt w.bytes.toNat
  let regionIndices : List Nat := if isStore then [0, 1, 2] else [0, 1, 2, 3]
  let s := regionIndices.foldl (fun acc rIdx =>
    let (nextLbl, acc) := acc.freshLabel
    let rOff : Int32 := CTX_REGIONS_OFF + Int32.ofInt (rIdx * REGION_STRIDE.toInt)
    let acc := acc.emitAll
      [ .load64 .rcx .r15 rOff
      , .movRR64 .rdx .rax
      , .subRR64 .rdx .rcx ]
    let acc := acc.emitJcc .b nextLbl
    let acc := acc.emitAll
      [ .load64 .rcx .r15 (rOff + 8)
      , .cmpImm64 .rcx widthI32 ]
    let acc := acc.emitJcc .b nextLbl
    let acc := acc.emitAll
      [ .subImm64 .rcx widthI32
      , .cmpRR64 .rdx .rcx ]
    let acc := acc.emitJcc .a nextLbl
    let acc :=
      if isStore then
        let acc := acc.emitAll
          [ .load64 .rcx .r15 (rOff + 24)
          , .testRR64 .rcx .rcx ]
        acc.emitJcc .e nextLbl
      else acc
    let acc := acc.emitAll
      ([ .load64 .rcx .r15 (rOff + 16), .addRR64 .rcx .rdx ] ++ body)
    (acc.emitJmp doneLbl).emitLabel nextLbl
  ) s
  (s.emitJmp LBL_TRAP_ACCESS).emitLabel doneLbl

/-- Complete single-instruction compiler (including `stImm` via `emitCheckedMemAccessList`). -/
def compileInsnFull (ver : Version) (mode : JitMode) (pc : Nat) (insn : Sbpf.Insn)
    (s : EmitState) : EmitState :=
  match insn with
  | .stImm w dst off imm =>
    let xd := mapReg dst
    let s := s.emit (.movRR64 .rax xd)
    let s := if off != 0 then s.emit (.addImm64 .rax (Int32.ofInt off.toInt)) else s
    let body : List X64.Insn := match w with
      | .b1 => [ .movImm32 .rax imm.toUInt32, .store8  .rcx .rax 0 ]
      | .b2 => [ .movImm32 .rax imm.toUInt32, .store16 .rcx .rax 0 ]
      | .b4 => [ .movImm32 .rax imm.toUInt32, .store32 .rcx .rax 0 ]
      | .b8 => [ .movImm64 .rax (sext32To64 imm), .store64 .rcx .rax 0 ]
    emitCheckedMemAccessList s true w body
  | _ => compileInsn ver mode pc insn s

/-! ### Basic Block Compilation & Exact 2-Pass Label Assembler -/

/-- Compile one basic block starting at `blk.startPc`, prepending exact CU deduction
    (`sub qword [r15 + 0], insnCount; jl LBL_TRAP_OOC`). -/
def compileBlockBody (prog : VerifiedProgram) (mode : JitMode) (blk : BasicBlock)
    (s : EmitState) : EmitState :=
  let s := { s with blkStartPc := blk.startPc }
  let s := s.emitLabel (LBL_BLOCK_BASE + blk.startPc)
  -- Exact basic-block CU metering (guarantees termination!)
  let s := s.emit (.subMemImm64 .r15 CTX_CU_OFF (Int32.ofInt blk.insnCount))
  let s := s.emitJcc .l LBL_TRAP_OOC
  -- Lower all instructions in `[blk.startPc, blk.endPc)`
  Id.run do
    let mut st := s
    let mut pc := blk.startPc
    let mut terminated := false
    while pc < blk.endPc do
      match prog.insns[pc]! with
      | none => pc := pc + 1
      | some insn =>
        st := compileInsnFull prog.version mode pc insn st
        terminated := insn.isBlockTerminator
        pc := pc + insn.slots
    -- If block falls through without an explicit terminator:
    if !terminated then
      if blk.endPc ≥ prog.numSlots then
        st := st.emitJmp LBL_TRAP_OVERRUN
      else if mode == .onTheFly then
        st := emitTransferToPc .onTheFly st blk.endPc
    else if blk.endPc ≥ prog.numSlots then
      -- Conditional branch or syscall fallthrough at very end of `.text` → execution overrun
      match prog.insns[blk.endPc - 1]! with
      | some (.ja _) | some (.exit) | some (.callImm _) | some (.callReg _) => pure ()
      | _ =>
        if mode == .eager then st := st.emitJmp LBL_TRAP_OVERRUN
    return st

/-- Size in bytes of a `JitItem` (exact, deterministic — `jmpRel32` = 5B, `jccRel32` = 6B). -/
def JitItem.byteLen : JitItem → Nat
  | .insn i     => (X64.encodeInsn i).length
  | .label _    => 0
  | .jmpLbl _   => 5
  | .jccLbl _ _ => 6

/-- Result of assembling a `JitItem` stream into raw x86-64 machine code + label byte offsets. -/
structure AssembledCode where
  bytes        : ByteArray
  /-- Resolved `X64.Insn` stream (every branch already patched with concrete `rel32`). -/
  insns        : Array X64.Insn
  /-- Byte offset of every sBPF PC block leader (index `pc` → `some byteOff`). -/
  pcOffsets    : Array (Option Nat)
  deriving Inhabited

/-- Exact linear 2-pass assembler:
    Pass 1: compute exact byte offset of every label.
    Pass 2: patch every `jmpLbl`/`jccLbl` to exact `rel32` and emit canonical x86-64 bytes. -/
def assemble (numSlots : Nat) (items : Array JitItem) : AssembledCode := Id.run do
  -- Pass 1: record label byte offsets in a flat hash-free table (Assoc/Array)
  let mut lblOffs : Std.HashMap Nat Nat := {}
  let mut pos : Nat := 0
  for item in items do
    match item with
    | .label id => lblOffs := lblOffs.insert id pos
    | _ => pos := pos + item.byteLen
  -- Build pcOffsets array for `callx` / `exit` dispatch table
  let mut pcOffsets : Array (Option Nat) := Array.replicate numSlots none
  for pc in [0:numSlots] do
    match lblOffs[LBL_BLOCK_BASE + pc]? with
    | some off => pcOffsets := pcOffsets.set! pc (some off)
    | none => pure ()
  -- Pass 2: materialize concrete `X64.Insn`s and exact machine code bytes
  let mut bytes : ByteArray := ByteArray.emptyWithCapacity pos
  let mut insns : Array X64.Insn := Array.emptyWithCapacity items.size
  let mut cur : Nat := 0
  for item in items do
    match item with
    | .label _ => pure ()
    | .insn i =>
      insns := insns.push i
      let enc := X64.encodeInsn i
      for b in enc do bytes := bytes.push b
      cur := cur + enc.length
    | .jmpLbl id =>
      let tgt := lblOffs[id]?.getD 0
      let nextPos := cur + 5
      let rel : Int32 := Int32.ofInt ((tgt : Int) - (nextPos : Int))
      let i := X64.Insn.jmpRel32 rel
      insns := insns.push i
      for b in X64.encodeInsn i do bytes := bytes.push b
      cur := nextPos
    | .jccLbl cc id =>
      let tgt := lblOffs[id]?.getD 0
      let nextPos := cur + 6
      let rel : Int32 := Int32.ofInt ((tgt : Int) - (nextPos : Int))
      let i := X64.Insn.jccRel32 cc rel
      insns := insns.push i
      for b in X64.encodeInsn i do bytes := bytes.push b
      cur := nextPos
  return { bytes, insns, pcOffsets }

/-- **Eager Linear Single-Pass JIT Compiler**:
    Compiles an entire `VerifiedProgram` into one contiguous x86-64 machine-code buffer
    with direct native jumps between all basic blocks. -/
def compileProgram (prog : VerifiedProgram) : AssembledCode := Id.run do
  let mut st : EmitState := {}
  st := emitPrologue st
  st := st.emitJmp (LBL_BLOCK_BASE + prog.entryPc)
  for blk in prog.blocks do
    st := compileBlockBody prog .eager blk st
  st := emitEpilogueAndTraps st
  return assemble prog.numSlots st.items

/-- **On-the-Fly Lazy Basic-Block JIT Compiler**:
    Compiles ONLY the single basic block starting at `blk.startPc` into a standalone
    native x86-64 function `extern "C" fn(*mut JitContext)` on first execution!
    Cold code in large programs is NEVER compiled. -/
def compileBasicBlock (prog : VerifiedProgram) (blk : BasicBlock) : AssembledCode := Id.run do
  let mut st : EmitState := {}
  st := emitPrologue st
  st := compileBlockBody prog .onTheFly blk st
  st := emitEpilogueAndTraps st
  return assemble prog.numSlots st.items

end LeanSvmJit.Jit
