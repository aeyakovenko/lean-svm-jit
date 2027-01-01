/-
  LeanSvmJit.SelfCompile
  Pure Lean 4 self-compiler emitting a zero-dependency, position-independent (`-fPIC`)
  x86-64 Linux ELF64 shared library & static-PIE executable (`build/libleansvm_jit.so`).

  ZERO C compiler, ZERO Rust compiler, ZERO external linker, ZERO `libc.so.6` (`DT_NEEDED = 0`).
  Every machine-code instruction emitted both into `libleansvm_jit.so` AND at runtime by its
  self-compiled sBPF→x86-64 JIT compiler is derived directly from `X64.encodeInsn` (formally
  proven `#UD`-free via `x64_decode_encode_roundtrip`).

  Exported System V AMD64 C ABI symbols:
  - `lean_svm_jit_abi_version`   : ABI version & feature bitmask
  - `lean_svm_jit_parse_elf`     : Strict sBPF v0..v3 ELF64 `.so` loader
  - `lean_svm_jit_verify_sbpf`   : Static sBPF bytecode verifier
  - `lean_svm_jit_compile_block` : On-the-fly single basic-block sBPF → x86-64 JIT compiler
  - `lean_svm_jit_exec_native`   : W^X (`SYS_mmap`/`SYS_mprotect`/`SYS_munmap`) native executor
  - `lean_svm_jit_run_elf`       : One-shot ELF parse + verify + JIT + W^X native execution
  - `litesvm_new`                : Allocate zero-dep `mmap`-backed LiteSVM runtime instance
  - `litesvm_free`               : Release LiteSVM runtime instance via `SYS_munmap`
  - `litesvm_context`            : Obtain `LeanSvmJitContext*` from a LiteSVM instance
  - `litesvm_execute_elf`        : Execute a Solana sBPF `.so` ELF inside a LiteSVM instance
  - `_start`                     : Direct PIE executable self-test entry (`./libleansvm_jit.so`)
-/
import LeanSvmJit.X64
import LeanSvmJit.ElfX64

namespace LeanSvmJit.SelfCompile

open LeanSvmJit.X64
open LeanSvmJit.ElfX64

/-! ### Shared Context & Memory Constants (Exact Match to `LeanSvmJit.Jit` & `include/lean_svm_jit.h`) -/

def CTX_CU_OFF      : Int32 := 0x58
def CTX_EXIT_OFF    : Int32 := 0x60
def CTX_SYSCALL_OFF : Int32 := 0x64
def CTX_NEXTPC_OFF  : Int32 := 0x68
def CTX_DEPTH_OFF   : Int32 := 0x70
def CTX_RO_PTR      : Int32 := 0x78
def CTX_RO_LEN      : Int32 := 0x80
def CTX_ST_PTR      : Int32 := 0x88
def CTX_ST_LEN      : Int32 := 0x90
def CTX_HP_PTR      : Int32 := 0x98
def CTX_HP_LEN      : Int32 := 0xA0
def CTX_IN_PTR      : Int32 := 0xA8
def CTX_IN_LEN      : Int32 := 0xB0
def CTX_TRAMP_OFF   : Int32 := 0xB8
def CTX_FRAMES_OFF  : Int32 := 0xC0

def EXIT_OK            : Int32 := 0
def EXIT_OOC           : Int32 := 1
def EXIT_DIV_ZERO      : Int32 := 2
def EXIT_MEM_VIOLATION : Int32 := 3
def EXIT_CALL_DEPTH    : Int32 := 4
def EXIT_SYSCALL       : Int32 := 5
def EXIT_INVALID_OP    : Int32 := 6
def EXIT_BLOCK_CONT    : Int32 := 7

def MM_RODATA_START : UInt64 := 0x100000000
def MM_STACK_START  : UInt64 := 0x200000000
def MM_HEAP_START   : UInt64 := 0x300000000
def MM_INPUT_START  : UInt64 := 0x400000000

-- Linux x86-64 syscall numbers
def SYS_WRITE      : UInt32 := 1
def SYS_MMAP       : UInt32 := 9
def SYS_MPROTECT   : UInt32 := 10
def SYS_MUNMAP     : UInt32 := 11
def SYS_EXIT_GROUP : UInt32 := 231

-- LiteSvmInstance layout (192 KiB = 0x30000 bytes via SYS_mmap)
def LITESVM_MMAP_SIZE  : UInt32 := 0x30000
def LITESVM_STACK_OFF  : Int32  := 0x01000
def LITESVM_STACK_LEN  : UInt32 := 0x10000 -- 64 KiB
def LITESVM_HEAP_OFF   : Int32  := 0x11000
def LITESVM_HEAP_LEN   : UInt32 := 0x08000 -- 32 KiB
def LITESVM_INPUT_OFF  : Int32  := 0x19000
def LITESVM_INPUT_LEN  : UInt32 := 0x10000 -- 64 KiB

-- Runtime JIT page buffer size (64 KiB)
def JIT_PAGE_SIZE      : UInt32 := 0x10000

/-! ### `.rodata` Section Layout (Banner Strings + Embedded Self-Test sBPF v3 Bytecode) -/

def bannerPassStr : String :=
  "lean-svm-jit: self-test PASS (r0=55, 0 deps, -fPIC W^X native x86-64 JIT)\n"

def bannerFailStr : String :=
  "lean-svm-jit: self-test FAIL\n"

/-- Helper to encode one 8-byte sBPF instruction slot into little-endian bytes. -/
private def sbpfSlot (opc dst src : UInt8) (off : Int16) (imm : Int32) : ByteArray :=
  let regs : UInt8 := (dst &&& (0xF : UInt8)) ||| ((src &&& (0xF : UInt8)) <<< (4 : UInt8))
  let offU : UInt16 := off.toUInt16
  let immU : UInt32 := imm.toUInt32
  ByteArray.empty
    |>.push opc |>.push regs
    |>.push (offU &&& 0xFF).toUInt8 |>.push ((offU >>> 8) &&& 0xFF).toUInt8
    |>.push (immU &&& 0xFF).toUInt8 |>.push ((immU >>> 8) &&& 0xFF).toUInt8
    |>.push ((immU >>> 16) &&& 0xFF).toUInt8 |>.push ((immU >>> 24) &&& 0xFF).toUInt8

/-- Embedded sBPF v3 self-test program: computes `sum(1..10) = 55` using stack memory (`r10-8`),
    `ALU64`, backward conditional loop, and `EXIT`. Exercises 4-region memory bounds, CU metering,
    W^X `mmap`/`mprotect`, and native x86-64 execution! -/
def selfTestSbpfBytes : ByteArray :=
  sbpfSlot 0xB7 0 0 0 0       ++ -- pc=0: mov64 r0, 0
  sbpfSlot 0xB7 1 0 0 10      ++ -- pc=1: mov64 r1, 10
  sbpfSlot 0x7B 10 0 (-8) 0   ++ -- pc=2: stxdw [r10-8], r0
  sbpfSlot 0x79 2 10 (-8) 0   ++ -- pc=3: ldxdw r2, [r10-8]  <-- loop
  sbpfSlot 0x0F 2 1 0 0       ++ -- pc=4: add64 r2, r1
  sbpfSlot 0x7B 10 2 (-8) 0   ++ -- pc=5: stxdw [r10-8], r2
  sbpfSlot 0x17 1 0 0 1       ++ -- pc=6: sub64 r1, 1
  sbpfSlot 0x55 1 0 (-5) 0    ++ -- pc=7: jne r1, 0, -5 (target = 7+1-5 = 3)
  sbpfSlot 0x79 0 10 (-8) 0   ++ -- pc=8: ldxdw r0, [r10-8]
  sbpfSlot 0x95 0 0 0 0          -- pc=9: exit

structure RodataLayout where
  bytes         : ByteArray
  passOff       : Nat
  passLen       : Nat
  failOff       : Nat
  failLen       : Nat
  selfTestOff   : Nat
  selfTestLen   : Nat

def buildRodata : RodataLayout :=
  let passB := bannerPassStr.toUTF8
  let failB := bannerFailStr.toUTF8
  let passOff := 0
  let failOff := alignUp passB.size 8
  let b1 := padTo passB failOff ++ failB
  let selfTestOff := alignUp b1.size 8
  let b2 := padTo b1 selfTestOff ++ selfTestSbpfBytes
  { bytes       := b2
  , passOff     := passOff
  , passLen     := passB.size
  , failOff     := failOff
  , failLen     := failB.size
  , selfTestOff := selfTestOff
  , selfTestLen := selfTestSbpfBytes.size }

/-! ### Clean PIC Assembly Builder Monad -/

abbrev PicM := StateM (Array AsmItem)

private def emit (item : AsmItem) : PicM Unit := modify (·.push item)
private def ins (i : X64.Insn) : PicM Unit := emit (.insn i)
private def lbl (s : String) : PicM Unit := emit (.label s)
private def jmp (s : String) : PicM Unit := emit (.jmpLabel s)
private def jcc (cc : Cond) (s : String) : PicM Unit := emit (.jccLabel cc s)
private def call (s : String) : PicM Unit := emit (.callLabel s)
private def leaRo (d : Reg) (off : Nat) : PicM Unit := emit (.leaRodata d off)

/-! ### Compile-Time Byte Packing Helpers (Derived Directly From Proven `X64.encodeInsn`) -/

private def bytesToU32 (b0 b1 b2 b3 : UInt8) : UInt32 :=
  b0.toUInt32 ||| (b1.toUInt32 <<< 8) ||| (b2.toUInt32 <<< 16) ||| (b3.toUInt32 <<< 24)

private def bytesToU64 (bs : List UInt8) : UInt64 :=
  let get (idx : Nat) : UInt64 := (bs.getD idx 0).toUInt64
  get 0 ||| (get 1 <<< 8) ||| (get 2 <<< 16) ||| (get 3 <<< 24) |||
  (get 4 <<< 32) ||| (get 5 <<< 40) ||| (get 6 <<< 48) ||| (get 7 <<< 56)

/-- Emit runtime x86-64 code (inside `lean_svm_jit_compile_block`) that writes the exact
    constant byte list `bs` to `[r14 + r15]`, checking capacity `[rbp + 0x00]` and advancing `r15`.
    Clobbers `rax`, `rsi`, `rdi` only. -/
private def emitConstBytes (bs : List UInt8) : PicM Unit := do
  let n := bs.length
  if n == 0 then return
  -- Capacity check: r15 + n <= out_cap ([rbp + 0])
  ins (.movRR64 .rax .r15)
  ins (.addImm64 .rax (Int32.ofInt n))
  ins (.cmpRR64 .rax .r15)
  jcc .b "cb_oom"
  ins (.load64 .rsi .rbp 0x00)
  ins (.cmpRR64 .rax .rsi)
  jcc .a "cb_oom"
  -- rsi = r14 + r15 (current write pointer)
  ins (.movRR64 .rsi .r14)
  ins (.addRR64 .rsi .r15)
  -- Emit 8-byte, 4-byte, 1-byte chunks
  let mut off : Nat := 0
  let mut rem := bs
  while rem.length >= 8 do
    let w := bytesToU64 rem
    ins (.movImm64 .rdi w)
    ins (.store64 .rsi .rdi (Int32.ofInt off))
    rem := rem.drop 8
    off := off + 8
  while rem.length >= 4 do
    let w := bytesToU32 (rem.getD 0 0) (rem.getD 1 0) (rem.getD 2 0) (rem.getD 3 0)
    ins (.movImm32 .rdi w)
    ins (.store32 .rsi .rdi (Int32.ofInt off))
    rem := rem.drop 4
    off := off + 4
  for b in rem do
    ins (.movImm32 .rdi b.toUInt32)
    ins (.store8 .rsi .rdi (Int32.ofInt off))
    off := off + 1
  ins (.addImm64 .r15 (Int32.ofInt n))

/-- Emit runtime x86-64 code that writes the exact proven encoding of `insns` into `[r14 + r15]`. -/
private def emitConstInsns (insns : List X64.Insn) : PicM Unit :=
  emitConstBytes (encodeInsns insns)

/-- Exact 4-byte prefix of `load64 dst .r12 0` / `store64 .r12 src 0` (`[r12 + disp32]`). -/
private def memR12PrefixU32 (i : X64.Insn) : UInt32 :=
  let bs := encodeInsn i
  bytesToU32 (bs.getD 0 0) (bs.getD 1 0) (bs.getD 2 0) (bs.getD 3 0)

/-! ### Runtime JIT Block Constants (Computed From Exact `X64.encodeInsns` Lengths) -/

/-- Common epilogue emitted at offset `5` of every compiled JIT block.
    Saves `cu_remaining` (`rbx`), returns `exit_code` in `rax`, restores callee-saved regs. -/
private def jitEpilogueInsns : List X64.Insn :=
  [ .store64 .r12 .rbx CTX_CU_OFF
  , .load32 .rax .r12 CTX_EXIT_OFF
  , .addImm64 .rsp 8
  , .popReg .r15
  , .popReg .r14
  , .popReg .r13
  , .popReg .r12
  , .popReg .rbx
  , .popReg .rbp
  , .ret ]

private def jitEpilogueLen : Int32 := Int32.ofInt (encodeInsns jitEpilogueInsns).length

/-- Exact byte length of a trap emitted by `cb_emit_trap`:
    `storeMemImm32 .r12 0x60 code` (12B) + `jmpRel32 rel` (5B) = 17 bytes. -/
private def jitTrapLen : Int32 := 17

/-- Prologue emitted right after `jitEpilogueInsns` at offset `5 + jitEpilogueLen`.
    Sets up a standard System V AMD64 frame pointer (`push rbp; mov rbp, rsp`) and never
    clobbers `rbp` inside the JIT block. -/
private def jitProloguePrefixInsns : List X64.Insn :=
  [ .pushReg .rbp
  , .movRR64 .rbp .rsp
  , .pushReg .rbx
  , .pushReg .r12
  , .pushReg .r13
  , .pushReg .r14
  , .pushReg .r15
  , .subImm64 .rsp 8
  , .movRR64 .r12 .rdi
  , .load64 .rbx .r12 CTX_CU_OFF ]

/-- Build the exact inline 4-region (or 3-writable-region) bounds-check x86-64 instruction list
    for a guest access of `width` bytes (`1`, `2`, `4`, or `8`).
    Expects guest vaddr in `r8`; on success sets `rsi = host_ptr + offset` and jumps past the
    17-byte `EXIT_MEM_VIOLATION` trap that immediately follows. -/
private def jitMemCheckInsns (width : Int32) (isWrite : Bool) : List X64.Insn :=
  let regions : List (UInt64 × Int32 × Int32) :=
    (if isWrite then [] else [(MM_RODATA_START, CTX_RO_PTR, CTX_RO_LEN)]) ++
    [ (MM_STACK_START, CTX_ST_PTR, CTX_ST_LEN)
    , (MM_HEAP_START,  CTX_HP_PTR, CTX_HP_LEN)
    , (MM_INPUT_START, CTX_IN_PTR, CTX_IN_LEN) ]
  -- Compute exact length of one region check (all regions have identical instruction shapes!)
  let oneRegionShape (vaddr : UInt64) (ptrOff lenOff : Int32) (skipToNext toDone : Int32) :
      List X64.Insn :=
    let afterJb : List X64.Insn :=
      [ .subImm64 .rdx width
      , .cmpRR64 .rsi .rdx
      , .jccRel32 .a 0 -- patched below
      , .load64 .rdx .r12 ptrOff
      , .addRR64 .rsi .rdx
      , .jmpRel32 toDone ]
    let afterJa : List X64.Insn :=
      [ .load64 .rdx .r12 ptrOff
      , .addRR64 .rsi .rdx
      , .jmpRel32 toDone ]
    let jbRel : Int32 := Int32.ofInt (encodeInsns afterJb).length
    let jaRel : Int32 := Int32.ofInt (encodeInsns afterJa).length
    let _ := skipToNext
    [ .movRR64 .rsi .r8
    , .movImm64 .rdx vaddr
    , .subRR64 .rsi .rdx
    , .load64 .rdx .r12 lenOff
    , .cmpImm64 .rdx width
    , .jccRel32 .b jbRel
    , .subImm64 .rdx width
    , .cmpRR64 .rsi .rdx
    , .jccRel32 .a jaRel
    , .load64 .rdx .r12 ptrOff
    , .addRR64 .rsi .rdx
    , .jmpRel32 toDone ]
  let sampleLen : Nat := (encodeInsns (oneRegionShape MM_STACK_START CTX_ST_PTR CTX_ST_LEN 0 0)).length
  let totalRegions := regions.length
  Id.run do
    let mut acc : List X64.Insn := []
    let mut idx : Nat := 0
    for (vaddr, ptrOff, lenOff) in regions do
      let remAfter := totalRegions - 1 - idx
      let toDone : Int32 := Int32.ofInt (remAfter * sampleLen + jitTrapLen.toInt.toNat)
      acc := acc ++ oneRegionShape vaddr ptrOff lenOff 0 toDone
      idx := idx + 1
    return acc

/-! ### Export 1: `lean_svm_jit_abi_version` -/

private def emitAbiVersion : PicM Unit := do
  lbl "lean_svm_jit_abi_version"
  -- v1.0 | flags: EAGER(1) | ON_THE_FLY(2) | WX_STRICT(4) | SBPF_V0_V3(8) = 0x0001_0000_0000_000F
  ins (.movImm64 .rax 0x000100000000000F)
  ins .ret

/-! ### Export 2: `lean_svm_jit_parse_elf(rdi=elf, rsi=len, rdx=out_info) -> rax` -/

private def emitParseElf : PicM Unit := do
  lbl "lean_svm_jit_parse_elf"
  ins (.pushReg .rbx)
  ins (.pushReg .rbp)
  ins (.pushReg .r12)
  ins (.pushReg .r13)
  ins (.pushReg .r14)
  ins (.pushReg .r15)
  -- r12 = elf_ptr, r13 = elf_len, r14 = out_info
  ins (.movRR64 .r12 .rdi)
  ins (.movRR64 .r13 .rsi)
  ins (.movRR64 .r14 .rdx)
  -- Need at least 64 bytes for Elf64_Ehdr
  ins (.cmpImm64 .r13 64)
  jcc .b "pe_err_small"
  -- Zero out_info (8 * 8 = 64 bytes)
  ins (.xorRR64 .rax .rax)
  for k in [0, 8, 16, 24, 32, 40, 48, 56] do
    ins (.store64 .r14 .rax (Int32.ofInt k))
  -- Check magic \x7fELF (0x464C457F)
  ins (.load32 .rax .r12 0)
  ins (.movImm32 .rcx 0x464C457F)
  ins (.cmpRR32 .rax .rcx)
  jcc .ne "pe_err_hdr"
  -- EI_CLASS == 2 (ELFCLASS64), EI_DATA == 1 (ELFDATA2LSB)
  ins (.load8z .rax .r12 4)
  ins (.cmpImm32 .rax 2)
  jcc .ne "pe_err_hdr"
  ins (.load8z .rax .r12 5)
  ins (.cmpImm32 .rax 1)
  jcc .ne "pe_err_hdr"
  -- e_type == 3 (ET_DYN)
  ins (.load16z .rax .r12 16)
  ins (.cmpImm32 .rax 3)
  jcc .ne "pe_err_hdr"
  -- e_machine == 247 (EM_BPF) or 263 (EM_SBPF)
  ins (.load16z .rax .r12 18)
  ins (.cmpImm32 .rax 247)
  jcc .e "pe_mach_ok"
  ins (.cmpImm32 .rax 263)
  jcc .ne "pe_err_hdr"
  lbl "pe_mach_ok"
  -- e_flags (sbpf_version <= 3)
  ins (.load32 .rax .r12 48)
  ins (.cmpImm32 .rax 3)
  jcc .a "pe_err_hdr"
  ins (.store64 .r14 .rax 0x00) -- out_info->sbpf_version
  -- e_phentsize == 56
  ins (.load16z .rax .r12 54)
  ins (.cmpImm32 .rax 56)
  jcc .ne "pe_err_phdr"
  -- r15 = e_phoff, rbx = e_phnum, rbp = e_entry
  ins (.load64 .r15 .r12 32)
  ins (.load16z .rbx .r12 56)
  ins (.load64 .rbp .r12 24)
  -- Overflow-free check: e_phoff <= elf_len && e_phnum * 56 <= elf_len - e_phoff
  ins (.cmpRR64 .r15 .r13)
  jcc .a "pe_err_phdr"
  ins (.movRR64 .rax .rbx)
  ins (.movImm64 .rcx 56)
  ins (.imulRR64 .rax .rcx)
  ins (.movRR64 .rdx .r13)
  ins (.subRR64 .rdx .r15)
  ins (.cmpRR64 .rax .rdx)
  jcc .a "pe_err_phdr"
  -- Loop over program headers: rcx = index (0..rbx-1), r8 = r12 + r15
  ins (.xorRR64 .rcx .rcx)
  ins (.movRR64 .r8 .r12)
  ins (.addRR64 .r8 .r15)
  lbl "pe_ph_loop"
  ins (.cmpRR64 .rcx .rbx)
  jcc .ae "pe_ph_done"
  -- p_type == PT_LOAD (1)?
  ins (.load32 .rax .r8 0)
  ins (.cmpImm32 .rax 1)
  jcc .ne "pe_ph_next"
  -- Load p_flags (r9), p_offset (r10), p_vaddr (r11), p_filesz (rdi)
  ins (.load32 .r9 .r8 4)
  ins (.load64 .r10 .r8 8)
  ins (.load64 .r11 .r8 16)
  ins (.load64 .rdi .r8 32)
  -- Bounds check: p_offset <= elf_len && p_filesz <= elf_len - p_offset
  ins (.cmpRR64 .r10 .r13)
  jcc .a "pe_err_phdr"
  ins (.movRR64 .rdx .r13)
  ins (.subRR64 .rdx .r10)
  ins (.cmpRR64 .rdi .rdx)
  jcc .a "pe_err_phdr"
  -- Executable segment (PF_X = 1)?
  ins (.testImm32 .r9 1)
  jcc .e "pe_check_ro"
  -- text_len must be > 0 and 8-byte aligned
  ins (.testRR64 .rdi .rdi)
  jcc .e "pe_err_phdr"
  ins (.testImm64 .rdi 7)
  jcc .ne "pe_err_phdr"
  ins (.store64 .r14 .r10 0x08) -- text_off
  ins (.store64 .r14 .rdi 0x10) -- text_len
  ins (.store64 .r14 .r11 0x30) -- text_vaddr
  -- Compute entry_pc if e_entry in [p_vaddr, p_vaddr + p_filesz) and 8B aligned
  ins (.movRR64 .rax .rbp)
  ins (.subRR64 .rax .r11)
  ins (.cmpRR64 .rax .rdi)
  jcc .ae "pe_ph_next"
  ins (.testImm64 .rax 7)
  jcc .ne "pe_ph_next"
  ins (.shrImm64 .rax 3)
  ins (.store64 .r14 .rax 0x28) -- entry_pc
  jmp "pe_ph_next"
  lbl "pe_check_ro"
  -- Read-only segment (PF_R = 4, not PF_X)?
  ins (.testImm32 .r9 4)
  jcc .e "pe_ph_next"
  ins (.store64 .r14 .r10 0x18) -- rodata_off
  ins (.store64 .r14 .rdi 0x20) -- rodata_len
  ins (.store64 .r14 .r11 0x38) -- rodata_vaddr
  lbl "pe_ph_next"
  ins (.addImm64 .r8 56)
  ins (.addImm64 .rcx 1)
  jmp "pe_ph_loop"
  lbl "pe_ph_done"
  -- Ensure non-empty .text found
  ins (.load64 .rax .r14 0x10)
  ins (.testRR64 .rax .rax)
  jcc .e "pe_err_notext"
  ins (.xorRR64 .rax .rax)
  jmp "pe_ret"
  lbl "pe_err_small"
  ins (.movImm64 .rax (Int64.toUInt64 (-1)))
  jmp "pe_ret"
  lbl "pe_err_hdr"
  ins (.movImm64 .rax (Int64.toUInt64 (-2)))
  jmp "pe_ret"
  lbl "pe_err_phdr"
  ins (.movImm64 .rax (Int64.toUInt64 (-3)))
  jmp "pe_ret"
  lbl "pe_err_notext"
  ins (.movImm64 .rax (Int64.toUInt64 (-4)))
  lbl "pe_ret"
  ins (.popReg .r15)
  ins (.popReg .r14)
  ins (.popReg .r13)
  ins (.popReg .r12)
  ins (.popReg .rbp)
  ins (.popReg .rbx)
  ins .ret

/-! ### Export 3: `lean_svm_jit_verify_sbpf(rdi=code, rsi=len, rdx=ver) -> rax` -/

private def emitVerifySbpf : PicM Unit := do
  lbl "lean_svm_jit_verify_sbpf"
  ins (.pushReg .rbx)
  ins (.pushReg .r12)
  ins (.pushReg .r13)
  -- r12 = code_ptr, r13 = num_slots, rbx = sbpf_ver
  ins (.movRR64 .r12 .rdi)
  ins (.movRR64 .rbx .rdx)
  -- Check len > 0, (len & 7) == 0, len <= 0x100000 (1 MiB), ver <= 3
  ins (.testRR64 .rsi .rsi)
  jcc .e "vf_err_len"
  ins (.testImm64 .rsi 7)
  jcc .ne "vf_err_len"
  ins (.cmpImm64 .rsi 0x100000)
  jcc .a "vf_err_len"
  ins (.cmpImm64 .rbx 3)
  jcc .a "vf_err_len"
  ins (.movRR64 .r13 .rsi)
  ins (.shrImm64 .r13 3)
  -- rcx = pc (0..r13-1)
  ins (.xorRR64 .rcx .rcx)
  lbl "vf_loop"
  ins (.cmpRR64 .rcx .r13)
  jcc .ae "vf_ok"
  -- r8 = code_ptr + pc * 8
  ins (.movRR64 .r8 .rcx)
  ins (.shlImm64 .r8 3)
  ins (.addRR64 .r8 .r12)
  -- Load opc (rax), regs (rdx), dst (r9), src (r10)
  ins (.load8z .rax .r8 0)
  ins (.load8z .rdx .r8 1)
  ins (.movRR64 .r9 .rdx)
  ins (.andImm64 .r9 0x0F)
  ins (.movRR64 .r10 .rdx)
  ins (.shrImm64 .r10 4)
  -- Check dst <= 10 && src <= 10
  ins (.cmpImm64 .r9 10)
  jcc .a "vf_err_reg"
  ins (.cmpImm64 .r10 10)
  jcc .a "vf_err_reg"
  -- LDDW (0x18)?
  ins (.cmpImm64 .rax 0x18)
  jcc .ne "vf_not_lddw"
  ins (.cmpImm64 .r9 10)
  jcc .e "vf_err_r10"
  -- Need pc + 1 < num_slots and next slot low 32 bits == 0
  ins (.movRR64 .r11 .rcx)
  ins (.addImm64 .r11 1)
  ins (.cmpRR64 .r11 .r13)
  jcc .ae "vf_err_lddw"
  ins (.load32 .rdi .r8 8)
  ins (.testRR32 .rdi .rdi)
  jcc .ne "vf_err_lddw"
  ins (.addImm64 .rcx 2)
  jmp "vf_loop"
  lbl "vf_not_lddw"
  -- r11 = opc & 7 (instruction class)
  ins (.movRR64 .r11 .rax)
  ins (.andImm64 .r11 7)
  -- Class 4 (ALU32) or Class 7 (ALU64)?
  ins (.cmpImm64 .r11 4)
  jcc .e "vf_alu"
  ins (.cmpImm64 .r11 7)
  jcc .e "vf_alu"
  -- Class 1 (LDX)?
  ins (.cmpImm64 .r11 1)
  jcc .e "vf_ldx"
  -- Class 2 (ST) or Class 3 (STX)?
  ins (.cmpImm64 .r11 2)
  jcc .e "vf_st"
  ins (.cmpImm64 .r11 3)
  jcc .e "vf_st"
  -- Class 5 (JMP) or Class 6 (JMP32)?
  ins (.cmpImm64 .r11 5)
  jcc .e "vf_jmp"
  ins (.cmpImm64 .r11 6)
  jcc .e "vf_jmp"
  jmp "vf_err_opc"
  lbl "vf_alu"
  -- Disallow writing r10 (except V1/V2 manual stack bump 0x07 ADD64_IMM r10)
  ins (.cmpImm64 .r9 10)
  jcc .ne "vf_next"
  ins (.cmpImm64 .rax 0x07)
  jcc .ne "vf_err_r10"
  ins (.cmpImm64 .rbx 1)
  jcc .b "vf_err_r10"
  ins (.cmpImm64 .rbx 2)
  jcc .a "vf_err_r10"
  jmp "vf_next"
  lbl "vf_ldx"
  ins (.cmpImm64 .r9 10)
  jcc .e "vf_err_r10"
  ins (.movRR64 .rdi .rax)
  ins (.andImm64 .rdi 0xE0)
  ins (.cmpImm64 .rdi 0x60)
  jcc .ne "vf_err_opc"
  jmp "vf_next"
  lbl "vf_st"
  ins (.movRR64 .rdi .rax)
  ins (.andImm64 .rdi 0xE0)
  ins (.cmpImm64 .rdi 0x60)
  jcc .ne "vf_err_opc"
  jmp "vf_next"
  lbl "vf_jmp"
  -- EXIT (0x95), CALL (0x85), CALLX (0x8D)
  ins (.cmpImm64 .rax 0x95)
  jcc .e "vf_next"
  ins (.cmpImm64 .rax 0x85)
  jcc .e "vf_call"
  ins (.cmpImm64 .rax 0x8D)
  jcc .e "vf_next"
  -- Branch target = pc + 1 + sext16(off) must be in [0, num_slots)
  ins (.load16z .rdi .r8 2)
  ins (.shlImm64 .rdi 48)
  ins (.sarImm64 .rdi 48)
  ins (.addRR64 .rdi .rcx)
  ins (.addImm64 .rdi 1)
  ins (.cmpRR64 .rdi .r13)
  jcc .ae "vf_err_jmp"
  jmp "vf_next"
  lbl "vf_call"
  -- If internal call (src == 1), check pc + 1 + sext32(imm) in [0, num_slots)
  ins (.cmpImm64 .r10 1)
  jcc .ne "vf_next"
  ins (.load32 .rdi .r8 4)
  ins (.movsx64_32 .rdi .rdi)
  ins (.addRR64 .rdi .rcx)
  ins (.addImm64 .rdi 1)
  ins (.cmpRR64 .rdi .r13)
  jcc .ae "vf_err_jmp"
  lbl "vf_next"
  ins (.addImm64 .rcx 1)
  jmp "vf_loop"
  lbl "vf_ok"
  ins (.xorRR64 .rax .rax)
  jmp "vf_ret"
  lbl "vf_err_len"
  ins (.movImm64 .rax (Int64.toUInt64 (-1)))
  jmp "vf_ret"
  lbl "vf_err_opc"
  ins (.movImm64 .rax (Int64.toUInt64 (-2)))
  jmp "vf_ret"
  lbl "vf_err_reg"
  ins (.movImm64 .rax (Int64.toUInt64 (-3)))
  jmp "vf_ret"
  lbl "vf_err_r10"
  ins (.movImm64 .rax (Int64.toUInt64 (-4)))
  jmp "vf_ret"
  lbl "vf_err_lddw"
  ins (.movImm64 .rax (Int64.toUInt64 (-5)))
  jmp "vf_ret"
  lbl "vf_err_jmp"
  ins (.movImm64 .rax (Int64.toUInt64 (-6)))
  lbl "vf_ret"
  ins (.popReg .r13)
  ins (.popReg .r12)
  ins (.popReg .rbx)
  ins .ret

/-! ### Export 4: `lean_svm_jit_compile_block` (Self-Compiled On-the-Fly sBPF → x86-64 JIT!)

  Signature:
    `int64_t lean_svm_jit_compile_block(const uint8_t *code, uint64_t code_len,
                                        uint64_t start_pc, uint32_t sbpf_ver,
                                        uint8_t *out_buf, uint64_t out_cap)`
  Returns bytes emitted (`>= 0`) or negative error (`-1` bad pc/code, `-2` buffer too small).

  Internal register discipline (preserved across all helpers):
    `r12` = `code_ptr`, `r13` = `num_slots`, `r14` = `out_buf`, `r15` = `out_pos`
    `rbp` = local frame pointer:
      `[rbp + 0x00]` = `out_cap`
      `[rbp + 0x08]` = `sbpf_ver`
      `[rbp + 0x10]` = `cur_pc`
      `[rbp + 0x18]` = `cu_patch_off`
      `[rbp + 0x20]` = `block_insns`
      `[rbp + 0x28]` = `dst_idx`
      `[rbp + 0x30]` = `src_idx`
      `[rbp + 0x38]` = `off_sext`
      `[rbp + 0x40]` = `imm_sext`
      `[rbp + 0x48]` = `opc`
-/

/-- Helper routines called inside `lean_svm_jit_compile_block`:
    - `cb_emit_u32(edi=val)` : append 4 bytes LE to `[r14 + r15]`
    - `cb_emit_u64(rdi=val)` : append 8 bytes LE to `[r14 + r15]`
    - `cb_emit_r12_disp(edi=prefix4, esi=reg_idx)` : emit 4-byte prefix + `reg_idx*8` disp32
    - `cb_emit_trap(edi=exit_code)` : emit exact 17-byte `store exit_code; jmp epilogue`
    - `cb_emit_div64_guard` / `cb_emit_div32_guard` : inline `#DE`-free guards!
    - `cb_emit_set_nextpc_and_exit(rdi=next_pc, esi=exit_code)` : emit block exit! -/
private def emitCompileBlockHelpers : PicM Unit := do
  -- cb_emit_u32(edi=val) -> rax = 0 on ok, -2 on oom
  lbl "cb_emit_u32"
  ins (.movRR64 .rax .r15)
  ins (.addImm64 .rax 4)
  ins (.load64 .rcx .rbp 0x00)
  ins (.cmpRR64 .rax .rcx)
  jcc .a "cb_helper_oom"
  ins (.movRR64 .rcx .r14)
  ins (.addRR64 .rcx .r15)
  ins (.store32 .rcx .rdi 0)
  ins (.addImm64 .r15 4)
  ins (.xorRR64 .rax .rax)
  ins .ret

  -- cb_emit_u64(rdi=val)
  lbl "cb_emit_u64"
  ins (.movRR64 .rax .r15)
  ins (.addImm64 .rax 8)
  ins (.load64 .rcx .rbp 0x00)
  ins (.cmpRR64 .rax .rcx)
  jcc .a "cb_helper_oom"
  ins (.movRR64 .rcx .r14)
  ins (.addRR64 .rcx .r15)
  ins (.store64 .rcx .rdi 0)
  ins (.addImm64 .r15 8)
  ins (.xorRR64 .rax .rax)
  ins .ret

  -- cb_emit_r12_disp(edi=prefix4, esi=reg_idx) -> emits 8 bytes: prefix4 ++ le32(reg_idx*8)
  lbl "cb_emit_r12_disp"
  ins (.movRR64 .rax .r15)
  ins (.addImm64 .rax 8)
  ins (.load64 .rcx .rbp 0x00)
  ins (.cmpRR64 .rax .rcx)
  jcc .a "cb_helper_oom"
  ins (.movRR64 .rcx .r14)
  ins (.addRR64 .rcx .r15)
  ins (.store32 .rcx .rdi 0)
  ins (.shlImm64 .rsi 3)
  ins (.store32 .rcx .rsi 4)
  ins (.addImm64 .r15 8)
  ins (.xorRR64 .rax .rax)
  ins .ret

  -- cb_emit_mov_imm64(edi=prefix2, rsi=imm64) -> emits 10 bytes: prefix2 ++ le64(imm64)
  lbl "cb_emit_mov_imm64"
  ins (.movRR64 .rax .r15)
  ins (.addImm64 .rax 10)
  ins (.load64 .rcx .rbp 0x00)
  ins (.cmpRR64 .rax .rcx)
  jcc .a "cb_helper_oom"
  ins (.movRR64 .rcx .r14)
  ins (.addRR64 .rcx .r15)
  ins (.store16 .rcx .rdi 0)
  ins (.store64 .rcx .rsi 2)
  ins (.addImm64 .r15 10)
  ins (.xorRR64 .rax .rax)
  ins .ret

  -- cb_emit_trap(edi=exit_code) -> emits EXACT 17 bytes:
  --   storeMemImm32 .r12 0x60 exit_code (12B) + jmpRel32 (5 - (r15+5)) = jmpRel32 (-r15) (5B)
  lbl "cb_emit_trap"
  ins (.movRR64 .rax .r15)
  ins (.addImm64 .rax 17)
  ins (.load64 .rcx .rbp 0x00)
  ins (.cmpRR64 .rax .rcx)
  jcc .a "cb_helper_oom"
  ins (.movRR64 .rcx .r14)
  ins (.addRR64 .rcx .r15)
  -- First 8 bytes of `storeMemImm32 .r12 0x60 0`
  let trapPfx := bytesToU64 (encodeInsn (.storeMemImm32 .r12 CTX_EXIT_OFF 0))
  ins (.movImm64 .rdx trapPfx)
  ins (.store64 .rcx .rdx 0)
  ins (.store32 .rcx .rdi 8)
  ins (.movImm32 .rdx 0xE9)
  ins (.store8 .rcx .rdx 12)
  -- rel32 = -(r15 + 12)  (since 0xE9 is at offset r15+12, next_rip = r15+17, target = 5!)
  ins (.movRR64 .rdx .r15)
  ins (.addImm64 .rdx 12)
  ins (.neg64 .rdx)
  ins (.store32 .rcx .rdx 13)
  ins (.addImm64 .r15 17)
  ins (.xorRR64 .rax .rax)
  ins .ret

  -- cb_emit_set_nextpc_and_exit(rdi=next_pc, esi=exit_code)
  -- Emits: mov rdx, next_pc (10B) + store64 .r12 .rdx 0x68 (8B) + trap(exit_code) (17B) = 35B
  lbl "cb_emit_set_nextpc_and_exit"
  ins (.pushReg .rbx)
  ins (.movRR64 .rbx .rsi)       -- save exit_code
  ins (.movRR64 .rsi .rdi)       -- rsi = next_pc
  -- movImm64 .rdx next_pc prefix = [0x48, 0xBA] = 0xBA48
  let movRdxPfx : UInt32 :=
    let bs := encodeInsn (.movImm64 .rdx 0)
    (bs.getD 0 0).toUInt32 ||| ((bs.getD 1 0).toUInt32 <<< 8)
  ins (.movImm32 .rdi movRdxPfx)
  call "cb_emit_mov_imm64"
  ins (.testRR64 .rax .rax)
  jcc .ne "cb_sn_fail"
  -- store64 .r12 .rdx CTX_NEXTPC_OFF (8B)
  ins (.movImm64 .rdi (bytesToU64 (encodeInsn (.store64 .r12 .rdx CTX_NEXTPC_OFF))))
  call "cb_emit_u64"
  ins (.testRR64 .rax .rax)
  jcc .ne "cb_sn_fail"
  -- trap(exit_code)
  ins (.movRR64 .rdi .rbx)
  call "cb_emit_trap"
  lbl "cb_sn_fail"
  ins (.popReg .rbx)
  ins .ret

  lbl "cb_helper_oom"
  ins (.movImm64 .rax (Int64.toUInt64 (-2)))
  ins .ret

set_option maxRecDepth 4096 in
private def emitCompileBlock : PicM Unit := do
  emitCompileBlockHelpers

  let pfxLoadRax := memR12PrefixU32 (.load64 .rax .r12 0)
  let pfxLoadRcx := memR12PrefixU32 (.load64 .rcx .r12 0)
  let pfxStoreRax := memR12PrefixU32 (.store64 .r12 .rax 0)
  let movRcxPfx : UInt32 :=
    let bs := encodeInsn (.movImm64 .rcx 0)
    (bs.getD 0 0).toUInt32 ||| ((bs.getD 1 0).toUInt32 <<< 8)
  let movRaxPfx : UInt32 :=
    let bs := encodeInsn (.movImm64 .rax 0)
    (bs.getD 0 0).toUInt32 ||| ((bs.getD 1 0).toUInt32 <<< 8)

  -- Local helper macros for calling `cb_emit_r12_disp` / `cb_emit_trap` with OOM check
  let emitLoadDstToRax : PicM Unit := do
    ins (.movImm32 .rdi pfxLoadRax)
    ins (.load64 .rsi .rbp 0x28)
    call "cb_emit_r12_disp"
    ins (.testRR64 .rax .rax)
    jcc .ne "cb_oom"

  let emitLoadSrcToRcx : PicM Unit := do
    ins (.movImm32 .rdi pfxLoadRcx)
    ins (.load64 .rsi .rbp 0x30)
    call "cb_emit_r12_disp"
    ins (.testRR64 .rax .rax)
    jcc .ne "cb_oom"

  let emitStoreRaxToDst : PicM Unit := do
    ins (.movImm32 .rdi pfxStoreRax)
    ins (.load64 .rsi .rbp 0x28)
    call "cb_emit_r12_disp"
    ins (.testRR64 .rax .rax)
    jcc .ne "cb_oom"

  let emitLoadImmSextToRcx : PicM Unit := do
    ins (.movImm32 .rdi movRcxPfx)
    ins (.load64 .rsi .rbp 0x40)
    call "cb_emit_mov_imm64"
    ins (.testRR64 .rax .rax)
    jcc .ne "cb_oom"

  let emitTrapCode (code : Int32) : PicM Unit := do
    ins (.movImm32 .rdi code.toUInt32)
    call "cb_emit_trap"
    ins (.testRR64 .rax .rax)
    jcc .ne "cb_oom"

  lbl "lean_svm_jit_compile_block"
  ins (.pushReg .rbx)
  ins (.pushReg .rbp)
  ins (.pushReg .r12)
  ins (.pushReg .r13)
  ins (.pushReg .r14)
  ins (.pushReg .r15)
  -- Allocate 0x58 bytes (88B; 6 pushes + 88B = 136B, +8 return addr = 144 = 16*9 -> 16-byte aligned!)
  ins (.subImm64 .rsp 0x58)
  ins (.movRR64 .rbp .rsp)
  -- Save args: rdi=code, rsi=code_len, rdx=start_pc, rcx=sbpf_ver, r8=out_buf, r9=out_cap
  ins (.movRR64 .r12 .rdi)
  ins (.movRR64 .r13 .rsi)
  ins (.shrImm64 .r13 3)
  ins (.movRR64 .r14 .r8)
  ins (.xorRR64 .r15 .r15)
  ins (.store64 .rbp .r9 0x00)   -- out_cap
  ins (.store64 .rbp .rcx 0x08)  -- sbpf_ver
  ins (.store64 .rbp .rdx 0x10)  -- cur_pc
  ins (.xorRR64 .rax .rax)
  ins (.store64 .rbp .rax 0x20)  -- block_insns = 0
  -- Validate start_pc < num_slots
  ins (.cmpRR64 .rdx .r13)
  jcc .ae "cb_bad_pc"

  -- 1. Emit offset 0: jmpRel32 jitEpilogueLen (5B) + jitEpilogueInsns
  emitConstInsns ([.jmpRel32 jitEpilogueLen] ++ jitEpilogueInsns)
  -- 2. Emit block prologue prefix
  emitConstInsns jitProloguePrefixInsns
  -- 3. Record cu_patch_off = r15 + 3 (`subImm64 .rbx 0` has 3-byte opcode + 4-byte imm32)
  ins (.movRR64 .rax .r15)
  ins (.addImm64 .rax 3)
  ins (.store64 .rbp .rax 0x18)
  emitConstInsns [.subImm64 .rbx 0]
  -- 4. Emit OOC guard: jae +(3 + 17 = 20) over `xor rbx, rbx; trap(EXIT_OOC)`
  emitConstInsns [.jccRel32 .ae 20, .xorRR64 .rbx .rbx]
  emitTrapCode EXIT_OOC

  -- === Main basic-block instruction loop ===
  lbl "cb_loop"
  ins (.load64 .rcx .rbp 0x10) -- cur_pc
  ins (.cmpRR64 .rcx .r13)
  jcc .ae "cb_fallthrough_end"
  -- Increment block_insns
  ins (.load64 .rax .rbp 0x20)
  ins (.addImm64 .rax 1)
  ins (.store64 .rbp .rax 0x20)
  -- Load 8-byte sBPF slot at code_ptr + cur_pc*8 into rbx
  ins (.movRR64 .rax .rcx)
  ins (.shlImm64 .rax 3)
  ins (.addRR64 .rax .r12)
  ins (.load64 .rbx .rax 0)
  -- Decode fields: opc, dst, src, off_sext, imm_sext
  ins (.movRR64 .rdx .rbx)
  ins (.andImm64 .rdx 0xFF)
  ins (.store64 .rbp .rdx 0x48) -- opc
  ins (.movRR64 .rax .rbx)
  ins (.shrImm64 .rax 8)
  ins (.andImm64 .rax 0x0F)
  ins (.store64 .rbp .rax 0x28) -- dst_idx
  ins (.movRR64 .rax .rbx)
  ins (.shrImm64 .rax 12)
  ins (.andImm64 .rax 0x0F)
  ins (.store64 .rbp .rax 0x30) -- src_idx
  ins (.movRR64 .rax .rbx)
  ins (.shrImm64 .rax 16)
  ins (.shlImm64 .rax 48)
  ins (.sarImm64 .rax 48)
  ins (.store64 .rbp .rax 0x38) -- off_sext
  ins (.movRR64 .rax .rbx)
  ins (.shrImm64 .rax 32)
  ins (.movsx64_32 .rax .rax)
  ins (.store64 .rbp .rax 0x40) -- imm_sext

  -- Dispatch by opc (in rdx)
  ins (.cmpImm64 .rdx 0x18)
  jcc .e "cb_op_lddw"
  ins (.movRR64 .rax .rdx)
  ins (.andImm64 .rax 7)
  ins (.cmpImm64 .rax 7)
  jcc .e "cb_op_alu64"
  ins (.cmpImm64 .rax 4)
  jcc .e "cb_op_alu32"
  ins (.cmpImm64 .rax 1)
  jcc .e "cb_op_ldx"
  ins (.cmpImm64 .rax 2)
  jcc .e "cb_op_st"
  ins (.cmpImm64 .rax 3)
  jcc .e "cb_op_stx"
  ins (.cmpImm64 .rax 5)
  jcc .e "cb_op_jmp"
  ins (.cmpImm64 .rax 6)
  jcc .e "cb_op_jmp32"
  jmp "cb_invalid_op"

  -- ---- LDDW (0x18): 2-slot 64-bit immediate load ----
  lbl "cb_op_lddw"
  ins (.load64 .rcx .rbp 0x10)
  ins (.addImm64 .rcx 1)
  ins (.cmpRR64 .rcx .r13)
  jcc .ae "cb_invalid_op"
  -- Load hi32 from slot cur_pc + 1
  ins (.movRR64 .rax .rcx)
  ins (.shlImm64 .rax 3)
  ins (.addRR64 .rax .r12)
  ins (.load32 .rsi .rax 4)     -- hi32 in esi
  ins (.shlImm64 .rsi 32)
  ins (.movRR64 .rax .rbx)
  ins (.shrImm64 .rax 32)       -- lo32 zero-extended in rax
  ins (.orRR64 .rsi .rax)       -- rsi = full 64-bit imm
  ins (.movImm32 .rdi movRaxPfx)
  call "cb_emit_mov_imm64"
  ins (.testRR64 .rax .rax)
  jcc .ne "cb_oom"
  emitStoreRaxToDst
  -- Advance cur_pc += 2
  ins (.load64 .rcx .rbp 0x10)
  ins (.addImm64 .rcx 2)
  ins (.store64 .rbp .rcx 0x10)
  jmp "cb_loop"

  -- ---- ALU64 (class 7) ----
  lbl "cb_op_alu64"
  emitLoadDstToRax
  -- Check IMM (bit 3 == 0) vs REG (bit 3 == 1)
  ins (.load64 .rdx .rbp 0x48)
  ins (.testImm64 .rdx 8)
  jcc .ne "cb_a64_reg"
  emitLoadImmSextToRcx
  jmp "cb_a64_dispatch"
  lbl "cb_a64_reg"
  emitLoadSrcToRcx
  lbl "cb_a64_dispatch"
  ins (.load64 .rdx .rbp 0x48)
  ins (.andImm64 .rdx 0xF0)
  ins (.cmpImm64 .rdx 0x00); jcc .e "cb_a64_add"
  ins (.cmpImm64 .rdx 0x10); jcc .e "cb_a64_sub"
  ins (.cmpImm64 .rdx 0x20); jcc .e "cb_a64_mul"
  ins (.cmpImm64 .rdx 0x30); jcc .e "cb_a64_div"
  ins (.cmpImm64 .rdx 0x40); jcc .e "cb_a64_or"
  ins (.cmpImm64 .rdx 0x50); jcc .e "cb_a64_and"
  ins (.cmpImm64 .rdx 0x60); jcc .e "cb_a64_lsh"
  ins (.cmpImm64 .rdx 0x70); jcc .e "cb_a64_rsh"
  ins (.cmpImm64 .rdx 0x80); jcc .e "cb_a64_neg"
  ins (.cmpImm64 .rdx 0x90); jcc .e "cb_a64_mod"
  ins (.cmpImm64 .rdx 0xA0); jcc .e "cb_a64_xor"
  ins (.cmpImm64 .rdx 0xB0); jcc .e "cb_a64_mov"
  ins (.cmpImm64 .rdx 0xC0); jcc .e "cb_a64_arsh"
  ins (.cmpImm64 .rdx 0xE0); jcc .e "cb_a64_sdiv"
  ins (.cmpImm64 .rdx 0xF0); jcc .e "cb_a64_smod"
  jmp "cb_invalid_op"

  lbl "cb_a64_add";  emitConstInsns [.addRR64 .rax .rcx]; jmp "cb_alu_store"
  lbl "cb_a64_sub";  emitConstInsns [.subRR64 .rax .rcx]; jmp "cb_alu_store"
  lbl "cb_a64_mul";  emitConstInsns [.imulRR64 .rax .rcx]; jmp "cb_alu_store"
  lbl "cb_a64_or";   emitConstInsns [.orRR64 .rax .rcx]; jmp "cb_alu_store"
  lbl "cb_a64_and";  emitConstInsns [.andRR64 .rax .rcx]; jmp "cb_alu_store"
  lbl "cb_a64_lsh";  emitConstInsns [.shlCl64 .rax]; jmp "cb_alu_store"
  lbl "cb_a64_rsh";  emitConstInsns [.shrCl64 .rax]; jmp "cb_alu_store"
  lbl "cb_a64_neg";  emitConstInsns [.neg64 .rax]; jmp "cb_alu_store"
  lbl "cb_a64_xor";  emitConstInsns [.xorRR64 .rax .rcx]; jmp "cb_alu_store"
  lbl "cb_a64_mov";  emitConstInsns [.movRR64 .rax .rcx]; jmp "cb_alu_store"
  lbl "cb_a64_arsh"; emitConstInsns [.sarCl64 .rax]; jmp "cb_alu_store"
  lbl "cb_a64_div"
  emitConstInsns [.testRR64 .rcx .rcx, .jccRel32 .ne jitTrapLen]
  emitTrapCode EXIT_DIV_ZERO
  emitConstInsns [.xorRR64 .rdx .rdx, .div64 .rcx]
  jmp "cb_alu_store"
  lbl "cb_a64_mod"
  emitConstInsns [.testRR64 .rcx .rcx, .jccRel32 .ne jitTrapLen]
  emitTrapCode EXIT_DIV_ZERO
  emitConstInsns [.xorRR64 .rdx .rdx, .div64 .rcx, .movRR64 .rax .rdx]
  jmp "cb_alu_store"
  lbl "cb_a64_sdiv"
  -- Inline zero guard + INT64_MIN/-1 guard (ZERO #DE possible!)
  emitConstInsns [.testRR64 .rcx .rcx, .jccRel32 .ne jitTrapLen]
  emitTrapCode EXIT_DIV_ZERO
  let sdivOvfTail := encodeInsns [.cmpImm64 .rcx (-1), .jccRel32 .ne jitTrapLen]
  emitConstInsns [
    .movImm64 .rdx 0x8000000000000000,
    .cmpRR64 .rax .rdx,
    .jccRel32 .ne (Int32.ofInt (sdivOvfTail.length + jitTrapLen.toInt.toNat)),
    .cmpImm64 .rcx (-1),
    .jccRel32 .ne jitTrapLen
  ]
  emitTrapCode EXIT_DIV_ZERO
  emitConstInsns [.cqo, .idiv64 .rcx]
  jmp "cb_alu_store"
  lbl "cb_a64_smod"
  emitConstInsns [.testRR64 .rcx .rcx, .jccRel32 .ne jitTrapLen]
  emitTrapCode EXIT_DIV_ZERO
  let smodOvfTail := encodeInsns [.cmpImm64 .rcx (-1), .jccRel32 .ne jitTrapLen]
  emitConstInsns [
    .movImm64 .rdx 0x8000000000000000,
    .cmpRR64 .rax .rdx,
    .jccRel32 .ne (Int32.ofInt (smodOvfTail.length + jitTrapLen.toInt.toNat)),
    .cmpImm64 .rcx (-1),
    .jccRel32 .ne jitTrapLen
  ]
  emitTrapCode EXIT_DIV_ZERO
  emitConstInsns [.cqo, .idiv64 .rcx, .movRR64 .rax .rdx]
  jmp "cb_alu_store"

  -- ---- ALU32 (class 4) + END (0xD4 / 0xDC) ----
  lbl "cb_op_alu32"
  emitLoadDstToRax
  ins (.load64 .rdx .rbp 0x48)
  -- END (0xD4 LE, 0xDC BE)?
  ins (.movRR64 .rax .rdx)
  ins (.andImm64 .rax 0xF0)
  ins (.cmpImm64 .rax 0xD0)
  jcc .e "cb_a32_end"
  ins (.testImm64 .rdx 8)
  jcc .ne "cb_a32_reg"
  emitLoadImmSextToRcx
  jmp "cb_a32_dispatch"
  lbl "cb_a32_reg"
  emitLoadSrcToRcx
  lbl "cb_a32_dispatch"
  ins (.load64 .rdx .rbp 0x48)
  ins (.andImm64 .rdx 0xF0)
  ins (.cmpImm64 .rdx 0x00); jcc .e "cb_a32_add"
  ins (.cmpImm64 .rdx 0x10); jcc .e "cb_a32_sub"
  ins (.cmpImm64 .rdx 0x20); jcc .e "cb_a32_mul"
  ins (.cmpImm64 .rdx 0x30); jcc .e "cb_a32_div"
  ins (.cmpImm64 .rdx 0x40); jcc .e "cb_a32_or"
  ins (.cmpImm64 .rdx 0x50); jcc .e "cb_a32_and"
  ins (.cmpImm64 .rdx 0x60); jcc .e "cb_a32_lsh"
  ins (.cmpImm64 .rdx 0x70); jcc .e "cb_a32_rsh"
  ins (.cmpImm64 .rdx 0x80); jcc .e "cb_a32_neg"
  ins (.cmpImm64 .rdx 0x90); jcc .e "cb_a32_mod"
  ins (.cmpImm64 .rdx 0xA0); jcc .e "cb_a32_xor"
  ins (.cmpImm64 .rdx 0xB0); jcc .e "cb_a32_mov"
  ins (.cmpImm64 .rdx 0xC0); jcc .e "cb_a32_arsh"
  jmp "cb_invalid_op"

  lbl "cb_a32_add";  emitConstInsns [.addRR32 .rax .rcx]; jmp "cb_a32_maybe_sext"
  lbl "cb_a32_sub";  emitConstInsns [.subRR32 .rax .rcx]; jmp "cb_a32_maybe_sext"
  lbl "cb_a32_mul";  emitConstInsns [.imulRR32 .rax .rcx]; jmp "cb_a32_maybe_sext"
  lbl "cb_a32_maybe_sext"
  -- sBPF v0/v1/v3 sign-extend ADD32/SUB32/MUL32 results to 64 bits (v2 leaves zero-extended)
  ins (.load64 .rax .rbp 0x08)
  ins (.cmpImm64 .rax 2)
  jcc .e "cb_alu_store"
  emitConstInsns [.movsx64_32 .rax .rax]
  jmp "cb_alu_store"
  lbl "cb_a32_or";   emitConstInsns [.orRR32 .rax .rcx]; jmp "cb_alu_store"
  lbl "cb_a32_and";  emitConstInsns [.andRR32 .rax .rcx]; jmp "cb_alu_store"
  lbl "cb_a32_lsh";  emitConstInsns [.shlCl32 .rax]; jmp "cb_alu_store"
  lbl "cb_a32_rsh";  emitConstInsns [.shrCl32 .rax]; jmp "cb_alu_store"
  lbl "cb_a32_neg";  emitConstInsns [.neg32 .rax]; jmp "cb_alu_store"
  lbl "cb_a32_xor";  emitConstInsns [.xorRR32 .rax .rcx]; jmp "cb_alu_store"
  lbl "cb_a32_mov";  emitConstInsns [.movRR32 .rax .rcx]; jmp "cb_alu_store"
  lbl "cb_a32_arsh"; emitConstInsns [.sarCl32 .rax]; jmp "cb_alu_store"
  lbl "cb_a32_div"
  emitConstInsns [.testRR32 .rcx .rcx, .jccRel32 .ne jitTrapLen]
  emitTrapCode EXIT_DIV_ZERO
  emitConstInsns [.xorRR32 .rdx .rdx, .div32 .rcx]
  jmp "cb_alu_store"
  lbl "cb_a32_mod"
  emitConstInsns [.testRR32 .rcx .rcx, .jccRel32 .ne jitTrapLen]
  emitTrapCode EXIT_DIV_ZERO
  emitConstInsns [.xorRR32 .rdx .rdx, .div32 .rcx, .movRR32 .rax .rdx]
  jmp "cb_alu_store"

  -- END (0xD4 = LE, 0xDC = BE; imm = 16 / 32 / 64)
  lbl "cb_a32_end"
  ins (.load64 .rax .rbp 0x40) -- imm
  ins (.testImm64 .rdx 8)      -- 0 = LE (host is LE: truncate only), 8 = BE (byte-swap)
  jcc .ne "cb_end_be"
  ins (.cmpImm64 .rax 16); jcc .e "cb_end_le16"
  ins (.cmpImm64 .rax 32); jcc .e "cb_end_le32"
  ins (.cmpImm64 .rax 64); jcc .e "cb_alu_store"
  jmp "cb_invalid_op"
  lbl "cb_end_le16"; emitConstInsns [.andImm64 .rax 0xFFFF]; jmp "cb_alu_store"
  lbl "cb_end_le32"; emitConstInsns [.movRR32 .rax .rax]; jmp "cb_alu_store"
  lbl "cb_end_be"
  ins (.cmpImm64 .rax 16); jcc .e "cb_end_be16"
  ins (.cmpImm64 .rax 32); jcc .e "cb_end_be32"
  ins (.cmpImm64 .rax 64); jcc .e "cb_end_be64"
  jmp "cb_invalid_op"
  lbl "cb_end_be16"; emitConstInsns [.rol16Imm .rax 8, .andImm64 .rax 0xFFFF]; jmp "cb_alu_store"
  lbl "cb_end_be32"; emitConstInsns [.bswap32 .rax]; jmp "cb_alu_store"
  lbl "cb_end_be64"; emitConstInsns [.bswap64 .rax]; jmp "cb_alu_store"

  lbl "cb_alu_store"
  emitStoreRaxToDst
  jmp "cb_advance_1"

  -- ---- LDX (class 1): dst = *[src + sext16(off)] (4-region bounds checked!) ----
  lbl "cb_op_ldx"
  emitLoadSrcToRcx
  -- r8 = rcx + sext16(off)
  ins (.movImm32 .rdi movRaxPfx)
  ins (.load64 .rsi .rbp 0x38)
  call "cb_emit_mov_imm64"
  ins (.testRR64 .rax .rax); jcc .ne "cb_oom"
  emitConstInsns [.movRR64 .r8 .rcx, .addRR64 .r8 .rax]
  -- Dispatch size bits: (opc & 0x18): 0x10=B(1), 0x08=H(2), 0x00=W(4), 0x18=DW(8)
  ins (.load64 .rdx .rbp 0x48)
  ins (.andImm64 .rdx 0x18)
  ins (.cmpImm64 .rdx 0x10); jcc .e "cb_ldx_1"
  ins (.cmpImm64 .rdx 0x08); jcc .e "cb_ldx_2"
  ins (.cmpImm64 .rdx 0x00); jcc .e "cb_ldx_4"
  ins (.cmpImm64 .rdx 0x18); jcc .e "cb_ldx_8"
  jmp "cb_invalid_op"

  lbl "cb_ldx_1"
  emitConstInsns (jitMemCheckInsns 1 false); emitTrapCode EXIT_MEM_VIOLATION
  emitConstInsns [.load8z .rax .rsi 0]; jmp "cb_alu_store"
  lbl "cb_ldx_2"
  emitConstInsns (jitMemCheckInsns 2 false); emitTrapCode EXIT_MEM_VIOLATION
  emitConstInsns [.load16z .rax .rsi 0]; jmp "cb_alu_store"
  lbl "cb_ldx_4"
  emitConstInsns (jitMemCheckInsns 4 false); emitTrapCode EXIT_MEM_VIOLATION
  emitConstInsns [.load32 .rax .rsi 0]; jmp "cb_alu_store"
  lbl "cb_ldx_8"
  emitConstInsns (jitMemCheckInsns 8 false); emitTrapCode EXIT_MEM_VIOLATION
  emitConstInsns [.load64 .rax .rsi 0]; jmp "cb_alu_store"

  -- ---- ST (class 2) & STX (class 3): *[dst + sext16(off)] = imm / src (rodata write traps!) ----
  lbl "cb_op_st"
  emitLoadDstToRax
  emitLoadImmSextToRcx
  jmp "cb_store_common"
  lbl "cb_op_stx"
  emitLoadDstToRax
  emitLoadSrcToRcx
  lbl "cb_store_common"
  -- Move base (currently in rax) into r8 FIRST before loading imm into rax!
  emitConstInsns [.movRR64 .r8 .rax]
  -- r8 = base + sext16(off) (preserving value to store in rcx!)
  ins (.movImm32 .rdi movRaxPfx)
  ins (.load64 .rsi .rbp 0x38)
  call "cb_emit_mov_imm64"
  ins (.testRR64 .rax .rax); jcc .ne "cb_oom"
  emitConstInsns [.addRR64 .r8 .rax]
  ins (.load64 .rdx .rbp 0x48)
  ins (.andImm64 .rdx 0x18)
  ins (.cmpImm64 .rdx 0x10); jcc .e "cb_st_1"
  ins (.cmpImm64 .rdx 0x08); jcc .e "cb_st_2"
  ins (.cmpImm64 .rdx 0x00); jcc .e "cb_st_4"
  ins (.cmpImm64 .rdx 0x18); jcc .e "cb_st_8"
  jmp "cb_invalid_op"

  lbl "cb_st_1"
  emitConstInsns (jitMemCheckInsns 1 true); emitTrapCode EXIT_MEM_VIOLATION
  emitConstInsns [.store8 .rsi .rcx 0]; jmp "cb_advance_1"
  lbl "cb_st_2"
  emitConstInsns (jitMemCheckInsns 2 true); emitTrapCode EXIT_MEM_VIOLATION
  emitConstInsns [.store16 .rsi .rcx 0]; jmp "cb_advance_1"
  lbl "cb_st_4"
  emitConstInsns (jitMemCheckInsns 4 true); emitTrapCode EXIT_MEM_VIOLATION
  emitConstInsns [.store32 .rsi .rcx 0]; jmp "cb_advance_1"
  lbl "cb_st_8"
  emitConstInsns (jitMemCheckInsns 8 true); emitTrapCode EXIT_MEM_VIOLATION
  emitConstInsns [.store64 .rsi .rcx 0]; jmp "cb_advance_1"

  -- ---- JMP (class 5) ----
  lbl "cb_op_jmp"
  ins (.load64 .rdx .rbp 0x48)
  ins (.cmpImm64 .rdx 0x05); jcc .e "cb_jmp_ja"
  ins (.cmpImm64 .rdx 0x85); jcc .e "cb_jmp_call"
  ins (.cmpImm64 .rdx 0x95); jcc .e "cb_jmp_exit"
  -- Conditional 64-bit branch
  emitLoadDstToRax
  ins (.load64 .rdx .rbp 0x48)
  ins (.testImm64 .rdx 8)
  jcc .ne "cb_j64_reg"
  emitLoadImmSextToRcx
  jmp "cb_j64_cmp"
  lbl "cb_j64_reg"
  emitLoadSrcToRcx
  lbl "cb_j64_cmp"
  ins (.load64 .rdx .rbp 0x48)
  ins (.andImm64 .rdx 0xF0)
  ins (.cmpImm64 .rdx 0x40) -- JSET uses TEST instead of CMP
  jcc .e "cb_j64_test"
  emitConstInsns [.cmpRR64 .rax .rcx]
  jmp "cb_jcc_emit"
  lbl "cb_j64_test"
  emitConstInsns [.testRR64 .rax .rcx]
  jmp "cb_jcc_emit"

  -- ---- JMP32 (class 6) ----
  lbl "cb_op_jmp32"
  emitLoadDstToRax
  ins (.load64 .rdx .rbp 0x48)
  ins (.testImm64 .rdx 8)
  jcc .ne "cb_j32_reg"
  emitLoadImmSextToRcx
  jmp "cb_j32_cmp"
  lbl "cb_j32_reg"
  emitLoadSrcToRcx
  lbl "cb_j32_cmp"
  ins (.load64 .rdx .rbp 0x48)
  ins (.andImm64 .rdx 0xF0)
  ins (.cmpImm64 .rdx 0x40)
  jcc .e "cb_j32_test"
  emitConstInsns [.cmpRR32 .rax .rcx]
  jmp "cb_jcc_emit"
  lbl "cb_j32_test"
  emitConstInsns [.testRR32 .rax .rcx]

  -- Emit conditional branch pair (35B untaken + 35B taken):
  --   jcc +35 -> taken; set_nextpc(fallthrough, 7); [taken]: set_nextpc(target, 7)
  lbl "cb_jcc_emit"
  ins (.load64 .rdx .rbp 0x48)
  ins (.andImm64 .rdx 0xF0)
  -- Map sBPF branch nibble -> x86-64 `jccRel32 cc 35`
  let emitJccCase (nibble : Int32) (cc : Cond) (caseLbl : String) : PicM Unit := do
    ins (.cmpImm64 .rdx nibble)
    jcc .e caseLbl
    let _ := cc
  emitJccCase 0x10 .e  "cb_cc_e"
  emitJccCase 0x20 .a  "cb_cc_a"
  emitJccCase 0x30 .ae "cb_cc_ae"
  emitJccCase 0x40 .ne "cb_cc_ne" -- JSET: nonzero after TEST
  emitJccCase 0x50 .ne "cb_cc_ne"
  emitJccCase 0x60 .g  "cb_cc_g"
  emitJccCase 0x70 .ge "cb_cc_ge"
  emitJccCase 0xA0 .b  "cb_cc_b"
  emitJccCase 0xB0 .be "cb_cc_be"
  emitJccCase 0xC0 .l  "cb_cc_l"
  emitJccCase 0xD0 .le "cb_cc_le"
  jmp "cb_invalid_op"

  for (name, cc) in [
    ("cb_cc_e", Cond.e), ("cb_cc_a", Cond.a), ("cb_cc_ae", Cond.ae),
    ("cb_cc_ne", Cond.ne), ("cb_cc_g", Cond.g), ("cb_cc_ge", Cond.ge),
    ("cb_cc_b", Cond.b), ("cb_cc_be", Cond.be), ("cb_cc_l", Cond.l), ("cb_cc_le", Cond.le)
  ] do
    lbl name
    emitConstInsns [.jccRel32 cc 35]
    jmp "cb_jcc_targets"

  lbl "cb_jcc_targets"
  -- Untaken path (exact 35 bytes): next_pc = cur_pc + 1, exit_code = 7
  ins (.load64 .rdi .rbp 0x10)
  ins (.addImm64 .rdi 1)
  ins (.movImm32 .rsi EXIT_BLOCK_CONT.toUInt32)
  call "cb_emit_set_nextpc_and_exit"
  ins (.testRR64 .rax .rax); jcc .ne "cb_oom"
  -- Taken path (exact 35 bytes): next_pc = cur_pc + 1 + off_sext, exit_code = 7
  ins (.load64 .rdi .rbp 0x10)
  ins (.addImm64 .rdi 1)
  ins (.load64 .rax .rbp 0x38)
  ins (.addRR64 .rdi .rax)
  ins (.movImm32 .rsi EXIT_BLOCK_CONT.toUInt32)
  call "cb_emit_set_nextpc_and_exit"
  ins (.testRR64 .rax .rax); jcc .ne "cb_oom"
  jmp "cb_finish_block"

  -- JA (0x05): unconditional jump to cur_pc + 1 + off_sext
  lbl "cb_jmp_ja"
  ins (.load64 .rdi .rbp 0x10)
  ins (.addImm64 .rdi 1)
  ins (.load64 .rax .rbp 0x38)
  ins (.addRR64 .rdi .rax)
  ins (.movImm32 .rsi EXIT_BLOCK_CONT.toUInt32)
  call "cb_emit_set_nextpc_and_exit"
  ins (.testRR64 .rax .rax); jcc .ne "cb_oom"
  jmp "cb_finish_block"

  -- CALL (0x85): internal PC call (`src == 1`) vs static syscall (`src != 1`)
  lbl "cb_jmp_call"
  ins (.load64 .rax .rbp 0x30) -- src_idx
  ins (.cmpImm64 .rax 1)
  jcc .ne "cb_call_syscall"
  -- Internal call: check call_depth < 64, push r6..r10 + return_pc, bump r10, jump target
  emitConstInsns [.load64 .rax .r12 CTX_DEPTH_OFF, .cmpImm64 .rax 64, .jccRel32 .b jitTrapLen]
  emitTrapCode EXIT_CALL_DEPTH
  -- rdi = frame_ptr = r12 + CTX_FRAMES_OFF + depth * 48
  emitConstInsns [
    .movRR64 .rdi .rax,
    .movImm64 .rcx 48,
    .imulRR64 .rdi .rcx,
    .addRR64 .rdi .r12,
    .addImm64 .rdi CTX_FRAMES_OFF,
    -- Save r6..r10 ([r12 + 48..80]) into [rdi + 0..32]
    .load64 .rdx .r12 48, .store64 .rdi .rdx 0,
    .load64 .rdx .r12 56, .store64 .rdi .rdx 8,
    .load64 .rdx .r12 64, .store64 .rdi .rdx 16,
    .load64 .rdx .r12 72, .store64 .rdi .rdx 24,
    .load64 .rdx .r12 80, .store64 .rdi .rdx 32,
    -- Increment call_depth
    .addImm64 .rax 1,
    .store64 .r12 .rax CTX_DEPTH_OFF
  ]
  -- Save return_pc = cur_pc + 1 into [rdi + 40]
  ins (.load64 .rsi .rbp 0x10)
  ins (.addImm64 .rsi 1)
  ins (.movImm32 .rdi movRaxPfx)
  call "cb_emit_mov_imm64"
  ins (.testRR64 .rax .rax); jcc .ne "cb_oom"
  emitConstInsns [.store64 .rdi .rax 40]
  -- Bump r10 ([r12 + 80]) by a frame
  emitConstInsns [.load64 .rax .r12 80, .addImm64 .rax 4096, .store64 .r12 .rax 80]
  -- target_pc = cur_pc + 1 + imm_sext
  ins (.load64 .rdi .rbp 0x10)
  ins (.addImm64 .rdi 1)
  ins (.load64 .rax .rbp 0x40)
  ins (.addRR64 .rdi .rax)
  ins (.movImm32 .rsi EXIT_BLOCK_CONT.toUInt32)
  call "cb_emit_set_nextpc_and_exit"
  ins (.testRR64 .rax .rax); jcc .ne "cb_oom"
  jmp "cb_finish_block"

  -- Static syscall: store syscall_id = imm32 at [r12 + 0x64], next_pc = cur_pc + 1, exit_code = 5
  lbl "cb_call_syscall"
  ins (.movImm32 .rdi movRaxPfx)
  ins (.load64 .rsi .rbp 0x40)
  call "cb_emit_mov_imm64"
  ins (.testRR64 .rax .rax); jcc .ne "cb_oom"
  emitConstInsns [.store32 .r12 .rax CTX_SYSCALL_OFF]
  ins (.load64 .rdi .rbp 0x10)
  ins (.addImm64 .rdi 1)
  ins (.movImm32 .rsi EXIT_SYSCALL.toUInt32)
  call "cb_emit_set_nextpc_and_exit"
  ins (.testRR64 .rax .rax); jcc .ne "cb_oom"
  jmp "cb_finish_block"

  -- EXIT (0x95): if call_depth == 0 -> EXIT_OK (0); else pop frame -> EXIT_BLOCK_CONT (7)
  lbl "cb_jmp_exit"
  emitConstInsns [.load64 .rax .r12 CTX_DEPTH_OFF, .testRR64 .rax .rax, .jccRel32 .ne jitTrapLen]
  emitTrapCode EXIT_OK
  emitConstInsns [
    .subImm64 .rax 1,
    .store64 .r12 .rax CTX_DEPTH_OFF,
    .movImm64 .rcx 48,
    .imulRR64 .rax .rcx,
    .addRR64 .rax .r12,
    .addImm64 .rax CTX_FRAMES_OFF,
    .load64 .rdx .rax 0,  .store64 .r12 .rdx 48,
    .load64 .rdx .rax 8,  .store64 .r12 .rdx 56,
    .load64 .rdx .rax 16, .store64 .r12 .rdx 64,
    .load64 .rdx .rax 24, .store64 .r12 .rdx 72,
    .load64 .rdx .rax 32, .store64 .r12 .rdx 80,
    .load64 .rdx .rax 40, .store64 .r12 .rdx CTX_NEXTPC_OFF
  ]
  emitTrapCode EXIT_BLOCK_CONT
  jmp "cb_finish_block"

  -- Advance to next sBPF instruction in basic block
  lbl "cb_advance_1"
  ins (.load64 .rcx .rbp 0x10)
  ins (.addImm64 .rcx 1)
  ins (.store64 .rbp .rcx 0x10)
  jmp "cb_loop"

  lbl "cb_fallthrough_end"
  emitTrapCode EXIT_INVALID_OP

  -- Patch exact block_insns into prologue `sub rbx, imm32` and return r15 (bytes written)!
  lbl "cb_finish_block"
  ins (.load64 .rax .rbp 0x18) -- cu_patch_off
  ins (.addRR64 .rax .r14)
  ins (.load32 .rcx .rbp 0x20) -- block_insns
  ins (.store32 .rax .rcx 0)
  ins (.movRR64 .rax .r15)
  jmp "cb_ret"

  lbl "cb_bad_pc"
  ins (.movImm64 .rax (Int64.toUInt64 (-1)))
  jmp "cb_ret"
  lbl "cb_oom"
  ins (.movImm64 .rax (Int64.toUInt64 (-2)))
  jmp "cb_ret"
  lbl "cb_invalid_op"
  ins (.movImm64 .rax (Int64.toUInt64 (-3)))
  lbl "cb_ret"
  ins (.addImm64 .rsp 0x58)
  ins (.popReg .r15)
  ins (.popReg .r14)
  ins (.popReg .r13)
  ins (.popReg .r12)
  ins (.popReg .rbp)
  ins (.popReg .rbx)
  ins .ret

/-! ### Export 5: `lean_svm_jit_exec_native(rdi=code, rsi=len, rdx=ver, rcx=mode, r8=ctx) -> rax`
    Zero-dependency W^X native x86-64 executor using raw Linux `SYS_mmap`/`SYS_mprotect`/`SYS_munmap`! -/

private def emitExecNative : PicM Unit := do
  lbl "lean_svm_jit_exec_native"
  ins (.pushReg .rbx)
  ins (.pushReg .rbp)
  ins (.pushReg .r12)
  ins (.pushReg .r13)
  ins (.pushReg .r14)
  ins (.pushReg .r15)
  ins (.subImm64 .rsp 0x18) -- 6 pushes + 24B + 8B ret = 80 = 16*5 (16B aligned!)
  -- Save args: r12=code, r13=len, r14=ver, r15=ctx
  ins (.movRR64 .r12 .rdi)
  ins (.movRR64 .r13 .rsi)
  ins (.movRR64 .r14 .rdx)
  ins (.movRR64 .r15 .r8)
  -- 1. Static verification before allocating or emitting a single byte!
  call "lean_svm_jit_verify_sbpf"
  ins (.testRR64 .rax .rax)
  jcc .l "en_ret"
  -- 2. Allocate 64 KiB RW buffer via raw Linux SYS_mmap (9)
  ins (.movImm32 .rax SYS_MMAP)
  ins (.xorRR64 .rdi .rdi)               -- addr = NULL
  ins (.movImm32 .rsi JIT_PAGE_SIZE)     -- len = 64 KiB
  ins (.movImm32 .rdx 3)                 -- PROT_READ | PROT_WRITE
  ins (.movImm32 .r10 0x22)              -- MAP_PRIVATE | MAP_ANONYMOUS
  ins (.movImm64 .r8 (Int64.toUInt64 (-1)))
  ins (.xorRR64 .r9 .r9)
  ins .syscall
  -- Check mmap error (rax >= -4095 unsigned)
  ins (.movImm64 .rcx (Int64.toUInt64 (-4095)))
  ins (.cmpRR64 .rax .rcx)
  jcc .ae "en_err_mmap"
  ins (.movRR64 .rbx .rax) -- rbx = jit_buf
  -- 3. On-the-fly W^X execution loop
  lbl "en_loop"
  -- Flip jit_buf to RW (SYS_mprotect = 10, prot = 3)
  ins (.movImm32 .rax SYS_MPROTECT)
  ins (.movRR64 .rdi .rbx)
  ins (.movImm32 .rsi JIT_PAGE_SIZE)
  ins (.movImm32 .rdx 3)
  ins .syscall
  -- Compile single basic block starting at ctx->next_pc
  ins (.movRR64 .rdi .r12)
  ins (.movRR64 .rsi .r13)
  ins (.load64 .rdx .r15 CTX_NEXTPC_OFF)
  ins (.movRR64 .rcx .r14)
  ins (.movRR64 .r8 .rbx)
  ins (.movImm32 .r9 JIT_PAGE_SIZE)
  call "lean_svm_jit_compile_block"
  ins (.testRR64 .rax .rax)
  jcc .le "en_unmap_err"
  -- Flip jit_buf to RX (SYS_mprotect = 10, prot = 5) — STRICT W^X!
  ins (.movImm32 .rax SYS_MPROTECT)
  ins (.movRR64 .rdi .rbx)
  ins (.movImm32 .rsi JIT_PAGE_SIZE)
  ins (.movImm32 .rdx 5)
  ins .syscall
  -- Execute compiled native x86-64 machine code! (rdi = ctx)
  ins (.movRR64 .rdi .r15)
  ins (.callReg .rbx)
  -- Save exit_code in rbp
  ins (.movRR64 .rbp .rax)
  -- EXIT_BLOCK_CONT (7)? Continue on-the-fly loop!
  ins (.cmpImm64 .rbp EXIT_BLOCK_CONT)
  jcc .e "en_loop"
  -- EXIT_SYSCALL (5)? If ctx->syscall_trampoline != 0, invoke callback!
  ins (.cmpImm64 .rbp EXIT_SYSCALL)
  jcc .ne "en_done"
  ins (.load64 .rax .r15 CTX_TRAMP_OFF)
  ins (.testRR64 .rax .rax)
  jcc .e "en_done"
  ins (.movRR64 .rdi .r15)
  ins (.callReg .rax)
  ins (.testRR64 .rax .rax)
  jcc .e "en_loop"
  ins (.movRR64 .rbp .rax)
  lbl "en_done"
  -- 4. Unmap jit_buf via raw Linux SYS_munmap (11)
  ins (.movImm32 .rax SYS_MUNMAP)
  ins (.movRR64 .rdi .rbx)
  ins (.movImm32 .rsi JIT_PAGE_SIZE)
  ins .syscall
  ins (.movRR64 .rax .rbp)
  jmp "en_ret"
  lbl "en_unmap_err"
  ins (.movRR64 .rbp .rax)
  ins (.movImm32 .rax SYS_MUNMAP)
  ins (.movRR64 .rdi .rbx)
  ins (.movImm32 .rsi JIT_PAGE_SIZE)
  ins .syscall
  ins (.movRR64 .rax .rbp)
  jmp "en_ret"
  lbl "en_err_mmap"
  ins (.movImm64 .rax (Int64.toUInt64 (-10)))
  lbl "en_ret"
  ins (.addImm64 .rsp 0x18)
  ins (.popReg .r15)
  ins (.popReg .r14)
  ins (.popReg .r13)
  ins (.popReg .r12)
  ins (.popReg .rbp)
  ins (.popReg .rbx)
  ins .ret

/-! ### Export 6: `lean_svm_jit_run_elf(rdi=elf, rsi=len, rdx=mode, rcx=ctx) -> rax` -/

private def emitRunElf : PicM Unit := do
  lbl "lean_svm_jit_run_elf"
  ins (.pushReg .rbx)
  ins (.pushReg .r12)
  ins (.pushReg .r13)
  ins (.pushReg .r14)
  -- 4 pushes + 0x48 (72B) + 8 ret = 112 = 16*7 (16-byte aligned!)
  ins (.subImm64 .rsp 0x48)
  ins (.movRR64 .r12 .rdi) -- elf_ptr
  ins (.movRR64 .r13 .rdx) -- mode
  ins (.movRR64 .r14 .rcx) -- ctx
  -- parse_elf(elf_ptr, elf_len, rsp)
  ins (.movRR64 .rdx .rsp)
  call "lean_svm_jit_parse_elf"
  ins (.testRR64 .rax .rax)
  jcc .l "re_ret"
  -- Populate ctx->rodata_ptr/len and ctx->next_pc from LeanSvmElfInfo at [rsp]
  ins (.load64 .rax .rsp 0x18) -- rodata_off
  ins (.addRR64 .rax .r12)
  ins (.store64 .r14 .rax CTX_RO_PTR)
  ins (.load64 .rax .rsp 0x20) -- rodata_len
  ins (.store64 .r14 .rax CTX_RO_LEN)
  ins (.load64 .rax .rsp 0x28) -- entry_pc
  ins (.store64 .r14 .rax CTX_NEXTPC_OFF)
  -- Call lean_svm_jit_exec_native(elf + text_off, text_len, sbpf_ver, mode, ctx)
  ins (.load64 .rdi .rsp 0x08) -- text_off
  ins (.addRR64 .rdi .r12)
  ins (.load64 .rsi .rsp 0x10) -- text_len
  ins (.load64 .rdx .rsp 0x00) -- sbpf_version
  ins (.movRR64 .rcx .r13)     -- mode
  ins (.movRR64 .r8 .r14)      -- ctx
  call "lean_svm_jit_exec_native"
  lbl "re_ret"
  ins (.addImm64 .rsp 0x48)
  ins (.popReg .r14)
  ins (.popReg .r13)
  ins (.popReg .r12)
  ins (.popReg .rbx)
  ins .ret

/-! ### Exports 7..10: Zero-Dep `mmap`-Backed LiteSVM Drop-In C API -/

private def emitLiteSvmApi : PicM Unit := do
  -- litesvm_new() -> void* (NULL on failure)
  lbl "litesvm_new"
  ins (.movImm32 .rax SYS_MMAP)
  ins (.xorRR64 .rdi .rdi)
  ins (.movImm32 .rsi LITESVM_MMAP_SIZE)
  ins (.movImm32 .rdx 3)    -- PROT_READ | PROT_WRITE
  ins (.movImm32 .r10 0x22) -- MAP_PRIVATE | MAP_ANONYMOUS
  ins (.movImm64 .r8 (Int64.toUInt64 (-1)))
  ins (.xorRR64 .r9 .r9)
  ins .syscall
  ins (.movImm64 .rcx (Int64.toUInt64 (-4095)))
  ins (.cmpRR64 .rax .rcx)
  jcc .ae "ls_new_fail"
  -- Initialize embedded LeanSvmJitContext at [rax + 0]:
  -- stack_ptr = rax + 0x01000, stack_len = 0x10000
  ins (.movRR64 .rcx .rax)
  ins (.addImm64 .rcx LITESVM_STACK_OFF)
  ins (.store64 .rax .rcx CTX_ST_PTR)
  ins (.movImm32 .rdx LITESVM_STACK_LEN)
  ins (.store64 .rax .rdx CTX_ST_LEN)
  -- heap_ptr = rax + 0x11000, heap_len = 0x8000
  ins (.movRR64 .rcx .rax)
  ins (.addImm64 .rcx LITESVM_HEAP_OFF)
  ins (.store64 .rax .rcx CTX_HP_PTR)
  ins (.movImm32 .rdx LITESVM_HEAP_LEN)
  ins (.store64 .rax .rdx CTX_HP_LEN)
  -- input_ptr = rax + 0x19000, input_len = 0x10000
  ins (.movRR64 .rcx .rax)
  ins (.addImm64 .rcx LITESVM_INPUT_OFF)
  ins (.store64 .rax .rcx CTX_IN_PTR)
  ins (.movImm32 .rdx LITESVM_INPUT_LEN)
  ins (.store64 .rax .rdx CTX_IN_LEN)
  -- Default r10 = MM_STACK_START + 4096 (V3 frame top), r1 = MM_INPUT_START, cu = 200_000
  ins (.movImm64 .rcx MM_INPUT_START)
  ins (.store64 .rax .rcx 8)  -- r1
  ins (.movImm64 .rcx (MM_STACK_START + 4096))
  ins (.store64 .rax .rcx 80) -- r10
  ins (.movImm32 .rcx 200000)
  ins (.store64 .rax .rcx CTX_CU_OFF)
  ins .ret
  lbl "ls_new_fail"
  ins (.xorRR64 .rax .rax)
  ins .ret

  -- litesvm_free(rdi=vm) -> i64
  lbl "litesvm_free"
  ins (.testRR64 .rdi .rdi)
  jcc .e "ls_free_ok"
  ins (.movImm32 .rax SYS_MUNMAP)
  ins (.movImm32 .rsi LITESVM_MMAP_SIZE)
  ins .syscall
  ins .ret
  lbl "ls_free_ok"
  ins (.xorRR64 .rax .rax)
  ins .ret

  -- litesvm_context(rdi=vm) -> LeanSvmJitContext* (identity: ctx is at offset 0!)
  lbl "litesvm_context"
  ins (.movRR64 .rax .rdi)
  ins .ret

  -- litesvm_execute_elf(rdi=vm, rsi=elf, rdx=elf_len, rcx=cu_limit, r8=out_r0) -> i64
  lbl "litesvm_execute_elf"
  ins (.pushReg .rbx)
  ins (.pushReg .r12)
  ins (.pushReg .r13)
  ins (.movRR64 .r12 .rdi) -- vm (= ctx*)
  ins (.movRR64 .r13 .r8)  -- out_r0
  -- Reset r0..r9 = 0, r1 = MM_INPUT_START, r10 = MM_STACK_START + 4096, call_depth = 0, cu = cu_limit
  ins (.xorRR64 .rax .rax)
  for k in [0, 16, 24, 32, 40, 48, 56, 64, 72] do
    ins (.store64 .r12 .rax (Int32.ofInt k))
  ins (.store64 .r12 .rax CTX_DEPTH_OFF)
  ins (.movImm64 .rax MM_INPUT_START)
  ins (.store64 .r12 .rax 8)
  ins (.movImm64 .rax (MM_STACK_START + 4096))
  ins (.store64 .r12 .rax 80)
  ins (.store64 .r12 .rcx CTX_CU_OFF)
  -- Call lean_svm_jit_run_elf(elf, elf_len, mode=1, ctx=r12)
  ins (.movRR64 .rdi .rsi)
  ins (.movRR64 .rsi .rdx)
  ins (.movImm32 .rdx 1)
  ins (.movRR64 .rcx .r12)
  call "lean_svm_jit_run_elf"
  -- If out_r0 != NULL, store ctx->regs[0]
  ins (.testRR64 .r13 .r13)
  jcc .e "ls_exec_done"
  ins (.load64 .rbx .r12 0)
  ins (.store64 .r13 .rbx 0)
  lbl "ls_exec_done"
  ins (.popReg .r13)
  ins (.popReg .r12)
  ins (.popReg .rbx)
  ins .ret

/-! ### Static-PIE Direct Executable Entry (`_start`): Built-In W^X Self-Test! -/

private def emitStart (ro : RodataLayout) : PicM Unit := do
  lbl "_start"
  -- Align rsp to 16 bytes (kernel enters `_start` 16-byte aligned; sub 8? No, call aligns!)
  ins (.andImm64 .rsp (-16))
  call "litesvm_new"
  ins (.testRR64 .rax .rax)
  jcc .e "st_fail"
  ins (.movRR64 .r12 .rax) -- vm / ctx*
  -- Run embedded sBPF v3 self-test (sum 1..10 = 55) through full W^X JIT!
  leaRo .rdi ro.selfTestOff
  ins (.movImm32 .rsi ro.selfTestLen.toUInt32)
  ins (.movImm32 .rdx 3)   -- sBPF v3
  ins (.movImm32 .rcx 1)   -- On-the-fly W^X mode
  ins (.movRR64 .r8 .r12)
  call "lean_svm_jit_exec_native"
  ins (.testRR64 .rax .rax)
  jcc .ne "st_fail_free"
  -- Verify r0 == 55!
  ins (.load64 .rax .r12 0)
  ins (.cmpImm64 .rax 55)
  jcc .ne "st_fail_free"
  -- Free vm
  ins (.movRR64 .rdi .r12)
  call "litesvm_free"
  -- Print PASS banner via raw SYS_write(1, bannerPass, len) and exit(0)
  ins (.movImm32 .rax SYS_WRITE)
  ins (.movImm32 .rdi 1)
  leaRo .rsi ro.passOff
  ins (.movImm32 .rdx ro.passLen.toUInt32)
  ins .syscall
  ins (.movImm32 .rax SYS_EXIT_GROUP)
  ins (.xorRR64 .rdi .rdi)
  ins .syscall

  lbl "st_fail_free"
  ins (.movRR64 .rdi .r12)
  call "litesvm_free"
  lbl "st_fail"
  ins (.movImm32 .rax SYS_WRITE)
  ins (.movImm32 .rdi 2)
  leaRo .rsi ro.failOff
  ins (.movImm32 .rdx ro.failLen.toUInt32)
  ins .syscall
  ins (.movImm32 .rax SYS_EXIT_GROUP)
  ins (.movImm32 .rdi 1)
  ins .syscall

/-! ### Top-Level Self-Compiler Entry Point (`buildLibLeanSvmJitSo`) -/

def exportedSymbols : List ExportSym :=
  [ { name := "lean_svm_jit_abi_version",   label := "lean_svm_jit_abi_version" }
  , { name := "lean_svm_jit_parse_elf",     label := "lean_svm_jit_parse_elf" }
  , { name := "lean_svm_jit_verify_sbpf",   label := "lean_svm_jit_verify_sbpf" }
  , { name := "lean_svm_jit_compile_block", label := "lean_svm_jit_compile_block" }
  , { name := "lean_svm_jit_exec_native",   label := "lean_svm_jit_exec_native" }
  , { name := "lean_svm_jit_run_elf",       label := "lean_svm_jit_run_elf" }
  , { name := "litesvm_new",                label := "litesvm_new" }
  , { name := "litesvm_free",               label := "litesvm_free" }
  , { name := "litesvm_context",            label := "litesvm_context" }
  , { name := "litesvm_execute_elf",        label := "litesvm_execute_elf" }
  , { name := "_start",                     label := "_start" }
  ]

def buildPicItems (ro : RodataLayout) : Array AsmItem :=
  let prog : PicM Unit := do
    emitAbiVersion
    emitParseElf
    emitVerifySbpf
    emitCompileBlock
    emitExecNative
    emitRunElf
    emitLiteSvmApi
    emitStart ro
  (prog.run #[]).2

/-- Self-compile the entire zero-dependency `-fPIC` x86-64 shared library `libleansvm_jit.so`
    directly from Lean 4! -/
def buildLibLeanSvmJitSo : Except String BuiltElf :=
  let ro := buildRodata
  let items := buildPicItems ro
  emitSharedLibX64 "libleansvm_jit.so" "_start" exportedSymbols ro.bytes items

end LeanSvmJit.SelfCompile
