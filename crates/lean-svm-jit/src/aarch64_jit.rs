//! Native AArch64 (ARM64) sBPF v0..v3 JIT compiler (`#[cfg(all(target_arch = "aarch64", unix))]`).
//!
//! Zero external dependencies. Compiles Solana sBPF bytecode directly to native ARM64 machine code
//! using the exact same `SbpfJitContext`, `SbpfCompileConfig`, `SbpfExitCode`, `TlbEntry`, CoW
//! `CB_KIND_RESOLVE_ADDR` / `CB_KIND_SLOW_MEM` / `CB_KIND_SYSCALL` trampolines, and exact CU
//! metering as `sbpf_jit.rs`.
//!
//! Register allocation (zero sBPF register spills across all 11 guest registers):
//! - Callee-saved (preserved across C trampoline calls):
//!   - `x19`: `ctx_ptr` (`*mut SbpfJitContext`)
//!   - `x20`: `cu_remaining` (`i64`)
//!   - `x21..x25`: sBPF `r6..r10`
//!   - `x26`: `code_base` (base pointer of AArch64 executable buffer)
//!   - `x27`: `call_depth` (`u32`)
//!   - `x28`: `pc_table` (`*const u32`, maps sBPF PC -> AArch64 word offset or `u32::MAX`)
//! - Caller-saved (saved/restored around C trampoline calls):
//!   - `x9..x14`: sBPF `r0..r5`
//!   - `x15`: `stack_bias` (`stack_host_ptr.wrapping_sub(MM_STACK_START)`)
//! - Scratch: `x0..x8`, `x16`, `x17`.

#![cfg(all(target_arch = "aarch64", unix))]

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use crate::aarch64_validator::{validate_aarch64_unit, Aarch64UnitMeta};
use crate::runtime_validator::runtime_validation_enabled;
use crate::sbpf::{decode_at, AluOp, EndianKind, Insn, JmpCond, MemWidth, Version};
use crate::sbpf_jit::{
    CodeSizeStats, SbpfCompileConfig, SbpfExitCode, SbpfJitContext, CB_KIND_RESOLVE_ADDR,
    CB_KIND_SYSCALL,
};
use crate::x64::HardwareTrap;

// ============================================================================
// POSIX executable mmap + AArch64 I-cache / D-cache coherence
// ============================================================================

extern "C" {
    fn mmap(
        addr: *mut core::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut core::ffi::c_void;
    fn mprotect(addr: *mut core::ffi::c_void, length: usize, prot: i32) -> i32;
    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
}

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const PROT_EXEC: i32 = 4;
const MAP_PRIVATE: i32 = 0x02;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_FAILED: *mut core::ffi::c_void = !0usize as *mut core::ffi::c_void;

struct MmapCodeBuf {
    ptr: *mut u8,
    cap: usize,
    len_bytes: usize,
}

unsafe impl Send for MmapCodeBuf {}
unsafe impl Sync for MmapCodeBuf {}

impl MmapCodeBuf {
    fn from_words(words: &[u32]) -> Result<Self, &'static str> {
        let len_bytes = words.len() * 4;
        let cap = (len_bytes.max(1) + 65535) & !65535;
        let p = unsafe {
            mmap(
                core::ptr::null_mut(),
                cap,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p == MAP_FAILED || p.is_null() {
            return Err("aarch64 mmap RW failed");
        }
        unsafe {
            core::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, p as *mut u8, len_bytes);
            clear_icache(p as usize, len_bytes);
            if mprotect(p, cap, PROT_READ | PROT_EXEC) != 0 {
                munmap(p, cap);
                return Err("aarch64 mprotect RX failed");
            }
        }
        Ok(Self {
            ptr: p as *mut u8,
            cap,
            len_bytes,
        })
    }

    #[inline]
    fn base_addr(&self) -> u64 {
        self.ptr as u64
    }
}

impl Drop for MmapCodeBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.cap > 0 {
            unsafe {
                munmap(self.ptr as *mut core::ffi::c_void, self.cap);
            }
        }
    }
}

#[inline]
unsafe fn clear_icache(start: usize, len: usize) {
    if len == 0 {
        return;
    }
    let end = start + len;
    // Clean D-cache lines to PoU (64-byte stride is universal minimum on ARMv8/v9; Neoverse-V2 = 64B)
    let mut addr = start & !63usize;
    while addr < end {
        core::arch::asm!("dc cvau, {p}", p = in(reg) addr, options(nostack, preserves_flags));
        addr += 64;
    }
    core::arch::asm!("dsb ish", options(nostack, preserves_flags));
    let mut addr = start & !63usize;
    while addr < end {
        core::arch::asm!("ic ivau, {p}", p = in(reg) addr, options(nostack, preserves_flags));
        addr += 64;
    }
    core::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
}

// ============================================================================
// SbpfJitContext byte offsets (verified against sbpf_jit.rs)
// ============================================================================

const OFF_CU: u32 = 0;
const OFF_EXIT_CODE: u32 = 8;
const OFF_CALL_DEPTH: u32 = 12;
const OFF_NEXT_PC: u32 = 16;
const OFF_SYSCALL_OR_OP: u32 = 24;
const OFF_TRAMPOLINE_PTR: u32 = 32;
const OFF_REGS: u32 = 56;
const OFF_FRAMES: u32 = 272;
const OFF_SLOW_MEM_ADDR: u32 = 3352;
const OFF_SLOW_MEM_VAL: u32 = 3360;
const OFF_CB_KIND: u32 = 3368;
const OFF_TLB: u32 = 3384;
const OFF_SMALL_TLB: u32 = 5432;
const OFF_FIXED_REGIONS: u32 = 7488;
const OFF_STACK_BIAS: u32 = 7616;
const OFF_FLAT_REGIONS: u32 = 8416;
const OFF_REGION0_LEN: u32 = 152; // regions[0].len (full stack size)
const OFF_REGION2_LEN: u32 = 216; // regions[2].len (full heap size)

const _: () = {
    assert!(core::mem::offset_of!(SbpfJitContext, cu_remaining) == OFF_CU as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, exit_code) == OFF_EXIT_CODE as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, call_depth) == OFF_CALL_DEPTH as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, next_pc) == OFF_NEXT_PC as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, syscall_or_op) == OFF_SYSCALL_OR_OP as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, trampoline_ptr) == OFF_TRAMPOLINE_PTR as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, regs) == OFF_REGS as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, frames) == OFF_FRAMES as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, slow_mem_addr) == OFF_SLOW_MEM_ADDR as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, slow_mem_val) == OFF_SLOW_MEM_VAL as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, cb_kind) == OFF_CB_KIND as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, tlb) == OFF_TLB as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, small_tlb) == OFF_SMALL_TLB as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, fixed_regions) == OFF_FIXED_REGIONS as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, stack_bias) == OFF_STACK_BIAS as usize);
    assert!(core::mem::offset_of!(SbpfJitContext, flat_regions) == OFF_FLAT_REGIONS as usize);
};

// Register assignments
const X0: u32 = 0;
const X1: u32 = 1;
const X2: u32 = 2;
const X3: u32 = 3;
const X4: u32 = 4;
const X5: u32 = 5;
const X6: u32 = 6; // block-local coalesced r10 stack host base
const X7: u32 = 7; // block-local coalesced non-r10 load host base
const X8: u32 = 8; // permanent pointer to &ctx.flat_regions[0] (reloaded after C calls)
const X15: u32 = 15; // stack_bias (reloaded after C calls)
const X16: u32 = 16; // scratch
const X17: u32 = 17; // active stack_len = ctx.fixed_regions[2].write_len (reloaded after C calls)
const X_CTX: u32 = 19;
const X_CU: u32 = 20;
const X_CODE_BASE: u32 = 26;
const X_DEPTH: u32 = 27;
const X_PC_TABLE: u32 = 28;
const X_FP: u32 = 29;
const X_LR: u32 = 30;
const X_SP: u32 = 31;
const XZR: u32 = 31;

/// Map sBPF register `0..=10` to its permanent AArch64 GPR.
#[inline(always)]
const fn map_sbpf_reg(r: u8) -> u32 {
    match r {
        0 => 9,
        1 => 10,
        2 => 11,
        3 => 12,
        4 => 13,
        5 => 14,
        6 => 21,
        7 => 22,
        8 => 23,
        9 => 24,
        _ => 25, // r10
    }
}

// ============================================================================
// Low-level AArch64 instruction encoder
// ============================================================================

const COND_EQ: u32 = 0;
const COND_NE: u32 = 1;
const COND_HS: u32 = 2; // >= unsigned
const COND_LO: u32 = 3; // < unsigned
const COND_HI: u32 = 8; // > unsigned
const COND_LS: u32 = 9; // <= unsigned
const COND_GE: u32 = 10; // >= signed
const COND_LT: u32 = 11; // < signed
const COND_GT: u32 = 12; // > signed
const COND_LE: u32 = 13; // <= signed

#[inline]
const fn enc_movz64(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xD280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd
}
#[inline]
const fn enc_movn64(rd: u32, imm16: u16, hw: u32) -> u32 {
    0x9280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd
}
#[inline]
const fn enc_movk64(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xF280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd
}
#[inline]
const fn enc_movz32(rd: u32, imm16: u16, hw: u32) -> u32 {
    0x5280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd
}
#[inline]
const fn enc_movk32(rd: u32, imm16: u16, hw: u32) -> u32 {
    0x7280_0000 | (hw << 21) | ((imm16 as u32) << 5) | rd
}
#[inline]
const fn enc_add64_imm(rd: u32, rn: u32, imm12: u32, shift12: bool) -> u32 {
    0x9100_0000 | ((shift12 as u32) << 22) | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_sub64_imm(rd: u32, rn: u32, imm12: u32, shift12: bool) -> u32 {
    0xD100_0000 | ((shift12 as u32) << 22) | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_subs64_imm(rd: u32, rn: u32, imm12: u32, shift12: bool) -> u32 {
    0xF100_0000 | ((shift12 as u32) << 22) | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_add32_imm(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x1100_0000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_sub32_imm(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x5100_0000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_subs32_imm(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x7100_0000 | ((imm12 & 0xFFF) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_add64_reg(rd: u32, rn: u32, rm: u32, lsl: u32) -> u32 {
    0x8B00_0000 | (rm << 16) | ((lsl & 63) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_sub64_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0xCB00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_subs64_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0xEB00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_ccmp64_reg(rn: u32, rm: u32, nzcv: u32, cond: u32) -> u32 {
    0xFA40_0000 | (rm << 16) | ((cond & 0xF) << 12) | (rn << 5) | (nzcv & 0xF)
}
#[inline]
const fn enc_add32_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x0B00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_sub32_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x4B00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_subs32_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x6B00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_and64_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8A00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_ands64_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0xEA00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_orr64_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0xAA00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_eor64_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0xCA00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_and32_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x0A00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_ands32_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x6A00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_orr32_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x2A00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_eor32_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x4A00_0000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_eor64_lsr(rd: u32, rn: u32, rm: u32, lsr: u32) -> u32 {
    0xCA40_0000 | (rm << 16) | ((lsr & 63) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_lslv64(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC0_2000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_lsrv64(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC0_2400 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_asrv64(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC0_2800 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_lslv32(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1AC0_2000 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_lsrv32(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1AC0_2400 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_asrv32(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1AC0_2800 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_ubfm64(rd: u32, rn: u32, immr: u32, imms: u32) -> u32 {
    0xD340_0000 | ((immr & 63) << 16) | ((imms & 63) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_sbfm64(rd: u32, rn: u32, immr: u32, imms: u32) -> u32 {
    0x9340_0000 | ((immr & 63) << 16) | ((imms & 63) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_ubfm32(rd: u32, rn: u32, immr: u32, imms: u32) -> u32 {
    0x5300_0000 | ((immr & 31) << 16) | ((imms & 31) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_sbfm32(rd: u32, rn: u32, immr: u32, imms: u32) -> u32 {
    0x1300_0000 | ((immr & 31) << 16) | ((imms & 31) << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_sxtw(rd: u32, rn: u32) -> u32 {
    enc_sbfm64(rd, rn, 0, 31)
}
#[inline]
const fn enc_mul64(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9B00_7C00 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_mul32(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1B00_7C00 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_msub64(rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    0x9B00_8000 | (rm << 16) | (ra << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_msub32(rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    0x1B00_8000 | (rm << 16) | (ra << 10) | (rn << 5) | rd
}
#[inline]
const fn enc_umulh(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9BC0_7C00 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_smulh(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9B40_7C00 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_udiv64(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC0_0800 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_sdiv64(rd: u32, rn: u32, rm: u32) -> u32 {
    0x9AC0_0C00 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_udiv32(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1AC0_0800 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_sdiv32(rd: u32, rn: u32, rm: u32) -> u32 {
    0x1AC0_0C00 | (rm << 16) | (rn << 5) | rd
}
#[inline]
const fn enc_rev16_32(rd: u32, rn: u32) -> u32 {
    0x5AC0_0400 | (rn << 5) | rd
}
#[inline]
const fn enc_rev32(rd: u32, rn: u32) -> u32 {
    0x5AC0_0800 | (rn << 5) | rd
}
#[inline]
const fn enc_rev64(rd: u32, rn: u32) -> u32 {
    0xDAC0_0C00 | (rn << 5) | rd
}
#[inline]
const fn enc_ldr_uoff(w: MemWidth, rt: u32, rn: u32, byte_off: u32) -> u32 {
    match w {
        MemWidth::B1 => 0x3940_0000 | ((byte_off & 0xFFF) << 10) | (rn << 5) | rt,
        MemWidth::B2 => 0x7940_0000 | (((byte_off >> 1) & 0xFFF) << 10) | (rn << 5) | rt,
        MemWidth::B4 => 0xB940_0000 | (((byte_off >> 2) & 0xFFF) << 10) | (rn << 5) | rt,
        MemWidth::B8 => 0xF940_0000 | (((byte_off >> 3) & 0xFFF) << 10) | (rn << 5) | rt,
    }
}
#[inline]
const fn enc_str_uoff(w: MemWidth, rt: u32, rn: u32, byte_off: u32) -> u32 {
    match w {
        MemWidth::B1 => 0x3900_0000 | ((byte_off & 0xFFF) << 10) | (rn << 5) | rt,
        MemWidth::B2 => 0x7900_0000 | (((byte_off >> 1) & 0xFFF) << 10) | (rn << 5) | rt,
        MemWidth::B4 => 0xB900_0000 | (((byte_off >> 2) & 0xFFF) << 10) | (rn << 5) | rt,
        MemWidth::B8 => 0xF900_0000 | (((byte_off >> 3) & 0xFFF) << 10) | (rn << 5) | rt,
    }
}
#[inline]
const fn enc_ldr32_reg_lsl2(rt: u32, rn: u32, rm: u32) -> u32 {
    // LDR Wt, [Xn, Xm, LSL #2]
    0xB860_7800 | (rm << 16) | (rn << 5) | rt
}
#[inline]
const fn enc_stp64_pre(rt1: u32, rt2: u32, rn: u32, imm_bytes: i32) -> u32 {
    let imm7 = ((imm_bytes / 8) as u32) & 0x7F;
    0xA980_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1
}
#[inline]
const fn enc_ldp64_post(rt1: u32, rt2: u32, rn: u32, imm_bytes: i32) -> u32 {
    let imm7 = ((imm_bytes / 8) as u32) & 0x7F;
    0xA8C0_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1
}
#[inline]
const fn enc_stp64_off(rt1: u32, rt2: u32, rn: u32, imm_bytes: i32) -> u32 {
    let imm7 = ((imm_bytes / 8) as u32) & 0x7F;
    0xA900_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1
}
#[inline]
const fn enc_ldp64_off(rt1: u32, rt2: u32, rn: u32, imm_bytes: i32) -> u32 {
    let imm7 = ((imm_bytes / 8) as u32) & 0x7F;
    0xA940_0000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1
}
#[inline]
const fn enc_b(word_off: i32) -> u32 {
    0x1400_0000 | ((word_off as u32) & 0x03FF_FFFF)
}
#[inline]
const fn enc_bl(word_off: i32) -> u32 {
    0x9400_0000 | ((word_off as u32) & 0x03FF_FFFF)
}
#[inline]
const fn enc_bcond(cond: u32, word_off: i32) -> u32 {
    0x5400_0000 | (((word_off as u32) & 0x7_FFFF) << 5) | (cond & 0xF)
}
#[inline]
const fn enc_cbz32(rt: u32, word_off: i32) -> u32 {
    0x3400_0000 | (((word_off as u32) & 0x7_FFFF) << 5) | rt
}
#[inline]
const fn enc_cbnz32(rt: u32, word_off: i32) -> u32 {
    0x3500_0000 | (((word_off as u32) & 0x7_FFFF) << 5) | rt
}
#[inline]
const fn enc_br(rn: u32) -> u32 {
    0xD61F_0000 | (rn << 5)
}
#[inline]
const fn enc_blr(rn: u32) -> u32 {
    0xD63F_0000 | (rn << 5)
}
#[inline]
const fn enc_ret() -> u32 {
    0xD65F_03C0
}

// ============================================================================
// Emitter helpers
// ============================================================================

struct Emitter {
    words: Vec<u32>,
    cold_stubs: Vec<ColdStub>,
}

enum ColdStub {
    /// Exact OOC stub: refund `ic`, set `next_pc = start_pc`, `exit_code = ExactStepOoc`, branch to `common_exit`
    OocBlock {
        branch_word: usize,
        start_pc: usize,
        ic: u32,
    },
    /// Trap stub: refund `cu_refund`, set `next_pc = fault_pc`, `exit_code = code`, branch to `common_exit`
    Trap {
        branch_word: usize,
        is_uncond: bool,
        fault_pc: usize,
        cu_refund: u32,
        code: SbpfExitCode,
    },
    /// Lazy uncompiled `callx` target: push frame, set `next_pc = target_slot (in X0)`, `exit_code = Continue`
    CallxUncompiled {
        branch_word: usize,
        ret_pc: usize,
        manual_stack: bool,
        stack_frame_size: u32,
    },
    /// Coalesced `r10` stack span miss: expands lazy stack if within `regions[0].len`, else exact AV!
    StackSpanMiss {
        branch_word: usize,
        resume_word: usize,
        min_off: i16,
        span: u32,
        first_pc: usize,
        cu_refund_before: u32,
        helper_store1: usize,
    },
    /// Coalesced non-`r10` load span miss: enables lazy heap if within `regions[2].len`, else exact AV!
    LoadSpanMiss {
        branch_words: [usize; 2],
        resume_word: usize,
        base_arm_reg: u32,
        min_off: i16,
        span: u32,
        first_pc: usize,
        cu_refund_before: u32,
        helper_load1: usize,
    },
}

impl ColdStub {
    #[inline]
    fn first_branch_word(&self) -> usize {
        match *self {
            ColdStub::OocBlock { branch_word, .. }
            | ColdStub::Trap { branch_word, .. }
            | ColdStub::CallxUncompiled { branch_word, .. }
            | ColdStub::StackSpanMiss { branch_word, .. } => branch_word,
            ColdStub::LoadSpanMiss { branch_words, .. } => branch_words[0].min(branch_words[1]),
        }
    }
}

impl Emitter {
    fn new(cap: usize) -> Self {
        Self {
            words: Vec::with_capacity(cap),
            cold_stubs: Vec::new(),
        }
    }

    #[inline(always)]
    fn pos(&self) -> usize {
        self.words.len()
    }

    #[inline(always)]
    fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    fn emit_mov_imm64(&mut self, rd: u32, val: u64) {
        let inv = !val;
        if inv <= 0xFFFF {
            self.emit(enc_movn64(rd, inv as u16, 0));
            return;
        }
        let h0 = (val & 0xFFFF) as u16;
        let h1 = ((val >> 16) & 0xFFFF) as u16;
        let h2 = ((val >> 32) & 0xFFFF) as u16;
        let h3 = ((val >> 48) & 0xFFFF) as u16;
        // Pick first non-zero chunk for MOVZ
        if h0 != 0 || (h1 == 0 && h2 == 0 && h3 == 0) {
            self.emit(enc_movz64(rd, h0, 0));
            if h1 != 0 { self.emit(enc_movk64(rd, h1, 1)); }
            if h2 != 0 { self.emit(enc_movk64(rd, h2, 2)); }
            if h3 != 0 { self.emit(enc_movk64(rd, h3, 3)); }
        } else if h1 != 0 {
            self.emit(enc_movz64(rd, h1, 1));
            if h2 != 0 { self.emit(enc_movk64(rd, h2, 2)); }
            if h3 != 0 { self.emit(enc_movk64(rd, h3, 3)); }
        } else if h2 != 0 {
            self.emit(enc_movz64(rd, h2, 2));
            if h3 != 0 { self.emit(enc_movk64(rd, h3, 3)); }
        } else {
            self.emit(enc_movz64(rd, h3, 3));
        }
    }

    fn emit_mov_imm32(&mut self, rd: u32, val: u32) {
        let lo = (val & 0xFFFF) as u16;
        let hi = (val >> 16) as u16;
        self.emit(enc_movz32(rd, lo, 0));
        if hi != 0 {
            self.emit(enc_movk32(rd, hi, 1));
        }
    }

    /// Emit `rd = rn + off` for arbitrary small `off: u32` (< 16 MiB).
    fn emit_add_u32(&mut self, rd: u32, rn: u32, off: u32) {
        if off == 0 {
            if rd != rn {
                self.emit(enc_orr64_reg(rd, XZR, rn));
            }
            return;
        }
        let hi = off >> 12;
        let lo = off & 0xFFF;
        if hi == 0 {
            self.emit(enc_add64_imm(rd, rn, lo, false));
        } else if lo == 0 {
            self.emit(enc_add64_imm(rd, rn, hi, true));
        } else {
            self.emit(enc_add64_imm(rd, rn, hi, true));
            self.emit(enc_add64_imm(rd, rd, lo, false));
        }
    }

    /// Emit `rd = rn + off` for `off: i16`.
    fn emit_add_i16(&mut self, rd: u32, rn: u32, off: i16) {
        if off == 0 {
            if rd != rn {
                self.emit(enc_orr64_reg(rd, XZR, rn));
            }
        } else if off > 0 && (off as u32) < 4096 {
            self.emit(enc_add64_imm(rd, rn, off as u32, false));
        } else if off < 0 && (-(off as i32) as u32) < 4096 {
            self.emit(enc_sub64_imm(rd, rn, (-(off as i32)) as u32, false));
        } else if off > 0 {
            let v = off as u32;
            self.emit(enc_add64_imm(rd, rn, v >> 12, true));
            if (v & 0xFFF) != 0 {
                self.emit(enc_add64_imm(rd, rd, v & 0xFFF, false));
            }
        } else {
            let v = (-(off as i32)) as u32;
            self.emit(enc_sub64_imm(rd, rn, v >> 12, true));
            if (v & 0xFFF) != 0 {
                self.emit(enc_sub64_imm(rd, rd, v & 0xFFF, false));
            }
        }
    }
}

// ============================================================================
// Compiled AArch64 unit
// ============================================================================

struct Aarch64Unit {
    code: MmapCodeBuf,
    pc_table: Vec<u32>, // sBPF slot -> AArch64 word offset, or u32::MAX if uncompiled
    /// Sorted `(bl_ret_word_off, fault_pc, cu_refund)` for exact AccessViolation recovery
    mem_fault_sites: Vec<(u32, u32, u32)>,
    num_slots: usize,
}

/// Native AArch64 compiled sBPF program (supports both Lazy on-demand CFG compilation and Eager
/// full-program compilation, thread-safe via `RwLock`).
pub struct Aarch64CompiledProgram {
    cfg: SbpfCompileConfig,
    entry_pc: usize,
    lazy: bool,
    unit: RwLock<Option<Arc<Aarch64Unit>>>,
    compile_batches: AtomicU64,
}

impl Aarch64CompiledProgram {
    pub fn new(
        cfg: SbpfCompileConfig,
        text: &[u8],
        entry_pc: usize,
        lazy: bool,
        lookup_syscall: &dyn Fn(u32) -> bool,
    ) -> Result<Self, &'static str> {
        let initial = if lazy {
            None
        } else {
            let u = compile_aarch64_unit(cfg, text, &[entry_pc], true, lookup_syscall)?;
            Some(Arc::new(u))
        };
        Ok(Self {
            cfg,
            entry_pc,
            lazy,
            unit: RwLock::new(initial),
            compile_batches: AtomicU64::new(0),
        })
    }

    pub fn code_bytes(&self) -> usize {
        self.unit
            .read()
            .unwrap()
            .as_ref()
            .map(|u| u.code.len_bytes)
            .unwrap_or(0)
    }

    pub fn batches(&self) -> u64 {
        self.compile_batches.load(Ordering::Relaxed)
    }

    pub fn reset_telemetry(&self) {
        self.compile_batches.store(0, Ordering::Relaxed);
    }

    pub fn reset_runtime_telemetry(&self) {
        self.reset_telemetry();
    }

    pub fn runtime_telemetry(&self) -> (u64, u64, u64) {
        (0, 0, self.batches())
    }

    pub fn code_size_stats(&self) -> CodeSizeStats {
        let rd = self.unit.read().unwrap();
        let Some(u) = rd.as_ref() else {
            return CodeSizeStats::default();
        };
        let compiled_blocks = u.pc_table.iter().filter(|&&w| w != u32::MAX).count();
        CodeSizeStats {
            total_bytes: u.code.len_bytes,
            hot_bytes: u.code.len_bytes,
            total_sbpf_slots: u.num_slots,
            compiled_blocks,
            batches: self.batches() as usize,
            ..CodeSizeStats::default()
        }
    }

    /// Execute natively on AArch64 hardware using the exact same `SbpfJitContext` and trampoline!
    ///
    /// # Safety
    /// `ctx` must hold valid host region pointers, `user_data`, and `trampoline`.
    pub unsafe fn run_with_text(
        &self,
        ctx: &mut SbpfJitContext,
        start_pc: usize,
        text: &[u8],
        lookup_syscall: &dyn Fn(u32) -> bool,
        trampoline: unsafe extern "C" fn(u64) -> u32,
    ) -> Result<SbpfExitCode, HardwareTrap> {
        ctx.trampoline_ptr = trampoline as usize as u64;
        let mut cur_pc = start_pc;
        let num_slots = text.len() / 8;

        loop {
            if cur_pc >= num_slots {
                ctx.next_pc = cur_pc as u64;
                ctx.exit_code = SbpfExitCode::ExecutionOverrun as u32;
                return Ok(SbpfExitCode::ExecutionOverrun);
            }

            // Acquire compiled unit (lazy-compile reachable CFG on first invoke or callx miss!)
            let unit_arc: Arc<Aarch64Unit> = {
                let rd = self.unit.read().unwrap();
                match rd.as_ref() {
                    Some(u) if cur_pc < u.pc_table.len() && u.pc_table[cur_pc] != u32::MAX => {
                        Arc::clone(u)
                    }
                    _ => {
                        drop(rd);
                        let mut wr = self.unit.write().unwrap();
                        let need_compile = match wr.as_ref() {
                            Some(u) if cur_pc < u.pc_table.len() && u.pc_table[cur_pc] != u32::MAX => {
                                false
                            }
                            _ => true,
                        };
                        if need_compile {
                            // If already had a compiled unit and hit an uncompiled `callx` target,
                            // preserve all previously compiled block leaders/roots + new `cur_pc`.
                            let upgrade_full = wr.is_some();
                            let roots = if let Some(prev) = wr.as_ref() {
                                let mut r: Vec<usize> = prev
                                    .pc_table
                                    .iter()
                                    .enumerate()
                                    .filter_map(|(i, &w)| (w != u32::MAX).then_some(i))
                                    .collect();
                                if !r.contains(&self.entry_pc) {
                                    r.push(self.entry_pc);
                                }
                                if !r.contains(&cur_pc) {
                                    r.push(cur_pc);
                                }
                                r
                            } else {
                                vec![cur_pc]
                            };
                            let u = compile_aarch64_unit(
                                self.cfg,
                                text,
                                &roots,
                                upgrade_full || !self.lazy,
                                lookup_syscall,
                            )
                            .map_err(|_| HardwareTrap::UndefinedOpcode(cur_pc))?;
                            self.compile_batches.fetch_add(1, Ordering::Relaxed);
                            *wr = Some(Arc::new(u));
                        }
                        Arc::clone(wr.as_ref().unwrap())
                    }
                }
            };

            let start_word = unit_arc.pc_table[cur_pc];
            if start_word == u32::MAX {
                ctx.next_pc = cur_pc as u64;
                ctx.exit_code = SbpfExitCode::CallOutsideTextSegment as u32;
                return Ok(SbpfExitCode::CallOutsideTextSegment);
            }

            ctx.num_slots = unit_arc.num_slots as u64;
            // Sync unified 5-slot `flat_regions` from `fixed_regions[0..4]` + `tlb[0]` (MM_INPUT_START)
            ctx.flat_regions[0] = ctx.fixed_regions[0];
            ctx.flat_regions[1] = ctx.fixed_regions[1];
            ctx.flat_regions[2] = ctx.fixed_regions[2];
            ctx.flat_regions[3] = ctx.fixed_regions[3];
            ctx.flat_regions[4] = if ctx.tlb[0].vaddr == 0x4_0000_0000 {
                ctx.tlb[0]
            } else {
                crate::sbpf_jit::TlbEntry::default()
            };
            let entry_fn: unsafe extern "C" fn(*mut SbpfJitContext, u64, u64, *const u32) =
                core::mem::transmute(unit_arc.code.base_addr());
            entry_fn(
                ctx as *mut SbpfJitContext,
                start_word as u64,
                unit_arc.code.base_addr(),
                unit_arc.pc_table.as_ptr(),
            );

            let ec = SbpfExitCode::from_u32(ctx.exit_code);
            match ec {
                SbpfExitCode::Continue => {
                    // Lazy `callx` hit an uncompiled target: frame is already pushed, `ctx.next_pc` = target slot!
                    cur_pc = ctx.next_pc as usize;
                    continue;
                }
                SbpfExitCode::ResolveMemFault => {
                    let ret_word = ctx.next_pc as u32;
                    if let Ok(idx) = unit_arc
                        .mem_fault_sites
                        .binary_search_by_key(&ret_word, |s| s.0)
                    {
                        let (_, fault_pc, cu_refund) = unit_arc.mem_fault_sites[idx];
                        ctx.cu_remaining += cu_refund as i64;
                        ctx.next_pc = fault_pc as u64;
                    }
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return Ok(SbpfExitCode::AccessViolation);
                }
                SbpfExitCode::ExactStepOoc => {
                    // Execute the final `< block_ic` instructions 1-by-1 for bit-exact OOC PC & CU!
                    return Ok(exec_exact_ooc_steps(
                        self.cfg,
                        ctx,
                        ctx.next_pc as usize,
                        text,
                        lookup_syscall,
                        trampoline,
                    ));
                }
                other => return Ok(other),
            }
        }
    }
}

// ============================================================================
// Basic-block CFG discovery & single-pass AArch64 compilation
// ============================================================================

fn discover_blocks(
    ver: Version,
    text: &[u8],
    roots: &[usize],
    full_program: bool,
) -> (Vec<usize>, Vec<bool>) {
    let num_slots = text.len() / 8;
    let mut is_leader = vec![false; num_slots];
    let mut visited = vec![false; num_slots];
    let mut work: VecDeque<usize> = VecDeque::new();

    if full_program {
        // Seed entry + linear scan to find all function entries & jump/call targets
        let mut pc = 0usize;
        if num_slots > 0 {
            is_leader[0] = true;
        }
        for &r in roots {
            if r < num_slots {
                is_leader[r] = true;
            }
        }
        while pc < num_slots {
            match decode_at(ver, text, pc) {
                Ok(insn) => {
                    let next = pc + insn.slots();
                    match insn {
                        Insn::Ja { off } => {
                            let t = (pc as isize) + 1 + (off as isize);
                            if t >= 0 && (t as usize) < num_slots {
                                is_leader[t as usize] = true;
                            }
                            if next < num_slots {
                                is_leader[next] = true;
                            }
                        }
                        Insn::Jcc64Imm { off, .. }
                        | Insn::Jcc64Reg { off, .. }
                        | Insn::Jcc32Imm { off, .. }
                        | Insn::Jcc32Reg { off, .. } => {
                            let t = (pc as isize) + 1 + (off as isize);
                            if t >= 0 && (t as usize) < num_slots {
                                is_leader[t as usize] = true;
                            }
                            if next < num_slots {
                                is_leader[next] = true;
                            }
                        }
                        Insn::CallImm { target_pc } => {
                            if target_pc < num_slots {
                                is_leader[target_pc] = true;
                            }
                            if next < num_slots {
                                is_leader[next] = true;
                            }
                        }
                        Insn::CallSyscall { .. } | Insn::CallReg { .. } | Insn::Exit => {
                            if next < num_slots {
                                is_leader[next] = true;
                            }
                        }
                        _ => {}
                    }
                    pc = next;
                }
                Err(_) => {
                    pc += 1;
                    if pc < num_slots {
                        is_leader[pc] = true;
                    }
                }
            }
        }
        let leaders: Vec<usize> = (0..num_slots).filter(|&i| is_leader[i]).collect();
        return (leaders, is_leader);
    }

    // Lazy reachable CFG discovery from `roots`
    for &r in roots {
        if r < num_slots && !is_leader[r] {
            is_leader[r] = true;
            work.push_back(r);
        }
    }
    while let Some(mut pc) = work.pop_front() {
        while pc < num_slots && !visited[pc] {
            visited[pc] = true;
            let Ok(insn) = decode_at(ver, text, pc) else {
                break;
            };
            let next = pc + insn.slots();
            match insn {
                Insn::Ja { off } => {
                    let t = (pc as isize) + 1 + (off as isize);
                    if t >= 0 && (t as usize) < num_slots {
                        let tu = t as usize;
                        is_leader[tu] = true;
                        if !visited[tu] {
                            work.push_back(tu);
                        }
                    }
                    break;
                }
                Insn::Jcc64Imm { off, .. }
                | Insn::Jcc64Reg { off, .. }
                | Insn::Jcc32Imm { off, .. }
                | Insn::Jcc32Reg { off, .. } => {
                    let t = (pc as isize) + 1 + (off as isize);
                    if t >= 0 && (t as usize) < num_slots {
                        let tu = t as usize;
                        is_leader[tu] = true;
                        if !visited[tu] {
                            work.push_back(tu);
                        }
                    }
                    if next < num_slots {
                        is_leader[next] = true;
                        if !visited[next] {
                            work.push_back(next);
                        }
                    }
                    break;
                }
                Insn::CallImm { target_pc } => {
                    if target_pc < num_slots {
                        is_leader[target_pc] = true;
                        if !visited[target_pc] {
                            work.push_back(target_pc);
                        }
                    }
                    if next < num_slots {
                        is_leader[next] = true;
                        if !visited[next] {
                            work.push_back(next);
                        }
                    }
                    break;
                }
                Insn::CallSyscall { .. } | Insn::CallReg { .. } => {
                    if next < num_slots {
                        is_leader[next] = true;
                        if !visited[next] {
                            work.push_back(next);
                        }
                    }
                    break;
                }
                Insn::Exit => break,
                _ => {
                    pc = next;
                }
            }
        }
    }
    let leaders: Vec<usize> = (0..num_slots).filter(|&i| is_leader[i]).collect();
    (leaders, is_leader)
}

#[cfg(test)]
pub(crate) struct Aarch64ValidationSnapshot {
    pub words: Vec<u32>,
    pub pc_table: Vec<u32>,
    pub mem_fault_sites: Vec<(u32, u32, u32)>,
    pub common_exit_word: usize,
    pub return_ok_word: usize,
    pub helper_syscall_word: usize,
    pub helper_resolve_mem_word: usize,
    pub helper_addr_table: [usize; 8],
    pub blocks_start_word: usize,
}

fn compile_aarch64_unit(
    cfg: SbpfCompileConfig,
    text: &[u8],
    roots: &[usize],
    full_program: bool,
    lookup_syscall: &dyn Fn(u32) -> bool,
) -> Result<Aarch64Unit, &'static str> {
    let (unit, _) = compile_aarch64_unit_inner(cfg, text, roots, full_program, lookup_syscall)?;
    Ok(unit)
}

#[cfg(test)]
pub(crate) fn compile_aarch64_for_validation_test(
    cfg: SbpfCompileConfig,
    text: &[u8],
    roots: &[usize],
    full_program: bool,
) -> Result<Aarch64ValidationSnapshot, &'static str> {
    let (_, snap) = compile_aarch64_unit_inner(cfg, text, roots, full_program, &|_| true)?;
    Ok(snap)
}

#[cfg(test)]
type InnerCompileResult = Result<(Aarch64Unit, Aarch64ValidationSnapshot), &'static str>;
#[cfg(not(test))]
type InnerCompileResult = Result<(Aarch64Unit, ()), &'static str>;

fn compile_aarch64_unit_inner(
    cfg: SbpfCompileConfig,
    text: &[u8],
    roots: &[usize],
    full_program: bool,
    lookup_syscall: &dyn Fn(u32) -> bool,
) -> InnerCompileResult {
    let ver = cfg.version;
    let num_slots = text.len() / 8;
    let (leaders, is_leader) = discover_blocks(ver, text, roots, full_program);
    let mut e = Emitter::new(leaders.len() * 24 + 256);
    let mut pc_table = vec![u32::MAX; num_slots];

    // ========================================================================
    // 0. Entry prologue at word 0:
    //    args: x0 = ctx_ptr, x1 = start_word_off, x2 = code_base, x3 = pc_table
    // ========================================================================
    e.emit(enc_stp64_pre(X_FP, X_LR, X_SP, -96));
    e.emit(enc_stp64_off(19, 20, X_SP, 16));
    e.emit(enc_stp64_off(21, 22, X_SP, 32));
    e.emit(enc_stp64_off(23, 24, X_SP, 48));
    e.emit(enc_stp64_off(25, 26, X_SP, 64));
    e.emit(enc_stp64_off(27, 28, X_SP, 80));

    e.emit(enc_orr64_reg(X_CTX, XZR, X0));
    e.emit(enc_orr64_reg(X_CODE_BASE, XZR, X2));
    e.emit(enc_orr64_reg(X_PC_TABLE, XZR, X3));
    // Load cu_remaining, call_depth, r0..r10, stack_bias
    e.emit(enc_ldr_uoff(MemWidth::B8, X_CU, X_CTX, OFF_CU));
    e.emit(enc_ldr_uoff(MemWidth::B4, X_DEPTH, X_CTX, OFF_CALL_DEPTH));
    for r in 0u8..=10 {
        e.emit(enc_ldr_uoff(
            MemWidth::B8,
            map_sbpf_reg(r),
            X_CTX,
            OFF_REGS + (r as u32) * 8,
        ));
    }
    e.emit(enc_ldr_uoff(MemWidth::B8, X15, X_CTX, OFF_STACK_BIAS));
    e.emit(enc_ldr_uoff(MemWidth::B8, X17, X_CTX, OFF_FIXED_REGIONS + 80)); // fixed_regions[2].write_len
    e.emit_add_u32(X8, X_CTX, OFF_FLAT_REGIONS);
    // Jump to `code_base + (start_word_off << 2)`
    e.emit(enc_add64_reg(X0, X_CODE_BASE, X1, 2));
    e.emit(enc_br(X0));

    // ========================================================================
    // 1. Common exit epilogue: expects `ctx.exit_code` (and `ctx.next_pc` if needed) already set
    // ========================================================================
    let common_exit_word = e.pos();
    e.emit(enc_str_uoff(MemWidth::B8, X_CU, X_CTX, OFF_CU));
    e.emit(enc_str_uoff(MemWidth::B4, X_DEPTH, X_CTX, OFF_CALL_DEPTH));
    for r in 0u8..=10 {
        e.emit(enc_str_uoff(
            MemWidth::B8,
            map_sbpf_reg(r),
            X_CTX,
            OFF_REGS + (r as u32) * 8,
        ));
    }
    e.emit(enc_ldp64_off(27, 28, X_SP, 80));
    e.emit(enc_ldp64_off(25, 26, X_SP, 64));
    e.emit(enc_ldp64_off(23, 24, X_SP, 48));
    e.emit(enc_ldp64_off(21, 22, X_SP, 32));
    e.emit(enc_ldp64_off(19, 20, X_SP, 16));
    e.emit(enc_ldp64_post(X_FP, X_LR, X_SP, 96));
    e.emit(enc_ret());

    // Quick `return Ok` landing pad
    let return_ok_word = e.pos();
    e.emit(enc_str_uoff(MemWidth::B4, XZR, X_CTX, OFF_EXIT_CODE));
    e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));

    // ========================================================================
    // 2. Shared Syscall helper (called via `BL`):
    //    Caller already wrote `ctx.syscall_or_op = hash`, `ctx.cb_kind = CB_KIND_SYSCALL`,
    //    `ctx.next_pc = pc`. Preserves X_LR in X16 (actually stack-saved!).
    //    On rc != 0: jumps directly to `common_exit_word`!
    // ========================================================================
    let helper_syscall_word = e.pos();
    e.emit(enc_stp64_pre(X_LR, XZR, X_SP, -16));
    // Save caller-saved sBPF r0..r5, r10, cu_remaining into ctx
    e.emit(enc_str_uoff(MemWidth::B8, X_CU, X_CTX, OFF_CU));
    for r in 0u8..=5 {
        e.emit(enc_str_uoff(
            MemWidth::B8,
            map_sbpf_reg(r),
            X_CTX,
            OFF_REGS + (r as u32) * 8,
        ));
    }
    e.emit(enc_str_uoff(MemWidth::B8, map_sbpf_reg(10), X_CTX, OFF_REGS + 80));
    // Call `trampoline(ctx_ptr)`
    e.emit(enc_ldr_uoff(MemWidth::B8, X16, X_CTX, OFF_TRAMPOLINE_PTR));
    e.emit(enc_orr64_reg(X0, XZR, X_CTX));
    e.emit(enc_blr(X16));
    // Reload cu_remaining, r0..r5 (syscalls only modify r0 & cu_remaining, reload r0..r5 + stack_bias!)
    e.emit(enc_ldr_uoff(MemWidth::B8, X_CU, X_CTX, OFF_CU));
    for r in 0u8..=5 {
        e.emit(enc_ldr_uoff(
            MemWidth::B8,
            map_sbpf_reg(r),
            X_CTX,
            OFF_REGS + (r as u32) * 8,
        ));
    }
    e.emit(enc_ldr_uoff(MemWidth::B8, X15, X_CTX, OFF_STACK_BIAS));
    e.emit(enc_ldr_uoff(MemWidth::B8, X17, X_CTX, OFF_FIXED_REGIONS + 80));
    emit_sync_flat_regions(&mut e);
    e.emit(enc_ldp64_post(X_LR, XZR, X_SP, 16));
    // If rc (w0) != 0 -> exit via common_exit (ctx.exit_code already set by trampoline)
    let cbz_ok = e.pos();
    e.emit(0); // patched below
    e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
    let ret_pos = e.pos();
    e.words[cbz_ok] = enc_cbz32(X0, (ret_pos - cbz_ok) as i32);
    e.emit(enc_ret());

    // ========================================================================
    // 3. Shared Slow Memory Resolver helper (tail-called via `B` from `helper_addr_*`):
    //    Inputs:
    //      X0 = guest virtual address `va`
    //      X1 = packed `(is_store << 8) | width`
    //      X_LR = return address of the `BL helper_addr_*` callsite!
    //    Outputs (on success):
    //      X1 = resolved host pointer (ready for direct LDR/STR!)
    //      Preserves all sBPF regs `r0..r10` (`x9..x14`, `x21..x25`), `x15`, `x17`, `x19..x20`, `x26..x28`!
    //    On failure (AccessViolation):
    //      Sets `ctx.next_pc = (X_LR - X_CODE_BASE) >> 2` (exact `bl_ret_word`),
    //      `ctx.exit_code = ResolveMemFault`, jumps directly to `common_exit_word`!
    // ========================================================================
    let helper_resolve_mem_word = e.pos();
    // First check L2 `small_tlb[((va >> 7) ^ (va >> 13)) & 63]` inline (fast CoW hit!)
    // Preserves X6, X7, X8 across BOTH L2 hits and cold misses!
    e.emit(enc_ubfm64(X3, X0, 7, 63)); // X3 = va >> 7
    e.emit(enc_eor64_lsr(X3, X3, X0, 13)); // X3 ^= va >> 13
    e.emit(enc_movz64(X4, 63, 0));
    e.emit(enc_and64_reg(X3, X3, X4));
    e.emit_add_u32(X4, X_CTX, OFF_SMALL_TLB);
    e.emit(enc_add64_reg(X4, X4, X3, 5)); // &small_tlb[bucket]
    e.emit(enc_ldr_uoff(MemWidth::B8, X5, X4, 0)); // vaddr
    e.emit(enc_movz64(X2, 0x100, 0));
    e.emit(enc_ands64_reg(XZR, X1, X2));
    let br_is_load = e.pos();
    e.emit(0); // b.eq load_len
    e.emit(enc_ldr_uoff(MemWidth::B8, X2, X4, 16)); // write_len
    let br_got_len = e.pos();
    e.emit(0);
    let pos_load_len = e.pos();
    e.words[br_is_load] = enc_bcond(COND_EQ, (pos_load_len - br_is_load) as i32);
    e.emit(enc_ldr_uoff(MemWidth::B8, X2, X4, 8)); // read_len
    let pos_got_len = e.pos();
    e.words[br_got_len] = enc_b((pos_got_len - br_got_len) as i32);
    e.emit(enc_movz64(X16, 0xFF, 0));
    e.emit(enc_and64_reg(X16, X1, X16));
    e.emit(enc_subs64_reg(X2, X2, X16)); // X2 = len - width
    e.emit(enc_sub64_reg(X5, X0, X5)); // X5 = va - vaddr
    e.emit(enc_ccmp64_reg(X5, X2, 2, COND_HS));
    let br_l2_miss = e.pos();
    e.emit(0); // b.hi l2_miss
    // L2 HIT! X1 = host_ptr + (va - vaddr)
    e.emit(enc_ldr_uoff(MemWidth::B8, X1, X4, 24));
    e.emit(enc_add64_reg(X1, X1, X5, 0));
    e.emit(enc_ret());

    // L2 MISS -> call C trampoline with CB_KIND_RESOLVE_ADDR
    let pos_l2_miss = e.pos();
    e.words[br_l2_miss] = enc_bcond(COND_HI, (pos_l2_miss - br_l2_miss) as i32);
    // Save X_LR, X6, X7, and caller-saved sBPF regs x9..x14 on native stack!
    e.emit(enc_stp64_pre(X_LR, XZR, X_SP, -80));
    e.emit(enc_stp64_off(9, 10, X_SP, 16));
    e.emit(enc_stp64_off(11, 12, X_SP, 32));
    e.emit(enc_stp64_off(13, 14, X_SP, 48));
    e.emit(enc_stp64_off(6, 7, X_SP, 64));
    // Store cb_kind = CB_KIND_RESOLVE_ADDR, slow_mem_addr = X0, syscall_or_op = X1
    e.emit(enc_movz32(X3, CB_KIND_RESOLVE_ADDR as u16, 0));
    e.emit(enc_str_uoff(MemWidth::B4, X3, X_CTX, OFF_CB_KIND));
    e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_SLOW_MEM_ADDR));
    e.emit(enc_str_uoff(MemWidth::B8, X1, X_CTX, OFF_SYSCALL_OR_OP));
    e.emit(enc_ldr_uoff(MemWidth::B8, X16, X_CTX, OFF_TRAMPOLINE_PTR));
    e.emit(enc_orr64_reg(X0, XZR, X_CTX));
    e.emit(enc_blr(X16));
    // Restore X6, X7, X8, x9..x14, stack_bias x15, stack_len x17, X_LR + sync flat_regions[2..5]
    e.emit(enc_ldr_uoff(MemWidth::B8, X15, X_CTX, OFF_STACK_BIAS));
    e.emit(enc_ldr_uoff(MemWidth::B8, X17, X_CTX, OFF_FIXED_REGIONS + 80));
    emit_sync_flat_regions(&mut e);

    e.emit(enc_ldp64_off(6, 7, X_SP, 64));
    e.emit(enc_ldp64_off(13, 14, X_SP, 48));
    e.emit(enc_ldp64_off(11, 12, X_SP, 32));
    e.emit(enc_ldp64_off(9, 10, X_SP, 16));
    e.emit(enc_ldp64_post(X_LR, XZR, X_SP, 80));
    // Check rc (w0) == 0
    let br_res_fail = e.pos();
    e.emit(0); // cbnz w0, resolve_fail
    // Success! Load resolved host_ptr from ctx.slow_mem_val into X1 and return
    e.emit(enc_ldr_uoff(MemWidth::B8, X1, X_CTX, OFF_SLOW_MEM_VAL));
    e.emit(enc_ret());

    // Failure: store exact `bl_ret_word = (X_LR - X_CODE_BASE) >> 2` in `ctx.next_pc`, exit ResolveMemFault
    let pos_res_fail = e.pos();
    e.words[br_res_fail] = enc_cbnz32(X0, (pos_res_fail - br_res_fail) as i32);
    e.emit(enc_sub64_reg(X3, X_LR, X_CODE_BASE));
    e.emit(enc_ubfm64(X3, X3, 2, 63)); // >> 2
    e.emit(enc_str_uoff(MemWidth::B8, X3, X_CTX, OFF_NEXT_PC));
    e.emit(enc_movz32(X3, SbpfExitCode::ResolveMemFault as u16, 0));
    e.emit(enc_str_uoff(MemWidth::B4, X3, X_CTX, OFF_EXIT_CODE));
    e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));

    // ========================================================================
    // 3b. 8 tiny shared L1i-hot memory address resolvers (`helper_addr_table[is_store*4 + w_idx]`):
    //     Unified 5-slot direct table via `X8 = &ctx.flat_regions[0]` (zero `slot < 4` branch!).
    //     Input:  X0 = guest VA
    //     Output: X1 = host pointer (or tail-call to `helper_resolve_mem_word` on miss)
    //     Clobbers: X2, X3, X4, X5 (preserves X6, X7, X8!)
    // ========================================================================
    let mut helper_addr_table = [0usize; 8];
    let widths = [MemWidth::B1, MemWidth::B2, MemWidth::B4, MemWidth::B8];
    for is_store in 0usize..2 {
        for (wi, &w) in widths.iter().enumerate() {
            let width = w.bytes() as u32;
            helper_addr_table[is_store * 4 + wi] = e.pos();
            e.emit(enc_ubfm64(X2, X0, 32, 63)); // slot = va >> 32
            e.emit(enc_subs64_imm(XZR, X2, 5, false));
            let br_oob_slot = e.pos();
            e.emit(0); // b.hs .slow
            e.emit(enc_add64_reg(X3, X8, X2, 5)); // &flat_regions[slot]
            if is_store == 0 {
                e.emit(enc_ldp64_off(X4, X5, X3, 0)); // vaddr, read_len in 1 LDP!
            } else {
                e.emit(enc_ldr_uoff(MemWidth::B8, X4, X3, 0)); // vaddr
                e.emit(enc_ldr_uoff(MemWidth::B8, X5, X3, 16)); // write_len
            }
            e.emit(enc_sub64_reg(X4, X0, X4)); // off = va - vaddr
            let br_miss = if width == 1 {
                e.emit(enc_subs64_reg(XZR, X4, X5));
                let b = e.pos();
                e.emit(0); // b.hs .slow
                (b, COND_HS)
            } else {
                e.emit(enc_subs64_imm(X5, X5, width, false));
                e.emit(enc_ccmp64_reg(X4, X5, 2, COND_HS));
                let b = e.pos();
                e.emit(0); // b.hi .slow
                (b, COND_HI)
            };
            e.emit(enc_ldr_uoff(MemWidth::B8, X1, X3, 24)); // host_ptr
            e.emit(enc_add64_reg(X1, X1, X4, 0));
            e.emit(enc_ret());
            // Miss -> tail-call `helper_resolve_mem_word` (preserves caller's X_LR, X6, X7, X8!)
            let pos_slow = e.pos();
            e.words[br_oob_slot] = enc_bcond(COND_HS, (pos_slow - br_oob_slot) as i32);
            e.words[br_miss.0] = enc_bcond(br_miss.1, (pos_slow - br_miss.0) as i32);
            let op_bits = ((is_store as u32) << 8) | width;
            e.emit(enc_movz32(X1, op_bits as u16, 0));
            e.emit(enc_b(helper_resolve_mem_word as i32 - e.pos() as i32));
        }
    }

    // ========================================================================
    // 4. Emit every basic block!
    // ========================================================================
    let blocks_start_word = e.pos();
    let mut uncond_patches: Vec<(usize, usize)> = Vec::new(); // (word_idx, target_pc)
    let mut mem_fault_sites: Vec<(u32, u32, u32)> = Vec::new(); // (bl_ret_word, fault_pc, cu_refund)
    let need_sext = !ver.explicit_sign_ext();
    let swap_sub = ver.swap_sub_imm();
    let enable_pqr = ver.enable_pqr();
    let manual_stack = ver.manual_stack_frame_bump();
    let stack_frame_sz = cfg.stack_frame_size as u32;
    let max_depth_m1 = cfg.max_call_depth.saturating_sub(1) as u32;

    for (li, &b_start) in leaders.iter().enumerate() {
        let next_leader = leaders.get(li + 1).copied();
        // 19-bit `B.cond` is ±262144 words. Flush once the oldest stub is past
        // 128_000 so a following block cannot silently wrap the offset.
        let stubs_within_range = e.cold_stubs.first().map_or(true, |s| {
            e.pos().saturating_sub(s.first_branch_word()) <= COLD_STUB_BCOND_FLUSH_WORDS
        });
        let can_fallthrough_next = e.cold_stubs.len() < 800 && stubs_within_range;
        // Measure block instructions
        let mut b_insns: Vec<(usize, Insn)> = Vec::new();
        let mut pc = b_start;
        let mut decode_err_pc: Option<usize> = None;
        while pc < num_slots {
            if pc != b_start && is_leader[pc] {
                break;
            }
            match decode_at(ver, text, pc) {
                Ok(insn) => {
                    let is_term = insn.is_block_terminator();
                    let slots = insn.slots();
                    b_insns.push((pc, insn));
                    pc += slots;
                    if is_term {
                        break;
                    }
                }
                Err(_) => {
                    decode_err_pc = Some(pc);
                    break;
                }
            }
        }

        let block_word = e.pos();
        pc_table[b_start] = block_word as u32;

        if b_insns.is_empty() {
            // Invalid opcode right at block leader
            let err_pc = decode_err_pc.unwrap_or(b_start);
            e.emit_mov_imm64(X0, err_pc as u64);
            e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
            e.emit(enc_movz32(X0, SbpfExitCode::InvalidInstruction as u16, 0));
            e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
            e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
            continue;
        }

        // Exact block CU metering: `cu_remaining -= block_ic; if < 0 -> exact_ooc_stub`
        let block_ic = b_insns.len() as u32;
        if block_ic < 4096 {
            e.emit(enc_subs64_imm(X_CU, X_CU, block_ic, false));
        } else {
            e.emit_mov_imm64(X0, block_ic as u64);
            e.emit(enc_subs64_reg(X_CU, X_CU, X0));
        }
        let ooc_br = e.pos();
        e.emit(0); // patched to OOC cold stub
        e.cold_stubs.push(ColdStub::OocBlock {
            branch_word: ooc_br,
            start_pc: b_start,
            ic: block_ic,
        });

        let mut terminated = false;
        // Block-local coalesced base caches:
        // - `r10_cache`: `(min_off, max_end)` verified in `[MM_STACK_START .. MM_STACK_START + X17)` with `X6 = host_ptr(r10 + min_off)`.
        // - `load_cache`: `(base_sbpf_reg, min_off, max_end)` verified in `flat_regions[slot]` with `X7 = host_ptr(base + min_off)`.
        let mut r10_cache: Option<(i32, i32)> = None;
        let mut load_cache: Option<(u8, i32, i32)> = None;

        for (step_idx, &(ipc, insn)) in b_insns.iter().enumerate() {
            // A single straight-line block pushes its own `OocBlock` `B.LT` before this
            // loop, when the stub list was empty, so the block-start gate never sees it.
            // Flush at an instruction boundary (never between a helper `BL` and its
            // guest `LDR`/`STR`) once that forward `B.cond` would pass 128_000 words.
            if cold_stub_bcond_needs_flush(&e) {
                flush_cold_stubs_with_skip(&mut e, common_exit_word)?;
            }
            let cu_refund = block_ic - (step_idx as u32 + 1);
            let cu_refund_before = block_ic - (step_idx as u32);
            // Helper to check if a memory op can use an already-verified base register cache,
            // or establish a new coalesced span if >= 2 accesses share the base in this block.
            match insn {
                Insn::Lddw { dst, imm } => {
                    e.emit_mov_imm64(map_sbpf_reg(dst), imm);
                }
                Insn::Alu64Imm { op, dst, imm } => {
                    let rd = map_sbpf_reg(dst);
                    let imm64 = imm as i64 as u64;
                    match op {
                        AluOp::Add => {
                            if imm >= 0 && (imm as u32) < 4096 {
                                if imm != 0 {
                                    e.emit(enc_add64_imm(rd, rd, imm as u32, false));
                                }
                            } else if imm < 0 && imm > -4096 {
                                e.emit(enc_sub64_imm(rd, rd, (-imm) as u32, false));
                            } else {
                                e.emit_mov_imm64(X0, imm64);
                                e.emit(enc_add64_reg(rd, rd, X0, 0));
                            }
                        }
                        AluOp::Sub => {
                            if swap_sub {
                                e.emit_mov_imm64(X0, imm64);
                                e.emit(enc_sub64_reg(rd, X0, rd));
                            } else if imm >= 0 && (imm as u32) < 4096 {
                                if imm != 0 {
                                    e.emit(enc_sub64_imm(rd, rd, imm as u32, false));
                                }
                            } else if imm < 0 && imm > -4096 {
                                e.emit(enc_add64_imm(rd, rd, (-imm) as u32, false));
                            } else {
                                e.emit_mov_imm64(X0, imm64);
                                e.emit(enc_sub64_reg(rd, rd, X0));
                            }
                        }
                        AluOp::Mul => {
                            e.emit_mov_imm64(X0, imm64);
                            e.emit(enc_mul64(rd, rd, X0));
                        }
                        AluOp::Div => {
                            if imm == 0 {
                                let br = e.pos();
                                e.emit(0);
                                e.cold_stubs.push(ColdStub::Trap {
                                    branch_word: br,
                                    is_uncond: true,
                                    fault_pc: ipc,
                                    cu_refund,
                                    code: SbpfExitCode::DivideByZero,
                                });
                            } else {
                                let d = if enable_pqr { imm as u32 as u64 } else { imm64 };
                                e.emit_mov_imm64(X0, d);
                                e.emit(enc_udiv64(rd, rd, X0));
                            }
                        }
                        AluOp::Mod => {
                            if imm == 0 {
                                let br = e.pos();
                                e.emit(0);
                                e.cold_stubs.push(ColdStub::Trap {
                                    branch_word: br,
                                    is_uncond: true,
                                    fault_pc: ipc,
                                    cu_refund,
                                    code: SbpfExitCode::DivideByZero,
                                });
                            } else {
                                let d = if enable_pqr { imm as u32 as u64 } else { imm64 };
                                e.emit_mov_imm64(X0, d);
                                e.emit(enc_udiv64(X1, rd, X0));
                                e.emit(enc_msub64(rd, X1, X0, rd));
                            }
                        }
                        AluOp::Sdiv | AluOp::Smod => {
                            if imm == 0 {
                                let br = e.pos();
                                e.emit(0);
                                e.cold_stubs.push(ColdStub::Trap {
                                    branch_word: br,
                                    is_uncond: true,
                                    fault_pc: ipc,
                                    cu_refund,
                                    code: SbpfExitCode::DivideByZero,
                                });
                            } else {
                                if imm == -1 {
                                    e.emit_mov_imm64(X1, i64::MIN as u64);
                                    e.emit(enc_subs64_reg(XZR, rd, X1));
                                    let br = e.pos();
                                    e.emit(0);
                                    e.cold_stubs.push(ColdStub::Trap {
                                        branch_word: br,
                                        is_uncond: false,
                                        fault_pc: ipc,
                                        cu_refund,
                                        code: SbpfExitCode::DivideOverflow,
                                    });
                                }
                                e.emit_mov_imm64(X0, imm64);
                                if op == AluOp::Sdiv {
                                    e.emit(enc_sdiv64(rd, rd, X0));
                                } else {
                                    e.emit(enc_sdiv64(X1, rd, X0));
                                    e.emit(enc_msub64(rd, X1, X0, rd));
                                }
                            }
                        }
                        AluOp::Uhmul => {
                            e.emit_mov_imm64(X0, imm as u32 as u64);
                            e.emit(enc_umulh(rd, rd, X0));
                        }
                        AluOp::Shmul => {
                            e.emit_mov_imm64(X0, imm64);
                            e.emit(enc_smulh(rd, rd, X0));
                        }
                        AluOp::Hor64 => {
                            e.emit_mov_imm64(X0, (imm as u32 as u64) << 32);
                            e.emit(enc_orr64_reg(rd, rd, X0));
                        }
                        AluOp::Or => {
                            e.emit_mov_imm64(X0, imm64);
                            e.emit(enc_orr64_reg(rd, rd, X0));
                        }
                        AluOp::And => {
                            e.emit_mov_imm64(X0, imm64);
                            e.emit(enc_and64_reg(rd, rd, X0));
                        }
                        AluOp::Xor => {
                            e.emit_mov_imm64(X0, imm64);
                            e.emit(enc_eor64_reg(rd, rd, X0));
                        }
                        AluOp::Mov => {
                            e.emit_mov_imm64(rd, imm64);
                        }
                        AluOp::Neg => {
                            e.emit(enc_sub64_reg(rd, XZR, rd));
                        }
                        AluOp::Lsh => {
                            let sh = (imm as u32) & 63;
                            if sh != 0 {
                                e.emit(enc_ubfm64(rd, rd, 64 - sh, 63 - sh));
                            }
                        }
                        AluOp::Rsh => {
                            let sh = (imm as u32) & 63;
                            if sh != 0 {
                                e.emit(enc_ubfm64(rd, rd, sh, 63));
                            }
                        }
                        AluOp::Arsh => {
                            let sh = (imm as u32) & 63;
                            if sh != 0 {
                                e.emit(enc_sbfm64(rd, rd, sh, 63));
                            }
                        }
                    }
                }
                Insn::Alu64Reg { op, dst, src } => {
                    let rd = map_sbpf_reg(dst);
                    let rs = map_sbpf_reg(src);
                    match op {
                        AluOp::Add => e.emit(enc_add64_reg(rd, rd, rs, 0)),
                        AluOp::Sub => e.emit(enc_sub64_reg(rd, rd, rs)),
                        AluOp::Mul => e.emit(enc_mul64(rd, rd, rs)),
                        AluOp::Or => e.emit(enc_orr64_reg(rd, rd, rs)),
                        AluOp::And => e.emit(enc_and64_reg(rd, rd, rs)),
                        AluOp::Xor => e.emit(enc_eor64_reg(rd, rd, rs)),
                        AluOp::Mov => {
                            if rd != rs {
                                e.emit(enc_orr64_reg(rd, XZR, rs));
                            }
                        }
                        AluOp::Lsh => e.emit(enc_lslv64(rd, rd, rs)),
                        AluOp::Rsh => e.emit(enc_lsrv64(rd, rd, rs)),
                        AluOp::Arsh => e.emit(enc_asrv64(rd, rd, rs)),
                        AluOp::Uhmul => e.emit(enc_umulh(rd, rd, rs)),
                        AluOp::Shmul => e.emit(enc_smulh(rd, rd, rs)),
                        AluOp::Div | AluOp::Mod => {
                            e.emit(enc_subs64_imm(XZR, rs, 0, false));
                            let br = e.pos();
                            e.emit(0);
                            e.cold_stubs.push(ColdStub::Trap {
                                branch_word: br,
                                is_uncond: false,
                                fault_pc: ipc,
                                cu_refund,
                                code: SbpfExitCode::DivideByZero,
                            });
                            if op == AluOp::Div {
                                e.emit(enc_udiv64(rd, rd, rs));
                            } else {
                                e.emit(enc_udiv64(X0, rd, rs));
                                e.emit(enc_msub64(rd, X0, rs, rd));
                            }
                        }
                        AluOp::Sdiv | AluOp::Smod => {
                            e.emit(enc_subs64_imm(XZR, rs, 0, false));
                            let br0 = e.pos();
                            e.emit(0);
                            e.cold_stubs.push(ColdStub::Trap {
                                branch_word: br0,
                                is_uncond: false,
                                fault_pc: ipc,
                                cu_refund,
                                code: SbpfExitCode::DivideByZero,
                            });
                            // Check rs == -1 && rd == i64::MIN
                            e.emit(enc_movn64(X0, 0, 0)); // -1
                            e.emit(enc_subs64_reg(XZR, rs, X0));
                            let skip_ov = e.pos();
                            e.emit(0); // b.ne skip_ov
                            e.emit_mov_imm64(X1, i64::MIN as u64);
                            e.emit(enc_subs64_reg(XZR, rd, X1));
                            let br_ov = e.pos();
                            e.emit(0);
                            e.cold_stubs.push(ColdStub::Trap {
                                branch_word: br_ov,
                                is_uncond: false,
                                fault_pc: ipc,
                                cu_refund,
                                code: SbpfExitCode::DivideOverflow,
                            });
                            let after_ov = e.pos();
                            e.words[skip_ov] = enc_bcond(COND_NE, (after_ov - skip_ov) as i32);
                            if op == AluOp::Sdiv {
                                e.emit(enc_sdiv64(rd, rd, rs));
                            } else {
                                e.emit(enc_sdiv64(X0, rd, rs));
                                e.emit(enc_msub64(rd, X0, rs, rd));
                            }
                        }
                        AluOp::Neg | AluOp::Hor64 => {}
                    }
                }
                Insn::Alu32Imm { op, dst, imm } => {
                    let rd = map_sbpf_reg(dst);
                    let imm_u = imm as u32;
                    match op {
                        AluOp::Add => {
                            if imm >= 0 && imm_u < 4096 {
                                e.emit(enc_add32_imm(rd, rd, imm_u));
                            } else if imm < 0 && imm > -4096 {
                                e.emit(enc_sub32_imm(rd, rd, (-imm) as u32));
                            } else {
                                e.emit_mov_imm32(X0, imm_u);
                                e.emit(enc_add32_reg(rd, rd, X0));
                            }
                            if need_sext {
                                e.emit(enc_sxtw(rd, rd));
                            }
                        }
                        AluOp::Sub => {
                            if swap_sub {
                                e.emit_mov_imm32(X0, imm_u);
                                e.emit(enc_sub32_reg(rd, X0, rd));
                            } else if imm >= 0 && imm_u < 4096 {
                                e.emit(enc_sub32_imm(rd, rd, imm_u));
                            } else if imm < 0 && imm > -4096 {
                                e.emit(enc_add32_imm(rd, rd, (-imm) as u32));
                            } else {
                                e.emit_mov_imm32(X0, imm_u);
                                e.emit(enc_sub32_reg(rd, rd, X0));
                            }
                            if need_sext {
                                e.emit(enc_sxtw(rd, rd));
                            }
                        }
                        AluOp::Mul => {
                            e.emit_mov_imm32(X0, imm_u);
                            e.emit(enc_mul32(rd, rd, X0));
                            if !enable_pqr && need_sext {
                                e.emit(enc_sxtw(rd, rd));
                            }
                        }
                        AluOp::Div => {
                            if imm == 0 {
                                let br = e.pos();
                                e.emit(0);
                                e.cold_stubs.push(ColdStub::Trap {
                                    branch_word: br,
                                    is_uncond: true,
                                    fault_pc: ipc,
                                    cu_refund,
                                    code: SbpfExitCode::DivideByZero,
                                });
                            } else {
                                e.emit_mov_imm32(X0, imm_u);
                                e.emit(enc_udiv32(rd, rd, X0));
                            }
                        }
                        AluOp::Mod => {
                            if imm == 0 {
                                let br = e.pos();
                                e.emit(0);
                                e.cold_stubs.push(ColdStub::Trap {
                                    branch_word: br,
                                    is_uncond: true,
                                    fault_pc: ipc,
                                    cu_refund,
                                    code: SbpfExitCode::DivideByZero,
                                });
                            } else {
                                e.emit_mov_imm32(X0, imm_u);
                                e.emit(enc_udiv32(X1, rd, X0));
                                e.emit(enc_msub32(rd, X1, X0, rd));
                            }
                        }
                        AluOp::Sdiv | AluOp::Smod => {
                            if imm == 0 {
                                let br = e.pos();
                                e.emit(0);
                                e.cold_stubs.push(ColdStub::Trap {
                                    branch_word: br,
                                    is_uncond: true,
                                    fault_pc: ipc,
                                    cu_refund,
                                    code: SbpfExitCode::DivideByZero,
                                });
                            } else {
                                if imm == -1 {
                                    e.emit_mov_imm32(X1, i32::MIN as u32);
                                    e.emit(enc_subs32_reg(XZR, rd, X1));
                                    let br = e.pos();
                                    e.emit(0);
                                    e.cold_stubs.push(ColdStub::Trap {
                                        branch_word: br,
                                        is_uncond: false,
                                        fault_pc: ipc,
                                        cu_refund,
                                        code: SbpfExitCode::DivideOverflow,
                                    });
                                }
                                e.emit_mov_imm32(X0, imm_u);
                                if op == AluOp::Sdiv {
                                    e.emit(enc_sdiv32(rd, rd, X0));
                                } else {
                                    e.emit(enc_sdiv32(X1, rd, X0));
                                    e.emit(enc_msub32(rd, X1, X0, rd));
                                }
                            }
                        }
                        AluOp::Or => {
                            e.emit_mov_imm32(X0, imm_u);
                            e.emit(enc_orr32_reg(rd, rd, X0));
                        }
                        AluOp::And => {
                            e.emit_mov_imm32(X0, imm_u);
                            e.emit(enc_and32_reg(rd, rd, X0));
                        }
                        AluOp::Xor => {
                            e.emit_mov_imm32(X0, imm_u);
                            e.emit(enc_eor32_reg(rd, rd, X0));
                        }
                        AluOp::Mov => {
                            e.emit_mov_imm32(rd, imm_u);
                        }
                        AluOp::Neg => {
                            e.emit(enc_sub32_reg(rd, XZR, rd));
                        }
                        AluOp::Lsh => {
                            let sh = imm_u & 31;
                            if sh == 0 {
                                e.emit(enc_orr32_reg(rd, XZR, rd));
                            } else {
                                e.emit(enc_ubfm32(rd, rd, 32 - sh, 31 - sh));
                            }
                        }
                        AluOp::Rsh => {
                            let sh = imm_u & 31;
                            if sh == 0 {
                                e.emit(enc_orr32_reg(rd, XZR, rd));
                            } else {
                                e.emit(enc_ubfm32(rd, rd, sh, 31));
                            }
                        }
                        AluOp::Arsh => {
                            let sh = imm_u & 31;
                            if sh == 0 {
                                e.emit(enc_orr32_reg(rd, XZR, rd));
                            } else {
                                e.emit(enc_sbfm32(rd, rd, sh, 31));
                            }
                        }
                        AluOp::Uhmul | AluOp::Shmul | AluOp::Hor64 => {}
                    }
                }
                Insn::Alu32Reg { op, dst, src } => {
                    let rd = map_sbpf_reg(dst);
                    let rs = map_sbpf_reg(src);
                    match op {
                        AluOp::Add => {
                            e.emit(enc_add32_reg(rd, rd, rs));
                            if need_sext {
                                e.emit(enc_sxtw(rd, rd));
                            }
                        }
                        AluOp::Sub => {
                            e.emit(enc_sub32_reg(rd, rd, rs));
                            if need_sext {
                                e.emit(enc_sxtw(rd, rd));
                            }
                        }
                        AluOp::Mul => {
                            e.emit(enc_mul32(rd, rd, rs));
                            if !enable_pqr && need_sext {
                                e.emit(enc_sxtw(rd, rd));
                            }
                        }
                        AluOp::Or => e.emit(enc_orr32_reg(rd, rd, rs)),
                        AluOp::And => e.emit(enc_and32_reg(rd, rd, rs)),
                        AluOp::Xor => e.emit(enc_eor32_reg(rd, rd, rs)),
                        AluOp::Mov => {
                            if ver.explicit_sign_ext() {
                                e.emit(enc_sxtw(rd, rs));
                            } else {
                                e.emit(enc_orr32_reg(rd, XZR, rs));
                            }
                        }
                        AluOp::Lsh => e.emit(enc_lslv32(rd, rd, rs)),
                        AluOp::Rsh => e.emit(enc_lsrv32(rd, rd, rs)),
                        AluOp::Arsh => e.emit(enc_asrv32(rd, rd, rs)),
                        AluOp::Div | AluOp::Mod => {
                            e.emit(enc_subs32_imm(XZR, rs, 0));
                            let br = e.pos();
                            e.emit(0);
                            e.cold_stubs.push(ColdStub::Trap {
                                branch_word: br,
                                is_uncond: false,
                                fault_pc: ipc,
                                cu_refund,
                                code: SbpfExitCode::DivideByZero,
                            });
                            if op == AluOp::Div {
                                e.emit(enc_udiv32(rd, rd, rs));
                            } else {
                                e.emit(enc_udiv32(X0, rd, rs));
                                e.emit(enc_msub32(rd, X0, rs, rd));
                            }
                        }
                        AluOp::Sdiv | AluOp::Smod => {
                            e.emit(enc_subs32_imm(XZR, rs, 0));
                            let br0 = e.pos();
                            e.emit(0);
                            e.cold_stubs.push(ColdStub::Trap {
                                branch_word: br0,
                                is_uncond: false,
                                fault_pc: ipc,
                                cu_refund,
                                code: SbpfExitCode::DivideByZero,
                            });
                            e.emit_mov_imm32(X0, u32::MAX);
                            e.emit(enc_subs32_reg(XZR, rs, X0));
                            let skip_ov = e.pos();
                            e.emit(0);
                            e.emit_mov_imm32(X1, i32::MIN as u32);
                            e.emit(enc_subs32_reg(XZR, rd, X1));
                            let br_ov = e.pos();
                            e.emit(0);
                            e.cold_stubs.push(ColdStub::Trap {
                                branch_word: br_ov,
                                is_uncond: false,
                                fault_pc: ipc,
                                cu_refund,
                                code: SbpfExitCode::DivideOverflow,
                            });
                            let after_ov = e.pos();
                            e.words[skip_ov] = enc_bcond(COND_NE, (after_ov - skip_ov) as i32);
                            if op == AluOp::Sdiv {
                                e.emit(enc_sdiv32(rd, rd, rs));
                            } else {
                                e.emit(enc_sdiv32(X0, rd, rs));
                                e.emit(enc_msub32(rd, X0, rs, rd));
                            }
                        }
                        AluOp::Neg | AluOp::Uhmul | AluOp::Shmul | AluOp::Hor64 => {}
                    }
                }
                Insn::Endian { kind, dst } => {
                    let rd = map_sbpf_reg(dst);
                    match kind {
                        EndianKind::Le16 => {
                            e.emit(enc_ubfm64(rd, rd, 0, 15));
                        }
                        EndianKind::Le32 => {
                            e.emit(enc_orr32_reg(rd, XZR, rd));
                        }
                        EndianKind::Le64 => {}
                        EndianKind::Be16 => {
                            e.emit(enc_rev16_32(rd, rd));
                            e.emit(enc_ubfm64(rd, rd, 0, 15));
                        }
                        EndianKind::Be32 => {
                            e.emit(enc_rev32(rd, rd));
                        }
                        EndianKind::Be64 => {
                            e.emit(enc_rev64(rd, rd));
                        }
                    }
                }
                Insn::Ldx { w, dst, src, off } => {
                    let rd = map_sbpf_reg(dst);
                    let rs = map_sbpf_reg(src);
                    let wb = w.bytes() as i32;
                    let off_i = off as i32;
                    let mut emitted = false;
                    if src == 10 {
                        if r10_cache.is_none() {
                            if let Some((min_o, max_e)) = scan_r10_span(&b_insns[step_idx..]) {
                                emit_r10_span_setup(
                                    &mut e,
                                    min_o as i16,
                                    (max_e - min_o) as u32,
                                    ipc,
                                    cu_refund_before,
                                    helper_addr_table[4],
                                );
                                r10_cache = Some((min_o, max_e));
                            }
                        }
                        if let Some((min_o, max_e)) = r10_cache {
                            let d = off_i - min_o;
                            if off_i >= min_o && off_i + wb <= max_e && (d % wb) == 0 {
                                e.emit(enc_ldr_uoff(w, rd, X6, d as u32));
                                emitted = true;
                            }
                        }
                    } else {
                        let cache_hit = match load_cache {
                            Some((breg, min_o, max_e)) if breg == src => {
                                let d = off_i - min_o;
                                off_i >= min_o && off_i + wb <= max_e && (d % wb) == 0
                            }
                            _ => false,
                        };
                        if !cache_hit {
                            if let Some((min_o, max_e)) = scan_load_span(&b_insns[step_idx..], src) {
                                emit_load_span_setup(
                                    &mut e,
                                    rs,
                                    min_o as i16,
                                    (max_e - min_o) as u32,
                                    ipc,
                                    cu_refund_before,
                                    helper_addr_table[0],
                                );
                                load_cache = Some((src, min_o, max_e));
                            }
                        }
                        if let Some((breg, min_o, max_e)) = load_cache {
                            let d = off_i - min_o;
                            if breg == src && off_i >= min_o && off_i + wb <= max_e && (d % wb) == 0 {
                                e.emit(enc_ldr_uoff(w, rd, X7, d as u32));
                                emitted = true;
                            }
                        }
                    }
                    if !emitted {
                        emit_mem_addr_fast(
                            &mut e,
                            &mut mem_fault_sites,
                            &helper_addr_table,
                            src,
                            rs,
                            off,
                            w,
                            false,
                            ipc,
                            cu_refund,
                        );
                        // X1 holds resolved host_ptr!
                        e.emit(enc_ldr_uoff(w, rd, X1, 0));
                    }
                }
                Insn::Stx { w, dst, src, off } => {
                    let rd = map_sbpf_reg(dst);
                    let rs = map_sbpf_reg(src);
                    let wb = w.bytes() as i32;
                    let off_i = off as i32;
                    let mut emitted = false;
                    if dst == 10 {
                        if r10_cache.is_none() {
                            if let Some((min_o, max_e)) = scan_r10_span(&b_insns[step_idx..]) {
                                emit_r10_span_setup(
                                    &mut e,
                                    min_o as i16,
                                    (max_e - min_o) as u32,
                                    ipc,
                                    cu_refund_before,
                                    helper_addr_table[4],
                                );
                                r10_cache = Some((min_o, max_e));
                            }
                        }
                        if let Some((min_o, max_e)) = r10_cache {
                            let d = off_i - min_o;
                            if off_i >= min_o && off_i + wb <= max_e && (d % wb) == 0 {
                                e.emit(enc_str_uoff(w, rs, X6, d as u32));
                                emitted = true;
                            }
                        }
                    }
                    if !emitted {
                        emit_mem_addr_fast(
                            &mut e,
                            &mut mem_fault_sites,
                            &helper_addr_table,
                            dst,
                            rd,
                            off,
                            w,
                            true,
                            ipc,
                            cu_refund,
                        );
                        // X1 holds resolved host_ptr!
                        e.emit(enc_str_uoff(w, rs, X1, 0));
                    }
                }
                Insn::StImm { w, dst, off, imm } => {
                    let rd = map_sbpf_reg(dst);
                    let wb = w.bytes() as i32;
                    let off_i = off as i32;
                    let mut emitted = false;
                    if dst == 10 {
                        if r10_cache.is_none() {
                            if let Some((min_o, max_e)) = scan_r10_span(&b_insns[step_idx..]) {
                                emit_r10_span_setup(
                                    &mut e,
                                    min_o as i16,
                                    (max_e - min_o) as u32,
                                    ipc,
                                    cu_refund_before,
                                    helper_addr_table[4],
                                );
                                r10_cache = Some((min_o, max_e));
                            }
                        }
                        if let Some((min_o, max_e)) = r10_cache {
                            let d = off_i - min_o;
                            if off_i >= min_o && off_i + wb <= max_e && (d % wb) == 0 {
                                e.emit_mov_imm64(X0, imm as i64 as u64);
                                e.emit(enc_str_uoff(w, X0, X6, d as u32));
                                emitted = true;
                            }
                        }
                    }
                    if !emitted {
                        emit_mem_addr_fast(
                            &mut e,
                            &mut mem_fault_sites,
                            &helper_addr_table,
                            dst,
                            rd,
                            off,
                            w,
                            true,
                            ipc,
                            cu_refund,
                        );
                        e.emit_mov_imm64(X0, imm as i64 as u64);
                        e.emit(enc_str_uoff(w, X0, X1, 0));
                    }
                }
                Insn::Ja { off } => {
                    let tgt = (ipc as isize) + 1 + (off as isize);
                    if tgt < 0 || (tgt as usize) >= num_slots {
                        e.emit_mov_imm64(X0, ipc as u64);
                        e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                        e.emit(enc_movz32(X0, SbpfExitCode::ExecutionOverrun as u16, 0));
                        e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                        e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
                    } else {
                        let br = e.pos();
                        e.emit(0);
                        uncond_patches.push((br, tgt as usize));
                    }
                    terminated = true;
                }
                Insn::Jcc64Imm { cond, dst, off, imm } => {
                    let rd = map_sbpf_reg(dst);
                    let imm64 = imm as i64 as u64;
                    if cond == JmpCond::Set {
                        e.emit_mov_imm64(X0, imm64);
                        e.emit(enc_ands64_reg(XZR, rd, X0));
                    } else if imm >= 0 && (imm as u32) < 4096 {
                        e.emit(enc_subs64_imm(XZR, rd, imm as u32, false));
                    } else {
                        e.emit_mov_imm64(X0, imm64);
                        e.emit(enc_subs64_reg(XZR, rd, X0));
                    }
                    emit_jcc_pair(&mut e, &mut uncond_patches, cond, ipc, off, num_slots, common_exit_word, can_fallthrough_next && next_leader == Some(ipc + 1));
                    terminated = true;
                }
                Insn::Jcc64Reg { cond, dst, src, off } => {
                    let rd = map_sbpf_reg(dst);
                    let rs = map_sbpf_reg(src);
                    if cond == JmpCond::Set {
                        e.emit(enc_ands64_reg(XZR, rd, rs));
                    } else {
                        e.emit(enc_subs64_reg(XZR, rd, rs));
                    }
                    emit_jcc_pair(&mut e, &mut uncond_patches, cond, ipc, off, num_slots, common_exit_word, can_fallthrough_next && next_leader == Some(ipc + 1));
                    terminated = true;
                }
                Insn::Jcc32Imm { cond, dst, off, imm } => {
                    let rd = map_sbpf_reg(dst);
                    let imm_u = imm as u32;
                    if cond == JmpCond::Set {
                        e.emit_mov_imm32(X0, imm_u);
                        e.emit(enc_ands32_reg(XZR, rd, X0));
                    } else if imm >= 0 && imm_u < 4096 {
                        e.emit(enc_subs32_imm(XZR, rd, imm_u));
                    } else {
                        e.emit_mov_imm32(X0, imm_u);
                        e.emit(enc_subs32_reg(XZR, rd, X0));
                    }
                    emit_jcc_pair(&mut e, &mut uncond_patches, cond, ipc, off, num_slots, common_exit_word, can_fallthrough_next && next_leader == Some(ipc + 1));
                    terminated = true;
                }
                Insn::Jcc32Reg { cond, dst, src, off } => {
                    let rd = map_sbpf_reg(dst);
                    let rs = map_sbpf_reg(src);
                    if cond == JmpCond::Set {
                        e.emit(enc_ands32_reg(XZR, rd, rs));
                    } else {
                        e.emit(enc_subs32_reg(XZR, rd, rs));
                    }
                    emit_jcc_pair(&mut e, &mut uncond_patches, cond, ipc, off, num_slots, common_exit_word, can_fallthrough_next && next_leader == Some(ipc + 1));
                    terminated = true;
                }
                Insn::CallImm { target_pc } => {
                    // Check call depth < max_call_depth - 1
                    e.emit(enc_subs32_imm(XZR, X_DEPTH, max_depth_m1));
                    let br_skip = e.pos();
                    e.emit(0); // b.lo ok
                    e.emit_mov_imm64(X0, ipc as u64);
                    e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                    e.emit(enc_movz32(X0, SbpfExitCode::CallDepthExceeded as u16, 0));
                    e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                    e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
                    let ok_pos = e.pos();
                    e.words[br_skip] = enc_bcond(COND_LO, (ok_pos - br_skip) as i32);

                    // Push frame at `ctx.frames[depth]` (48 bytes = (depth * 3) << 4)
                    emit_push_frame(&mut e, ipc + 1, manual_stack, stack_frame_sz);
                    let br = e.pos();
                    e.emit(0);
                    uncond_patches.push((br, target_pc));
                    terminated = true;
                }
                Insn::CallSyscall { hash } => {
                    if !lookup_syscall(hash) {
                        e.emit_mov_imm64(X0, ipc as u64);
                        e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                        e.emit(enc_movz32(X0, SbpfExitCode::UnsupportedInstruction as u16, 0));
                        e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                        e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
                        terminated = true;
                    } else {
                        e.emit_mov_imm32(X0, hash);
                        e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_SYSCALL_OR_OP));
                        e.emit(enc_movz32(X0, CB_KIND_SYSCALL as u16, 0));
                        e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_CB_KIND));
                        e.emit_mov_imm64(X0, ipc as u64);
                        e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                        e.emit(enc_bl(helper_syscall_word as i32 - e.pos() as i32));
                        // Fall through to `ipc + 1`
                        if ipc + 1 < num_slots {
                            if !(can_fallthrough_next && next_leader == Some(ipc + 1)) {
                                let br = e.pos();
                                e.emit(0);
                                uncond_patches.push((br, ipc + 1));
                            }
                        } else {
                            e.emit_mov_imm64(X0, (ipc + 1) as u64);
                            e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                            e.emit(enc_movz32(X0, SbpfExitCode::ExecutionOverrun as u16, 0));
                            e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                            e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
                        }
                        terminated = true;
                    }
                }
                Insn::CallReg { reg } => {
                    let rs = map_sbpf_reg(reg);
                    // Check call depth
                    e.emit(enc_subs32_imm(XZR, X_DEPTH, max_depth_m1));
                    let br_cd_ok = e.pos();
                    e.emit(0);
                    e.emit_mov_imm64(X0, ipc as u64);
                    e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                    e.emit(enc_movz32(X0, SbpfExitCode::CallDepthExceeded as u16, 0));
                    e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                    e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
                    let cd_ok_pos = e.pos();
                    e.words[br_cd_ok] = enc_bcond(COND_LO, (cd_ok_pos - br_cd_ok) as i32);

                    // Compute target_slot = (rs - text_vaddr) / 8, checking alignment & bounds
                    e.emit_mov_imm64(X1, cfg.text_vaddr);
                    e.emit(enc_subs64_reg(X0, rs, X1));
                    let br_bad1 = e.pos();
                    e.emit(0); // b.lo bad
                    e.emit(enc_movz64(X2, 7, 0));
                    e.emit(enc_ands64_reg(XZR, X0, X2));
                    let br_bad2 = e.pos();
                    e.emit(0); // b.ne bad
                    e.emit(enc_ubfm64(X0, X0, 3, 63)); // X0 = target_slot
                    e.emit_mov_imm64(X2, num_slots as u64);
                    e.emit(enc_subs64_reg(XZR, X0, X2));
                    let br_ok_slot = e.pos();
                    e.emit(0); // b.lo ok_slot

                    let pos_bad = e.pos();
                    e.words[br_bad1] = enc_bcond(COND_LO, (pos_bad - br_bad1) as i32);
                    e.words[br_bad2] = enc_bcond(COND_NE, (pos_bad - br_bad2) as i32);
                    e.emit_mov_imm64(X0, ipc as u64);
                    e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                    e.emit(enc_movz32(X0, SbpfExitCode::CallOutsideTextSegment as u16, 0));
                    e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                    e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));

                    let pos_ok_slot = e.pos();
                    e.words[br_ok_slot] = enc_bcond(COND_LO, (pos_ok_slot - br_ok_slot) as i32);
                    // Lookup `w1 = pc_table[X0]`
                    e.emit(enc_ldr32_reg_lsl2(X1, X_PC_TABLE, X0));
                    e.emit_mov_imm32(X2, u32::MAX);
                    e.emit(enc_subs32_reg(XZR, X1, X2));
                    let br_uncomp = e.pos();
                    e.emit(0); // b.eq cold_uncompiled
                    e.cold_stubs.push(ColdStub::CallxUncompiled {
                        branch_word: br_uncomp,
                        ret_pc: ipc + 1,
                        manual_stack,
                        stack_frame_size: stack_frame_sz,
                    });
                    // Compiled hit! Push frame & branch to `code_base + (w1 << 2)`!
                    // Note: save X1 in X16 before emit_push_frame (which uses X2, X3)
                    e.emit(enc_orr64_reg(X16, XZR, X1));
                    emit_push_frame(&mut e, ipc + 1, manual_stack, stack_frame_sz);
                    e.emit(enc_add64_reg(X16, X_CODE_BASE, X16, 2));
                    e.emit(enc_br(X16));
                    terminated = true;
                }
                Insn::Exit => {
                    // Range-safe (±128 MiB): if call_depth == 0 -> B return_ok_word
                    e.emit(enc_cbnz32(X_DEPTH, 2));
                    e.emit(enc_b(return_ok_word as i32 - e.pos() as i32));
                    // Pop frame: depth -= 1
                    e.emit(enc_sub32_imm(X_DEPTH, X_DEPTH, 1));
                    // frame_ptr = ctx + OFF_FRAMES + depth * 48
                    e.emit(enc_add64_reg(X2, X_DEPTH, X_DEPTH, 1)); // depth * 3
                    e.emit(enc_add64_imm(X3, X_CTX, OFF_FRAMES, false));
                    e.emit(enc_add64_reg(X3, X3, X2, 4)); // + (depth * 3) << 4
                    e.emit(enc_ldr_uoff(MemWidth::B8, map_sbpf_reg(6), X3, 0));
                    e.emit(enc_ldr_uoff(MemWidth::B8, map_sbpf_reg(7), X3, 8));
                    e.emit(enc_ldr_uoff(MemWidth::B8, map_sbpf_reg(8), X3, 16));
                    e.emit(enc_ldr_uoff(MemWidth::B8, map_sbpf_reg(9), X3, 24));
                    e.emit(enc_ldr_uoff(MemWidth::B8, map_sbpf_reg(10), X3, 32));
                    e.emit(enc_ldr_uoff(MemWidth::B8, X0, X3, 40)); // return_pc
                    // Bounds-check return_pc < num_slots (CallImm/CallReg at last slot pushes num_slots)
                    e.emit_mov_imm64(X2, num_slots as u64);
                    e.emit(enc_subs64_reg(XZR, X0, X2));
                    let br_in_bounds = e.pos();
                    e.emit(0); // b.lo in_bounds
                    e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                    e.emit(enc_movz32(X0, SbpfExitCode::ExecutionOverrun as u16, 0));
                    e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                    e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
                    let pos_in_bounds = e.pos();
                    e.words[br_in_bounds] = enc_bcond(COND_LO, (pos_in_bounds - br_in_bounds) as i32);

                    e.emit(enc_ldr32_reg_lsl2(X1, X_PC_TABLE, X0));
                    e.emit_mov_imm32(X2, u32::MAX);
                    e.emit(enc_subs32_reg(XZR, X1, X2));
                    let br_compiled = e.pos();
                    e.emit(0); // b.ne compiled
                    e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                    e.emit_mov_imm32(X0, SbpfExitCode::Continue as u32);
                    e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                    e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
                    let pos_compiled = e.pos();
                    e.words[br_compiled] = enc_bcond(COND_NE, (pos_compiled - br_compiled) as i32);

                    e.emit(enc_add64_reg(X1, X_CODE_BASE, X1, 2));
                    e.emit(enc_br(X1));
                    terminated = true;
                }
            }
            if let Some(wr) = insn_writes_reg(insn) {
                if wr == 10 {
                    r10_cache = None;
                }
                if let Some((breg, _, _)) = load_cache {
                    if wr == breg {
                        load_cache = None;
                    }
                }
            }
        }

        if !terminated {
            if let Some(err_pc) = decode_err_pc {
                e.emit_mov_imm64(X0, err_pc as u64);
                e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                e.emit(enc_movz32(X0, SbpfExitCode::InvalidInstruction as u16, 0));
                e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
            } else if pc < num_slots {
                if !(can_fallthrough_next && next_leader == Some(pc)) {
                    let br = e.pos();
                    e.emit(0);
                    uncond_patches.push((br, pc));
                }
            } else {
                e.emit_mov_imm64(X0, pc as u64);
                e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                e.emit(enc_movz32(X0, SbpfExitCode::ExecutionOverrun as u16, 0));
                e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
            }
        }

        // Periodically flush cold stubs ONLY when this block did not fall through to `next_leader`!
        if !can_fallthrough_next {
            flush_cold_stubs(&mut e, common_exit_word)?;
        }
    }

    // ========================================================================
    // 5. Emit all remaining cold stubs!
    // ========================================================================
    flush_cold_stubs(&mut e, common_exit_word)?;

    // ========================================================================
    // 6. Patch all inter-block unconditional branches (`B`, ±128 MiB range)!
    // ========================================================================
    for (bw, tgt_pc) in uncond_patches {
        let tw = pc_table[tgt_pc];
        if tw == u32::MAX {
            return Err("Unresolved uncond branch target in aarch64_jit");
        }
        e.words[bw] = enc_b(tw as i32 - bw as i32);
    }

    if runtime_validation_enabled(cfg.validate_on_compile) {
        let meta = Aarch64UnitMeta {
            words: &e.words,
            pc_table: &pc_table,
            mem_fault_sites: &mem_fault_sites,
            common_exit_word,
            return_ok_word,
            helper_syscall_word,
            helper_resolve_mem_word,
            helper_addr_table,
            blocks_start_word,
        };
        if validate_aarch64_unit(&meta).is_err() {
            return Err("AArch64 compile-time validator rejected emitted code");
        }
    }

    let code = MmapCodeBuf::from_words(&e.words)?;
    #[cfg(test)]
    let snap = Aarch64ValidationSnapshot {
        words: e.words,
        pc_table: pc_table.clone(),
        mem_fault_sites: mem_fault_sites.clone(),
        common_exit_word,
        return_ok_word,
        helper_syscall_word,
        helper_resolve_mem_word,
        helper_addr_table,
        blocks_start_word,
    };
    #[cfg(not(test))]
    let snap = ();
    Ok((
        Aarch64Unit {
            code,
            pc_table,
            mem_fault_sites,
            num_slots,
        },
        snap,
    ))
}

/// Oldest pending forward `B.cond` must be patched before it reaches this distance.
/// `enc_bcond` keeps 19 bits (±262_144 words); 128_000 leaves room for the stub body.
const COLD_STUB_BCOND_FLUSH_WORDS: usize = 128_000;

fn cold_stub_bcond_needs_flush(e: &Emitter) -> bool {
    e.cold_stubs.first().is_some_and(|s| {
        e.pos().saturating_sub(s.first_branch_word()) > COLD_STUB_BCOND_FLUSH_WORDS
    })
}

/// Emit pending cold stubs in the middle of a block. An unconditional `B` skips the
/// bodies so the fast path falls into the next guest instruction.
fn flush_cold_stubs_with_skip(
    e: &mut Emitter,
    common_exit_word: usize,
) -> Result<(), &'static str> {
    if e.cold_stubs.is_empty() {
        return Ok(());
    }
    let skip = e.pos();
    e.emit(0);
    flush_cold_stubs(e, common_exit_word)?;
    let delta = e.pos() as i32 - skip as i32;
    // `B` is a signed 26-bit word offset (±33_554_432). Stub bodies are far smaller.
    if delta <= 0 || delta >= (1 << 25) {
        return Err("cold stub skip branch out of B range");
    }
    e.words[skip] = enc_b(delta);
    Ok(())
}

fn flush_cold_stubs(e: &mut Emitter, common_exit_word: usize) -> Result<(), &'static str> {
    let stubs = core::mem::take(&mut e.cold_stubs);
    for stub in stubs {
        let stub_pos = e.pos();
        match stub {
            ColdStub::OocBlock {
                branch_word,
                start_pc,
                ic,
            } => {
                let delta = stub_pos as i32 - branch_word as i32;
                if delta.abs() < 260_000 {
                    e.words[branch_word] = enc_bcond(COND_LT, delta);
                } else {
                    return Err("OOC cold stub out of B.cond range");
                }
                if ic < 4096 {
                    e.emit(enc_add64_imm(X_CU, X_CU, ic, false));
                } else {
                    e.emit_mov_imm64(X0, ic as u64);
                    e.emit(enc_add64_reg(X_CU, X_CU, X0, 0));
                }
                e.emit_mov_imm64(X0, start_pc as u64);
                e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                e.emit(enc_movz32(X0, SbpfExitCode::ExactStepOoc as u16, 0));
                e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
            }
            ColdStub::Trap {
                branch_word,
                is_uncond,
                fault_pc,
                cu_refund,
                code,
            } => {
                let delta = stub_pos as i32 - branch_word as i32;
                if is_uncond {
                    e.words[branch_word] = enc_b(delta);
                } else if delta.abs() < 260_000 {
                    e.words[branch_word] = enc_bcond(COND_EQ, delta);
                } else {
                    return Err("Trap cold stub out of B.cond range");
                }
                if cu_refund > 0 {
                    if cu_refund < 4096 {
                        e.emit(enc_add64_imm(X_CU, X_CU, cu_refund, false));
                    } else {
                        e.emit_mov_imm64(X0, cu_refund as u64);
                        e.emit(enc_add64_reg(X_CU, X_CU, X0, 0));
                    }
                }
                e.emit_mov_imm64(X0, fault_pc as u64);
                e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                e.emit(enc_movz32(X0, code as u16, 0));
                e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
            }
            ColdStub::CallxUncompiled {
                branch_word,
                ret_pc,
                manual_stack,
                stack_frame_size,
            } => {
                let delta = stub_pos as i32 - branch_word as i32;
                if delta.abs() >= 260_000 {
                    return Err("CallxUncompiled cold stub out of B.cond range");
                }
                e.words[branch_word] = enc_bcond(COND_EQ, delta);
                emit_push_frame(e, ret_pc, manual_stack, stack_frame_size);
                e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                e.emit_mov_imm32(X0, SbpfExitCode::Continue as u32);
                e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
            }
            ColdStub::StackSpanMiss {
                branch_word,
                resume_word,
                min_off,
                span,
                first_pc,
                cu_refund_before,
                helper_store1,
            } => {
                let delta = stub_pos as i32 - branch_word as i32;
                if delta.abs() >= 260_000 {
                    return Err("StackSpanMiss cold stub out of B.cond range");
                }
                e.words[branch_word] = enc_bcond(COND_HI, delta);
                // Recompute X0 = r10 + min_off, check against full stack size `ctx.regions[0].len`!
                e.emit_add_i16(X0, map_sbpf_reg(10), min_off);
                e.emit(enc_movz64(X2, 2, 2)); // MM_STACK_START
                e.emit(enc_sub64_reg(X3, X0, X2)); // off
                e.emit(enc_ldr_uoff(MemWidth::B8, X2, X_CTX, OFF_REGION0_LEN)); // full_stack_len
                e.emit(enc_subs64_imm(X4, X2, span, false));
                e.emit(enc_ccmp64_reg(X3, X4, 2, COND_HS));
                let br_true_av = e.pos();
                e.emit(0); // b.hi true_av
                // Safe lazy stack expansion! Probe the span's END byte (`r10 + min_off + span - 1`)
                // so `helper_store1` misses `flat_regions[2]` and expands `X17` even when `min_off < X17`!
                let probe_end_off = span.saturating_sub(1);
                if probe_end_off > 0 {
                    if probe_end_off < 4096 {
                        e.emit(enc_add64_imm(X0, X0, probe_end_off, false));
                    } else {
                        e.emit_mov_imm64(X2, probe_end_off as u64);
                        e.emit(enc_add64_reg(X0, X0, X2, 0));
                    }
                }
                let bl_pos = e.pos();
                e.emit(enc_bl(helper_store1 as i32 - bl_pos as i32));
                e.emit_add_i16(X0, map_sbpf_reg(10), min_off);
                e.emit(enc_add64_reg(X6, X0, X15, 0));
                e.emit(enc_b(resume_word as i32 - e.pos() as i32));

                let pos_true_av = e.pos();
                e.words[br_true_av] = enc_bcond(COND_HI, (pos_true_av - br_true_av) as i32);
                if cu_refund_before > 0 {
                    if cu_refund_before < 4096 {
                        e.emit(enc_add64_imm(X_CU, X_CU, cu_refund_before, false));
                    } else {
                        e.emit_mov_imm64(X0, cu_refund_before as u64);
                        e.emit(enc_add64_reg(X_CU, X_CU, X0, 0));
                    }
                }
                e.emit_mov_imm64(X0, first_pc as u64);
                e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                e.emit(enc_movz32(X0, SbpfExitCode::ExactStepOoc as u16, 0));
                e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
            }
            ColdStub::LoadSpanMiss {
                branch_words,
                resume_word,
                base_arm_reg,
                min_off,
                span,
                first_pc,
                cu_refund_before,
                helper_load1,
            } => {
                let d0 = stub_pos as i32 - branch_words[0] as i32;
                let d1 = stub_pos as i32 - branch_words[1] as i32;
                if d0.abs() >= 260_000 || d1.abs() >= 260_000 {
                    return Err("LoadSpanMiss cold stub out of B.cond range");
                }
                e.words[branch_words[0]] = enc_bcond(COND_HS, d0);
                e.words[branch_words[1]] = enc_bcond(COND_HI, d1);
                // Check if this is a recoverable lazy-heap read (`slot == 3` and within `regions[2].len`)!
                e.emit_add_i16(X0, base_arm_reg, min_off);
                e.emit(enc_ubfm64(X2, X0, 32, 63));
                e.emit(enc_subs64_imm(XZR, X2, 3, false));
                let br_not_heap = e.pos();
                e.emit(0); // b.ne exact_av
                e.emit(enc_movz64(X2, 3, 2)); // MM_HEAP_START
                e.emit(enc_sub64_reg(X3, X0, X2));
                e.emit(enc_ldr_uoff(MemWidth::B8, X2, X_CTX, OFF_REGION2_LEN)); // full_heap_len
                e.emit(enc_subs64_imm(X4, X2, span, false));
                e.emit(enc_ccmp64_reg(X3, X4, 2, COND_HS));
                let br_true_av = e.pos();
                e.emit(0); // b.hi exact_av
                // Safe lazy heap read enable! Probe span end byte, then shift host ptr back to span start!
                let probe_end_off = span.saturating_sub(1);
                if probe_end_off > 0 {
                    if probe_end_off < 4096 {
                        e.emit(enc_add64_imm(X0, X0, probe_end_off, false));
                    } else {
                        e.emit_mov_imm64(X2, probe_end_off as u64);
                        e.emit(enc_add64_reg(X0, X0, X2, 0));
                    }
                }
                let bl_pos = e.pos();
                e.emit(enc_bl(helper_load1 as i32 - bl_pos as i32));
                if probe_end_off > 0 {
                    if probe_end_off < 4096 {
                        e.emit(enc_sub64_imm(X7, X1, probe_end_off, false));
                    } else {
                        e.emit_mov_imm64(X2, probe_end_off as u64);
                        e.emit(enc_sub64_reg(X7, X1, X2));
                    }
                } else {
                    e.emit(enc_orr64_reg(X7, XZR, X1));
                }
                e.emit(enc_b(resume_word as i32 - e.pos() as i32));

                let pos_exact_av = e.pos();
                e.words[br_not_heap] = enc_bcond(COND_NE, (pos_exact_av - br_not_heap) as i32);
                e.words[br_true_av] = enc_bcond(COND_HI, (pos_exact_av - br_true_av) as i32);
                if cu_refund_before > 0 {
                    if cu_refund_before < 4096 {
                        e.emit(enc_add64_imm(X_CU, X_CU, cu_refund_before, false));
                    } else {
                        e.emit_mov_imm64(X0, cu_refund_before as u64);
                        e.emit(enc_add64_reg(X_CU, X_CU, X0, 0));
                    }
                }
                e.emit_mov_imm64(X0, first_pc as u64);
                e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
                e.emit(enc_movz32(X0, SbpfExitCode::ExactStepOoc as u16, 0));
                e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
                e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
            }
        }
    }
    Ok(())
}

#[inline]
fn insn_writes_reg(insn: Insn) -> Option<u8> {
    match insn {
        Insn::Lddw { dst, .. }
        | Insn::Ldx { dst, .. }
        | Insn::Alu64Imm { dst, .. }
        | Insn::Alu64Reg { dst, .. }
        | Insn::Alu32Imm { dst, .. }
        | Insn::Alu32Reg { dst, .. }
        | Insn::Endian { dst, .. } => Some(dst),
        _ => None,
    }
}

/// Scan forward from `insns[0]` until `r10` is modified; if `>= 2` accesses use `r10` within a
/// `<= 4096`-byte span (and `min_off >= -32768`), return `Some((min_off, max_end))`.
fn scan_r10_span(insns: &[(usize, Insn)]) -> Option<(i32, i32)> {
    let mut min_o = i32::MAX;
    let mut max_e = i32::MIN;
    let mut count = 0usize;
    for &(_, insn) in insns {
        match insn {
            Insn::Ldx { w, src: 10, off, .. }
            | Insn::Stx { w, dst: 10, off, .. }
            | Insn::StImm { w, dst: 10, off, .. } => {
                let o = off as i32;
                let e = o + w.bytes() as i32;
                let new_min = min_o.min(o);
                let new_max = max_e.max(e);
                if new_min < -32768 || new_max - new_min >= 4096 {
                    break;
                }
                min_o = new_min;
                max_e = new_max;
                count += 1;
            }
            _ => {}
        }
        if insn_writes_reg(insn) == Some(10) {
            break;
        }
    }
    if count >= 2 && max_e > min_o {
        Some((min_o, max_e))
    } else {
        None
    }
}

/// Scan forward from `insns[0]` until `base_reg` is modified; if `>= 2` loads use `base_reg`
/// within a `<= 4096`-byte span (and `min_off >= -32768`), return `Some((min_off, max_end))`.
fn scan_load_span(insns: &[(usize, Insn)], base_reg: u8) -> Option<(i32, i32)> {
    let mut min_o = i32::MAX;
    let mut max_e = i32::MIN;
    let mut count = 0usize;
    for &(_, insn) in insns {
        if let Insn::Ldx { w, src, off, .. } = insn {
            if src == base_reg {
                let o = off as i32;
                let e = o + w.bytes() as i32;
                let new_min = min_o.min(o);
                let new_max = max_e.max(e);
                if new_min < -32768 || new_max - new_min >= 4096 {
                    break;
                }
                min_o = new_min;
                max_e = new_max;
                count += 1;
            }
        }
        if insn_writes_reg(insn) == Some(base_reg) {
            break;
        }
    }
    if count >= 2 && max_e > min_o {
        Some((min_o, max_e))
    } else {
        None
    }
}

fn emit_r10_span_setup(
    e: &mut Emitter,
    min_off: i16,
    span: u32,
    first_pc: usize,
    cu_refund_before: u32,
    helper_store1: usize,
) {
    e.emit_add_i16(X0, map_sbpf_reg(10), min_off);
    e.emit(enc_movz64(X2, 2, 2)); // MM_STACK_START
    e.emit(enc_sub64_reg(X3, X0, X2));
    e.emit(enc_subs64_imm(X4, X17, span, false));
    e.emit(enc_ccmp64_reg(X3, X4, 2, COND_HS));
    e.emit(enc_add64_reg(X6, X0, X15, 0)); // X6 = host_ptr(r10 + min_off), preserves flags!
    let br = e.pos();
    e.emit(0); // b.hi cold_stack_span_miss
    let resume = e.pos();
    e.cold_stubs.push(ColdStub::StackSpanMiss {
        branch_word: br,
        resume_word: resume,
        min_off,
        span,
        first_pc,
        cu_refund_before,
        helper_store1,
    });
}

fn emit_load_span_setup(
    e: &mut Emitter,
    base_arm_reg: u32,
    min_off: i16,
    span: u32,
    first_pc: usize,
    cu_refund_before: u32,
    helper_load1: usize,
) {
    e.emit_add_i16(X0, base_arm_reg, min_off);
    e.emit(enc_ubfm64(X2, X0, 32, 63)); // slot = va >> 32
    e.emit(enc_subs64_imm(XZR, X2, 5, false));
    let br0 = e.pos();
    e.emit(0); // b.hs cold_load_span_miss
    e.emit(enc_add64_reg(X3, X8, X2, 5)); // &flat_regions[slot]
    e.emit(enc_ldr_uoff(MemWidth::B8, X4, X3, 0)); // vaddr
    e.emit(enc_ldr_uoff(MemWidth::B8, X5, X3, 8)); // read_len
    e.emit(enc_sub64_reg(X4, X0, X4)); // off = va - vaddr
    e.emit(enc_subs64_imm(X5, X5, span, false));
    e.emit(enc_ccmp64_reg(X4, X5, 2, COND_HS));
    e.emit(enc_ldr_uoff(MemWidth::B8, X7, X3, 24)); // host_ptr
    e.emit(enc_add64_reg(X7, X7, X4, 0)); // X7 = host_ptr(base + min_off), preserves flags!
    let br1 = e.pos();
    e.emit(0); // b.hi cold_load_span_miss
    let resume = e.pos();
    e.cold_stubs.push(ColdStub::LoadSpanMiss {
        branch_words: [br0, br1],
        resume_word: resume,
        base_arm_reg,
        min_off,
        span,
        first_pc,
        cu_refund_before,
        helper_load1,
    });
}

/// Sync `fixed_regions[2..4]` and `tlb[0]` (or zero if cleared) into `flat_regions[2..5]`.
fn emit_sync_flat_regions(e: &mut Emitter) {
    e.emit_add_u32(X8, X_CTX, OFF_FLAT_REGIONS);
    e.emit_add_u32(X1, X_CTX, OFF_FIXED_REGIONS);
    e.emit(enc_ldp64_off(X2, X3, X1, 64));
    e.emit(enc_stp64_off(X2, X3, X8, 64));
    e.emit(enc_ldp64_off(X2, X3, X1, 80));
    e.emit(enc_stp64_off(X2, X3, X8, 80));
    e.emit(enc_ldp64_off(X2, X3, X1, 96));
    e.emit(enc_stp64_off(X2, X3, X8, 96));
    e.emit(enc_ldp64_off(X2, X3, X1, 112));
    e.emit(enc_stp64_off(X2, X3, X8, 112));
    // Sync tlb[0] -> flat_regions[4] if tlb[0].vaddr == MM_INPUT_START, else zero flat_regions[4]
    e.emit_add_u32(X1, X_CTX, OFF_TLB);
    e.emit(enc_ldp64_off(X2, X3, X1, 0));
    e.emit(enc_movz64(X4, 4, 2)); // 0x4_0000_0000
    e.emit(enc_subs64_reg(XZR, X2, X4));
    let br_clear = e.pos();
    e.emit(0); // b.ne clear_flat4
    e.emit(enc_stp64_off(X2, X3, X8, 128));
    e.emit(enc_ldp64_off(X2, X3, X1, 16));
    e.emit(enc_stp64_off(X2, X3, X8, 144));
    let br_done = e.pos();
    e.emit(0); // b done
    let pos_clear = e.pos();
    e.words[br_clear] = enc_bcond(COND_NE, (pos_clear - br_clear) as i32);
    e.emit(enc_stp64_off(XZR, XZR, X8, 128));
    e.emit(enc_stp64_off(XZR, XZR, X8, 144));
    let pos_done = e.pos();
    e.words[br_done] = enc_b((pos_done - br_done) as i32);
}

fn emit_push_frame(e: &mut Emitter, ret_pc: usize, manual_stack: bool, stack_frame_size: u32) {
    // frame_ptr = ctx + OFF_FRAMES + depth * 48 (uses scratch X2, X3)
    e.emit(enc_add64_reg(X2, X_DEPTH, X_DEPTH, 1)); // depth * 3
    e.emit(enc_add64_imm(X3, X_CTX, OFF_FRAMES, false));
    e.emit(enc_add64_reg(X3, X3, X2, 4));
    e.emit(enc_str_uoff(MemWidth::B8, map_sbpf_reg(6), X3, 0));
    e.emit(enc_str_uoff(MemWidth::B8, map_sbpf_reg(7), X3, 8));
    e.emit(enc_str_uoff(MemWidth::B8, map_sbpf_reg(8), X3, 16));
    e.emit(enc_str_uoff(MemWidth::B8, map_sbpf_reg(9), X3, 24));
    e.emit(enc_str_uoff(MemWidth::B8, map_sbpf_reg(10), X3, 32));
    e.emit_mov_imm64(X2, ret_pc as u64);
    e.emit(enc_str_uoff(MemWidth::B8, X2, X3, 40));
    e.emit(enc_add32_imm(X_DEPTH, X_DEPTH, 1));
    if !manual_stack {
        e.emit_add_u32(map_sbpf_reg(10), map_sbpf_reg(10), stack_frame_size);
    }
}

fn emit_jcc_pair(
    e: &mut Emitter,
    uncond_patches: &mut Vec<(usize, usize)>,
    cond: JmpCond,
    ipc: usize,
    off: i16,
    num_slots: usize,
    common_exit_word: usize,
    fallthrough_next: bool,
) {
    let ac = match cond {
        JmpCond::Eq => COND_EQ,
        JmpCond::Ne => COND_NE,
        JmpCond::Gt => COND_HI,
        JmpCond::Ge => COND_HS,
        JmpCond::Lt => COND_LO,
        JmpCond::Le => COND_LS,
        JmpCond::Sgt => COND_GT,
        JmpCond::Sge => COND_GE,
        JmpCond::Slt => COND_LT,
        JmpCond::Sle => COND_LE,
        JmpCond::Set => COND_NE,
    };
    let tgt = (ipc as isize) + 1 + (off as isize);
    if tgt < 0 || (tgt as usize) >= num_slots {
        let br_not_taken = e.pos();
        e.emit(0); // b.!cond fallthrough
        e.emit_mov_imm64(X0, ipc as u64);
        e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
        e.emit(enc_movz32(X0, SbpfExitCode::ExecutionOverrun as u16, 0));
        e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
        e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
        let ft = e.pos();
        e.words[br_not_taken] = enc_bcond(ac ^ 1, (ft - br_not_taken) as i32);
    } else {
        // Range-safe (±128 MiB): B.!cond +2; B taken_pc; [fallthrough]
        e.emit(enc_bcond(ac ^ 1, 2));
        let br = e.pos();
        e.emit(0);
        uncond_patches.push((br, tgt as usize));
    }
    let next = ipc + 1;
    if next < num_slots {
        if !fallthrough_next {
            let br = e.pos();
            e.emit(0);
            uncond_patches.push((br, next));
        }
    } else {
        e.emit_mov_imm64(X0, next as u64);
        e.emit(enc_str_uoff(MemWidth::B8, X0, X_CTX, OFF_NEXT_PC));
        e.emit(enc_movz32(X0, SbpfExitCode::ExecutionOverrun as u16, 0));
        e.emit(enc_str_uoff(MemWidth::B4, X0, X_CTX, OFF_EXIT_CODE));
        e.emit(enc_b(common_exit_word as i32 - e.pos() as i32));
    }
}

/// Emit compact memory address resolution into `X1` (host pointer).
/// - For `r10` stack accesses: zero-load 7-insn inline `CCMP` fast path using `X15` (`stack_bias`)
///   and `X17` (`fixed_regions[2].write_len`), falling back to `BL helper_addr_*` on miss.
/// - For general accesses: 2-insn `add + BL helper_addr_*` to shared L1i-hot resolver (ZERO cold
///   stubs; exact `(fault_pc, cu_refund)` recovered from sorted `mem_fault_sites` only on AV).
fn emit_mem_addr_fast(
    e: &mut Emitter,
    mem_fault_sites: &mut Vec<(u32, u32, u32)>,
    helper_addr_table: &[usize; 8],
    base_sbpf_reg: u8,
    base_arm_reg: u32,
    off: i16,
    w: MemWidth,
    is_store: bool,
    fault_pc: usize,
    cu_refund: u32,
) {
    let w_idx = match w {
        MemWidth::B1 => 0,
        MemWidth::B2 => 1,
        MemWidth::B4 => 2,
        MemWidth::B8 => 3,
    };
    let helper_word = helper_addr_table[(is_store as usize) * 4 + w_idx];

    // X0 = base + off
    e.emit_add_i16(X0, base_arm_reg, off);

    if base_sbpf_reg == 10 {
        let width = w.bytes() as u32;
        e.emit(enc_movz64(X2, 2, 2)); // 0x2_0000_0000 = MM_STACK_START
        e.emit(enc_sub64_reg(X3, X0, X2)); // off = va - MM_STACK_START
        if width == 1 {
            e.emit(enc_subs64_reg(XZR, X3, X17));
            e.emit(enc_add64_reg(X1, X0, X15, 0)); // host_ptr = va + stack_bias (preserves flags)
            e.emit(enc_bcond(COND_LO, 2)); // fast hit: skip BL!
        } else {
            e.emit(enc_subs64_imm(X4, X17, width, false));
            e.emit(enc_ccmp64_reg(X3, X4, 2, COND_HS));
            e.emit(enc_add64_reg(X1, X0, X15, 0)); // host_ptr = va + stack_bias (preserves flags)
            e.emit(enc_bcond(COND_LS, 2)); // fast hit: skip BL!
        }
        let bl_pos = e.pos();
        e.emit(enc_bl(helper_word as i32 - bl_pos as i32));
        mem_fault_sites.push(((bl_pos + 1) as u32, fault_pc as u32, cu_refund));
        return;
    }

    // General standalone non-r10 access (`k == 1`): compact 2-insn `add + BL helper_addr_*`
    // to the L1i-hot shared 5-slot `flat_regions` resolver (keeps Eager code compact for L1i/L2i,
    // while multi-load runs are coalesced into 1-insn `LDR [X7, #off]` via `load_cache`!).
    let bl_pos = e.pos();
    e.emit(enc_bl(helper_word as i32 - bl_pos as i32));
    mem_fault_sites.push(((bl_pos + 1) as u32, fault_pc as u32, cu_refund));
}

// ============================================================================
// Exact step-by-step OOC finisher (only runs when 0 <= cu_remaining < block_ic)
// ============================================================================

unsafe fn resolve_addr_via_trampoline(
    ctx: &mut SbpfJitContext,
    va: u64,
    width: u64,
    is_store: bool,
    trampoline: unsafe extern "C" fn(u64) -> u32,
) -> Option<*mut u8> {
    ctx.cb_kind = CB_KIND_RESOLVE_ADDR as u32;
    ctx.slow_mem_addr = va;
    ctx.syscall_or_op = ((is_store as u64) << 8) | width;
    ctx.slow_mem_val = 0;
    let rc = trampoline(ctx as *mut SbpfJitContext as u64);
    if rc == 0 && ctx.slow_mem_val != 0 {
        Some(ctx.slow_mem_val as *mut u8)
    } else {
        None
    }
}

unsafe fn resolve_mem_step(
    ctx: &mut SbpfJitContext,
    va: u64,
    w: MemWidth,
    is_store: bool,
    trampoline: unsafe extern "C" fn(u64) -> u32,
) -> Option<*mut u8> {
    let width = w.bytes();
    let slot = (va >> 32) as usize;
    for r in &ctx.regions {
        if r.len > 0 && va >= r.vaddr && va - r.vaddr <= r.len && r.len - (va - r.vaddr) >= width {
            if is_store && r.writable == 0 {
                return None;
            }
            let off = va - r.vaddr;
            let lazy_unexpanded_store = is_store
                && (slot == 2 || slot == 3)
                && ctx.fixed_regions[slot].vaddr == r.vaddr
                && (off + width > ctx.fixed_regions[slot].write_len);
            if (is_store && r.writable == 2) || lazy_unexpanded_store {
                return resolve_addr_via_trampoline(ctx, va, width, is_store, trampoline);
            }
            return Some((r.host_ptr.wrapping_add(off)) as *mut u8);
        }
    }
    if slot == 4 && ctx.tlb[0].vaddr == 0x4_0000_0000 && va >= ctx.tlb[0].vaddr {
        let off = va - ctx.tlb[0].vaddr;
        let len = if is_store {
            ctx.tlb[0].write_len
        } else {
            ctx.tlb[0].read_len
        };
        if off <= len && len - off >= width {
            return Some((ctx.tlb[0].host_ptr.wrapping_add(off)) as *mut u8);
        }
    }
    resolve_addr_via_trampoline(ctx, va, width, is_store, trampoline)
}

unsafe fn exec_exact_ooc_steps(
    cfg: SbpfCompileConfig,
    ctx: &mut SbpfJitContext,
    start_pc: usize,
    text: &[u8],
    lookup_syscall: &dyn Fn(u32) -> bool,
    trampoline: unsafe extern "C" fn(u64) -> u32,
) -> SbpfExitCode {
    let ver = cfg.version;
    let num_slots = text.len() / 8;
    let need_sext = !ver.explicit_sign_ext();
    let swap_sub = ver.swap_sub_imm();
    let enable_pqr = ver.enable_pqr();
    let manual_stack = ver.manual_stack_frame_bump();
    let mut pc = start_pc;

    loop {
        if pc >= num_slots {
            ctx.next_pc = pc as u64;
            ctx.exit_code = SbpfExitCode::ExecutionOverrun as u32;
            return SbpfExitCode::ExecutionOverrun;
        }
        let Ok(insn) = decode_at(ver, text, pc) else {
            ctx.next_pc = pc as u64;
            ctx.exit_code = SbpfExitCode::InvalidInstruction as u32;
            return SbpfExitCode::InvalidInstruction;
        };
        ctx.cu_remaining -= 1;
        if ctx.cu_remaining < 0 {
            ctx.next_pc = pc as u64;
            ctx.exit_code = SbpfExitCode::OutOfCompute as u32;
            return SbpfExitCode::OutOfCompute;
        }

        let next_pc = pc + insn.slots();
        match insn {
            Insn::Lddw { dst, imm } => {
                ctx.regs[dst as usize] = imm;
                pc = next_pc;
            }
            Insn::Ldx { w, dst, src, off } => {
                let va = ctx.regs[src as usize].wrapping_add(off as i64 as u64);
                let Some(p) = resolve_mem_step(ctx, va, w, false, trampoline) else {
                    ctx.next_pc = pc as u64;
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return SbpfExitCode::AccessViolation;
                };
                let mut buf = [0u8; 8];
                core::ptr::copy_nonoverlapping(p, buf.as_mut_ptr(), w.bytes() as usize);
                ctx.regs[dst as usize] = u64::from_le_bytes(buf);
                pc = next_pc;
            }
            Insn::Stx { w, dst, src, off } => {
                let va = ctx.regs[dst as usize].wrapping_add(off as i64 as u64);
                let Some(p) = resolve_mem_step(ctx, va, w, true, trampoline) else {
                    ctx.next_pc = pc as u64;
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return SbpfExitCode::AccessViolation;
                };
                let buf = ctx.regs[src as usize].to_le_bytes();
                core::ptr::copy_nonoverlapping(buf.as_ptr(), p, w.bytes() as usize);
                pc = next_pc;
            }
            Insn::StImm { w, dst, off, imm } => {
                let va = ctx.regs[dst as usize].wrapping_add(off as i64 as u64);
                let Some(p) = resolve_mem_step(ctx, va, w, true, trampoline) else {
                    ctx.next_pc = pc as u64;
                    ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                    return SbpfExitCode::AccessViolation;
                };
                let buf = (imm as i64 as u64).to_le_bytes();
                core::ptr::copy_nonoverlapping(buf.as_ptr(), p, w.bytes() as usize);
                pc = next_pc;
            }
            Insn::Alu64Imm { op, dst, imm } => {
                let d = ctx.regs[dst as usize];
                let r = imm as i64 as u64;
                let res = match op {
                    AluOp::Add => d.wrapping_add(r),
                    AluOp::Sub => if swap_sub { r.wrapping_sub(d) } else { d.wrapping_sub(r) },
                    AluOp::Mul => d.wrapping_mul(r),
                    AluOp::Div => {
                        let dv = if enable_pqr { imm as u32 as u64 } else { r };
                        if dv == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        d / dv
                    }
                    AluOp::Mod => {
                        let dv = if enable_pqr { imm as u32 as u64 } else { r };
                        if dv == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        d % dv
                    }
                    AluOp::Sdiv => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        if (d as i64) == i64::MIN && (r as i64) == -1 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideOverflow as u32; return SbpfExitCode::DivideOverflow; }
                        ((d as i64) / (r as i64)) as u64
                    }
                    AluOp::Smod => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        if (d as i64) == i64::MIN && (r as i64) == -1 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideOverflow as u32; return SbpfExitCode::DivideOverflow; }
                        ((d as i64) % (r as i64)) as u64
                    }
                    AluOp::Uhmul => (((d as u128) * (imm as u32 as u128)) >> 64) as u64,
                    AluOp::Shmul => (((d as i64 as i128) * (imm as i64 as i128)) >> 64) as u64,
                    AluOp::Hor64 => d | ((imm as u32 as u64) << 32),
                    AluOp::Or => d | r,
                    AluOp::And => d & r,
                    AluOp::Xor => d ^ r,
                    AluOp::Mov => r,
                    AluOp::Neg => (d as i64).wrapping_neg() as u64,
                    AluOp::Lsh => d.wrapping_shl(imm as u32),
                    AluOp::Rsh => d.wrapping_shr(imm as u32),
                    AluOp::Arsh => ((d as i64).wrapping_shr(imm as u32)) as u64,
                };
                ctx.regs[dst as usize] = res;
                pc = next_pc;
            }
            Insn::Alu64Reg { op, dst, src } => {
                let d = ctx.regs[dst as usize];
                let r = ctx.regs[src as usize];
                let res = match op {
                    AluOp::Add => d.wrapping_add(r),
                    AluOp::Sub => d.wrapping_sub(r),
                    AluOp::Mul => d.wrapping_mul(r),
                    AluOp::Div => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        d / r
                    }
                    AluOp::Mod => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        d % r
                    }
                    AluOp::Sdiv => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        if (d as i64) == i64::MIN && (r as i64) == -1 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideOverflow as u32; return SbpfExitCode::DivideOverflow; }
                        ((d as i64) / (r as i64)) as u64
                    }
                    AluOp::Smod => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        if (d as i64) == i64::MIN && (r as i64) == -1 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideOverflow as u32; return SbpfExitCode::DivideOverflow; }
                        ((d as i64) % (r as i64)) as u64
                    }
                    AluOp::Uhmul => (((d as u128) * (r as u128)) >> 64) as u64,
                    AluOp::Shmul => (((d as i64 as i128) * (r as i64 as i128)) >> 64) as u64,
                    AluOp::Or => d | r,
                    AluOp::And => d & r,
                    AluOp::Xor => d ^ r,
                    AluOp::Mov => r,
                    AluOp::Lsh => d.wrapping_shl(r as u32),
                    AluOp::Rsh => d.wrapping_shr(r as u32),
                    AluOp::Arsh => ((d as i64).wrapping_shr(r as u32)) as u64,
                    _ => d,
                };
                ctx.regs[dst as usize] = res;
                pc = next_pc;
            }
            Insn::Alu32Imm { op, dst, imm } => {
                let d = ctx.regs[dst as usize] as u32;
                let r = imm as u32;
                let ext = |v: u32, sx: bool| if sx { v as i32 as i64 as u64 } else { v as u64 };
                let res = match op {
                    AluOp::Add => ext(d.wrapping_add(r), need_sext),
                    AluOp::Sub => ext(if swap_sub { r.wrapping_sub(d) } else { d.wrapping_sub(r) }, need_sext),
                    AluOp::Mul => ext(d.wrapping_mul(r), !enable_pqr && need_sext),
                    AluOp::Div => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        (d / r) as u64
                    }
                    AluOp::Mod => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        (d % r) as u64
                    }
                    AluOp::Sdiv => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        if (d as i32) == i32::MIN && imm == -1 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideOverflow as u32; return SbpfExitCode::DivideOverflow; }
                        ((d as i32) / imm) as u32 as u64
                    }
                    AluOp::Smod => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        if (d as i32) == i32::MIN && imm == -1 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideOverflow as u32; return SbpfExitCode::DivideOverflow; }
                        ((d as i32) % imm) as u32 as u64
                    }
                    AluOp::Or => (d | r) as u64,
                    AluOp::And => (d & r) as u64,
                    AluOp::Xor => (d ^ r) as u64,
                    AluOp::Mov => r as u64,
                    AluOp::Neg => (d as i32).wrapping_neg() as u32 as u64,
                    AluOp::Lsh => d.wrapping_shl(r) as u64,
                    AluOp::Rsh => d.wrapping_shr(r) as u64,
                    AluOp::Arsh => ((d as i32).wrapping_shr(r) as u32) as u64,
                    _ => d as u64,
                };
                ctx.regs[dst as usize] = res;
                pc = next_pc;
            }
            Insn::Alu32Reg { op, dst, src } => {
                let d = ctx.regs[dst as usize] as u32;
                let r = ctx.regs[src as usize] as u32;
                let ext = |v: u32, sx: bool| if sx { v as i32 as i64 as u64 } else { v as u64 };
                let res = match op {
                    AluOp::Add => ext(d.wrapping_add(r), need_sext),
                    AluOp::Sub => ext(d.wrapping_sub(r), need_sext),
                    AluOp::Mul => ext(d.wrapping_mul(r), !enable_pqr && need_sext),
                    AluOp::Div => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        (d / r) as u64
                    }
                    AluOp::Mod => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        (d % r) as u64
                    }
                    AluOp::Sdiv => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        if (d as i32) == i32::MIN && (r as i32) == -1 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideOverflow as u32; return SbpfExitCode::DivideOverflow; }
                        ((d as i32) / (r as i32)) as u32 as u64
                    }
                    AluOp::Smod => {
                        if r == 0 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideByZero as u32; return SbpfExitCode::DivideByZero; }
                        if (d as i32) == i32::MIN && (r as i32) == -1 { ctx.next_pc = pc as u64; ctx.exit_code = SbpfExitCode::DivideOverflow as u32; return SbpfExitCode::DivideOverflow; }
                        ((d as i32) % (r as i32)) as u32 as u64
                    }
                    AluOp::Or => (d | r) as u64,
                    AluOp::And => (d & r) as u64,
                    AluOp::Xor => (d ^ r) as u64,
                    AluOp::Mov => ext(r, ver.explicit_sign_ext()),
                    AluOp::Lsh => d.wrapping_shl(r) as u64,
                    AluOp::Rsh => d.wrapping_shr(r) as u64,
                    AluOp::Arsh => ((d as i32).wrapping_shr(r) as u32) as u64,
                    _ => d as u64,
                };
                ctx.regs[dst as usize] = res;
                pc = next_pc;
            }
            Insn::Endian { kind, dst } => {
                let d = ctx.regs[dst as usize];
                ctx.regs[dst as usize] = match kind {
                    EndianKind::Le16 => d as u16 as u64,
                    EndianKind::Le32 => d as u32 as u64,
                    EndianKind::Le64 => d,
                    EndianKind::Be16 => (d as u16).swap_bytes() as u64,
                    EndianKind::Be32 => (d as u32).swap_bytes() as u64,
                    EndianKind::Be64 => d.swap_bytes(),
                };
                pc = next_pc;
            }
            Insn::Ja { off } => {
                pc = ((pc as isize) + 1 + (off as isize)) as usize;
            }
            Insn::Jcc64Imm { cond, dst, off, imm } => {
                let a = ctx.regs[dst as usize];
                let b = imm as i64 as u64;
                pc = if eval_cond64(cond, a, b) { ((pc as isize) + 1 + (off as isize)) as usize } else { next_pc };
            }
            Insn::Jcc64Reg { cond, dst, src, off } => {
                let a = ctx.regs[dst as usize];
                let b = ctx.regs[src as usize];
                pc = if eval_cond64(cond, a, b) { ((pc as isize) + 1 + (off as isize)) as usize } else { next_pc };
            }
            Insn::Jcc32Imm { cond, dst, off, imm } => {
                let a = ctx.regs[dst as usize] as u32;
                let b = imm as u32;
                pc = if eval_cond32(cond, a, b) { ((pc as isize) + 1 + (off as isize)) as usize } else { next_pc };
            }
            Insn::Jcc32Reg { cond, dst, src, off } => {
                let a = ctx.regs[dst as usize] as u32;
                let b = ctx.regs[src as usize] as u32;
                pc = if eval_cond32(cond, a, b) { ((pc as isize) + 1 + (off as isize)) as usize } else { next_pc };
            }
            Insn::CallImm { target_pc } => {
                if (ctx.call_depth as usize) >= cfg.max_call_depth - 1 {
                    ctx.next_pc = pc as u64;
                    ctx.exit_code = SbpfExitCode::CallDepthExceeded as u32;
                    return SbpfExitCode::CallDepthExceeded;
                }
                let d = ctx.call_depth as usize;
                ctx.frames[d].saved_r6 = ctx.regs[6];
                ctx.frames[d].saved_r7 = ctx.regs[7];
                ctx.frames[d].saved_r8 = ctx.regs[8];
                ctx.frames[d].saved_r9 = ctx.regs[9];
                ctx.frames[d].saved_r10 = ctx.regs[10];
                ctx.frames[d].return_pc = next_pc as u64;
                ctx.call_depth += 1;
                if !manual_stack {
                    ctx.regs[10] = ctx.regs[10].wrapping_add(cfg.stack_frame_size as u64);
                }
                pc = target_pc;
            }
            Insn::CallSyscall { hash } => {
                if !lookup_syscall(hash) {
                    ctx.next_pc = pc as u64;
                    ctx.exit_code = SbpfExitCode::UnsupportedInstruction as u32;
                    return SbpfExitCode::UnsupportedInstruction;
                }
                ctx.cb_kind = CB_KIND_SYSCALL as u32;
                ctx.syscall_or_op = hash as u64;
                ctx.next_pc = pc as u64;
                let rc = trampoline(ctx as *mut SbpfJitContext as u64);
                if rc != 0 {
                    return SbpfExitCode::from_u32(ctx.exit_code);
                }
                pc = next_pc;
            }
            Insn::CallReg { reg } => {
                if (ctx.call_depth as usize) >= cfg.max_call_depth - 1 {
                    ctx.next_pc = pc as u64;
                    ctx.exit_code = SbpfExitCode::CallDepthExceeded as u32;
                    return SbpfExitCode::CallDepthExceeded;
                }
                let va = ctx.regs[reg as usize];
                if va < cfg.text_vaddr || ((va - cfg.text_vaddr) & 7) != 0 {
                    ctx.next_pc = pc as u64;
                    ctx.exit_code = SbpfExitCode::CallOutsideTextSegment as u32;
                    return SbpfExitCode::CallOutsideTextSegment;
                }
                let slot = ((va - cfg.text_vaddr) >> 3) as usize;
                if slot >= num_slots {
                    ctx.next_pc = pc as u64;
                    ctx.exit_code = SbpfExitCode::CallOutsideTextSegment as u32;
                    return SbpfExitCode::CallOutsideTextSegment;
                }
                let d = ctx.call_depth as usize;
                ctx.frames[d].saved_r6 = ctx.regs[6];
                ctx.frames[d].saved_r7 = ctx.regs[7];
                ctx.frames[d].saved_r8 = ctx.regs[8];
                ctx.frames[d].saved_r9 = ctx.regs[9];
                ctx.frames[d].saved_r10 = ctx.regs[10];
                ctx.frames[d].return_pc = next_pc as u64;
                ctx.call_depth += 1;
                if !manual_stack {
                    ctx.regs[10] = ctx.regs[10].wrapping_add(cfg.stack_frame_size as u64);
                }
                pc = slot;
            }
            Insn::Exit => {
                if ctx.call_depth == 0 {
                    ctx.exit_code = SbpfExitCode::Ok as u32;
                    return SbpfExitCode::Ok;
                }
                ctx.call_depth -= 1;
                let d = ctx.call_depth as usize;
                ctx.regs[6] = ctx.frames[d].saved_r6;
                ctx.regs[7] = ctx.frames[d].saved_r7;
                ctx.regs[8] = ctx.frames[d].saved_r8;
                ctx.regs[9] = ctx.frames[d].saved_r9;
                ctx.regs[10] = ctx.frames[d].saved_r10;
                pc = ctx.frames[d].return_pc as usize;
            }
        }
    }
}

fn eval_cond64(c: JmpCond, a: u64, b: u64) -> bool {
    match c {
        JmpCond::Eq => a == b,
        JmpCond::Ne => a != b,
        JmpCond::Gt => a > b,
        JmpCond::Ge => a >= b,
        JmpCond::Lt => a < b,
        JmpCond::Le => a <= b,
        JmpCond::Sgt => (a as i64) > (b as i64),
        JmpCond::Sge => (a as i64) >= (b as i64),
        JmpCond::Slt => (a as i64) < (b as i64),
        JmpCond::Sle => (a as i64) <= (b as i64),
        JmpCond::Set => (a & b) != 0,
    }
}

fn eval_cond32(c: JmpCond, a: u32, b: u32) -> bool {
    match c {
        JmpCond::Eq => a == b,
        JmpCond::Ne => a != b,
        JmpCond::Gt => a > b,
        JmpCond::Ge => a >= b,
        JmpCond::Lt => a < b,
        JmpCond::Le => a <= b,
        JmpCond::Sgt => (a as i32) > (b as i32),
        JmpCond::Sge => (a as i32) >= (b as i32),
        JmpCond::Slt => (a as i32) < (b as i32),
        JmpCond::Sle => (a as i32) <= (b as i32),
        JmpCond::Set => (a & b) != 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mmap_code_buf_strict_wx_permissions() {
        let code = MmapCodeBuf::from_words(&[enc_ret()]).expect("from_words");
        let base = code.base_addr() as usize;
        let maps = std::fs::read_to_string("/proc/self/maps").expect("/proc/self/maps");
        let mut matched = false;
        for line in maps.lines() {
            let Some((range, rest)) = line.split_once(' ') else {
                continue;
            };
            let Some(perms) = rest.split_whitespace().next() else {
                continue;
            };
            if let Some((s, e)) = range.split_once('-') {
                if let (Ok(start), Ok(end)) =
                    (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
                {
                    if base >= start && base < end {
                        assert_eq!(perms, "r-xp", "expected strict RX perms for JIT code, got {perms}");
                        matched = true;
                        break;
                    }
                }
            }
        }
        assert!(matched, "MmapCodeBuf base {base:#x} not found in /proc/self/maps");
    }

    #[test]
    fn test_callx_uncompiled_stub_rejects_bcond_overflow() {
        let mut e = Emitter::new(260_100);
        e.words.resize(260_050, enc_ret());
        e.cold_stubs.push(ColdStub::CallxUncompiled {
            branch_word: 0,
            ret_pc: 1,
            manual_stack: false,
            stack_frame_size: 4096,
        });
        let err = flush_cold_stubs(&mut e, 0).unwrap_err();
        assert_eq!(err, "CallxUncompiled cold stub out of B.cond range");
    }
}
