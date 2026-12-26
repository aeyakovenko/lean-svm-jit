//! Complete Solana SVM syscall trampoline and handlers (zero external dependencies).
//!
//! Invoked directly from JIT-compiled x86-64 machine code via `ctx.trampoline_ptr`
//! (`extern "C" fn(*mut JitContext) -> u32`, returning `0` to continue or `1` to halt).

use crate::crypto::{
    create_program_address, edwards25519_add, edwards25519_mul, edwards25519_multiscalar_mul,
    edwards25519_sub, is_on_ed25519_curve, murmur3_32, ristretto255_add, ristretto255_mul,
    ristretto255_multiscalar_mul, ristretto255_sub, ristretto255_validate, secp256k1_recover,
    Keccak256, Sha256, Sha512,
};
use crate::crypto_ext::{
    alt_bn128_g1_add, alt_bn128_g1_compress, alt_bn128_g1_decompress, alt_bn128_g1_mul,
    alt_bn128_g2_add, alt_bn128_g2_compress, alt_bn128_g2_decompress, alt_bn128_g2_mul,
    alt_bn128_pairing, big_mod_exp_cu_cost, big_mod_exp_le, poseidon_bn254_x5, Blake3,
};
use crate::jit::{ExitCode, JitContext};
use crate::memory::{
    translate_guest_slice, translate_guest_slice_mut, InvokeAccount, SerializedInput,
};

/// Solana Clock sysvar (40 bytes, exact ABI layout).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockData {
    pub slot: u64,
    pub epoch_start_timestamp: i64,
    pub epoch: u64,
    pub leader_schedule_epoch: u64,
    pub unix_timestamp: i64,
}

impl Default for ClockData {
    fn default() -> Self {
        Self {
            slot: 0,
            epoch_start_timestamp: 0,
            epoch: 0,
            leader_schedule_epoch: 1,
            unix_timestamp: 0,
        }
    }
}

impl ClockData {
    pub fn to_bytes(&self) -> [u8; 40] {
        let mut out = [0u8; 40];
        out[0..8].copy_from_slice(&self.slot.to_le_bytes());
        out[8..16].copy_from_slice(&self.epoch_start_timestamp.to_le_bytes());
        out[16..24].copy_from_slice(&self.epoch.to_le_bytes());
        out[24..32].copy_from_slice(&self.leader_schedule_epoch.to_le_bytes());
        out[32..40].copy_from_slice(&self.unix_timestamp.to_le_bytes());
        out
    }

    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < 40 {
            return None;
        }
        Some(Self {
            slot: u64::from_le_bytes(b[0..8].try_into().ok()?),
            epoch_start_timestamp: i64::from_le_bytes(b[8..16].try_into().ok()?),
            epoch: u64::from_le_bytes(b[16..24].try_into().ok()?),
            leader_schedule_epoch: u64::from_le_bytes(b[24..32].try_into().ok()?),
            unix_timestamp: i64::from_le_bytes(b[32..40].try_into().ok()?),
        })
    }
}

/// Solana Rent sysvar (17 bytes, exact ABI layout).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RentData {
    pub lamports_per_byte_year: u64,
    pub exemption_threshold: f64,
    pub burn_percent: u8,
}

impl Default for RentData {
    fn default() -> Self {
        // Exact Agave 4.x / SIMD-0194 + SIMD-0437 (`set_lamports_per_byte_to_5080`) defaults
        Self {
            lamports_per_byte_year: 5080,
            exemption_threshold: 1.0,
            burn_percent: 50,
        }
    }
}

impl RentData {
    pub fn to_bytes(&self) -> [u8; 17] {
        let mut out = [0u8; 17];
        out[0..8].copy_from_slice(&self.lamports_per_byte_year.to_le_bytes());
        out[8..16].copy_from_slice(&self.exemption_threshold.to_bits().to_le_bytes());
        out[16] = self.burn_percent;
        out
    }

    pub fn minimum_balance(&self, data_len: usize) -> u64 {
        let bytes = (data_len as u64).saturating_add(128);
        ((bytes * self.lamports_per_byte_year) as f64 * self.exemption_threshold) as u64
    }

    pub fn is_exempt(&self, lamports: u64, data_len: usize) -> bool {
        lamports >= self.minimum_balance(data_len)
    }
}

/// Callback invoked for `sol_invoke_signed_c` / `sol_invoke_signed_rust`.
pub type CpiCallback<'a> = &'a mut dyn FnMut(
    &[u8; 32],             // callee program_id
    &[u8],                 // ix_data
    &[([u8; 32], bool, bool)], // (pubkey, is_signer, is_writable)
    &[[u8; 32]],           // derived PDA signers
    &mut [InvokeAccount],  // caller accounts (synced in/out)
    &mut i64,              // cu_remaining
    &mut Vec<String>,      // logs
    &mut ([u8; 32], Vec<u8>), // return_data
    usize,                 // next stack_height
) -> Result<(), u64>;

/// Host state attached to `JitContext.user_data` during a single BPF program invocation.
pub struct SyscallState<'a> {
    pub program_id: [u8; 32],
    pub stack_height: usize,
    pub clock: ClockData,
    pub rent: RentData,
    pub logs: &'a mut Vec<String>,
    pub return_data: &'a mut ([u8; 32], Vec<u8>),
    pub caller_accounts: &'a mut [InvokeAccount],
    pub ser_input: &'a mut SerializedInput,
    pub cpi_cb: CpiCallback<'a>,
    pub custom_error: Option<u64>,
    pub heap_pos: usize,
}

// Precomputed Solana Murmur3-32 syscall hashes
pub struct SyscallHashes {
    pub abort: u32,
    pub sol_panic: u32,
    pub sol_log: u32,
    pub sol_log_64: u32,
    pub sol_log_cu: u32,
    pub sol_log_pubkey: u32,
    pub sol_log_data: u32,
    pub sol_memcpy: u32,
    pub sol_memmove: u32,
    pub sol_memset: u32,
    pub sol_memcmp: u32,
    pub sol_sha256: u32,
    pub sol_keccak256: u32,
    pub sol_blake3: u32,
    pub sol_sha512: u32,
    pub sol_secp256k1_recover: u32,
    pub sol_curve_validate_point: u32,
    pub sol_curve_group_op: u32,
    pub sol_curve_multiscalar_mul: u32,
    pub sol_big_mod_exp: u32,
    pub sol_poseidon: u32,
    pub sol_alt_bn128_group_op: u32,
    pub sol_alt_bn128_compression: u32,
    pub sol_get_clock: u32,
    pub sol_get_rent: u32,
    pub sol_get_epoch_schedule: u32,
    pub sol_get_epoch_rewards: u32,
    pub sol_get_last_restart_slot: u32,
    pub sol_get_sysvar: u32,
    pub sol_get_processed_sibling_ix: u32,
    pub sol_create_pda: u32,
    pub sol_try_find_pda: u32,
    pub sol_set_return_data: u32,
    pub sol_get_return_data: u32,
    pub sol_get_stack_height: u32,
    pub sol_remaining_cu: u32,
    pub sol_alloc_free: u32,
    pub sol_invoke_signed_c: u32,
    pub sol_invoke_signed_rust: u32,
}

impl SyscallHashes {
    pub const fn compute() -> Self {
        Self {
            abort: murmur3_32(b"abort"),
            sol_panic: murmur3_32(b"sol_panic_"),
            sol_log: murmur3_32(b"sol_log_"),
            sol_log_64: murmur3_32(b"sol_log_64_"),
            sol_log_cu: murmur3_32(b"sol_log_compute_units_"),
            sol_log_pubkey: murmur3_32(b"sol_log_pubkey"),
            sol_log_data: murmur3_32(b"sol_log_data"),
            sol_memcpy: murmur3_32(b"sol_memcpy_"),
            sol_memmove: murmur3_32(b"sol_memmove_"),
            sol_memset: murmur3_32(b"sol_memset_"),
            sol_memcmp: murmur3_32(b"sol_memcmp_"),
            sol_sha256: murmur3_32(b"sol_sha256"),
            sol_keccak256: murmur3_32(b"sol_keccak256"),
            sol_blake3: murmur3_32(b"sol_blake3"),
            sol_sha512: murmur3_32(b"sol_sha512"),
            sol_secp256k1_recover: murmur3_32(b"sol_secp256k1_recover"),
            sol_curve_validate_point: murmur3_32(b"sol_curve_validate_point"),
            sol_curve_group_op: murmur3_32(b"sol_curve_group_op"),
            sol_curve_multiscalar_mul: murmur3_32(b"sol_curve_multiscalar_mul"),
            sol_big_mod_exp: murmur3_32(b"sol_big_mod_exp"),
            sol_poseidon: murmur3_32(b"sol_poseidon"),
            sol_alt_bn128_group_op: murmur3_32(b"sol_alt_bn128_group_op"),
            sol_alt_bn128_compression: murmur3_32(b"sol_alt_bn128_compression"),
            sol_get_clock: murmur3_32(b"sol_get_clock_sysvar"),
            sol_get_rent: murmur3_32(b"sol_get_rent_sysvar"),
            sol_get_epoch_schedule: murmur3_32(b"sol_get_epoch_schedule_sysvar"),
            sol_get_epoch_rewards: murmur3_32(b"sol_get_epoch_rewards_sysvar"),
            sol_get_last_restart_slot: murmur3_32(b"sol_get_last_restart_slot"),
            sol_get_sysvar: murmur3_32(b"sol_get_sysvar"),
            sol_get_processed_sibling_ix: murmur3_32(b"sol_get_processed_sibling_instruction"),
            sol_create_pda: murmur3_32(b"sol_create_program_address"),
            sol_try_find_pda: murmur3_32(b"sol_try_find_program_address"),
            sol_set_return_data: murmur3_32(b"sol_set_return_data"),
            sol_get_return_data: murmur3_32(b"sol_get_return_data"),
            sol_get_stack_height: murmur3_32(b"sol_get_stack_height"),
            sol_remaining_cu: murmur3_32(b"sol_remaining_compute_units"),
            sol_alloc_free: murmur3_32(b"sol_alloc_free_"),
            sol_invoke_signed_c: murmur3_32(b"sol_invoke_signed_c"),
            sol_invoke_signed_rust: murmur3_32(b"sol_invoke_signed_rust"),
        }
    }

    pub const fn is_supported(&self, hash: u32) -> bool {
        hash == self.abort
            || hash == self.sol_panic
            || hash == self.sol_log
            || hash == self.sol_log_64
            || hash == self.sol_log_cu
            || hash == self.sol_log_pubkey
            || hash == self.sol_log_data
            || hash == self.sol_memcpy
            || hash == self.sol_memmove
            || hash == self.sol_memset
            || hash == self.sol_memcmp
            || hash == self.sol_sha256
            || hash == self.sol_keccak256
            || hash == self.sol_blake3
            || hash == self.sol_sha512
            || hash == self.sol_secp256k1_recover
            || hash == self.sol_curve_validate_point
            || hash == self.sol_curve_group_op
            || hash == self.sol_curve_multiscalar_mul
            || hash == self.sol_big_mod_exp
            || hash == self.sol_poseidon
            || hash == self.sol_alt_bn128_group_op
            || hash == self.sol_alt_bn128_compression
            || hash == self.sol_get_clock
            || hash == self.sol_get_rent
            || hash == self.sol_get_epoch_schedule
            || hash == self.sol_get_epoch_rewards
            || hash == self.sol_get_last_restart_slot
            || hash == self.sol_get_sysvar
            || hash == self.sol_get_processed_sibling_ix
            || hash == self.sol_create_pda
            || hash == self.sol_try_find_pda
            || hash == self.sol_set_return_data
            || hash == self.sol_get_return_data
            || hash == self.sol_get_stack_height
            || hash == self.sol_remaining_cu
            || hash == self.sol_alloc_free
            || hash == self.sol_invoke_signed_c
            || hash == self.sol_invoke_signed_rust
    }
}

/// Compile-time precomputed Murmur3-32 syscall hash table (ZERO runtime hashing per syscall!).
pub const SYSCALL_HASHES: SyscallHashes = SyscallHashes::compute();

/// Sentinel stored in `SyscallState::custom_error` when `sol_memcpy_` detects overlapping buffers.
pub const SYSCALL_ERR_COPY_OVERLAPPING: u64 = u64::MAX - 1;
/// A CPI is missing its program account, an instruction account or an account info.
pub(crate) const SYSCALL_ERR_MISSING_ACCOUNT: u64 = u64::MAX - 2;
/// The accounts a CPI passes do not balance.
pub(crate) const SYSCALL_ERR_UNBALANCED: u64 = u64::MAX - 3;
/// A CPI asks for a signer or writable privilege the caller does not have.
pub(crate) const SYSCALL_ERR_PRIVILEGE: u64 = u64::MAX - 4;

/// Agave rejects a typed guest pointer that is not aligned for its type ("Unaligned pointer").
/// Guest regions are aligned on the host, so the guest address decides.
fn unaligned(vaddr: u64, align: u64) -> bool {
    vaddr % align != 0
}

/// Abort the syscall if any of the typed pointers is unaligned.
macro_rules! require_aligned {
    ($ctx:expr, $align:expr, $($vaddr:expr),+) => {
        if $(unaligned($vaddr, $align))||+ {
            $ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
    };
}

/// Unsigned, overflow-proof compute-unit deduction.
/// Monotonically decreases `ctx.cu_remaining` (never wraps, never adds CUs for any `cost: u64`).
fn consume_cu(ctx: &mut JitContext, cost: u64) -> bool {
    if ctx.cu_remaining < 0 || cost > (ctx.cu_remaining as u64) {
        ctx.cu_remaining = -1;
        ctx.exit_code = ExitCode::OutOfCompute as u32;
        false
    } else {
        ctx.cu_remaining -= cost as i64;
        true
    }
}

/// Zero-dependency Base58 encoder (Bitcoin/Solana alphabet) for `sol_log_pubkey` and `Program return:`.
pub(crate) fn base58_encode(input: &[u8]) -> String {
    const ALPHABET: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    let zeros = input.iter().take_while(|&&b| b == 0).count();
    let mut digits: Vec<u8> = Vec::with_capacity((input.len() - zeros) * 138 / 100 + 1);
    for &byte in &input[zeros..] {
        let mut carry = byte as u32;
        for d in digits.iter_mut() {
            carry += (*d as u32) << 8;
            *d = (carry % 58) as u8;
            carry /= 58;
        }
        while carry > 0 {
            digits.push((carry % 58) as u8);
            carry /= 58;
        }
    }
    let mut out = String::with_capacity(zeros + digits.len());
    for _ in 0..zeros {
        out.push('1');
    }
    for &d in digits.iter().rev() {
        out.push(ALPHABET[d as usize] as char);
    }
    out
}

/// Zero-dependency standard Base64 encoder (RFC 4648 with `=` padding) for `Program data:` / `Program return:`.
pub(crate) fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push('=');
    }
    out
}

/// System V AMD64 C trampoline called directly by JITted x86-64 code on `callSyscall`.
/// Returns `0` to resume guest execution, or `1` to halt immediately (`ctx.exit_code` already set).
///
/// # Safety
/// `ctx_ptr` must be a valid `*mut JitContext` with `user_data` pointing to `SyscallState`.
pub unsafe extern "C" fn syscall_trampoline(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut JitContext);
    if ctx.user_data.is_null() {
        ctx.exit_code = ExitCode::SyscallAbort as u32;
        return 1;
    }
    let state = &mut *(ctx.user_data as *mut SyscallState<'_>);
    let h = &SYSCALL_HASHES;
    let hash = ctx.syscall_hash as u32;
    let (r1, r2, r3, r4, r5) = (
        ctx.regs[1],
        ctx.regs[2],
        ctx.regs[3],
        ctx.regs[4],
        ctx.regs[5],
    );

    if hash == h.abort || hash == h.sol_panic {
        if hash == h.sol_panic {
            // Exact Agave 4.x `SyscallPanic`: charges `len` CUs before aborting!
            if !consume_cu(ctx, r2) {
                return 1;
            }
            if let Ok(len) = usize::try_from(r2) {
                if let Some(msg) = translate_guest_slice(&ctx.regions, r1, len, false) {
                    let s = String::from_utf8_lossy(msg);
                    state.logs.push(format!("Program panicked: {s}"));
                }
            }
        }
        ctx.exit_code = ExitCode::SyscallAbort as u32;
        return 1;
    }

    if hash == h.sol_log {
        // Exact Agave 4.x: `max(syscall_base_cost (100), len)`
        if !consume_cu(ctx, 100u64.max(r2)) {
            return 1;
        }
        let Ok(len) = usize::try_from(r2) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(bytes) = translate_guest_slice(&ctx.regions, r1, len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Ok(msg) = std::str::from_utf8(bytes) else {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        };
        state.logs.push(format!("Program log: {msg}"));
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_log_64 {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        state.logs.push(format!(
            "Program log: {r1:#x}, {r2:#x}, {r3:#x}, {r4:#x}, {r5:#x}"
        ));
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_log_cu {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        state.logs.push(format!(
            "Program consumption: {} units remaining",
            ctx.cu_remaining.max(0)
        ));
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_log_pubkey {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        let Some(bytes) = translate_guest_slice(&ctx.regions, r1, 32, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut k = [0u8; 32];
        k.copy_from_slice(bytes);
        state.logs.push(format!("Program log: {}", base58_encode(&k)));
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_log_data {
        // Exact Agave 4.x: `100 + 100 * fields.len + sum(field.len)` using overflow-proof `u64`
        if !consume_cu(ctx, 100) {
            return 1;
        }
        let Some(hdr_bytes) = r2.checked_mul(16).and_then(|n| usize::try_from(n).ok()) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Ok(count) = usize::try_from(r2) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        if count > 0 {
            require_aligned!(ctx, 8, r1);
        }
        let Some(fields_bytes) = translate_guest_slice(&ctx.regions, r1, hdr_bytes, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        if !consume_cu(ctx, r2.saturating_mul(100)) {
            return 1;
        }
        let mut total_bytes: u64 = 0;
        for i in 0..count {
            let len_u64 = u64::from_le_bytes(fields_bytes[i * 16 + 8..i * 16 + 16].try_into().unwrap());
            total_bytes = total_bytes.saturating_add(len_u64);
        }
        if !consume_cu(ctx, total_bytes) {
            return 1;
        }
        let mut encoded = Vec::with_capacity(count);
        for i in 0..count {
            let ptr = u64::from_le_bytes(fields_bytes[i * 16..i * 16 + 8].try_into().unwrap());
            let len_u64 = u64::from_le_bytes(fields_bytes[i * 16 + 8..i * 16 + 16].try_into().unwrap());
            let Ok(len) = usize::try_from(len_u64) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let Some(slice) = translate_guest_slice(&ctx.regions, ptr, len, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            encoded.push(base64_encode(slice));
        }
        state.logs.push(format!("Program data: {}", encoded.join(" ")));
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_memcpy || hash == h.sol_memmove {
        // Exact Agave 4.x `mem_op_consume`: `max(mem_op_base_cost (10), len / cpi_bytes_per_unit (250))`
        if !consume_cu(ctx, 10u64.max(r3 / 250)) {
            return 1;
        }
        if hash == h.sol_memcpy && r3 > 0 && r1.abs_diff(r2) < r3 {
            state.custom_error = Some(SYSCALL_ERR_COPY_OVERLAPPING);
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        let Ok(len) = usize::try_from(r3) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(src_bytes) = translate_guest_slice(&ctx.regions, r2, len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let src_ptr = src_bytes.as_ptr();
        let Some(dst_bytes) = translate_guest_slice_mut(&ctx.regions, r1, len) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let dst_ptr = dst_bytes.as_mut_ptr();
        if len > 0 {
            // `ptr::copy` handles both overlapping (`memmove`) and non-overlapping (`memcpy`)
            // with zero heap allocation and full hardware SIMD vectorization!
            core::ptr::copy(src_ptr, dst_ptr, len);
        }
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_memset {
        if !consume_cu(ctx, 10u64.max(r3 / 250)) {
            return 1;
        }
        let Ok(len) = usize::try_from(r3) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(dst_bytes) = translate_guest_slice_mut(&ctx.regions, r1, len) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        dst_bytes.fill(r2 as u8);
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_memcmp {
        if !consume_cu(ctx, 10u64.max(r3 / 250)) {
            return 1;
        }
        let Ok(len) = usize::try_from(r3) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(s1) = translate_guest_slice(&ctx.regions, r1, len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(s2) = translate_guest_slice(&ctx.regions, r2, len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let diff: i32 = if s1 == s2 {
            0
        } else {
            let mut d = 0i32;
            for i in 0..len {
                if s1[i] != s2[i] {
                    d = (s1[i] as i32) - (s2[i] as i32);
                    break;
                }
            }
            d
        };
        require_aligned!(ctx, 4, r4);
        let Some(res_out) = translate_guest_slice_mut(&ctx.regions, r4, 4) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        res_out.copy_from_slice(&diff.to_le_bytes());
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_sha256 || hash == h.sol_keccak256 || hash == h.sol_blake3 || hash == h.sol_sha512 {
        let count = r2 as usize;
        if count > 20_000 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        // Exact Agave 4.x `SyscallHash`: `85 + sum_i max(10, slice_i.len / 2)`
        if !consume_cu(ctx, 85) {
            return 1;
        }
        if count > 0 {
            require_aligned!(ctx, 8, r1);
        }
        let Some(vecs) = translate_guest_slice(&ctx.regions, r1, count.saturating_mul(16), false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        enum ActiveHasher {
            Sha256(Sha256),
            Keccak256(Keccak256),
            Blake3(Box<Blake3>),
            Sha512(Sha512),
        }
        let mut hasher = if hash == h.sol_sha256 {
            ActiveHasher::Sha256(Sha256::new())
        } else if hash == h.sol_keccak256 {
            ActiveHasher::Keccak256(Keccak256::new())
        } else if hash == h.sol_blake3 {
            ActiveHasher::Blake3(Box::new(Blake3::new()))
        } else {
            ActiveHasher::Sha512(Sha512::new())
        };
        for i in 0..count {
            let ptr = u64::from_le_bytes(vecs[i * 16..i * 16 + 8].try_into().unwrap());
            let len_u64 = u64::from_le_bytes(vecs[i * 16 + 8..i * 16 + 16].try_into().unwrap());
            let Ok(len) = usize::try_from(len_u64) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let Some(chunk) = translate_guest_slice(&ctx.regions, ptr, len, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            if !consume_cu(ctx, 10u64.max(len_u64 / 2)) {
                return 1;
            }
            match &mut hasher {
                ActiveHasher::Sha256(s) => s.update(chunk),
                ActiveHasher::Keccak256(k) => k.update(chunk),
                ActiveHasher::Blake3(b) => b.update(chunk),
                ActiveHasher::Sha512(s) => s.update(chunk),
            }
        }
        match hasher {
            ActiveHasher::Sha512(s) => {
                let digest = s.finalize();
                let Some(out) = translate_guest_slice_mut(&ctx.regions, r3, 64) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                out.copy_from_slice(&digest);
            }
            other => {
                let digest = match other {
                    ActiveHasher::Sha256(s) => s.finalize(),
                    ActiveHasher::Keccak256(k) => k.finalize(),
                    ActiveHasher::Blake3(b) => b.finalize(),
                    ActiveHasher::Sha512(_) => unreachable!(),
                };
                let Some(out) = translate_guest_slice_mut(&ctx.regions, r3, 32) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                out.copy_from_slice(&digest);
            }
        }
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_secp256k1_recover {
        // Exact Agave 4.x `secp256k1_recover_cost = 25_000`
        if !consume_cu(ctx, 25_000) {
            return 1;
        }
        // Validate output buffer is writable before reading inputs (matches Agave order)
        if translate_guest_slice_mut(&ctx.regions, r4, 64).is_none() {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        }
        let Some(hash_bytes) = translate_guest_slice(&ctx.regions, r1, 32, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(sig_bytes) = translate_guest_slice(&ctx.regions, r3, 64, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let hash_arr: [u8; 32] = hash_bytes.try_into().unwrap();
        let sig_arr: [u8; 64] = sig_bytes.try_into().unwrap();
        match secp256k1_recover(&hash_arr, r2, &sig_arr) {
            Ok(pubkey) => {
                let Some(out) = translate_guest_slice_mut(&ctx.regions, r4, 64) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                out.copy_from_slice(&pubkey);
                ctx.regs[0] = 0;
            }
            Err(code) => {
                ctx.regs[0] = code;
            }
        }
        return 0;
    }

    if hash == h.sol_curve_validate_point {
        // CURVE25519_EDWARDS = 0 (159 CU), CURVE25519_RISTRETTO = 1 (169 CU)
        let (cost, is_ristretto) = match r1 {
            0 => (159u64, false),
            1 => (169u64, true),
            _ => {
                ctx.exit_code = ExitCode::SyscallAbort as u32;
                return 1;
            }
        };
        if !consume_cu(ctx, cost) {
            return 1;
        }
        let Some(pt_bytes) = translate_guest_slice(&ctx.regions, r2, 32, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let pt: [u8; 32] = pt_bytes.try_into().unwrap();
        let valid = if is_ristretto {
            ristretto255_validate(&pt)
        } else {
            is_on_ed25519_curve(&pt)
        };
        ctx.regs[0] = if valid { 0 } else { 1 };
        return 0;
    }

    if hash == h.sol_curve_group_op {
        // curve_id: 0 = Edwards, 1 = Ristretto; group_op: 0 = ADD, 1 = SUB, 2 = MUL
        let cost = match (r1, r2) {
            (0, 0) => 473u64,
            (0, 1) => 475u64,
            (0, 2) => 2_177u64,
            (1, 0) => 521u64,
            (1, 1) => 519u64,
            (1, 2) => 2_208u64,
            _ => {
                ctx.exit_code = ExitCode::SyscallAbort as u32;
                return 1;
            }
        };
        if !consume_cu(ctx, cost) {
            return 1;
        }
        let Some(lhs_bytes) = translate_guest_slice(&ctx.regions, r3, 32, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(rhs_bytes) = translate_guest_slice(&ctx.regions, r4, 32, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let lhs: [u8; 32] = lhs_bytes.try_into().unwrap();
        let rhs: [u8; 32] = rhs_bytes.try_into().unwrap();
        let res = match (r1, r2) {
            (0, 0) => edwards25519_add(&lhs, &rhs),
            (0, 1) => edwards25519_sub(&lhs, &rhs),
            (0, 2) => edwards25519_mul(&lhs, &rhs),
            (1, 0) => ristretto255_add(&lhs, &rhs),
            (1, 1) => ristretto255_sub(&lhs, &rhs),
            (1, 2) => ristretto255_mul(&lhs, &rhs),
            _ => None,
        };
        match res {
            Some(out_pt) => {
                let Some(dst) = translate_guest_slice_mut(&ctx.regions, r5, 32) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                dst.copy_from_slice(&out_pt);
                ctx.regs[0] = 0;
            }
            None => {
                ctx.regs[0] = 1;
            }
        }
        return 0;
    }

    if hash == h.sol_curve_multiscalar_mul {
        // r1 = curve_id (0=Edwards, 1=Ristretto), r2 = scalars_addr, r3 = points_addr,
        // r4 = points_len (<= 512), r5 = result_point_addr
        if r4 > 512 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        let (base_cost, inc_cost, is_ristretto) = match r1 {
            0 => (2_273u64, 758u64, false),
            1 => (2_303u64, 788u64, true),
            _ => {
                ctx.exit_code = ExitCode::SyscallAbort as u32;
                return 1;
            }
        };
        let cost = base_cost.saturating_add(inc_cost.saturating_mul(r4.saturating_sub(1)));
        if !consume_cu(ctx, cost) {
            return 1;
        }
        let n = r4 as usize;
        let byte_len = n * 32;
        let Some(scalars_bytes) = translate_guest_slice(&ctx.regions, r2, byte_len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(points_bytes) = translate_guest_slice(&ctx.regions, r3, byte_len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut scalars = Vec::with_capacity(n);
        let mut points = Vec::with_capacity(n);
        for i in 0..n {
            scalars.push(scalars_bytes[i * 32..(i + 1) * 32].try_into().unwrap());
            points.push(points_bytes[i * 32..(i + 1) * 32].try_into().unwrap());
        }
        let res = if is_ristretto {
            ristretto255_multiscalar_mul(&scalars, &points)
        } else {
            edwards25519_multiscalar_mul(&scalars, &points)
        };
        match res {
            Some(out_pt) => {
                let Some(dst) = translate_guest_slice_mut(&ctx.regions, r5, 32) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                dst.copy_from_slice(&out_pt);
                ctx.regs[0] = 0;
            }
            None => {
                ctx.regs[0] = 1;
            }
        }
        return 0;
    }

    if hash == h.sol_big_mod_exp {
        // Exact Agave 4.3.2 / SIMD-0529 `SyscallBigModExp`:
        // r1 = params_addr (BigModExpParams: 6 * u64 = 48 bytes), r2 = result_addr
        if !consume_cu(ctx, 422) {
            return 1;
        }
        let Some(pbytes) = translate_guest_slice(&ctx.regions, r1, 48, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let base_addr = u64::from_le_bytes(pbytes[0..8].try_into().unwrap());
        let base_len = u64::from_le_bytes(pbytes[8..16].try_into().unwrap());
        let exp_addr = u64::from_le_bytes(pbytes[16..24].try_into().unwrap());
        let exp_len = u64::from_le_bytes(pbytes[24..32].try_into().unwrap());
        let mod_addr = u64::from_le_bytes(pbytes[32..40].try_into().unwrap());
        let mod_len = u64::from_le_bytes(pbytes[40..48].try_into().unwrap());
        if base_len > 512 || exp_len > 512 || mod_len > 512 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        let Some(exp_slice) = translate_guest_slice(&ctx.regions, exp_addr, exp_len as usize, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(op_cost) = big_mod_exp_cu_cost(base_len, mod_len, exp_slice) else {
            ctx.cu_remaining = -1;
            ctx.exit_code = ExitCode::OutOfCompute as u32;
            return 1;
        };
        if !consume_cu(ctx, op_cost) {
            return 1;
        }
        let Some(base_slice) = translate_guest_slice(&ctx.regions, base_addr, base_len as usize, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(mod_slice) = translate_guest_slice(&ctx.regions, mod_addr, mod_len as usize, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(val) = big_mod_exp_le(base_slice, exp_slice, mod_slice) else {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        };
        let Some(dst) = translate_guest_slice_mut(&ctx.regions, r2, mod_len as usize) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        dst.copy_from_slice(&val);
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_poseidon {
        // Exact Agave 4.3.2 `SyscallPoseidon`:
        // r1 = parameters (0 = Bn254X5), r2 = endianness (0 = BE, 1 = LE),
        // r3 = vals_addr (&[&[u8]]), r4 = vals_len (<= 12), r5 = result_addr (32 bytes)
        if r1 != 0 || (r2 != 0 && r2 != 1) || r4 > 12 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        let cost = 61u64.saturating_mul(r4.saturating_mul(r4)).saturating_add(542);
        if !consume_cu(ctx, cost) {
            return 1;
        }
        if translate_guest_slice_mut(&ctx.regions, r5, 32).is_none() {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        }
        let count = r4 as usize;
        let Some(vecs) = translate_guest_slice(&ctx.regions, r3, count * 16, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut inputs: Vec<Vec<u8>> = Vec::with_capacity(count);
        for i in 0..count {
            let ptr = u64::from_le_bytes(vecs[i * 16..i * 16 + 8].try_into().unwrap());
            let len = u64::from_le_bytes(vecs[i * 16 + 8..i * 16 + 16].try_into().unwrap()) as usize;
            let Some(chunk) = translate_guest_slice(&ctx.regions, ptr, len, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            inputs.push(chunk.to_vec());
        }
        let refs: Vec<&[u8]> = inputs.iter().map(|v| v.as_slice()).collect();
        match poseidon_bn254_x5(r2 == 0, &refs) {
            Ok(out) => {
                let Some(dst) = translate_guest_slice_mut(&ctx.regions, r5, 32) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                dst.copy_from_slice(&out);
                ctx.regs[0] = 0;
            }
            Err(_) => {
                ctx.regs[0] = 1;
            }
        }
        return 0;
    }

    if hash == h.sol_alt_bn128_group_op {
        // Exact Agave 4.3.2 `SyscallAltBn128`:
        // r1 = group_op (0/0x80=G1_ADD, 4/0x84=G2_ADD, 2/0x82=G1_MUL, 6/0x86=G2_MUL, 3/0x83=PAIRING)
        // r2 = input_addr, r3 = input_size, r4 = result_addr
        let (cost, out_len): (u64, usize) = match r1 {
            0 | 0x80 => (334, 64),
            4 | 0x84 => (535, 128),
            2 | 0x82 => (3_840, 64),
            6 | 0x86 => (15_670, 128),
            3 | 0x83 => {
                let ele_len = r3 / 192;
                let cost = 36_364u64
                    .saturating_add(12_121u64.saturating_mul(ele_len.saturating_sub(1)))
                    .saturating_add(85)
                    .saturating_add(r3)
                    .saturating_add(32);
                (cost, 32)
            }
            _ => {
                ctx.exit_code = ExitCode::SyscallAbort as u32;
                return 1;
            }
        };
        if !consume_cu(ctx, cost) {
            return 1;
        }
        if translate_guest_slice_mut(&ctx.regions, r4, out_len).is_none() {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        }
        let Some(input) = translate_guest_slice(&ctx.regions, r2, r3 as usize, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let be = (r1 & 0x80) == 0;
        let res: Option<Vec<u8>> = match r1 & 0x7f {
            0 => alt_bn128_g1_add(input, be).map(|a| a.to_vec()),
            4 => alt_bn128_g2_add(input, be).map(|a| a.to_vec()),
            2 => alt_bn128_g1_mul(input, be).map(|a| a.to_vec()),
            6 => alt_bn128_g2_mul(input, be).map(|a| a.to_vec()),
            3 => alt_bn128_pairing(input, be).map(|a| a.to_vec()),
            _ => None,
        };
        match res {
            Some(bytes) => {
                let Some(dst) = translate_guest_slice_mut(&ctx.regions, r4, out_len) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                dst.copy_from_slice(&bytes);
                ctx.regs[0] = 0;
            }
            None => {
                ctx.regs[0] = 1;
            }
        }
        return 0;
    }

    if hash == h.sol_alt_bn128_compression {
        // Exact Agave 4.3.2 `SyscallAltBn128Compression`:
        // r1 = op (0/0x80=G1_COMP, 1/0x81=G1_DECOMP, 2/0x82=G2_COMP, 3/0x83=G2_DECOMP)
        // r2 = input_addr, r3 = input_size, r4 = result_addr
        let (cost, out_len): (u64, usize) = match r1 {
            0 | 0x80 => (100 + 30, 32),
            1 | 0x81 => (100 + 398, 64),
            2 | 0x82 => (100 + 86, 64),
            3 | 0x83 => (100 + 13_610, 128),
            _ => {
                ctx.exit_code = ExitCode::SyscallAbort as u32;
                return 1;
            }
        };
        if !consume_cu(ctx, cost) {
            return 1;
        }
        if translate_guest_slice_mut(&ctx.regions, r4, out_len).is_none() {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        }
        let Some(input) = translate_guest_slice(&ctx.regions, r2, r3 as usize, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let be = (r1 & 0x80) == 0;
        let res: Option<Vec<u8>> = match r1 & 0x7f {
            0 => alt_bn128_g1_compress(input, be).map(|a| a.to_vec()),
            1 => alt_bn128_g1_decompress(input, be).map(|a| a.to_vec()),
            2 => alt_bn128_g2_compress(input, be).map(|a| a.to_vec()),
            3 => alt_bn128_g2_decompress(input, be).map(|a| a.to_vec()),
            _ => None,
        };
        match res {
            Some(bytes) => {
                let Some(dst) = translate_guest_slice_mut(&ctx.regions, r4, out_len) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                dst.copy_from_slice(&bytes);
                ctx.regs[0] = 0;
            }
            None => {
                ctx.regs[0] = 1;
            }
        }
        return 0;
    }

    if hash == h.sol_get_clock {
        // Exact Agave 4.x: `sysvar_base_cost (100) + size_of::<Clock>() (40) = 140`
        if !consume_cu(ctx, 140) {
            return 1;
        }
        if r1 >= 0x4_0000_0000 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        require_aligned!(ctx, 8, r1);
        let Some(out) = translate_guest_slice_mut(&ctx.regions, r1, 40) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        out.copy_from_slice(&state.clock.to_bytes());
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_get_rent {
        // Exact Agave 4.x: `sysvar_base_cost (100) + size_of::<Rent>() (24) = 124`
        if !consume_cu(ctx, 124) {
            return 1;
        }
        if r1 >= 0x4_0000_0000 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        require_aligned!(ctx, 8, r1);
        let Some(out) = translate_guest_slice_mut(&ctx.regions, r1, 24) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        out[0..17].copy_from_slice(&state.rent.to_bytes());
        out[17..24].fill(0);
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_get_epoch_schedule {
        // Exact Agave 4.x: `sysvar_base_cost (100) + size_of::<EpochSchedule>() (40) = 140`
        if !consume_cu(ctx, 140) {
            return 1;
        }
        if r1 >= 0x4_0000_0000 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        require_aligned!(ctx, 8, r1);
        let Some(out) = translate_guest_slice_mut(&ctx.regions, r1, 40) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        // Exact Solana `EpochSchedule::default()`: 432,000 slots/epoch, warmup=true, first_normal_epoch=14, first_normal_slot=524,256
        let mut buf = [0u8; 40];
        buf[0..8].copy_from_slice(&432_000u64.to_le_bytes());
        buf[8..16].copy_from_slice(&432_000u64.to_le_bytes());
        buf[16] = 1; // warmup = true
        buf[24..32].copy_from_slice(&14u64.to_le_bytes());
        buf[32..40].copy_from_slice(&524_256u64.to_le_bytes());
        out.copy_from_slice(&buf);
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_get_last_restart_slot {
        // Exact Agave 4.x: `sysvar_base_cost (100) + size_of::<LastRestartSlot>() (8) = 108`
        if !consume_cu(ctx, 108) {
            return 1;
        }
        if r1 >= 0x4_0000_0000 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        require_aligned!(ctx, 8, r1);
        let Some(out) = translate_guest_slice_mut(&ctx.regions, r1, 8) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        out.copy_from_slice(&0u64.to_le_bytes());
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_get_epoch_rewards {
        // Exact Agave 4.x: `sysvar_base_cost (100) + size_of::<EpochRewards>() (96) = 196`
        if !consume_cu(ctx, 196) {
            return 1;
        }
        if r1 >= 0x4_0000_0000 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        require_aligned!(ctx, 16, r1);
        let Some(out) = translate_guest_slice_mut(&ctx.regions, r1, 96) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        out.fill(0);
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_get_processed_sibling_ix {
        // Exact Agave 4.x: `syscall_base_cost = 100`, returns 0 if no sibling at index
        if !consume_cu(ctx, 100) {
            return 1;
        }
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_get_sysvar {
        let len_u64 = r4;
        // Exact Agave 4.x: `sysvar_base_cost (100) + (32 / 250) + max(len / 250, 10)`
        let cost = 100u64.saturating_add(10u64.max(len_u64 / 250));
        if !consume_cu(ctx, cost) {
            return 1;
        }
        if r2 >= crate::memory::MM_INPUT_START {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        let len = len_u64 as usize;
        if translate_guest_slice_mut(&ctx.regions, r2, len).is_none() {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        }
        let Some(id_bytes) = translate_guest_slice(&ctx.regions, r1, 32, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let Some(end_u64) = r3.checked_add(len_u64) else {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        };
        if r2.checked_add(len_u64).is_none() {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        let mut id = [0u8; 32];
        id.copy_from_slice(id_bytes);
        let data: Vec<u8> = if id == crate::builtins::SYSVAR_CLOCK_ID {
            state.clock.to_bytes().to_vec()
        } else if id == crate::builtins::SYSVAR_RENT_ID {
            state.rent.to_bytes().to_vec()
        } else if id == crate::builtins::SYSVAR_EPOCH_SCHEDULE_ID {
            // Bincode EpochSchedule::default() (33 bytes)
            let mut b = Vec::with_capacity(33);
            b.extend_from_slice(&432_000u64.to_le_bytes());
            b.extend_from_slice(&432_000u64.to_le_bytes());
            b.push(1u8); // warmup = true
            b.extend_from_slice(&14u64.to_le_bytes());
            b.extend_from_slice(&524_256u64.to_le_bytes());
            b
        } else if id == crate::builtins::SYSVAR_EPOCH_REWARDS_ID {
            // Bincode EpochRewards::default() (81 bytes, all zeros)
            vec![0u8; 81]
        } else if id == crate::builtins::SYSVAR_LAST_RESTART_SLOT_ID {
            // Bincode LastRestartSlot::default() (8 bytes)
            0u64.to_le_bytes().to_vec()
        } else if id == crate::builtins::SYSVAR_SLOT_HASHES_ID {
            // Bincode SlotHashes: count=1, entry=(slot, zero_hash) (48 bytes, matches LiteSVM default)
            let mut b = Vec::with_capacity(48);
            b.extend_from_slice(&1u64.to_le_bytes());
            b.extend_from_slice(&state.clock.slot.to_le_bytes());
            b.extend_from_slice(&[0u8; 32]);
            b
        } else if id == crate::builtins::SYSVAR_STAKE_HISTORY_ID {
            // Bincode StakeHistory::default() (count=0, 8 bytes)
            0u64.to_le_bytes().to_vec()
        } else {
            ctx.regs[0] = 2; // SYSVAR_NOT_FOUND
            return 0;
        };
        let off = r3 as usize;
        let end = end_u64 as usize;
        if end > data.len() {
            ctx.regs[0] = 1; // OFFSET_LENGTH_EXCEEDS_SYSVAR
            return 0;
        }
        let Some(out) = translate_guest_slice_mut(&ctx.regions, r2, len) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        out.copy_from_slice(&data[off..end]);
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_create_pda || hash == h.sol_try_find_pda {
        if !consume_cu(ctx, 1500) {
            return 1;
        }
        if r2 > 16 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        if r2 > 0 {
            require_aligned!(ctx, 8, r1);
        }
        let seeds_len = r2 as usize;
        let Some(seed_hdrs) = translate_guest_slice(&ctx.regions, r1, seeds_len * 16, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        // Zero-allocation pre-hashing of all seed slices once!
        let mut base_sha = Sha256::new();
        for i in 0..seeds_len {
            let ptr = u64::from_le_bytes(seed_hdrs[i * 16..i * 16 + 8].try_into().unwrap());
            let len = u64::from_le_bytes(seed_hdrs[i * 16 + 8..i * 16 + 16].try_into().unwrap()) as usize;
            if len > 32 {
                ctx.exit_code = ExitCode::SyscallAbort as u32;
                return 1;
            }
            let Some(s) = translate_guest_slice(&ctx.regions, ptr, len, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            base_sha.update(s);
        }
        let Some(prog_bytes) = translate_guest_slice(&ctx.regions, r3, 32, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        let mut prog_id = [0u8; 32];
        prog_id.copy_from_slice(prog_bytes);

        if hash == h.sol_create_pda {
            base_sha.update(&prog_id);
            base_sha.update(b"ProgramDerivedAddress");
            let candidate = base_sha.finalize();
            if !is_on_ed25519_curve(&candidate) {
                let Some(out) = translate_guest_slice_mut(&ctx.regions, r4, 32) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                out.copy_from_slice(&candidate);
                ctx.regs[0] = 0;
            } else {
                ctx.regs[0] = 1;
            }
        } else {
            // With 16 seeds the bump is one seed too many, so Agave tries all 255 bumps in vain.
            if seeds_len == 16 {
                if !consume_cu(ctx, 255 * 1500) {
                    return 1;
                }
                ctx.regs[0] = 1;
                return 0;
            }
            // Exact Agave 4.x: charges `1500` CUs per bump iteration tried (255 down to `bump`)!
            let mut bump = 255u8;
            let mut found = None;
            loop {
                let mut h_try = base_sha.clone();
                h_try.update(&[bump]);
                h_try.update(&prog_id);
                h_try.update(b"ProgramDerivedAddress");
                let candidate = h_try.finalize();
                if !is_on_ed25519_curve(&candidate) {
                    found = Some((candidate, bump));
                    break;
                }
                if bump == 0 {
                    break;
                }
                bump -= 1;
                if !consume_cu(ctx, 1500) {
                    return 1;
                }
            }
            match found {
                Some((pda, bump)) => {
                    let Some(out) = translate_guest_slice_mut(&ctx.regions, r4, 32) else {
                        ctx.exit_code = ExitCode::AccessViolation as u32;
                        return 1;
                    };
                    if r5 >= r4 && r5 - r4 < 32 {
                        state.custom_error = Some(SYSCALL_ERR_COPY_OVERLAPPING);
                        ctx.exit_code = ExitCode::SyscallAbort as u32;
                        return 1;
                    }
                    out.copy_from_slice(&pda);
                    let Some(bump_out) = translate_guest_slice_mut(&ctx.regions, r5, 1) else {
                        ctx.exit_code = ExitCode::AccessViolation as u32;
                        return 1;
                    };
                    bump_out[0] = bump;
                    ctx.regs[0] = 0;
                }
                None => ctx.regs[0] = 1,
            }
        }
        return 0;
    }

    if hash == h.sol_set_return_data {
        // Exact Agave 4.x: `100 + len / 250` (unsigned — never mints CUs on bit-63 lengths!)
        let cost = 100u64.saturating_add(r2 / 250);
        if !consume_cu(ctx, cost) {
            return 1;
        }
        if r2 > 1024 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        let len = r2 as usize;
        let Some(data) = translate_guest_slice(&ctx.regions, r1, len, false) else {
            ctx.exit_code = ExitCode::AccessViolation as u32;
            return 1;
        };
        *state.return_data = (state.program_id, data.to_vec());
        ctx.regs[0] = 0;
        return 0;
    }

    if hash == h.sol_get_return_data {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        let total_len = state.return_data.1.len();
        let copy_len = total_len.min(usize::try_from(r2).unwrap_or(usize::MAX));
        if copy_len > 0 {
            // Exact Agave 4.x: `(copy_len + 32) / 250`
            if !consume_cu(ctx, ((copy_len as u64).saturating_add(32)) / 250) {
                return 1;
            }
            let Some(out) = translate_guest_slice_mut(&ctx.regions, r1, copy_len) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let Some(pid_out) = translate_guest_slice_mut(&ctx.regions, r3, 32) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            if r1 < r3.saturating_add(32) && r3 < r1.saturating_add(copy_len as u64) {
                state.custom_error = Some(SYSCALL_ERR_COPY_OVERLAPPING);
                ctx.exit_code = ExitCode::SyscallAbort as u32;
                return 1;
            }
            out.copy_from_slice(&state.return_data.1[..copy_len]);
            pid_out.copy_from_slice(&state.return_data.0);
        }
        ctx.regs[0] = total_len as u64;
        return 0;
    }

    if hash == h.sol_get_stack_height {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        ctx.regs[0] = state.stack_height as u64;
        return 0;
    }

    if hash == h.sol_remaining_cu {
        if !consume_cu(ctx, 100) {
            return 1;
        }
        ctx.regs[0] = ctx.cu_remaining.max(0) as u64;
        return 0;
    }

    if hash == h.sol_alloc_free {
        // Legacy sBPF v0 bump allocator in heap Region 2 (zero extra CU in Agave!)
        let size = r1 as usize;
        let free_addr = r2;
        if free_addr != 0 {
            ctx.regs[0] = 0;
            return 0;
        }
        let heap = ctx.regions[2];
        let aligned_pos = (state.heap_pos + 7) & !7;
        if aligned_pos.saturating_add(size) > heap.len as usize {
            ctx.regs[0] = 0;
        } else {
            ctx.regs[0] = heap.vaddr + aligned_pos as u64;
            state.heap_pos = aligned_pos + size;
        }
        return 0;
    }

    if hash == h.sol_invoke_signed_c || hash == h.sol_invoke_signed_rust {
        // Exact Agave 4.x CPI base cost: `DEFAULT_INVOCATION_COST = 946`
        if !consume_cu(ctx, 946) {
            return 1;
        }
        if state.stack_height >= 5 {
            ctx.exit_code = ExitCode::CallDepthExceeded as u32;
            return 1;
        }
        let (callee_pid, ix_data, cpi_metas) = if hash == h.sol_invoke_signed_c {
            // SolInstruction (C ABI, 40 bytes):
            //   0..8: program_id_addr, 8..16: accounts_addr, 16..24: accounts_len,
            //   24..32: data_addr, 32..40: data_len
            require_aligned!(ctx, 8, r1);
            let Some(ix_hdr) = translate_guest_slice(&ctx.regions, r1, 40, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let pid_addr = u64::from_le_bytes(ix_hdr[0..8].try_into().unwrap());
            let accs_addr = u64::from_le_bytes(ix_hdr[8..16].try_into().unwrap());
            let accs_len_u64 = u64::from_le_bytes(ix_hdr[16..24].try_into().unwrap());
            let data_addr = u64::from_le_bytes(ix_hdr[24..32].try_into().unwrap());
            let data_len_u64 = u64::from_le_bytes(ix_hdr[32..40].try_into().unwrap());

            if accs_len_u64 > 255 || data_len_u64 > 10 * 1024 {
                ctx.exit_code = ExitCode::SyscallAbort as u32;
                return 1;
            }
            let accs_len = accs_len_u64 as usize;
            let data_len = data_len_u64 as usize;
            // Exact Agave 4.x translation cost: data_len / 250 + (accs_len * 34) / 250
            let trans_cost = (data_len as u64) / 250 + ((accs_len as u64) * 34) / 250;
            if !consume_cu(ctx, trans_cost) {
                return 1;
            }

            let Some(pid_slice) = translate_guest_slice(&ctx.regions, pid_addr, 32, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let mut callee_pid = [0u8; 32];
            callee_pid.copy_from_slice(pid_slice);

            let Some(ix_data_slice) = translate_guest_slice(&ctx.regions, data_addr, data_len, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let ix_data = ix_data_slice.to_vec();

            // SolAccountMeta (C ABI, 16 bytes): pubkey_addr (8), is_writable (1), is_signer (1), pad (6)
            let Some(meta_bytes_len) = accs_len.checked_mul(16) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            if accs_len > 0 {
                require_aligned!(ctx, 8, accs_addr);
            }
            let Some(meta_bytes) = translate_guest_slice(&ctx.regions, accs_addr, meta_bytes_len, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let mut cpi_metas = Vec::with_capacity(accs_len);
            for i in 0..accs_len {
                let base = i * 16;
                let pk_addr = u64::from_le_bytes(meta_bytes[base..base + 8].try_into().unwrap());
                let is_writable = meta_bytes[base + 8] != 0;
                let is_signer = meta_bytes[base + 9] != 0;
                let Some(pk_slice) = translate_guest_slice(&ctx.regions, pk_addr, 32, false) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                let mut pk = [0u8; 32];
                pk.copy_from_slice(pk_slice);
                cpi_metas.push((pk, is_signer, is_writable));
            }
            (callee_pid, ix_data, cpi_metas)
        } else {
            // `sol_invoke_signed_rust`: StableInstruction (80 bytes):
            //   0..24: accounts StableVec (addr, cap, len)
            //   24..48: data StableVec (addr, cap, len)
            //   48..80: program_id (32 bytes)
            require_aligned!(ctx, 8, r1);
            let Some(ix_hdr) = translate_guest_slice(&ctx.regions, r1, 80, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let accs_addr = u64::from_le_bytes(ix_hdr[0..8].try_into().unwrap());
            let accs_len_u64 = u64::from_le_bytes(ix_hdr[16..24].try_into().unwrap());
            let data_addr = u64::from_le_bytes(ix_hdr[24..32].try_into().unwrap());
            let data_len_u64 = u64::from_le_bytes(ix_hdr[40..48].try_into().unwrap());
            let mut callee_pid = [0u8; 32];
            callee_pid.copy_from_slice(&ix_hdr[48..80]);

            if accs_len_u64 > 255 || data_len_u64 > 10 * 1024 {
                ctx.exit_code = ExitCode::SyscallAbort as u32;
                return 1;
            }
            let accs_len = accs_len_u64 as usize;
            let data_len = data_len_u64 as usize;
            let trans_cost = (data_len as u64) / 250 + ((accs_len as u64) * 34) / 250;
            if !consume_cu(ctx, trans_cost) {
                return 1;
            }
            let Some(ix_data_slice) = translate_guest_slice(&ctx.regions, data_addr, data_len, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let ix_data = ix_data_slice.to_vec();

            // Rust AccountMeta (34 bytes): pubkey (32), is_signer (1), is_writable (1)
            let Some(meta_bytes_len) = accs_len.checked_mul(34) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let Some(meta_bytes) = translate_guest_slice(&ctx.regions, accs_addr, meta_bytes_len, false) else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            let mut cpi_metas = Vec::with_capacity(accs_len);
            for i in 0..accs_len {
                let base = i * 34;
                let mut pk = [0u8; 32];
                pk.copy_from_slice(&meta_bytes[base..base + 32]);
                let is_signer = meta_bytes[base + 32] != 0;
                let is_writable = meta_bytes[base + 33] != 0;
                cpi_metas.push((pk, is_signer, is_writable));
            }
            (callee_pid, ix_data, cpi_metas)
        };

        // Derive PDA signers from r4 (signers_seeds_addr), r5 (signers_seeds_len)
        let mut pda_signers = Vec::new();
        if r5 > 16 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        let signer_sets_len = r5 as usize;
        if signer_sets_len > 0 {
            require_aligned!(ctx, 8, r4);
            let Some(sets_bytes) =
                translate_guest_slice(&ctx.regions, r4, signer_sets_len * 16, false)
            else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            for s_i in 0..signer_sets_len {
                let s_addr = u64::from_le_bytes(sets_bytes[s_i * 16..s_i * 16 + 8].try_into().unwrap());
                let s_len_u64 = u64::from_le_bytes(sets_bytes[s_i * 16 + 8..s_i * 16 + 16].try_into().unwrap());
                if s_len_u64 > 16 {
                    ctx.exit_code = ExitCode::SyscallAbort as u32;
                    return 1;
                }
                let s_len = s_len_u64 as usize;
                if s_len > 0 {
                    require_aligned!(ctx, 8, s_addr);
                }
                let Some(seed_hdrs) = translate_guest_slice(&ctx.regions, s_addr, s_len * 16, false) else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                let mut owned_seeds = Vec::with_capacity(s_len);
                for j in 0..s_len {
                    let ptr = u64::from_le_bytes(seed_hdrs[j * 16..j * 16 + 8].try_into().unwrap());
                    let len_u64 = u64::from_le_bytes(seed_hdrs[j * 16 + 8..j * 16 + 16].try_into().unwrap());
                    if len_u64 > 32 {
                        ctx.exit_code = ExitCode::SyscallAbort as u32;
                        return 1;
                    }
                    let Some(chunk) = translate_guest_slice(&ctx.regions, ptr, len_u64 as usize, false) else {
                        ctx.exit_code = ExitCode::AccessViolation as u32;
                        return 1;
                    };
                    owned_seeds.push(chunk.to_vec());
                }
                let refs: Vec<&[u8]> = owned_seeds.iter().map(|v| v.as_slice()).collect();
                let Some(pda) = create_program_address(&refs, &state.program_id) else {
                    ctx.exit_code = ExitCode::SyscallAbort as u32;
                    return 1;
                };
                pda_signers.push(pda);
            }
        }

        // Exact Agave 4.x CPI `account_infos` translation cost: `(account_infos_len * 80) / 250`
        let account_infos_len = r3;
        if account_infos_len > 255 {
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        if !consume_cu(ctx, (account_infos_len * 80) / 250) {
            return 1;
        }

        // Collect caller `AccountInfo` (Rust, 48 bytes) / `SolAccountInfo` (C, 56 bytes)
        // `data_len` VM addresses so pre-CPI reallocs are visible to the callee and post-CPI
        // reallocs/CreateAccount/Allocate mutations are synced back into the caller's slice!
        // Matches Agave `solana_program_runtime::cpi::{update_callee_account, update_caller_account}`.
        let mut info_keys: Vec<[u8; 32]> = Vec::new();
        let mut caller_info_lens: Vec<([u8; 32], u64)> = Vec::new();
        if account_infos_len > 0 {
            let n_infos = account_infos_len as usize;
            let is_c_abi = hash == h.sol_invoke_signed_c;
            let stride = if is_c_abi { 56usize } else { 48usize };
            require_aligned!(ctx, 8, r2);
            let Some(infos_bytes) = translate_guest_slice(&ctx.regions, r2, n_infos * stride, false)
            else {
                ctx.exit_code = ExitCode::AccessViolation as u32;
                return 1;
            };
            info_keys.reserve(n_infos);
            caller_info_lens.reserve(n_infos);
            for i in 0..n_infos {
                let base = i * stride;
                let key_addr =
                    u64::from_le_bytes(infos_bytes[base..base + 8].try_into().unwrap());
                let Some(pk_slice) = translate_guest_slice(&ctx.regions, key_addr, 32, false)
                else {
                    ctx.exit_code = ExitCode::AccessViolation as u32;
                    return 1;
                };
                let mut pk = [0u8; 32];
                pk.copy_from_slice(pk_slice);
                // Agave uses the first info of a key.
                if info_keys.contains(&pk) {
                    continue;
                }
                info_keys.push(pk);
                let data_len_addr = if is_c_abi {
                    // `SolAccountInfo.data_len` is at offset +16
                    r2.wrapping_add((base + 16) as u64)
                } else {
                    // `AccountInfo.data` is `Rc<RefCell<&mut [u8]>>` at offset +16;
                    // `RcBox` layout: strong (8) + weak (8) + borrow (8) + ptr (8) + len (8)
                    let data_rc_addr = u64::from_le_bytes(
                        infos_bytes[base + 16..base + 24].try_into().unwrap(),
                    );
                    data_rc_addr.wrapping_add(32)
                };
                if data_len_addr < crate::memory::MM_INPUT_START {
                    caller_info_lens.push((pk, data_len_addr));
                }
            }
        }

        // Agave `prepare_next_instruction`, then `translate_accounts`, in that order: every account
        // of the instruction is an account of the caller with enough privilege, so is the callee
        // program, and each non-executable account has an info. Those are synced around the call.
        let mut refusal = None;
        for &(pk, req_signer, req_writable) in &cpi_metas {
            let mut held = state.caller_accounts.iter().filter(|a| a.key == pk).peekable();
            if held.peek().is_none() {
                refusal = Some(SYSCALL_ERR_MISSING_ACCOUNT);
                break;
            }
            let (signer, writable) = held.fold((false, false), |(s, w), a| {
                (s || a.is_signer, w || a.is_writable)
            });
            if (req_writable && !writable) || (req_signer && !signer && !pda_signers.contains(&pk)) {
                refusal = Some(SYSCALL_ERR_PRIVILEGE);
                break;
            }
        }
        if refusal.is_none() && !state.caller_accounts.iter().any(|a| a.key == callee_pid) {
            refusal = Some(SYSCALL_ERR_MISSING_ACCOUNT);
        }
        let mut synced: Vec<[u8; 32]> = Vec::with_capacity(cpi_metas.len());
        if refusal.is_none() {
            for &(pk, _, _) in &cpi_metas {
                if state.caller_accounts.iter().any(|a| a.key == pk && a.account.executable)
                    || synced.contains(&pk)
                {
                    continue;
                }
                if !info_keys.contains(&pk) {
                    refusal = Some(SYSCALL_ERR_MISSING_ACCOUNT);
                    break;
                }
                synced.push(pk);
            }
        }
        if refusal.is_some() {
            state.custom_error = refusal;
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }
        caller_info_lens.retain(|(pk, _)| synced.contains(pk));

        // Pre-CPI sync: if the caller resized a writable account via `AccountInfo::realloc`
        // (updating its heap `RefCell<&mut [u8]>` fat-pointer len before CPI), reflect that
        // length into `ser_input.buffer` before `deserialize_parameters` validates & snapshots.
        for &(pk, data_len_addr) in &caller_info_lens {
            if let Some(meta) = state.ser_input.metas.iter().find(|m| {
                m.duplicate_of.is_none()
                    && m.is_writable
                    && state.caller_accounts[m.original_index].key == pk
            }) {
                if let Some(len_bytes) = translate_guest_slice(&ctx.regions, data_len_addr, 8, false)
                {
                    let info_len = u64::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
                    let ser_len = u64::from_le_bytes(
                        state.ser_input.buffer[meta.data_len_off..meta.data_len_off + 8]
                            .try_into()
                            .unwrap(),
                    ) as usize;
                    if info_len != ser_len {
                        if info_len
                            > meta
                                .original_data_len
                                .saturating_add(crate::memory::MAX_PERMITTED_DATA_INCREASE)
                        {
                            ctx.exit_code = ExitCode::SyscallAbort as u32;
                            return 1;
                        }
                        if info_len < ser_len {
                            let zero_end =
                                (meta.data_off + ser_len).min(state.ser_input.buffer.len());
                            state.ser_input.buffer[meta.data_off + info_len..zero_end].fill(0);
                        }
                        state.ser_input.buffer[meta.data_len_off..meta.data_len_off + 8]
                            .copy_from_slice(&(info_len as u64).to_le_bytes());
                    }
                }
            }
        }

        // Copy the passed accounts into the runtime, checking the account rules on each and the
        // lamport balance over all of them, before the call.
        if let Err(e) = crate::memory::deserialize_accounts(
            &state.program_id,
            state.ser_input,
            state.caller_accounts,
            Some(&synced),
        ) {
            if e == "UnbalancedInstruction" {
                state.custom_error = Some(SYSCALL_ERR_UNBALANCED);
            }
            ctx.exit_code = ExitCode::SyscallAbort as u32;
            return 1;
        }

        // Execute CPI
        let res = (state.cpi_cb)(
            &callee_pid,
            &ix_data,
            &cpi_metas,
            &pda_signers,
            state.caller_accounts,
            &mut ctx.cu_remaining,
            state.logs,
            state.return_data,
            state.stack_height + 1,
        );

        match res {
            Ok(()) => {
                // Sync callee mutations BACK into caller's serialized input buffer!
                for meta in &state.ser_input.metas {
                    if meta.duplicate_of.is_some() {
                        continue;
                    }
                    let acc = &state.caller_accounts[meta.original_index];
                    // An account the call did not pass keeps the caller's pending changes.
                    if !synced.contains(&acc.key) {
                        continue;
                    }
                    let len = acc.account.data.len();
                    if len
                        > meta
                            .original_data_len
                            .saturating_add(crate::memory::MAX_PERMITTED_DATA_INCREASE)
                    {
                        ctx.exit_code = ExitCode::SyscallAbort as u32;
                        return 1;
                    }
                    let prev_len = u64::from_le_bytes(
                        state.ser_input.buffer[meta.data_len_off..meta.data_len_off + 8]
                            .try_into()
                            .unwrap(),
                    ) as usize;
                    state.ser_input.buffer[meta.lamports_off..meta.lamports_off + 8]
                        .copy_from_slice(&acc.account.lamports.to_le_bytes());
                    state.ser_input.buffer[meta.owner_off..meta.owner_off + 32]
                        .copy_from_slice(&acc.account.owner);
                    state.ser_input.buffer[meta.data_len_off..meta.data_len_off + 8]
                        .copy_from_slice(&(len as u64).to_le_bytes());
                    state.ser_input.buffer[meta.data_off..meta.data_off + len]
                        .copy_from_slice(&acc.account.data);
                    if len < prev_len {
                        let zero_end = (meta.data_off + prev_len).min(state.ser_input.buffer.len());
                        state.ser_input.buffer[meta.data_off + len..zero_end].fill(0);
                    }
                }
                // Sync callee data-length changes BACK into caller's `AccountInfo` /
                // `SolAccountInfo` structs (so post-CPI `data.borrow()` sees the new slice len!).
                for &(pk, data_len_addr) in &caller_info_lens {
                    if let Some(meta) = state.ser_input.metas.iter().find(|m| {
                        m.duplicate_of.is_none()
                            && m.is_writable
                            && state.caller_accounts[m.original_index].key == pk
                    }) {
                        let post_len =
                            state.caller_accounts[meta.original_index].account.data.len() as u64;
                        if let Some(dst) = translate_guest_slice_mut(&ctx.regions, data_len_addr, 8)
                        {
                            dst.copy_from_slice(&post_len.to_le_bytes());
                        }
                    }
                }
                if ctx.cu_remaining < 0 {
                    ctx.exit_code = ExitCode::OutOfCompute as u32;
                    return 1;
                }
                ctx.regs[0] = 0;
                return 0;
            }
            Err(code) => {
                state.custom_error = Some(code);
                ctx.exit_code = ExitCode::SyscallAbort as u32;
                return 1;
            }
        }
    }

    // Unknown syscall
    ctx.exit_code = ExitCode::SyscallAbort as u32;
    1
}
