//! Exact Solana SVM 4-region virtual memory layout and BPF ABI input serializer/deserializer.
//!
//! Matches Agave's `solana_program_runtime::serialization` bit-for-bit:
//! - Region 0 (`0x2_0000_0000`): Stack (`64 * 4096 = 256 KiB` RW; `512 KiB` with V0 gaps)
//! - Region 1 (`0x4_0000_0000`): Input buffer (serialized accounts + ix data + program_id, RW)
//! - Region 2 (`0x3_0000_0000`): Heap (`32 KiB` default, up to `256 KiB`, RW)
//! - Region 3 (`0x0` in V3 / `0x1_0000_0000` in V0..V2): Rodata (RO)

use crate::jit::JitRegion;

pub const MM_RODATA_START_V3: u64 = 0x0;
pub const MM_PROGRAM_START: u64 = 0x1_0000_0000;
pub const MM_STACK_START: u64 = 0x2_0000_0000;
pub const MM_HEAP_START: u64 = 0x3_0000_0000;
pub const MM_INPUT_START: u64 = 0x4_0000_0000;

pub const STACK_FRAME_SIZE: usize = 4096;
pub const MAX_CALL_DEPTH: usize = 64;
pub const MAX_PERMITTED_DATA_INCREASE: usize = 10 * 1024;
pub const BPF_ALIGN_OF_U128: usize = 8;

/// Runtime account record (zero external dependencies; converts to/from `solana_account::Account`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimeAccount {
    pub lamports: u64,
    pub data: Vec<u8>,
    pub owner: [u8; 32],
    pub executable: bool,
    pub rent_epoch: u64,
}

impl Default for RuntimeAccount {
    fn default() -> Self {
        Self {
            lamports: 0,
            data: Vec::new(),
            owner: [0u8; 32],
            executable: false,
            rent_epoch: 0,
        }
    }
}

/// Account metadata passed into a single BPF instruction invocation.
#[derive(Debug, Clone)]
pub struct InvokeAccount {
    pub key: [u8; 32],
    pub is_signer: bool,
    pub is_writable: bool,
    pub account: RuntimeAccount,
}

/// Recorded layout metadata for deserializing account mutations back out of the input buffer.
#[derive(Debug, Clone)]
pub struct SerializedAccountMeta {
    pub original_index: usize,
    pub duplicate_of: Option<usize>,
    pub lamports_off: usize,
    pub data_len_off: usize,
    pub data_off: usize,
    pub original_data_len: usize,
    pub owner_off: usize,
    pub is_writable: bool,
    pub is_signer: bool,
}

#[derive(Debug, Clone)]
pub struct SerializedInput {
    pub buffer: Vec<u8>,
    /// Active byte length of the serialized ABI payload within `buffer` (`<= buffer.len()`).
    pub used_len: usize,
    pub metas: Vec<SerializedAccountMeta>,
    /// Guest virtual address of the instruction data bytes (`MM_INPUT_START + ix_data_off`),
    /// passed in `r2` on VM entry per SIMD-0321 (`provide_instruction_data_offset_in_vm_r2`).
    pub instruction_data_vaddr: u64,
}

#[inline]
fn align_up(x: usize, align: usize) -> usize {
    (x + align - 1) & !(align - 1)
}

/// Guest address of the record of account `idx`, or of its first copy if it is a duplicate, as listed
/// after the program id per SIMD-0449 (`direct_account_pointers_in_program_input`).
#[inline]
fn account_record_vaddr(metas: &[SerializedAccountMeta], idx: usize) -> u64 {
    let first = metas[idx].duplicate_of.unwrap_or(idx);
    // Marker, flags and padding (8 bytes), key and owner come before the lamports.
    MM_INPUT_START + (metas[first].lamports_off - 72) as u64
}

/// Serialize accounts, instruction data, and `program_id` into Solana's exact BPF input ABI.
pub fn serialize_parameters(
    program_id: &[u8; 32],
    accounts: &[InvokeAccount],
    ix_data: &[u8],
) -> SerializedInput {
    serialize_parameters_into(Vec::new(), program_id, accounts, ix_data)
}

/// Serialize accounts, instruction data, and `program_id` into a caller-provided reusable buffer
/// (eliminating per-CPI `malloc`/`free` churn while STILL explicitly zeroing all 10 KiB realloc
/// slack and alignment padding bytes — zero dirty-buffer risk!).
pub fn serialize_parameters_into(
    mut buf: Vec<u8>,
    program_id: &[u8; 32],
    accounts: &[InvokeAccount],
    ix_data: &[u8],
) -> SerializedInput {
    buf.clear();
    let est: usize = 64
        + ix_data.len()
        + accounts
            .iter()
            .map(|a| 136 + a.account.data.len() + MAX_PERMITTED_DATA_INCREASE)
            .sum::<usize>();
    if buf.capacity() < est {
        buf.reserve(est - buf.capacity());
    }
    let mut metas: Vec<SerializedAccountMeta> = Vec::with_capacity(accounts.len());

    // Number of accounts (u64 LE)
    buf.extend_from_slice(&(accounts.len() as u64).to_le_bytes());

    for (idx, acc) in accounts.iter().enumerate() {
        // Check for duplicate pubkey earlier in the account list
        let dup_idx = accounts[..idx].iter().position(|prev| prev.key == acc.key);
        if let Some(first_idx) = dup_idx {
            // Union signer/writable privileges across duplicate occurrences of the same pubkey
            // (matches Agave `TransactionContext` account privilege deduplication).
            if acc.is_signer {
                metas[first_idx].is_signer = true;
                buf[metas[first_idx].owner_off - 32 - 4 - 3] = 1;
            }
            if acc.is_writable {
                metas[first_idx].is_writable = true;
                buf[metas[first_idx].owner_off - 32 - 4 - 2] = 1;
            }
            buf.push(first_idx as u8);
            buf.extend_from_slice(&[0u8; 7]); // 7-byte pad
            metas.push(SerializedAccountMeta {
                original_index: idx,
                duplicate_of: Some(first_idx),
                lamports_off: 0,
                data_len_off: 0,
                data_off: 0,
                original_data_len: 0,
                owner_off: 0,
                is_writable: acc.is_writable,
                is_signer: acc.is_signer,
            });
            continue;
        }

        buf.push(0xFF); // non-duplicate sentinel
        buf.push(acc.is_signer as u8);
        buf.push(acc.is_writable as u8);
        buf.push(acc.account.executable as u8);
        // 4 zero padding bytes (matches Agave 4.x `serialization.rs:565`)
        buf.extend_from_slice(&[0u8; 4]);
        // key (32 bytes)
        buf.extend_from_slice(&acc.key);
        // owner (32 bytes)
        let owner_off = buf.len();
        buf.extend_from_slice(&acc.account.owner);
        // lamports (u64 LE)
        let lamports_off = buf.len();
        buf.extend_from_slice(&acc.account.lamports.to_le_bytes());
        // data_len (u64 LE)
        let data_len_off = buf.len();
        let data_len = acc.account.data.len();
        buf.extend_from_slice(&(data_len as u64).to_le_bytes());
        // data bytes + 10 KiB realloc space + 8-byte alignment padding before rent_epoch
        let data_off = buf.len();
        buf.extend_from_slice(&acc.account.data);
        let aligned = align_up(buf.len() + MAX_PERMITTED_DATA_INCREASE, BPF_ALIGN_OF_U128);
        buf.resize(aligned, 0);
        // rent_epoch (u64 LE — Agave 4.x always serializes `u64::MAX`, SIMD-0084)
        buf.extend_from_slice(&u64::MAX.to_le_bytes());

        metas.push(SerializedAccountMeta {
            original_index: idx,
            duplicate_of: None,
            lamports_off,
            data_len_off,
            data_off,
            original_data_len: data_len,
            owner_off,
            is_writable: acc.is_writable,
            is_signer: acc.is_signer,
        });
    }

    // Instruction data length (u64 LE) + bytes
    buf.extend_from_slice(&(ix_data.len() as u64).to_le_bytes());
    let ix_data_off = buf.len();
    buf.extend_from_slice(ix_data);
    // Program ID (32 bytes)
    buf.extend_from_slice(program_id);
    // SIMD-0449: the address of each account's record, 8-byte aligned
    buf.resize(align_up(buf.len(), BPF_ALIGN_OF_U128), 0);
    for idx in 0..metas.len() {
        buf.extend_from_slice(&account_record_vaddr(&metas, idx).to_le_bytes());
    }

    let used_len = buf.len();
    SerializedInput {
        buffer: buf,
        used_len,
        metas,
        instruction_data_vaddr: MM_INPUT_START + ix_data_off as u64,
    }
}

/// Zero-slack-memset serializer operating on a pre-zeroed reusable buffer (`buf[0..buf.len()]`
/// MUST be all `0x00` on entry — restored by `scrub_serialized_input_for_reuse` on return!).
///
/// Produces a 100% bit-identical Solana BPF input ABI to `serialize_parameters_into`, while
/// skipping the `10,240`-byte realloc-slack `memset(0)` on every account (cutting per-invoke
/// serialization memory traffic by ~10–15x!).
pub fn serialize_parameters_zeroed_buf(
    mut buf: Vec<u8>,
    program_id: &[u8; 32],
    accounts: &[InvokeAccount],
    ix_data: &[u8],
) -> SerializedInput {
    let mut metas: Vec<SerializedAccountMeta> = Vec::with_capacity(accounts.len());
    // Pass 1: compute exact `used_len` and deduplicate accounts so we resize `buf` at most once.
    let mut total = 8usize;
    let mut dup_of: Vec<Option<usize>> = Vec::with_capacity(accounts.len());
    for (idx, acc) in accounts.iter().enumerate() {
        let d = accounts[..idx].iter().position(|prev| prev.key == acc.key);
        dup_of.push(d);
        if d.is_some() {
            total += 8;
        } else {
            let data_end = total + 88 + acc.account.data.len();
            let aligned = align_up(data_end + MAX_PERMITTED_DATA_INCREASE, BPF_ALIGN_OF_U128);
            total = aligned + 8; // rent_epoch
        }
    }
    total += 8 + ix_data.len() + 32;
    // SIMD-0449: the address of each account's record, 8-byte aligned
    let pointers_off = align_up(total, BPF_ALIGN_OF_U128);
    total = pointers_off + 8 * accounts.len();
    if buf.len() < total {
        buf.resize(total, 0);
    }

    // Pass 2: write ONLY non-zero fields; 4-byte header pad, 7-byte dup pad, and 10 KiB slack are ALREADY 0x00!
    buf[0..8].copy_from_slice(&(accounts.len() as u64).to_le_bytes());
    let mut pos = 8usize;

    for (idx, acc) in accounts.iter().enumerate() {
        if let Some(first_idx) = dup_of[idx] {
            if acc.is_signer {
                metas[first_idx].is_signer = true;
                buf[metas[first_idx].owner_off - 32 - 4 - 3] = 1;
            }
            if acc.is_writable {
                metas[first_idx].is_writable = true;
                buf[metas[first_idx].owner_off - 32 - 4 - 2] = 1;
            }
            buf[pos] = first_idx as u8;
            pos += 8;
            metas.push(SerializedAccountMeta {
                original_index: idx,
                duplicate_of: Some(first_idx),
                lamports_off: 0,
                data_len_off: 0,
                data_off: 0,
                original_data_len: 0,
                owner_off: 0,
                is_writable: acc.is_writable,
                is_signer: acc.is_signer,
            });
            continue;
        }

        buf[pos] = 0xFF;
        buf[pos + 1] = acc.is_signer as u8;
        buf[pos + 2] = acc.is_writable as u8;
        buf[pos + 3] = acc.account.executable as u8;
        // buf[pos + 4 .. pos + 8] already 0x00
        buf[pos + 8..pos + 40].copy_from_slice(&acc.key);
        let owner_off = pos + 40;
        buf[owner_off..owner_off + 32].copy_from_slice(&acc.account.owner);
        let lamports_off = pos + 72;
        buf[lamports_off..lamports_off + 8].copy_from_slice(&acc.account.lamports.to_le_bytes());
        let data_len_off = pos + 80;
        let data_len = acc.account.data.len();
        buf[data_len_off..data_len_off + 8].copy_from_slice(&(data_len as u64).to_le_bytes());
        let data_off = pos + 88;
        if data_len > 0 {
            buf[data_off..data_off + data_len].copy_from_slice(&acc.account.data);
        }
        // Skip `MAX_PERMITTED_DATA_INCREASE` + alignment pad (ALREADY 0x00!)
        let rent_off = align_up(data_off + data_len + MAX_PERMITTED_DATA_INCREASE, BPF_ALIGN_OF_U128);
        buf[rent_off..rent_off + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        pos = rent_off + 8;

        metas.push(SerializedAccountMeta {
            original_index: idx,
            duplicate_of: None,
            lamports_off,
            data_len_off,
            data_off,
            original_data_len: data_len,
            owner_off,
            is_writable: acc.is_writable,
            is_signer: acc.is_signer,
        });
    }

    buf[pos..pos + 8].copy_from_slice(&(ix_data.len() as u64).to_le_bytes());
    let ix_data_off = pos + 8;
    if !ix_data.is_empty() {
        buf[ix_data_off..ix_data_off + ix_data.len()].copy_from_slice(ix_data);
    }
    let pid_off = ix_data_off + ix_data.len();
    buf[pid_off..pid_off + 32].copy_from_slice(program_id);
    for idx in 0..metas.len() {
        let at = pointers_off + 8 * idx;
        buf[at..at + 8].copy_from_slice(&account_record_vaddr(&metas, idx).to_le_bytes());
    }
    debug_assert_eq!(align_up(pid_off + 32, BPF_ALIGN_OF_U128), pointers_off);

    SerializedInput {
        buffer: buf,
        used_len: total,
        metas,
        instruction_data_vaddr: MM_INPUT_START + ix_data_off as u64,
    }
}

/// Restore the all-zeros invariant of a `SerializedInput` buffer produced by
/// `serialize_parameters_zeroed_buf`, scrubbing ONLY the written headers/data/rent_epoch/ix_data
/// and any CoW-materialized account's 10 KiB slack (skipping untouched 10 KiB slack!).
pub fn scrub_serialized_input_for_reuse(
    ser: &mut SerializedInput,
    materialized_account_starts: &[usize],
    full_scrub: bool,
) {
    if full_scrub {
        ser.buffer[..ser.used_len].fill(0);
        return;
    }
    let buf = &mut ser.buffer;
    buf[0..8].fill(0);
    let mut pos = 8usize;
    for meta in &ser.metas {
        if meta.duplicate_of.is_some() {
            buf[pos] = 0;
            pos += 8;
            continue;
        }
        let data_end = meta.data_off + meta.original_data_len;
        let rent_off = align_up(data_end + MAX_PERMITTED_DATA_INCREASE, BPF_ALIGN_OF_U128);
        if materialized_account_starts.contains(&meta.lamports_off) {
            // Account was written via CoW -> scrub entire header + data + 10 KiB slack + rent_epoch!
            buf[pos..rent_off + 8].fill(0);
        } else {
            // Untouched account -> scrub ONLY header + data + 8B rent_epoch (skip 10 KiB slack!)
            buf[pos..data_end].fill(0);
            buf[rent_off..rent_off + 8].fill(0);
        }
        pos = rent_off + 8;
    }
    buf[pos..ser.used_len].fill(0);
}

/// Deserialize account mutations back from the BPF input buffer with **atomic** two-pass
/// Solana runtime safety checks (matches `LeanSvmJit.BoundaryProofs.deserializeIx` 1-to-1):
/// - Pass 1 (pure validation — zero mutations on error!):
///   1. Read-only accounts cannot change lamports, data, or owner.
///   2. Realloc growth is capped at `MAX_PERMITTED_DATA_INCREASE` (10 KiB).
///   3. Non-owner programs cannot debit lamports, change data, or reassign owner.
///   4. The owner can only change while the new data is all zeros.
///   5. Exact lamport conservation across all unique accounts (`∑ post == ∑ pre`).
/// - Pass 2 (commit): applies validated mutations and synchronizes duplicate account entries.
pub fn deserialize_parameters(
    program_id: &[u8; 32],
    ser: &SerializedInput,
    accounts: &mut [InvokeAccount],
) -> Result<(), &'static str> {
    deserialize_accounts(program_id, ser, accounts, None)
}

/// [`deserialize_parameters`] limited to the keys in `only` (all accounts when `None`).
///
/// Before a CPI, Agave copies back only the accounts the call passes. Every other account keeps the
/// runtime's state, so its pending changes are judged later, and lamports moved between a passed and
/// an unpassed account leave the transaction unbalanced: `UnbalancedInstruction`.
pub(crate) fn deserialize_accounts(
    program_id: &[u8; 32],
    ser: &SerializedInput,
    accounts: &mut [InvokeAccount],
    only: Option<&[[u8; 32]]>,
) -> Result<(), &'static str> {
    let mut pre_lamports_sum: u128 = 0;
    let mut post_lamports_sum: u128 = 0;
    let mut dirty_mask: u64 = 0;
    let mut dirty_extra: Vec<bool> = if ser.metas.len() > 64 {
        vec![false; ser.metas.len()]
    } else {
        Vec::new()
    };

    // Pass 1: validate EVERY account & global lamport conservation BEFORE mutating any account!
    for (mi, meta) in ser.metas.iter().enumerate() {
        if meta.duplicate_of.is_some() {
            continue;
        }
        let acc = &accounts[meta.original_index];
        pre_lamports_sum += acc.account.lamports as u128;
        if only.is_some_and(|keys| !keys.contains(&acc.key)) {
            post_lamports_sum += acc.account.lamports as u128;
            continue;
        }

        let new_lamports = u64::from_le_bytes(
            ser.buffer[meta.lamports_off..meta.lamports_off + 8]
                .try_into()
                .unwrap(),
        );
        let new_len = u64::from_le_bytes(
            ser.buffer[meta.data_len_off..meta.data_len_off + 8]
                .try_into()
                .unwrap(),
        ) as usize;
        let new_owner = &ser.buffer[meta.owner_off..meta.owner_off + 32];

        if new_len > meta.original_data_len.saturating_add(MAX_PERMITTED_DATA_INCREASE) {
            return Err("InvalidRealloc: exceeded 10 KiB data growth");
        }
        let new_data = &ser.buffer[meta.data_off..meta.data_off + new_len];

        let lamports_changed = new_lamports != acc.account.lamports;
        let owner_changed = new_owner != acc.account.owner.as_slice();
        let data_changed = new_data != acc.account.data.as_slice();

        if !meta.is_writable {
            if lamports_changed {
                return Err("ReadonlyLamportChange");
            }
            if data_changed || owner_changed {
                return Err("ReadonlyDataModified");
            }
            post_lamports_sum += acc.account.lamports as u128;
        } else {
            let owned_by_program = &acc.account.owner == program_id;
            if new_lamports < acc.account.lamports && !owned_by_program {
                return Err("ExternalAccountLamportSpend");
            }
            if data_changed && !owned_by_program {
                return Err("ExternalAccountDataModified");
            }
            // Agave `set_owner` runs after the data update, so it sees the new data.
            if owner_changed && !(owned_by_program && new_data.iter().all(|&b| b == 0)) {
                return Err("ModifiedProgramId");
            }
            if data_changed {
                if mi < 64 {
                    dirty_mask |= 1u64 << mi;
                } else {
                    dirty_extra[mi] = true;
                }
            }
            post_lamports_sum += new_lamports as u128;
        }
    }

    if pre_lamports_sum != post_lamports_sum {
        return Err("UnbalancedInstruction");
    }

    // Pass 2: commit validated mutations atomically to unique accounts, then sync duplicates.
    for (mi, meta) in ser.metas.iter().enumerate() {
        if meta.duplicate_of.is_some() || !meta.is_writable {
            continue;
        }
        let acc = &mut accounts[meta.original_index];
        if only.is_some_and(|keys| !keys.contains(&acc.key)) {
            continue;
        }
        let new_lamports = u64::from_le_bytes(
            ser.buffer[meta.lamports_off..meta.lamports_off + 8]
                .try_into()
                .unwrap(),
        );
        let new_owner = &ser.buffer[meta.owner_off..meta.owner_off + 32];

        acc.account.lamports = new_lamports;
        acc.account.owner.copy_from_slice(new_owner);
        let data_dirty = if mi < 64 {
            (dirty_mask & (1u64 << mi)) != 0
        } else {
            dirty_extra[mi]
        };
        if data_dirty {
            let new_len = u64::from_le_bytes(
                ser.buffer[meta.data_len_off..meta.data_len_off + 8]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let new_data = &ser.buffer[meta.data_off..meta.data_off + new_len];
            acc.account.data.clear();
            acc.account.data.extend_from_slice(new_data);
        }
    }
    for meta in &ser.metas {
        if let Some(first_idx) = meta.duplicate_of {
            let canonical = accounts[first_idx].account.clone();
            accounts[meta.original_index].account = canonical;
        }
    }
    Ok(())
}

/// Safe guest virtual-to-host translator used by syscalls (matches JIT inline bounds checks 1:1).
pub fn translate_guest_slice<'a>(
    regions: &[JitRegion; 4],
    vaddr: u64,
    len: usize,
    write: bool,
) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    let indices: &[usize] = if write { &[0, 1, 2] } else { &[0, 1, 2, 3] };
    for &idx in indices {
        let r = regions[idx];
        if write && r.writable == 0 {
            continue;
        }
        if vaddr >= r.vaddr {
            let off = vaddr - r.vaddr;
            if let Some(end) = off.checked_add(len as u64) {
                if end <= r.len && r.host_ptr != 0 {
                    let ptr = (r.host_ptr + off) as *const u8;
                    return Some(unsafe { std::slice::from_raw_parts(ptr, len) });
                }
            }
        }
    }
    None
}

/// Mutable variant of `translate_guest_slice` for writable guest buffers.
pub fn translate_guest_slice_mut<'a>(
    regions: &[JitRegion; 4],
    vaddr: u64,
    len: usize,
) -> Option<&'a mut [u8]> {
    if len == 0 {
        return Some(&mut []);
    }
    for idx in 0..3 {
        let r = regions[idx];
        if r.writable == 0 {
            continue;
        }
        if vaddr >= r.vaddr {
            let off = vaddr - r.vaddr;
            if let Some(end) = off.checked_add(len as u64) {
                if end <= r.len && r.host_ptr != 0 {
                    let ptr = (r.host_ptr + off) as *mut u8;
                    return Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) });
                }
            }
        }
    }
    None
}
