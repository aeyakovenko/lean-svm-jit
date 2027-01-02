//! Exact Solana SVM 4-region virtual memory layout and BPF ABI input serializer/deserializer.
//!
//! Matches Agave's `solana_program_runtime::serialization` bit-for-bit:
//! - Region 0 (`0x2_0000_0000`): Stack (`64 * 4096 = 256 KiB` RW; `512 KiB` with V0 gaps)
//! - Region 1 (`0x4_0000_0000`): Input buffer (serialized accounts + ix data + program_id). The data of
//!   each account is a region of its own (SIMD-0460): [`InputMap`]
//! - Region 2 (`0x3_0000_0000`): Heap (`32 KiB` default, up to `256 KiB`, RW)
//! - Region 3 (`0x0` in V3 / `0x1_0000_0000` in V0..V2): Rodata (RO)

use crate::jit::{JitContext, JitRegion};
use crate::sbpf::{AccessRun, Insn};

pub const MM_RODATA_START_V3: u64 = 0x0;
pub const MM_PROGRAM_START: u64 = 0x1_0000_0000;
pub const MM_STACK_START: u64 = 0x2_0000_0000;
pub const MM_HEAP_START: u64 = 0x3_0000_0000;
pub const MM_INPUT_START: u64 = 0x4_0000_0000;

pub const STACK_FRAME_SIZE: usize = 4096;
/// A program gets its stack in steps of this size, see [`InputMap`].
const STACK_STEP: u64 = 16 * 1024;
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
    /// Set if the accounts are regions of their own; otherwise the input is one writable region.
    pub regions: Option<InputMap>,
}

#[inline]
fn align_up(x: usize, align: usize) -> usize {
    (x + align - 1) & !(align - 1)
}

/// Zero bytes between the program id and the SIMD-0449 account pointer array.
#[inline]
fn pointer_padding(end_of_program_id: usize) -> usize {
    align_up(end_of_program_id, 8) - end_of_program_id
}

/// Guest address of each account's record; a duplicate points at its first occurrence
/// (SIMD-0449, `direct_account_pointers_in_program_input`, active on mainnet).
fn account_record_vaddrs(metas: &[SerializedAccountMeta]) -> impl Iterator<Item = u64> + '_ {
    // A record starts 40 bytes before its owner: marker, three flags, 4 padding, key.
    metas.iter().map(move |m| {
        let first = &metas[m.duplicate_of.unwrap_or(m.original_index)];
        MM_INPUT_START + (first.owner_off - 40) as u64
    })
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
            .map(|a| 128 + a.account.data.len() + MAX_PERMITTED_DATA_INCREASE)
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
    buf.resize(buf.len() + pointer_padding(buf.len()), 0);
    for vaddr in account_record_vaddrs(&metas) {
        buf.extend_from_slice(&vaddr.to_le_bytes());
    }

    let used_len = buf.len();
    SerializedInput {
        buffer: buf,
        used_len,
        metas,
        instruction_data_vaddr: MM_INPUT_START + ix_data_off as u64,
        regions: None,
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
    total += pointer_padding(total) + 8 * accounts.len();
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
    let mut pointer_off = pid_off + 32 + pointer_padding(pid_off + 32);
    for vaddr in account_record_vaddrs(&metas) {
        buf[pointer_off..pointer_off + 8].copy_from_slice(&vaddr.to_le_bytes());
        pointer_off += 8;
    }
    debug_assert_eq!(pointer_off, total);

    SerializedInput {
        buffer: buf,
        used_len: total,
        metas,
        instruction_data_vaddr: MM_INPUT_START + ix_data_off as u64,
        regions: None,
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

        // Agave sets the lamports first, then looks at the data.
        let lamports_changed = new_lamports != acc.account.lamports;
        let owned_by_program = &acc.account.owner == program_id;
        if lamports_changed && !meta.is_writable {
            return Err("ReadonlyLamportChange");
        }
        if new_lamports < acc.account.lamports && !owned_by_program {
            return Err("ExternalAccountLamportSpend");
        }
        if new_len > meta.original_data_len.saturating_add(MAX_PERMITTED_DATA_INCREASE) {
            return Err("InvalidRealloc: exceeded 10 KiB data growth");
        }
        let new_data = &ser.buffer[meta.data_off..meta.data_off + new_len];

        let owner_changed = new_owner != acc.account.owner.as_slice();
        let data_changed = new_data != acc.account.data.as_slice();

        if !meta.is_writable {
            if data_changed || owner_changed {
                return Err("ReadonlyDataModified");
            }
            post_lamports_sum += acc.account.lamports as u128;
        } else {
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

/// Largest data length of an account.
const MAX_ACCOUNT_DATA_LEN: u64 = 10 * 1024 * 1024;

/// A region of the input: the data of one account, or the bytes between two of them.
#[derive(Debug, Clone, Copy)]
struct InputRegion {
    start: u64,
    /// Bytes that can be accessed.
    len: u64,
    /// Bytes up to the next region.
    reserved: u64,
    writable: bool,
    is_account: bool,
}

/// An access that a program or a syscall was refused.
#[derive(Debug, Clone, Copy)]
struct Fault {
    addr: u64,
    len: u64,
    store: bool,
}

/// What Agave reports for a refused access to the address space of an account.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccountFault {
    /// A store to an account the instruction may not write.
    ReadonlyDataModified,
    /// A store to an account of another program.
    ExternalAccountDataModified,
    /// A load past the end of an account the program may not change.
    AccountDataTooSmall,
    /// An access past the end of an account the program may change.
    InvalidRealloc,
}

/// The regions of a program's input (SIMD-0460, `virtual_address_space_adjustments`).
///
/// The data of every account is a region that is as long as the data, and is writable only if the
/// program may change it. An access has to be inside one region. A store behind the data of a
/// changeable account, but inside its 10 KiB of room to grow, makes the region longer, also when a
/// syscall does it.
///
/// It also keeps how much of the stack the program has: as much as its checked accesses have reached. That and the
/// frames of its calls is all that it can have written, so only that has to be cleared after it.
#[derive(Debug, Clone)]
pub struct InputMap {
    regions: Vec<InputRegion>,
    host: *mut u8,
    insns: *const [Option<Insn>],
    fault: Option<Fault>,
    /// Whether a syscall ended the program.
    syscall_refused: bool,
    stack_lent: u64,
    /// What the program can get, 0 if the whole stack is in `regions[0]` from the start.
    stack_len: u64,
}

fn may_change_data(program_id: &[u8; 32], meta: &SerializedAccountMeta, owner: &[u8; 32]) -> bool {
    meta.is_writable && owner == program_id
}

impl InputMap {
    /// Splits `ser` into regions, for a program with the instructions `insns`, and returns the first
    /// one. `insns` and the buffer must stay where they are as long as the program runs.
    pub fn split(
        program_id: &[u8; 32],
        ser: &mut SerializedInput,
        accounts: &[InvokeAccount],
        insns: &[Option<Insn>],
    ) -> JitRegion {
        let mut regions = Vec::with_capacity(2 * ser.metas.len() + 1);
        let mut end = 0;
        let plain = |regions: &mut Vec<InputRegion>, start: u64, until: u64| {
            regions.push(InputRegion {
                start: MM_INPUT_START + start,
                len: until - start,
                reserved: until - start,
                writable: true,
                is_account: false,
            })
        };
        for meta in ser.metas.iter().filter(|m| m.duplicate_of.is_none()) {
            plain(&mut regions, end, meta.data_off as u64);
            let reserved = (meta.original_data_len + MAX_PERMITTED_DATA_INCREASE) as u64;
            let owner = &accounts[meta.original_index].account.owner;
            regions.push(InputRegion {
                start: MM_INPUT_START + meta.data_off as u64,
                len: meta.original_data_len as u64,
                reserved,
                writable: may_change_data(program_id, meta, owner),
                is_account: true,
            });
            end = meta.data_off as u64 + reserved;
        }
        plain(&mut regions, end, ser.used_len as u64);
        let host = ser.buffer.as_mut_ptr();
        let map = Self { regions, host, insns, fault: None, syscall_refused: false, stack_lent: 0, stack_len: 0 };
        let first = map.window(0);
        ser.regions = Some(map);
        first
    }

    fn find(&self, addr: u64) -> Option<usize> {
        self.regions.partition_point(|r| r.start <= addr).checked_sub(1)
    }

    fn fits(&self, index: usize, addr: u64, len: u64, store: bool) -> bool {
        let r = &self.regions[index];
        let end = (addr - r.start).checked_add(len);
        end.is_some_and(|end| end <= r.len) && (r.writable || !store)
    }

    fn host_at(&self, addr: u64) -> u64 {
        (self.host as u64).wrapping_add(addr.wrapping_sub(MM_INPUT_START))
    }

    /// The region of an access by the program or a syscall, longer than before if a store needs that.
    fn access(&mut self, addr: u64, len: u64, store: bool) -> Option<usize> {
        if let Some(i) = self.find(addr) {
            if self.fits(i, addr, len, store) {
                return Some(i);
            }
            let r = &mut self.regions[i];
            let end = (addr - r.start).checked_add(len);
            if store && r.is_account && r.writable && end.is_some_and(|end| end <= r.reserved) {
                r.len = r.len.max(r.reserved.min(MAX_ACCOUNT_DATA_LEN));
                if self.fits(i, addr, len, store) {
                    return Some(i);
                }
            }
        }
        self.fault = Some(Fault { addr, len, store });
        None
    }

    /// Whether `len` bytes at `addr` are in the stack. If so, the program has that part of it from now on.
    fn lend_stack(&mut self, addr: u64, len: u64) -> bool {
        match (addr - MM_STACK_START).checked_add(len) {
            Some(end) if end <= self.stack_len => {
                if end > self.stack_lent {
                    self.stack_lent = end.next_multiple_of(STACK_STEP).min(self.stack_len);
                }
                true
            }
            _ => false,
        }
    }

    fn window(&self, index: usize) -> JitRegion {
        let r = &self.regions[index];
        JitRegion {
            vaddr: r.start,
            len: r.len,
            host_ptr: self.host_at(r.start),
            writable: r.writable as u64,
        }
    }

    /// Answer generated code whose access is not inside `ctx.regions[1]` or `ctx.other_input`: make the region of the
    /// access current, or refuse. An access behind the part of the stack that the program has gets more of it. Merged accesses are checked one by one, since each of them may be
    /// in a region of its own; the regions are next to each other in host memory as well.
    pub(crate) fn serve_miss(&mut self, ctx: &mut JitContext, store: bool) -> bool {
        let (addr, span, tag) = (ctx.miss_addr, ctx.miss_span as u32, (ctx.miss_span >> 32) as u32);
        if addr >> 32 == MM_STACK_START >> 32 {
            if !self.lend_stack(addr, span as u64) {
                return false;
            }
            ctx.regions[0].len = self.stack_lent;
            ctx.miss_host = ctx.regions[0].host_ptr + (addr - MM_STACK_START);
            return true;
        }
        let current = if tag == 0 {
            self.access(addr, span as u64, store)
        } else {
            // SAFETY: the program outlives its map, see `split`.
            let insns = unsafe { &*self.insns };
            AccessRun::accesses(insns, tag)
                .try_fold(0, |_, (off, len)| self.access(addr.wrapping_add(off), len, store))
        };
        let Some(current) = current else { return false };
        let window = self.window(current);
        // A store may have made the region longer that was current already.
        if ctx.regions[1].vaddr != window.vaddr {
            ctx.other_input = ctx.regions[1];
        }
        ctx.regions[1] = window;
        ctx.miss_host = self.host_at(addr);
        true
    }

    /// To be called after every syscall.
    pub(crate) fn end_syscall(&mut self, refused: bool) {
        self.syscall_refused = refused;
        if !refused {
            // A syscall may go on after a refused access.
            self.fault = None;
        }
    }
}

impl SerializedInput {
    /// Gives the program the first part of a stack of `len` bytes, and returns how long that part is.
    pub(crate) fn start_stack(&mut self, len: usize) -> u64 {
        let map = self.regions.as_mut().expect("the input is split");
        map.stack_len = len as u64;
        map.stack_lent = STACK_STEP.min(map.stack_len);
        map.stack_lent
    }

    /// How much of its stack the program got.
    pub(crate) fn stack_lent(&self) -> usize {
        self.regions.as_ref().map_or(0, |map| map.stack_lent as usize)
    }

    /// Before a CPI, clears what the passed accounts had behind the length that the program gives them now. Until then
    /// it can still make them longer again and find the old bytes, after the call only zeros.
    pub(crate) fn clear_cut_data(&mut self, accounts: &[InvokeAccount], passed: &[[u8; 32]]) {
        let Some(map) = &self.regions else { return };
        for meta in self.metas.iter().filter(|m| m.duplicate_of.is_none()) {
            if !passed.contains(&accounts[meta.original_index].key) {
                continue;
            }
            let Some(i) = map.find(MM_INPUT_START + meta.data_off as u64) else { continue };
            let header = &self.buffer[meta.data_len_off..meta.data_len_off + 8];
            let (len, had) = (u64::from_le_bytes(header.try_into().unwrap()), map.regions[i].len);
            if map.regions[i].writable && len < had {
                self.buffer[meta.data_off + len as usize..meta.data_off + had as usize].fill(0);
            }
        }
    }

    /// After a CPI, brings the regions of the passed accounts in line with what the callee left.
    /// Returns the region that is current from now on, if the input is split.
    pub(crate) fn refresh_regions(
        &mut self,
        program_id: &[u8; 32],
        accounts: &[InvokeAccount],
        passed: &[[u8; 32]],
    ) -> Option<JitRegion> {
        let map = self.regions.as_mut()?;
        for meta in self.metas.iter().filter(|m| m.duplicate_of.is_none()) {
            let acc = &accounts[meta.original_index];
            if !passed.contains(&acc.key) {
                continue;
            }
            if let Some(i) = map.find(MM_INPUT_START + meta.data_off as u64) {
                map.regions[i].len = acc.account.data.len() as u64;
                map.regions[i].writable = may_change_data(program_id, meta, &acc.account.owner);
            }
        }
        Some(map.window(0))
    }

    /// Whether the program was ended by a syscall.
    pub(crate) fn syscall_refused(&self) -> bool {
        self.regions.as_ref().is_some_and(|map| map.syscall_refused)
    }

    /// Why the last access was refused, if it was to the address space of an account.
    pub fn account_fault(&self) -> Option<AccountFault> {
        let map = self.regions.as_ref()?;
        let Fault { addr, len, store } = map.fault?;
        let r = &map.regions[map.find(addr)?];
        if !r.is_account || addr.saturating_add(len) > r.start + r.reserved {
            return None;
        }
        let off = (r.start - MM_INPUT_START) as usize;
        let mut metas = self.metas.iter().filter(|m| m.duplicate_of.is_none());
        let writable_account = metas.any(|m| m.data_off == off && m.is_writable);
        Some(match (store, r.writable) {
            (_, true) => AccountFault::InvalidRealloc,
            (false, false) => AccountFault::AccountDataTooSmall,
            (true, false) if writable_account => AccountFault::ExternalAccountDataModified,
            (true, false) => AccountFault::ReadonlyDataModified,
        })
    }
}

/// Host address of `len` bytes at `vaddr`, by the same rules as generated code.
fn translate_guest(ctx: &JitContext, vaddr: u64, len: usize, write: bool) -> Option<u64> {
    let len = len as u64;
    // SAFETY: syscalls run with `user_data` set, and use the map only here and after a CPI.
    let mut map = unsafe {
        let state = ctx.user_data as *mut crate::syscalls::SyscallState<'_>;
        (*std::ptr::addr_of_mut!((*(*state).ser_input).regions)).as_mut()
    };
    if let Some(map) = map.as_mut().filter(|_| vaddr >> 32 == MM_INPUT_START >> 32) {
        // `regions[1]` may now be shorter than its region, but never longer.
        return map.access(vaddr, len, write).map(|_| map.host_at(vaddr));
    }
    if let Some(map) = map.as_mut().filter(|map| vaddr >> 32 == MM_STACK_START >> 32 && map.stack_len != 0) {
        // `regions[0]` may now be shorter than what the program has, but never longer.
        if map.lend_stack(vaddr, len) {
            return Some(ctx.regions[0].host_ptr + (vaddr - MM_STACK_START));
        }
        map.fault = Some(Fault { addr: vaddr, len, store: write });
        return None;
    }
    let regions = if write { &ctx.regions[..3] } else { &ctx.regions[..] };
    let hit = regions.iter().enumerate().find(|(i, r)| {
        // With a map, `regions[1]` is only a part of the input.
        !(map.is_some() && *i == 1)
            && (!write || r.writable != 0)
            && r.host_ptr != 0
            && vaddr >= r.vaddr
            && (vaddr - r.vaddr).checked_add(len).is_some_and(|end| end <= r.len)
    });
    if let (None, Some(map)) = (hit, map) {
        map.fault = Some(Fault { addr: vaddr, len, store: write });
    }
    hit.map(|(_, r)| r.host_ptr + (vaddr - r.vaddr))
}

/// Safe guest virtual-to-host translator used by syscalls (matches JIT inline bounds checks 1:1).
pub fn translate_guest_slice<'a>(
    ctx: &JitContext,
    vaddr: u64,
    len: usize,
    write: bool,
) -> Option<&'a [u8]> {
    if len == 0 {
        return Some(&[]);
    }
    let host = translate_guest(ctx, vaddr, len, write)?;
    // SAFETY: the range is inside a region.
    Some(unsafe { std::slice::from_raw_parts(host as *const u8, len) })
}

/// Mutable variant of `translate_guest_slice` for writable guest buffers.
pub fn translate_guest_slice_mut<'a>(
    ctx: &JitContext,
    vaddr: u64,
    len: usize,
) -> Option<&'a mut [u8]> {
    if len == 0 {
        return Some(&mut []);
    }
    let host = translate_guest(ctx, vaddr, len, true)?;
    // SAFETY: the range is inside a writable region.
    Some(unsafe { std::slice::from_raw_parts_mut(host as *mut u8, len) })
}
