//! The checks Agave makes on a transaction before any instruction runs: form, signatures,
//! recent blockhash, `ComputeBudget` instructions and the fee.

use crate::builtins::{
    durable_nonce_from_blockhash, parse_nonce_state, verify_ed25519_precompile,
    ADDRESS_LOOKUP_TABLE_PROGRAM_ID, COMPUTE_BUDGET_PROGRAM_ID, ED25519_PROGRAM_ID,
    SYSTEM_PROGRAM_ID,
};
use crate::runtime::{
    BuiltinError, ExecError, SvmEngine, DEFAULT_FEE_PER_SIG, MAX_COMPUTE_BUDGET,
};
use solana_address::Address;
use solana_message::VersionedMessage;
use solana_transaction::versioned::VersionedTransaction;

/// Executed transactions remembered for the replay check (`litesvm`'s default).
pub(crate) const HISTORY_CAPACITY: usize = 32;

const SECP256K1_PROGRAM_ID: [u8; 32] =
    solana_address::Address::from_str_const("KeccakSecp256k11111111111111111111111111111").to_bytes();
const SECP256R1_PROGRAM_ID: [u8; 32] =
    solana_address::Address::from_str_const("Secp256r1SigVerify1111111111111111111111111").to_bytes();

const MIN_HEAP: u32 = 32 * 1024;
const MAX_HEAP: u32 = 256 * 1024;
const MAX_ACCOUNT_LOCKS: usize = 64;
const BUILTIN_INSTRUCTION_CU: u64 = 3_000;
const INSTRUCTION_CU: u64 = 200_000;

pub(crate) struct Budget {
    pub compute_unit_limit: u64,
    pub compute_unit_price: u64,
    pub heap_size: Option<usize>,
}

const LOOKUP_TABLE_META_SIZE: usize = 56;
const SLOT_HASHES_MAX_ENTRIES: u64 = 512;

pub(crate) struct ResolvedAccounts {
    pub keys: Vec<Address>,
    pub static_len: usize,
    pub loaded_writable_len: usize,
}

impl ResolvedAccounts {
    pub fn is_signer(&self, msg: &VersionedMessage, idx: usize) -> bool {
        idx < self.static_len && msg.is_signer(idx)
    }

    pub fn is_writable(&self, msg: &VersionedMessage, idx: usize) -> bool {
        if idx < self.static_len {
            msg.is_maybe_writable_with_reserved_addresses(
                idx,
                None::<&std::collections::HashSet<Address>>,
            )
        } else if idx < self.static_len + self.loaded_writable_len {
            !is_reserved_readonly_address(&self.keys[idx].to_bytes())
        } else {
            false
        }
    }
}

fn is_reserved_readonly_address(key: &[u8; 32]) -> bool {
    crate::builtins::is_builtin_program(key)
        || *key == crate::builtins::SYSVAR_CLOCK_ID
        || *key == crate::builtins::SYSVAR_RENT_ID
        || *key == crate::builtins::SYSVAR_OWNER_ID
        || *key == SECP256K1_PROGRAM_ID
        || *key == SECP256R1_PROGRAM_ID
}

/// Signature count, static index bounds and unique static account keys.
pub(crate) fn check_form(tx: &VersionedTransaction) -> Result<(), ExecError> {
    tx.sanitize().map_err(|_| ExecError::SanitizeFailure)?;
    let keys = tx.message.static_account_keys();
    let loaded_total: usize = tx
        .message
        .address_table_lookups()
        .map(|ls| {
            ls.iter()
                .map(|l| l.writable_indexes.len() + l.readonly_indexes.len())
                .sum()
        })
        .unwrap_or(0);
    if keys.len().saturating_add(loaded_total) > MAX_ACCOUNT_LOCKS {
        return Err(ExecError::TooManyAccountLocks);
    }
    if (1..keys.len()).any(|i| keys[..i].contains(&keys[i])) {
        return Err(ExecError::AccountLoadedTwice);
    }
    Ok(())
}

/// Pre-execution precompile verification (0 fee charged on failure, full cross-instruction `tx_ix_datas`).
pub(crate) fn verify_precompiles(tx: &VersionedTransaction) -> Result<(), ExecError> {
    let keys = tx.message.static_account_keys();
    let ixs = tx.message.instructions();
    let tx_ix_datas: Vec<&[u8]> = ixs.iter().map(|ix| ix.data.as_slice()).collect();
    for (idx, ix) in ixs.iter().enumerate() {
        let program = keys[ix.program_id_index as usize].to_bytes();
        if program == ED25519_PROGRAM_ID {
            if let Err(code) = verify_ed25519_precompile(&ix.data, &tx_ix_datas) {
                return Err(ExecError::InstructionError(
                    idx as u8,
                    Box::new(ExecError::from_program_return(code)),
                ));
            }
        }
    }
    Ok(())
}

/// Resolve V0 Address Lookup Tables against `engine.accounts` in exact Agave order:
/// `[static_keys..., loaded_writable..., loaded_readonly...]`.
pub(crate) fn resolve_accounts(
    tx: &VersionedTransaction,
    engine: &SvmEngine,
) -> Result<ResolvedAccounts, ExecError> {
    let static_keys = tx.message.static_account_keys();
    let static_len = static_keys.len();
    let mut keys = static_keys.to_vec();
    let mut loaded_writable = Vec::new();
    let mut loaded_readonly = Vec::new();

    if let Some(lookups) = tx.message.address_table_lookups() {
        let current_slot = engine.clock.slot;
        for lookup in lookups {
            let Some(acc) = engine.accounts.get(&lookup.account_key.to_bytes()) else {
                return Err(ExecError::AddressLookupTableNotFound);
            };
            if acc.lamports == 0 {
                return Err(ExecError::AddressLookupTableNotFound);
            }
            if acc.owner != ADDRESS_LOOKUP_TABLE_PROGRAM_ID {
                return Err(ExecError::InvalidAddressLookupTableOwner);
            }
            let data = &acc.data;
            if data.len() < LOOKUP_TABLE_META_SIZE
                || (data.len() - LOOKUP_TABLE_META_SIZE) % 32 != 0
            {
                return Err(ExecError::InvalidAddressLookupTableData);
            }
            let disc = u32::from_le_bytes(data[0..4].try_into().unwrap());
            if disc != 1 || data[21] > 1 {
                return Err(ExecError::InvalidAddressLookupTableData);
            }
            let deactivation_slot = u64::from_le_bytes(data[4..12].try_into().unwrap());
            let last_extended_slot = u64::from_le_bytes(data[12..20].try_into().unwrap());
            let last_extended_start = data[20] as usize;
            let total_addrs = (data.len() - LOOKUP_TABLE_META_SIZE) / 32;

            let is_deactivated_expired = deactivation_slot != u64::MAX
                && current_slot > deactivation_slot
                && current_slot.saturating_sub(deactivation_slot) > SLOT_HASHES_MAX_ENTRIES;
            if is_deactivated_expired || deactivation_slot == current_slot {
                if !lookup.writable_indexes.is_empty() || !lookup.readonly_indexes.is_empty() {
                    return Err(ExecError::InvalidAddressLookupTableIndex);
                }
            }
            let active_len = if last_extended_slot == current_slot {
                last_extended_start.min(total_addrs)
            } else if last_extended_slot > current_slot {
                0
            } else {
                total_addrs
            };

            let read_addr = |table_idx: u8| -> Result<Address, ExecError> {
                let i = table_idx as usize;
                if i >= active_len {
                    return Err(ExecError::InvalidAddressLookupTableIndex);
                }
                let off = LOOKUP_TABLE_META_SIZE + i * 32;
                let mut raw = [0u8; 32];
                raw.copy_from_slice(&data[off..off + 32]);
                Ok(Address::new_from_array(raw))
            };

            for &w_idx in &lookup.writable_indexes {
                loaded_writable.push(read_addr(w_idx)?);
            }
            for &r_idx in &lookup.readonly_indexes {
                loaded_readonly.push(read_addr(r_idx)?);
            }
        }
    }

    let loaded_writable_len = loaded_writable.len();
    keys.extend(loaded_writable);
    keys.extend(loaded_readonly);

    if keys.len() > MAX_ACCOUNT_LOCKS {
        return Err(ExecError::TooManyAccountLocks);
    }
    if (1..keys.len()).any(|i| keys[..i].contains(&keys[i])) {
        return Err(ExecError::AccountLoadedTwice);
    }

    for ix in tx.message.instructions() {
        if (ix.program_id_index as usize) >= static_len
            || ix.accounts.iter().any(|&a| (a as usize) >= keys.len())
        {
            return Err(ExecError::SanitizeFailure);
        }
    }

    Ok(ResolvedAccounts {
        keys,
        static_len,
        loaded_writable_len,
    })
}

pub(crate) fn verify_signatures(tx: &VersionedTransaction) -> Result<(), ExecError> {
    let message = tx.message.serialize();
    let keys = tx.message.static_account_keys();
    for (signature, key) in tx.signatures.iter().zip(keys) {
        if !crate::crypto::ed25519_verify(
            &key.to_bytes(),
            &<[u8; 64]>::from(*signature),
            &message,
        ) {
            return Err(ExecError::SignatureFailure);
        }
    }
    Ok(())
}

/// The blockhash must be the latest one, or the stored value of the durable nonce that the first
/// instruction advances.
pub(crate) fn check_blockhash(
    tx: &VersionedTransaction,
    engine: &SvmEngine,
) -> Result<(), ExecError> {
    let recent = tx.message.recent_blockhash().to_bytes();
    if recent == engine.blockhash
        || (recent != durable_nonce_from_blockhash(&engine.blockhash)
            && advances_nonce(tx, engine, &recent))
    {
        Ok(())
    } else {
        Err(ExecError::BlockhashNotFound)
    }
}

fn advances_nonce(tx: &VersionedTransaction, engine: &SvmEngine, recent: &[u8; 32]) -> bool {
    let message = &tx.message;
    let keys = message.static_account_keys();
    let Some(first) = message.instructions().first() else {
        return false;
    };
    let Some(&nonce_index) = first.accounts.first() else {
        return false;
    };
    let nonce_index = nonce_index as usize;
    if nonce_index >= keys.len()
        || (first.program_id_index as usize) >= keys.len()
        || keys[first.program_id_index as usize].to_bytes() != SYSTEM_PROGRAM_ID
        || first.data.get(..4) != Some(&4u32.to_le_bytes()[..])
        || !message.is_maybe_writable_with_reserved_addresses(
            nonce_index,
            None::<&std::collections::HashSet<solana_address::Address>>,
        )
    {
        return false;
    }
    let Some(account) = engine.accounts.get(&keys[nonce_index].to_bytes()) else {
        return false;
    };
    if account.owner != SYSTEM_PROGRAM_ID {
        return false;
    }
    let Ok((legacy, Some((authority, nonce, _)))) = parse_nonce_state(&account.data) else {
        return false;
    };
    !legacy
        && nonce == *recent
        && first.accounts.iter().any(|&i| {
            let idx = i as usize;
            idx < keys.len() && message.is_signer(idx) && keys[idx].to_bytes() == authority
        })
}

pub(crate) fn compute_budget(tx: &VersionedTransaction) -> Result<Budget, ExecError> {
    let keys = tx.message.static_account_keys();
    let (mut limit, mut price, mut heap, mut loaded) = (None, None, None, None);
    let (mut builtins, mut others) = (0u64, 0u64);
    for (index, ix) in tx.message.instructions().iter().enumerate() {
        let program = keys[ix.program_id_index as usize].to_bytes();
        if is_costed_builtin(&program) {
            builtins += 1;
        } else {
            others += 1;
        }
        if program != COMPUTE_BUDGET_PROGRAM_ID {
            continue;
        }
        let invalid = ExecError::Builtin(BuiltinError::InvalidInstructionData);
        // Trailing bytes are allowed; a missing or unknown tag, or a short value, is not.
        let value = |width: usize| -> Result<u64, ExecError> {
            let bytes = ix.data.get(1..1 + width).ok_or(invalid.clone())?;
            let mut le = [0u8; 8];
            le[..width].copy_from_slice(bytes);
            Ok(u64::from_le_bytes(le))
        };
        let (slot, value): (&mut Option<u64>, u64) = match ix.data.first() {
            Some(1) => (&mut heap, value(4)?),
            Some(2) => (&mut limit, value(4)?),
            Some(3) => (&mut price, value(8)?),
            Some(4) => (&mut loaded, value(4)?),
            _ => return Err(invalid),
        };
        if slot.replace(value).is_some() {
            return Err(ExecError::DuplicateInstruction(index as u8));
        }
    }
    if let Some(bytes) = heap {
        if bytes < MIN_HEAP as u64 || bytes > MAX_HEAP as u64 || bytes % 1024 != 0 {
            return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
        }
    }
    if loaded == Some(0) {
        return Err(ExecError::InvalidLoadedAccountsDataSizeLimit);
    }
    Ok(Budget {
        compute_unit_limit: limit
            .unwrap_or(builtins * BUILTIN_INSTRUCTION_CU + others * INSTRUCTION_CU)
            .min(MAX_COMPUTE_BUDGET),
        compute_unit_price: price.unwrap_or(0),
        heap_size: heap.map(|bytes| bytes as usize),
    })
}

/// Programs Agave budgets as builtins when a transaction names no limit.
fn is_costed_builtin(program: &[u8; 32]) -> bool {
    *program != crate::builtins::ADDRESS_LOOKUP_TABLE_PROGRAM_ID
        && (crate::builtins::is_builtin_program(program) || *program == SECP256K1_PROGRAM_ID)
}

/// Base fee per transaction and precompile signature, plus the priority fee rounded up.
pub(crate) fn fee(tx: &VersionedTransaction, budget: &Budget) -> u64 {
    let keys = tx.message.static_account_keys();
    let precompile_signatures: u64 = tx
        .message
        .instructions()
        .iter()
        .filter(|ix| {
            let program = keys[ix.program_id_index as usize].to_bytes();
            [ED25519_PROGRAM_ID, SECP256K1_PROGRAM_ID, SECP256R1_PROGRAM_ID].contains(&program)
        })
        .map(|ix| ix.data.first().copied().unwrap_or(0) as u64)
        .sum();
    let priority = (budget.compute_unit_price as u128 * budget.compute_unit_limit as u128)
        .div_ceil(1_000_000);
    (tx.signatures.len() as u64 + precompile_signatures)
        .saturating_mul(DEFAULT_FEE_PER_SIG)
        .saturating_add(u64::try_from(priority).unwrap_or(u64::MAX))
}
