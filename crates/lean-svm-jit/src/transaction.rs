//! The checks Agave makes on a transaction before any instruction runs: form, signatures,
//! recent blockhash, `ComputeBudget` instructions and the fee.

use crate::builtins::{
    active_lookup_addresses, durable_nonce_from_blockhash, parse_nonce_state,
    ADDRESS_LOOKUP_TABLE_PROGRAM_ID, COMPUTE_BUDGET_PROGRAM_ID, ED25519_PROGRAM_ID,
    SYSTEM_PROGRAM_ID,
};
use crate::memory::RuntimeAccount;
use crate::runtime::{
    BuiltinError, ExecError, SvmEngine, DEFAULT_FEE_PER_SIG, MAX_COMPUTE_BUDGET, MAX_INSTRUCTION_TRACE_LENGTH,
};
use crate::syscalls::RentData;
use solana_address::Address;
use solana_message::v0::{LoadedAddresses, LoadedMessage, MessageAddressTableLookup};
use solana_message::VersionedMessage;
use solana_transaction::versioned::VersionedTransaction;
use std::collections::HashSet;
use std::sync::LazyLock;

/// Executed transactions remembered for the replay check (`litesvm`'s default).
pub(crate) const HISTORY_CAPACITY: usize = 32;

const SECP256K1_PROGRAM_ID: [u8; 32] =
    solana_address::Address::from_str_const("KeccakSecp256k11111111111111111111111111111").to_bytes();
const SECP256R1_PROGRAM_ID: [u8; 32] =
    solana_address::Address::from_str_const("Secp256r1SigVerify1111111111111111111111111").to_bytes();

/// Accounts that no transaction can write, whatever its message says (`agave-reserved-account-keys`).
static RESERVED: LazyLock<HashSet<Address>> = LazyLock::new(|| {
    [
        "AddressLookupTab1e1111111111111111111111111",
        "BPFLoader2111111111111111111111111111111111",
        "BPFLoader1111111111111111111111111111111111",
        "BPFLoaderUpgradeab1e11111111111111111111111",
        "ComputeBudget111111111111111111111111111111",
        "Config1111111111111111111111111111111111111",
        "Ed25519SigVerify111111111111111111111111111",
        "Feature111111111111111111111111111111111111",
        "LoaderV411111111111111111111111111111111111",
        "KeccakSecp256k11111111111111111111111111111",
        "Secp256r1SigVerify1111111111111111111111111",
        "StakeConfig11111111111111111111111111111111",
        "Stake11111111111111111111111111111111111111",
        "11111111111111111111111111111111",
        "Vote111111111111111111111111111111111111111",
        "ZkE1Gama1Proof11111111111111111111111111111",
        "ZkTokenProof1111111111111111111111111111111",
        "SysvarC1ock11111111111111111111111111111111",
        "SysvarEpochRewards1111111111111111111111111",
        "SysvarEpochSchedu1e111111111111111111111111",
        "SysvarFees111111111111111111111111111111111",
        "Sysvar1nstructions1111111111111111111111111",
        "SysvarLastRestartS1ot1111111111111111111111",
        "SysvarRecentB1ockHashes11111111111111111111",
        "SysvarRent111111111111111111111111111111111",
        "SysvarRewards111111111111111111111111111111",
        "SysvarS1otHashes111111111111111111111111111",
        "SysvarS1otHistory11111111111111111111111111",
        "SysvarStakeHistory1111111111111111111111111",
        "NativeLoader1111111111111111111111111111111",
        "Sysvar1111111111111111111111111111111111111",
    ]
    .map(Address::from_str_const)
    .into()
});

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

/// The accounts of a transaction, those from address lookup tables after the message's own.
/// An instruction's account indices point into this.
pub(crate) struct Accounts {
    pub keys: Vec<Address>,
    pub writable: Vec<bool>,
}

/// Signature count, index bounds, address lookup tables and unique account keys. Later code
/// indexes on these.
pub(crate) fn check_form(
    tx: &VersionedTransaction,
    engine: &SvmEngine,
) -> Result<Accounts, ExecError> {
    tx.sanitize().map_err(|_| ExecError::SanitizeFailure)?;
    if tx.message.instructions().len() > MAX_INSTRUCTION_TRACE_LENGTH {
        return Err(ExecError::SanitizeFailure);
    }
    let accounts = match &tx.message {
        VersionedMessage::V0(message) => {
            let tables = &message.address_table_lookups;
            let loaded = tables
                .iter()
                .map(|lookup| look_up(lookup, engine))
                .collect::<Result<LoadedAddresses, _>>()?;
            let message = LoadedMessage::new_borrowed(message, &loaded, &RESERVED);
            let keys: Vec<Address> = message.account_keys().iter().copied().collect();
            let writable = (0..keys.len()).map(|i| message.is_writable(i)).collect();
            Accounts { keys, writable }
        }
        message => {
            let keys = message.static_account_keys().to_vec();
            let writable = (0..keys.len())
                .map(|i| message.is_maybe_writable_with_reserved_addresses(i, Some(&*RESERVED)))
                .collect();
            Accounts { keys, writable }
        }
    };
    let keys = &accounts.keys;
    if keys.len() > MAX_ACCOUNT_LOCKS {
        return Err(ExecError::TooManyAccountLocks);
    }
    if (1..keys.len()).any(|i| keys[..i].contains(&keys[i])) {
        return Err(ExecError::AccountLoadedTwice);
    }
    Ok(accounts)
}

/// The addresses that a transaction takes from one table (Agave's `AddressLookupTable::lookup`).
fn look_up(
    lookup: &MessageAddressTableLookup,
    engine: &SvmEngine,
) -> Result<LoadedAddresses, ExecError> {
    let table = engine
        .accounts
        .get(&lookup.account_key.to_bytes())
        .ok_or(ExecError::AddressLookupTableNotFound)?;
    if table.owner != ADDRESS_LOOKUP_TABLE_PROGRAM_ID {
        return Err(ExecError::InvalidAddressLookupTableOwner);
    }
    let addresses = active_lookup_addresses(&table.data, engine.clock.slot, engine.slot_hashes())?;
    let pick = |indexes: &[u8]| {
        indexes
            .iter()
            .map(|&i| addresses.get(i as usize).copied().map(Address::new_from_array))
            .collect::<Option<Vec<_>>>()
            .ok_or(ExecError::InvalidAddressLookupTableIndex)
    };
    Ok(LoadedAddresses {
        writable: pick(&lookup.writable_indexes)?,
        readonly: pick(&lookup.readonly_indexes)?,
    })
}

/// What the Instructions sysvar holds while `message` runs. The last two bytes are the index of the
/// running instruction, here 0. `None` if an instruction starts beyond what a `u16` can name.
pub(crate) fn instructions_sysvar(message: &VersionedMessage, accounts: &Accounts) -> Option<Vec<u8>> {
    const SIGNER: u8 = 1;
    const WRITABLE: u8 = 2;
    let instructions = message.instructions();
    let mut starts = Vec::with_capacity(instructions.len());
    let mut bodies = Vec::new();
    for ix in instructions {
        starts.push(u16::try_from(2 + 2 * instructions.len() + bodies.len()).ok()?);
        bodies.extend((ix.accounts.len() as u16).to_le_bytes());
        for i in ix.accounts.iter().map(|&i| i as usize) {
            let signer = if message.is_signer(i) { SIGNER } else { 0 };
            let writable = if accounts.writable[i] { WRITABLE } else { 0 };
            bodies.push(signer | writable);
            bodies.extend(accounts.keys[i].to_bytes());
        }
        bodies.extend(accounts.keys[ix.program_id_index as usize].to_bytes());
        bodies.extend((ix.data.len() as u16).to_le_bytes());
        bodies.extend(&ix.data);
    }
    let mut data = (instructions.len() as u16).to_le_bytes().to_vec();
    data.extend(starts.into_iter().flat_map(u16::to_le_bytes));
    data.append(&mut bodies);
    data.extend([0, 0]);
    Some(data)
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
/// instruction advances. Returns the account of that nonce.
pub(crate) fn check_blockhash(
    tx: &VersionedTransaction,
    engine: &SvmEngine,
) -> Result<Option<[u8; 32]>, ExecError> {
    let recent = tx.message.recent_blockhash().to_bytes();
    if recent == engine.blockhash {
        return Ok(None);
    }
    if recent == durable_nonce_from_blockhash(&engine.blockhash) {
        return Err(ExecError::BlockhashNotFound);
    }
    advanced_nonce(tx, engine, &recent)
        .map(Some)
        .ok_or(ExecError::BlockhashNotFound)
}

fn advanced_nonce(
    tx: &VersionedTransaction,
    engine: &SvmEngine,
    recent: &[u8; 32],
) -> Option<[u8; 32]> {
    let message = &tx.message;
    let keys = message.static_account_keys();
    let first = message.instructions().first()?;
    let nonce_index = *first.accounts.first()? as usize;
    // A nonce account from a lookup table does not count.
    if nonce_index >= keys.len()
        || keys[first.program_id_index as usize].to_bytes() != SYSTEM_PROGRAM_ID
        || first.data.get(..4) != Some(&4u32.to_le_bytes()[..])
        || !message.is_maybe_writable_with_reserved_addresses(
            nonce_index,
            None::<&std::collections::HashSet<solana_address::Address>>,
        )
    {
        return None;
    }
    let key = keys[nonce_index].to_bytes();
    let account = engine.accounts.get(&key)?;
    if account.owner != SYSTEM_PROGRAM_ID {
        return None;
    }
    let Ok((legacy, Some((authority, nonce, _)))) = parse_nonce_state(&account.data) else {
        return None;
    };
    let advances = !legacy
        && nonce == *recent
        && first.accounts.iter().any(|&i| {
            message.is_signer(i as usize) && keys[i as usize].to_bytes() == authority
        });
    advances.then_some(key)
}

const NONCE_LEN: usize = 80;

/// Agave `validate_fee_payer`: only a wallet and a nonce account can pay a fee, and a nonce account keeps its rent.
pub(crate) fn check_fee_payer(
    payer: &RuntimeAccount,
    fee: u64,
    rent: &RentData,
) -> Result<(), ExecError> {
    if payer.lamports == 0 {
        return Err(ExecError::AccountNotFound);
    }
    let kept = match payer.data.len() {
        _ if payer.owner != SYSTEM_PROGRAM_ID => return Err(ExecError::InvalidAccountForFee),
        0 => 0,
        NONCE_LEN if matches!(parse_nonce_state(&payer.data), Ok((_, Some(_)))) => {
            rent.minimum_balance(NONCE_LEN)
        }
        _ => return Err(ExecError::InvalidAccountForFee),
    };
    if payer.lamports < fee.saturating_add(kept) {
        return Err(ExecError::InsufficientFundsForFee);
    }
    Ok(())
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
    crate::builtins::is_builtin_program(program) || *program == SECP256K1_PROGRAM_ID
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

#[cfg(test)]
mod tests {
    #[test]
    fn reserved_accounts_are_those_of_agave() {
        let agave = agave_reserved_account_keys::ReservedAccountKeys::default();
        assert_eq!(*super::RESERVED, agave.active);
    }
}
