//! Succinct, zero-dependency Solana native built-in programs:
//! - System Program (`11111111111111111111111111111111`)
//! - Compute Budget Program (`ComputeBudget111111111111111111111111111111`)
//! - Ed25519SigVerify Precompile, BPF Loader Upgradeable
//!
//! Bundled real mainnet sBPF ELFs automatically deployed by `SvmEngine::new()`:
//! - SPL Token Program (`TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA`): `pinocchio_token_program.so`
//! - SPL Token-2022 Program (`TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb`): `spl_token_2022.so`
//! - Associated Token Account Program (`ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL`): `spl_associated_token_account.so`
//! - Address Lookup Table Program (`AddressLookupTab1e1111111111111111111111111`): `address_lookup_table.so`

use crate::crypto::{
    ed25519_verify, find_program_address, is_on_ed25519_curve, Sha256,
};
use crate::memory::InvokeAccount;
use crate::runtime::{BuiltinError, ExecError};
use crate::sbpf::{parse_elf, verify_loaded_elf, Insn, VerifiedProgram};
use crate::syscalls::{may_be_deployed, RentData};

pub const SYSTEM_PROGRAM_ID: [u8; 32] = [0u8; 32];

/// `ComputeBudget111111111111111111111111111111`
pub const COMPUTE_BUDGET_PROGRAM_ID: [u8; 32] = [
    3, 6, 70, 111, 229, 33, 23, 50, 255, 236, 173, 186, 114, 195, 155, 231, 188, 140, 229, 187,
    197, 247, 18, 107, 44, 67, 155, 58, 64, 0, 0, 0,
];

/// `TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA`
pub const SPL_TOKEN_PROGRAM_ID: [u8; 32] = [
    6, 221, 246, 225, 215, 101, 161, 147, 217, 203, 225, 70, 206, 235, 121, 172, 28, 180, 133, 237,
    95, 91, 55, 145, 58, 140, 245, 133, 126, 255, 0, 169,
];

/// Real Solana mainnet SPL Token (`p-token` / `pinocchio_token_program.so`) sBPF ELF binary,
/// automatically deployed at `SPL_TOKEN_PROGRAM_ID` by `SvmEngine::new()`.
pub const PINOCCHIO_TOKEN_PROGRAM_ELF: &[u8] =
    include_bytes!("../programs/pinocchio_token_program.so");

/// `TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb`
pub const SPL_TOKEN_2022_PROGRAM_ID: [u8; 32] = [
    6, 221, 246, 225, 238, 117, 143, 222, 24, 66, 93, 188, 228, 108, 205, 218, 182, 26, 252, 77,
    131, 185, 13, 39, 254, 189, 249, 40, 216, 161, 139, 252,
];

/// Real Solana mainnet SPL Token-2022 (`spl_token_2022.so`) sBPF ELF binary,
/// automatically deployed at `SPL_TOKEN_2022_PROGRAM_ID` by `SvmEngine::new()`.
pub const SPL_TOKEN_2022_PROGRAM_ELF: &[u8] =
    include_bytes!("../programs/spl_token_2022.so");

/// `ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL`
pub const ATA_PROGRAM_ID: [u8; 32] = [
    140, 151, 37, 143, 78, 36, 137, 241, 187, 61, 16, 41, 20, 142, 13, 131, 11, 90, 19, 153, 218,
    255, 16, 132, 4, 142, 123, 216, 219, 233, 248, 89,
];

/// Real Solana mainnet Associated Token Account (`spl_associated_token_account.so`) sBPF ELF binary,
/// automatically deployed at `ATA_PROGRAM_ID` by `SvmEngine::new()`.
pub const SPL_ATA_PROGRAM_ELF: &[u8] =
    include_bytes!("../programs/spl_associated_token_account.so");

/// `BPFLoaderUpgradeab1e11111111111111111111111`
pub const BPF_LOADER_UPGRADEABLE_ID: [u8; 32] = [
    2, 168, 246, 145, 78, 136, 161, 176, 226, 16, 21, 62, 247, 99, 174, 43, 0, 194, 185, 61, 22,
    193, 36, 210, 192, 83, 122, 16, 4, 128, 0, 0,
];

/// `Ed25519SigVerify111111111111111111111111111`
pub const ED25519_PROGRAM_ID: [u8; 32] = [
    3, 125, 70, 214, 124, 147, 251, 190, 18, 249, 66, 143, 131, 141, 64, 255, 5, 112, 116, 73, 39,
    244, 138, 100, 252, 202, 112, 68, 128, 0, 0, 0,
];

/// `AddressLookupTab1e1111111111111111111111111`
pub const ADDRESS_LOOKUP_TABLE_PROGRAM_ID: [u8; 32] = [
    2, 119, 166, 175, 151, 51, 155, 122, 200, 141, 24, 146, 201, 4, 70, 245, 0, 2, 48, 146, 102,
    246, 46, 83, 193, 24, 36, 73, 130, 0, 0, 0,
];

/// Mainnet's Address Lookup Table program, automatically deployed at `ADDRESS_LOOKUP_TABLE_PROGRAM_ID`
/// by `SvmEngine::new()`. A trusted binary:
/// address `AddressLookupTab1e1111111111111111111111111`, deployed at slot 329184000, no upgrade authority,
/// sha256 `e264e1537c5ee1252aae1fa476c25000b641357bc6af4efab65f314160a99570`.
/// The file is the one that `litesvm` 0.18.5 ships, equal to mainnet's program data read at slot 488318675.
pub const ADDRESS_LOOKUP_TABLE_PROGRAM_ELF: &[u8] =
    include_bytes!("../programs/address_lookup_table.so");

/// `SysvarC1ock11111111111111111111111111111111`
pub const SYSVAR_CLOCK_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 199, 116, 201, 40, 86, 99, 152, 105, 29, 94, 182, 139, 94, 184, 163, 155,
    75, 109, 92, 115, 85, 91, 33, 0, 0, 0, 0,
];

/// `SysvarRent111111111111111111111111111111111`
pub const SYSVAR_RENT_ID: [u8; 32] = [
    6, 167, 213, 23, 25, 44, 92, 81, 33, 140, 201, 76, 61, 74, 241, 127, 88, 218, 238, 8, 155, 161,
    253, 68, 227, 219, 217, 138, 0, 0, 0, 0,
];

/// `SysvarEpochSchedu1e111111111111111111111111`
pub const SYSVAR_EPOCH_SCHEDULE_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 220, 63, 238, 2, 211, 228, 127, 1, 0, 248, 176, 84, 247, 148, 46, 96, 89,
    30, 63, 80, 135, 25, 168, 5, 0, 0, 0,
];

/// `SysvarEpochRewards1111111111111111111111111`
pub const SYSVAR_EPOCH_REWARDS_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 220, 63, 238, 2, 165, 88, 191, 131, 206, 102, 225, 68, 66, 42, 28, 52,
    149, 11, 39, 193, 134, 155, 90, 156, 0, 0, 0,
];

/// `SysvarLastRestartS1ot1111111111111111111111`
pub const SYSVAR_LAST_RESTART_SLOT_ID: [u8; 32] = [
    6, 167, 213, 23, 25, 6, 221, 225, 205, 63, 148, 125, 202, 180, 200, 244, 244, 245, 27, 173, 15,
    152, 19, 184, 0, 210, 137, 71, 31, 192, 0, 0,
];

/// `SysvarS1otHashes111111111111111111111111111`
pub const SYSVAR_SLOT_HASHES_ID: [u8; 32] = [
    6, 167, 213, 23, 25, 47, 10, 175, 198, 242, 101, 227, 251, 119, 204, 122, 218, 130, 197, 41,
    208, 190, 59, 19, 110, 45, 0, 85, 32, 0, 0, 0,
];

/// `SysvarStakeHistory1111111111111111111111111`
pub const SYSVAR_STAKE_HISTORY_ID: [u8; 32] = [
    6, 167, 213, 23, 25, 53, 132, 208, 254, 237, 155, 179, 67, 29, 19, 32, 107, 229, 68, 40, 27,
    87, 184, 86, 108, 197, 55, 95, 244, 0, 0, 0,
];

/// `SysvarRecentB1ockHashes11111111111111111111`
pub const SYSVAR_RECENT_BLOCKHASHES_ID: [u8; 32] = [
    6, 167, 213, 23, 25, 44, 86, 142, 224, 138, 132, 95, 115, 210, 151, 136, 207, 3, 92, 49, 69,
    178, 26, 179, 68, 216, 6, 46, 169, 64, 0, 0,
];

/// `SysvarFees111111111111111111111111111111111`
pub const SYSVAR_FEES_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 226, 90, 141, 131, 80, 60, 37, 26, 122, 240, 113, 38, 253, 114, 0, 223,
    111, 196, 237, 82, 106, 156, 144, 0, 0, 0, 0,
];

/// `Sysvar1nstructions1111111111111111111111111`
pub const SYSVAR_INSTRUCTIONS_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 123, 209, 102, 53, 218, 212, 4, 85, 253, 194, 192, 193, 36, 198, 143, 33,
    86, 117, 165, 219, 186, 203, 95, 8, 0, 0, 0,
];

/// `Sysvar1111111111111111111111111111111111111`
pub const SYSVAR_OWNER_ID: [u8; 32] = [
    6, 167, 213, 23, 24, 117, 247, 41, 199, 61, 147, 64, 143, 33, 97, 32, 6, 126, 216, 140, 118,
    224, 140, 40, 127, 193, 148, 96, 0, 0, 0, 0,
];

/// `1nc1nerator11111111111111111111111111111111` (exempt from post-tx rent-exemption checks)
pub const INCINERATOR_ID: [u8; 32] = [
    0, 51, 144, 114, 141, 52, 17, 96, 121, 189, 201, 17, 191, 255, 0, 219, 212, 77, 46, 205, 204,
    247, 156, 166, 225, 0, 56, 225, 0, 0, 0, 0,
];

/// Whether a program may call this one (Agave's `check_authorized_program`): never the signature
/// check, and of the upgradeable loader only Upgrade, SetAuthority, SetAuthorityChecked and Close.
pub(crate) fn may_be_called(program_id: &[u8; 32], data: &[u8]) -> bool {
    *program_id != ED25519_PROGRAM_ID
        && (*program_id != BPF_LOADER_UPGRADEABLE_ID || matches!(data.first(), Some(3 | 4 | 5 | 7)))
}

pub fn is_builtin_program(program_id: &[u8; 32]) -> bool {
    *program_id == SYSTEM_PROGRAM_ID
        || *program_id == COMPUTE_BUDGET_PROGRAM_ID
        || *program_id == ED25519_PROGRAM_ID
        || *program_id == BPF_LOADER_UPGRADEABLE_ID
}

fn exec_error_to_code(err: ExecError) -> u64 {
    match err {
        ExecError::Custom(0) => 1u64 << 32,
        ExecError::Custom(c) => c,
        ExecError::Builtin(b) => (b as u64) << 32,
        ExecError::MissingAccount => (BuiltinError::NotEnoughAccountKeys as u64) << 32,
        ExecError::ModifiedProgramId | ExecError::ExternalAccountLamportSpend | ExecError::ExternalAccountDataModified => {
            (BuiltinError::InvalidAccountOwner as u64) << 32
        }
        ExecError::ReadonlyLamportChange | ExecError::ReadonlyDataModified => {
            (BuiltinError::InvalidArgument as u64) << 32
        }
        _ => 1,
    }
}

/// Execute a built-in program instruction in-place. Returns `Ok(cu_cost)` or `Err(error_code)`.
pub fn execute_builtin(
    program_id: &[u8; 32],
    accounts: &mut [InvokeAccount],
    data: &[u8],
) -> Result<u64, u64> {
    execute_builtin_with_full_context(
        program_id,
        accounts,
        data,
        &[0u8; 32],
        0,
        &RentData::default(),
        &[],
    )
}

/// Execute a built-in program instruction with explicit blockhash and rent context
/// (required for exact `AdvanceNonceAccount` / `InitializeNonceAccount` / `WithdrawNonceAccount` parity).
pub fn execute_builtin_with_context(
    program_id: &[u8; 32],
    accounts: &mut [InvokeAccount],
    data: &[u8],
    blockhash: &[u8; 32],
    rent: &RentData,
) -> Result<u64, u64> {
    execute_builtin_with_full_context(program_id, accounts, data, blockhash, 0, rent, &[])
}

/// Execute a built-in / precompile program instruction returning typed Agave `ExecError`
/// (preserving runtime `InstructionError`s such as `ReadonlyLamportChange`,
/// `ExternalAccountLamportSpend`, `ModifiedProgramId`, `ReadonlyDataModified`, `MissingAccount`).
/// `simd_0706` and `call_cost` are for the loader, see [`exec_bpf_loader_upgradeable`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_builtin_typed(
    program_id: &[u8; 32],
    accounts: &mut [InvokeAccount],
    data: &[u8],
    blockhash: &[u8; 32],
    slot: u64,
    rent: &RentData,
    tx_ix_datas: &[&[u8]],
    simd_0706: bool,
    call_cost: &mut u64,
) -> Result<u64, ExecError> {
    if *program_id == SYSTEM_PROGRAM_ID {
        exec_system_program(accounts, data, blockhash, rent).map(|()| 150)
    } else if *program_id == COMPUTE_BUDGET_PROGRAM_ID {
        Ok(150)
    } else if *program_id == ED25519_PROGRAM_ID {
        verify_ed25519_precompile(data, tx_ix_datas)
            .map(|()| 0)
            .map_err(ExecError::from_program_return)
    } else if *program_id == BPF_LOADER_UPGRADEABLE_ID {
        exec_bpf_loader_upgradeable(accounts, data, slot, rent, simd_0706, call_cost)
    } else {
        Err(ExecError::ProgramNotFound)
    }
}

/// Execute a built-in / precompile program instruction with full transaction context
/// (`blockhash`, `slot`, `rent`, and all top-level transaction instruction data slices for
/// cross-instruction `Ed25519SigVerify` references).
pub fn execute_builtin_with_full_context(
    program_id: &[u8; 32],
    accounts: &mut [InvokeAccount],
    data: &[u8],
    blockhash: &[u8; 32],
    slot: u64,
    rent: &RentData,
    tx_ix_datas: &[&[u8]],
) -> Result<u64, u64> {
    execute_builtin_typed(program_id, accounts, data, blockhash, slot, rent, tx_ix_datas, false, &mut 0)
        .map_err(exec_error_to_code)
}

const MAX_PERMITTED_DATA_LENGTH: u64 = 10 * 1024 * 1024;
const MAX_SEED_LEN: usize = 32;
const PACKET_DATA_SIZE: usize = 1232;
const PDA_MARKER: &[u8; 21] = b"ProgramDerivedAddress";
const DEFAULT_LAMPORTS_PER_SIGNATURE: u64 = 5_000;

/// Exact Agave `solana_system_program`: `Pubkey::create_with_seed(base, seed, owner).map_err(|e| e as u64)?`
/// Note: Agave converts `PubkeyError` variants via `e as u64` into `InstructionError::from(u64)`:
/// - `MaxSeedLengthExceeded` (`0`) -> `InstructionError::Custom(0)`
/// - `InvalidSeeds` (`1`) -> `InstructionError::Custom(1)`
/// - `IllegalOwner` (`2`) -> `InstructionError::Custom(2)`
fn create_with_seed(base: &[u8; 32], seed: &str, owner: &[u8; 32]) -> Result<[u8; 32], ExecError> {
    if seed.len() > MAX_SEED_LEN {
        return Err(ExecError::Custom(0));
    }
    if &owner[owner.len() - PDA_MARKER.len()..] == PDA_MARKER {
        return Err(ExecError::Custom(2));
    }
    Ok(Sha256::hash_slices(&[base, seed.as_bytes(), owner]))
}

/// Exact Solana `DurableNonce::from_blockhash(blockhash)`.
pub(crate) fn durable_nonce_from_blockhash(blockhash: &[u8; 32]) -> [u8; 32] {
    Sha256::hash_slices(&[b"DURABLE_NONCE", blockhash])
}

/// Parse a bincode-encoded UTF-8 `String` (`u64` LE byte length + UTF-8 bytes) enforcing
/// Agave's `limited_deserialize(..., PACKET_DATA_SIZE)` byte-consumption limit (`1232`).
fn read_bincode_str<'a>(data: &'a [u8], off: &mut usize) -> Result<&'a str, ExecError> {
    if *off + 8 > data.len() || *off + 8 > PACKET_DATA_SIZE {
        return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
    }
    let len_u64 = u64::from_le_bytes(data[*off..*off + 8].try_into().unwrap());
    *off += 8;
    if len_u64 > PACKET_DATA_SIZE as u64 {
        return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
    }
    let len = len_u64 as usize;
    if *off + len > data.len() || *off + len > PACKET_DATA_SIZE {
        return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
    }
    let s = std::str::from_utf8(&data[*off..*off + len])
        .map_err(|_| ExecError::Builtin(BuiltinError::InvalidInstructionData))?;
    *off += len;
    Ok(s)
}

fn has_signer(accounts: &[InvokeAccount], key: &[u8; 32]) -> bool {
    accounts.iter().any(|a| a.key == *key && a.is_signer)
}

/// Exact Agave `system_processor::allocate` + `BorrowedInstructionAccount::set_data_length`.
fn sys_allocate(
    account: &mut InvokeAccount,
    signer_ok: bool,
    space: u64,
) -> Result<(), ExecError> {
    if !signer_ok {
        return Err(ExecError::Builtin(BuiltinError::MissingRequiredSignature));
    }
    if !account.account.data.is_empty() || account.account.owner != SYSTEM_PROGRAM_ID {
        return Err(ExecError::Custom(0)); // SystemError::AccountAlreadyInUse
    }
    if space > MAX_PERMITTED_DATA_LENGTH {
        return Err(ExecError::Custom(3)); // SystemError::InvalidAccountDataLength
    }
    // `BorrowedInstructionAccount::set_data_length` -> `can_data_be_resized` -> `can_data_be_changed`:
    if !account.is_writable {
        return Err(ExecError::ReadonlyDataModified);
    }
    if account.account.owner != SYSTEM_PROGRAM_ID {
        return Err(ExecError::ExternalAccountDataModified);
    }
    if space > 0 {
        account.account.data = vec![0u8; space as usize];
    }
    Ok(())
}

/// Exact Agave `system_processor::assign` + `BorrowedInstructionAccount::set_owner`.
fn sys_assign(
    account: &mut InvokeAccount,
    signer_ok: bool,
    owner: &[u8; 32],
) -> Result<(), ExecError> {
    if account.account.owner == *owner {
        return Ok(());
    }
    if !signer_ok {
        return Err(ExecError::Builtin(BuiltinError::MissingRequiredSignature));
    }
    // `BorrowedInstructionAccount::set_owner`:
    if account.account.owner != SYSTEM_PROGRAM_ID {
        return Err(ExecError::ModifiedProgramId);
    }
    if !account.is_writable {
        return Err(ExecError::ModifiedProgramId);
    }
    if !account.account.data.iter().all(|&b| b == 0) {
        return Err(ExecError::ModifiedProgramId);
    }
    account.account.owner = *owner;
    Ok(())
}

/// Exact Agave `system_processor::transfer_verified` + `BorrowedInstructionAccount::checked_{sub,add}_lamports`.
fn sys_transfer_verified(
    accounts: &mut [InvokeAccount],
    from_idx: usize,
    to_idx: usize,
    lamports: u64,
) -> Result<(), ExecError> {
    if !accounts[from_idx].account.data.is_empty() {
        return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
    }
    if lamports > accounts[from_idx].account.lamports {
        return Err(ExecError::Custom(1)); // SystemError::ResultWithNegativeLamports
    }
    // `from.checked_sub_lamports(lamports)` -> `from.set_lamports(old - lamports)`:
    // 1. An account not owned by System Program cannot have its balance decrease (`new < old`).
    if accounts[from_idx].account.owner != SYSTEM_PROGRAM_ID && lamports > 0 {
        return Err(ExecError::ExternalAccountLamportSpend);
    }
    // 2. Balance of read-only account may not change (checked even when `lamports == 0`!).
    if !accounts[from_idx].is_writable {
        return Err(ExecError::ReadonlyLamportChange);
    }
    if accounts[from_idx].key == accounts[to_idx].key {
        // Same account: sub then add leaves balance unchanged, still checks `to.is_writable()`.
        if !accounts[to_idx].is_writable {
            return Err(ExecError::ReadonlyLamportChange);
        }
        return Ok(());
    }
    // `to.checked_add_lamports(lamports)` -> `checked_add` BEFORE `to.set_lamports`:
    let new_to_lamports = accounts[to_idx]
        .account
        .lamports
        .checked_add(lamports)
        .ok_or(ExecError::Builtin(BuiltinError::ArithmeticOverflow))?;
    if !accounts[to_idx].is_writable {
        return Err(ExecError::ReadonlyLamportChange);
    }
    accounts[from_idx].account.lamports -= lamports;
    accounts[to_idx].account.lamports = new_to_lamports;
    Ok(())
}

fn sys_transfer(
    accounts: &mut [InvokeAccount],
    from_idx: usize,
    to_idx: usize,
    lamports: u64,
) -> Result<(), ExecError> {
    if !accounts[from_idx].is_signer {
        return Err(ExecError::Builtin(BuiltinError::MissingRequiredSignature));
    }
    sys_transfer_verified(accounts, from_idx, to_idx, lamports)
}

/// Deserialize Solana `nonce::versions::Versions` (80-byte bincode format).
/// Returns `(is_legacy, Option<(authority, durable_nonce, lamports_per_signature)>)`.
pub(crate) fn parse_nonce_state(data: &[u8]) -> Result<(bool, Option<([u8; 32], [u8; 32], u64)>), ExecError> {
    if data.len() < 8 {
        return Err(ExecError::Builtin(BuiltinError::InvalidAccountData));
    }
    let version = u32::from_le_bytes(data[0..4].try_into().unwrap());
    let is_legacy = match version {
        0 => true,
        1 => false,
        _ => return Err(ExecError::Builtin(BuiltinError::InvalidAccountData)),
    };
    let state = u32::from_le_bytes(data[4..8].try_into().unwrap());
    match state {
        0 => Ok((is_legacy, None)), // Uninitialized
        1 => {
            if data.len() < 80 {
                return Err(ExecError::Builtin(BuiltinError::InvalidAccountData));
            }
            let mut authority = [0u8; 32];
            authority.copy_from_slice(&data[8..40]);
            let mut durable_nonce = [0u8; 32];
            durable_nonce.copy_from_slice(&data[40..72]);
            let lps = u64::from_le_bytes(data[72..80].try_into().unwrap());
            Ok((is_legacy, Some((authority, durable_nonce, lps))))
        }
        _ => Err(ExecError::Builtin(BuiltinError::InvalidAccountData)),
    }
}

fn write_nonce_state(
    account: &mut InvokeAccount,
    initialized: Option<([u8; 32], [u8; 32], u64)>,
) -> Result<(), ExecError> {
    // `BorrowedInstructionAccount::set_state` -> `get_data_mut`:
    if !account.is_writable {
        return Err(ExecError::ReadonlyDataModified);
    }
    if account.account.owner != SYSTEM_PROGRAM_ID {
        return Err(ExecError::ExternalAccountDataModified);
    }
    write_nonce(&mut account.account.data, initialized)
}

/// What the nonce account of a failed transaction gets, so that the transaction cannot run again.
pub(crate) fn advance_nonce(data: &mut [u8], blockhash: &[u8; 32]) {
    if let Ok((_, Some((authority, ..)))) = parse_nonce_state(data) {
        let next = durable_nonce_from_blockhash(blockhash);
        let _ = write_nonce(data, Some((authority, next, DEFAULT_LAMPORTS_PER_SIGNATURE)));
    }
}

fn write_nonce(
    data: &mut [u8],
    initialized: Option<([u8; 32], [u8; 32], u64)>,
) -> Result<(), ExecError> {
    match initialized {
        None => {
            if data.len() < 8 {
                return Err(ExecError::Builtin(BuiltinError::AccountDataTooSmall));
            }
            data[0..4].copy_from_slice(&1u32.to_le_bytes()); // Versions::Current
            data[4..8].copy_from_slice(&0u32.to_le_bytes()); // State::Uninitialized
            Ok(())
        }
        Some((authority, durable_nonce, lps)) => {
            if data.len() < 80 {
                return Err(ExecError::Builtin(BuiltinError::AccountDataTooSmall));
            }
            data[0..4].copy_from_slice(&1u32.to_le_bytes()); // Versions::Current
            data[4..8].copy_from_slice(&1u32.to_le_bytes()); // State::Initialized
            data[8..40].copy_from_slice(&authority);
            data[40..72].copy_from_slice(&durable_nonce);
            data[72..80].copy_from_slice(&lps.to_le_bytes());
            Ok(())
        }
    }
}

fn exec_system_program(
    accounts: &mut [InvokeAccount],
    data: &[u8],
    blockhash: &[u8; 32],
    rent: &RentData,
) -> Result<(), ExecError> {
    if data.len() < 4 {
        return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
    }
    let disc = u32::from_le_bytes(data[0..4].try_into().unwrap());
    match disc {
        // 0: CreateAccount { lamports: u64, space: u64, owner: [u8; 32] }
        0 => {
            if data.len() < 52 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            if accounts.len() < 2 {
                return Err(ExecError::MissingAccount);
            }
            let lamports = u64::from_le_bytes(data[4..12].try_into().unwrap());
            let space = u64::from_le_bytes(data[12..20].try_into().unwrap());
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[20..52]);
            let to_signer = has_signer(accounts, &accounts[1].key);
            if accounts[1].account.lamports > 0 {
                return Err(ExecError::Custom(0)); // SystemError::AccountAlreadyInUse
            }
            sys_allocate(&mut accounts[1], to_signer, space)?;
            sys_assign(&mut accounts[1], to_signer, &owner)?;
            if accounts[0].key == accounts[1].key {
                accounts[0].account = accounts[1].account.clone();
            }
            sys_transfer(accounts, 0, 1, lamports)
        }
        // 1: Assign { owner: [u8; 32] }
        1 => {
            if data.len() < 36 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            if accounts.is_empty() {
                return Err(ExecError::MissingAccount);
            }
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[4..36]);
            let signer_ok = has_signer(accounts, &accounts[0].key);
            sys_assign(&mut accounts[0], signer_ok, &owner)
        }
        // 2: Transfer { lamports: u64 }
        2 => {
            if data.len() < 12 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            if accounts.len() < 2 {
                return Err(ExecError::MissingAccount);
            }
            let lamports = u64::from_le_bytes(data[4..12].try_into().unwrap());
            sys_transfer(accounts, 0, 1, lamports)
        }
        // 3: CreateAccountWithSeed { base: [u8; 32], seed: String, lamports: u64, space: u64, owner: [u8; 32] }
        3 => {
            if data.len() < 4 + 32 + 8 + 8 + 8 + 32 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            let mut base = [0u8; 32];
            base.copy_from_slice(&data[4..36]);
            let mut off = 36;
            let seed = read_bincode_str(data, &mut off)?;
            if off + 48 > data.len() || off + 48 > PACKET_DATA_SIZE {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            let lamports = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
            let space = u64::from_le_bytes(data[off + 8..off + 16].try_into().unwrap());
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[off + 16..off + 48]);
            if accounts.len() < 2 {
                return Err(ExecError::MissingAccount);
            }
            let derived = create_with_seed(&base, seed, &owner)?;
            if accounts[1].key != derived {
                return Err(ExecError::Custom(5)); // SystemError::AddressWithSeedMismatch
            }
            let base_signer = has_signer(accounts, &base);
            if accounts[1].account.lamports > 0 {
                return Err(ExecError::Custom(0)); // SystemError::AccountAlreadyInUse
            }
            sys_allocate(&mut accounts[1], base_signer, space)?;
            sys_assign(&mut accounts[1], base_signer, &owner)?;
            if accounts[0].key == accounts[1].key {
                accounts[0].account = accounts[1].account.clone();
            }
            sys_transfer(accounts, 0, 1, lamports)
        }
        // 4: AdvanceNonceAccount
        4 => {
            if accounts.len() < 2 {
                return Err(ExecError::MissingAccount);
            }
            if accounts[1].key != SYSVAR_RECENT_BLOCKHASHES_ID {
                return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
            }
            if !accounts[0].is_writable {
                return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
            }
            let (_, parsed) = parse_nonce_state(&accounts[0].account.data)?;
            let Some((authority, cur_nonce, _)) = parsed else {
                return Err(ExecError::Builtin(BuiltinError::InvalidAccountData));
            };
            if !has_signer(accounts, &authority) {
                return Err(ExecError::Builtin(BuiltinError::MissingRequiredSignature));
            }
            let next_nonce = durable_nonce_from_blockhash(blockhash);
            if cur_nonce == next_nonce {
                return Err(ExecError::Custom(7)); // SystemError::NonceBlockhashNotExpired
            }
            write_nonce_state(
                &mut accounts[0],
                Some((authority, next_nonce, DEFAULT_LAMPORTS_PER_SIGNATURE)),
            )
        }
        // 5: WithdrawNonceAccount(lamports: u64)
        5 => {
            if data.len() < 12 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            if accounts.len() < 4 {
                return Err(ExecError::MissingAccount);
            }
            if accounts[2].key != SYSVAR_RECENT_BLOCKHASHES_ID
                || accounts[3].key != SYSVAR_RENT_ID
            {
                return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
            }
            let lamports = u64::from_le_bytes(data[4..12].try_into().unwrap());
            if !accounts[0].is_writable {
                return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
            }
            let (_, parsed) = parse_nonce_state(&accounts[0].account.data)?;
            match parsed {
                None => {
                    if lamports > accounts[0].account.lamports {
                        return Err(ExecError::Builtin(BuiltinError::InsufficientFunds));
                    }
                    if !has_signer(accounts, &accounts[0].key) {
                        return Err(ExecError::Builtin(BuiltinError::MissingRequiredSignature));
                    }
                }
                Some((authority, cur_nonce, _)) => {
                    if lamports == accounts[0].account.lamports {
                        let next_nonce = durable_nonce_from_blockhash(blockhash);
                        if cur_nonce == next_nonce {
                            return Err(ExecError::Custom(7)); // NonceBlockhashNotExpired
                        }
                        if !has_signer(accounts, &authority) {
                            return Err(ExecError::Builtin(BuiltinError::MissingRequiredSignature));
                        }
                        write_nonce_state(&mut accounts[0], None)?;
                    } else {
                        let min_bal = rent.minimum_balance(accounts[0].account.data.len());
                        let needed = lamports
                            .checked_add(min_bal)
                            .ok_or(ExecError::Builtin(BuiltinError::InsufficientFunds))?;
                        if needed > accounts[0].account.lamports {
                            return Err(ExecError::Builtin(BuiltinError::InsufficientFunds));
                        }
                        if !has_signer(accounts, &authority) {
                            return Err(ExecError::Builtin(BuiltinError::MissingRequiredSignature));
                        }
                    }
                }
            }
            if accounts[0].account.owner != SYSTEM_PROGRAM_ID && lamports > 0 {
                return Err(ExecError::ExternalAccountLamportSpend);
            }
            if !accounts[0].is_writable {
                return Err(ExecError::ReadonlyLamportChange);
            }
            if accounts[0].key != accounts[1].key {
                let new_to = accounts[1]
                    .account
                    .lamports
                    .checked_add(lamports)
                    .ok_or(ExecError::Builtin(BuiltinError::ArithmeticOverflow))?;
                if !accounts[1].is_writable {
                    return Err(ExecError::ReadonlyLamportChange);
                }
                accounts[0].account.lamports -= lamports;
                accounts[1].account.lamports = new_to;
            } else if !accounts[1].is_writable {
                return Err(ExecError::ReadonlyLamportChange);
            }
            Ok(())
        }
        // 6: InitializeNonceAccount(authority: [u8; 32])
        6 => {
            if data.len() < 36 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            if accounts.len() < 3 {
                return Err(ExecError::MissingAccount);
            }
            if accounts[1].key != SYSVAR_RECENT_BLOCKHASHES_ID
                || accounts[2].key != SYSVAR_RENT_ID
            {
                return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
            }
            if !accounts[0].is_writable {
                return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
            }
            let mut authority = [0u8; 32];
            authority.copy_from_slice(&data[4..36]);
            let (_, parsed) = parse_nonce_state(&accounts[0].account.data)?;
            if parsed.is_some() {
                return Err(ExecError::Builtin(BuiltinError::InvalidAccountData));
            }
            let min_bal = rent.minimum_balance(accounts[0].account.data.len());
            if accounts[0].account.lamports < min_bal {
                return Err(ExecError::Builtin(BuiltinError::InsufficientFunds));
            }
            let next_nonce = durable_nonce_from_blockhash(blockhash);
            write_nonce_state(
                &mut accounts[0],
                Some((authority, next_nonce, DEFAULT_LAMPORTS_PER_SIGNATURE)),
            )
        }
        // 7: AuthorizeNonceAccount(new_authority: [u8; 32])
        7 => {
            if data.len() < 36 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            if accounts.is_empty() {
                return Err(ExecError::MissingAccount);
            }
            if !accounts[0].is_writable {
                return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
            }
            let mut new_auth = [0u8; 32];
            new_auth.copy_from_slice(&data[4..36]);
            let (_, parsed) = parse_nonce_state(&accounts[0].account.data)?;
            let Some((authority, cur_nonce, lps)) = parsed else {
                return Err(ExecError::Builtin(BuiltinError::InvalidAccountData));
            };
            if !has_signer(accounts, &authority) {
                return Err(ExecError::Builtin(BuiltinError::MissingRequiredSignature));
            }
            write_nonce_state(&mut accounts[0], Some((new_auth, cur_nonce, lps)))
        }
        // 8: Allocate { space: u64 }
        8 => {
            if data.len() < 12 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            if accounts.is_empty() {
                return Err(ExecError::MissingAccount);
            }
            let space = u64::from_le_bytes(data[4..12].try_into().unwrap());
            let signer_ok = has_signer(accounts, &accounts[0].key);
            sys_allocate(&mut accounts[0], signer_ok, space)
        }
        // 9: AllocateWithSeed { base: [u8; 32], seed: String, space: u64, owner: [u8; 32] }
        9 => {
            if data.len() < 4 + 32 + 8 + 8 + 32 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            let mut base = [0u8; 32];
            base.copy_from_slice(&data[4..36]);
            let mut off = 36;
            let seed = read_bincode_str(data, &mut off)?;
            if off + 40 > data.len() || off + 40 > PACKET_DATA_SIZE {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            let space = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[off + 8..off + 40]);
            if accounts.is_empty() {
                return Err(ExecError::MissingAccount);
            }
            let derived = create_with_seed(&base, seed, &owner)?;
            if accounts[0].key != derived {
                return Err(ExecError::Custom(5)); // AddressWithSeedMismatch
            }
            let base_signer = has_signer(accounts, &base);
            sys_allocate(&mut accounts[0], base_signer, space)?;
            sys_assign(&mut accounts[0], base_signer, &owner)
        }
        // 10: AssignWithSeed { base: [u8; 32], seed: String, owner: [u8; 32] }
        10 => {
            if data.len() < 4 + 32 + 8 + 32 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            let mut base = [0u8; 32];
            base.copy_from_slice(&data[4..36]);
            let mut off = 36;
            let seed = read_bincode_str(data, &mut off)?;
            if off + 32 > data.len() || off + 32 > PACKET_DATA_SIZE {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[off..off + 32]);
            if accounts.is_empty() {
                return Err(ExecError::MissingAccount);
            }
            let derived = create_with_seed(&base, seed, &owner)?;
            if accounts[0].key != derived {
                return Err(ExecError::Custom(5)); // AddressWithSeedMismatch
            }
            let base_signer = has_signer(accounts, &base);
            sys_assign(&mut accounts[0], base_signer, &owner)
        }
        // 11: TransferWithSeed { lamports: u64, from_seed: String, from_owner: [u8; 32] }
        11 => {
            if data.len() < 4 + 8 + 8 + 32 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            let lamports = u64::from_le_bytes(data[4..12].try_into().unwrap());
            let mut off = 12;
            let from_seed = read_bincode_str(data, &mut off)?;
            if off + 32 > data.len() || off + 32 > PACKET_DATA_SIZE {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            let mut from_owner = [0u8; 32];
            from_owner.copy_from_slice(&data[off..off + 32]);
            if accounts.len() < 3 {
                return Err(ExecError::MissingAccount);
            }
            if !accounts[1].is_signer {
                return Err(ExecError::Builtin(BuiltinError::MissingRequiredSignature));
            }
            let derived = create_with_seed(&accounts[1].key, from_seed, &from_owner)?;
            if accounts[0].key != derived {
                return Err(ExecError::Custom(5)); // AddressWithSeedMismatch
            }
            sys_transfer_verified(accounts, 0, 2, lamports)
        }
        // 12: UpgradeNonceAccount
        12 => {
            if accounts.is_empty() {
                return Err(ExecError::MissingAccount);
            }
            if accounts[0].account.owner != SYSTEM_PROGRAM_ID {
                return Err(ExecError::Builtin(BuiltinError::InvalidAccountOwner));
            }
            if !accounts[0].is_writable {
                return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
            }
            let (is_legacy, parsed) = parse_nonce_state(&accounts[0].account.data)?;
            if !is_legacy {
                return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
            }
            let Some((authority, cur_bh, lps)) = parsed else {
                return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
            };
            let upgraded_nonce = durable_nonce_from_blockhash(&cur_bh);
            write_nonce_state(&mut accounts[0], Some((authority, upgraded_nonce, lps)))
        }
        // 13: CreateAccountAllowPrefund { lamports: u64, space: u64, owner: [u8; 32] }
        13 => {
            if data.len() < 52 {
                return Err(ExecError::Builtin(BuiltinError::InvalidInstructionData));
            }
            let lamports = u64::from_le_bytes(data[4..12].try_into().unwrap());
            let space = u64::from_le_bytes(data[12..20].try_into().unwrap());
            let mut owner = [0u8; 32];
            owner.copy_from_slice(&data[20..52]);
            let required_accs = if lamports > 0 { 2 } else { 1 };
            if accounts.len() < required_accs {
                return Err(ExecError::MissingAccount);
            }
            let to_signer = has_signer(accounts, &accounts[0].key);
            sys_allocate(&mut accounts[0], to_signer, space)?;
            sys_assign(&mut accounts[0], to_signer, &owner)?;
            if lamports > 0 {
                if accounts[1].key == accounts[0].key {
                    accounts[1].account = accounts[0].account.clone();
                }
                sys_transfer(accounts, 1, 0, lamports)?;
            }
            Ok(())
        }
        _ => Err(ExecError::Builtin(BuiltinError::InvalidInstructionData)),
    }
}

// ============================================================================
// Ed25519SigVerify Precompile (`Ed25519SigVerify111111111111111111111111111`)
// ============================================================================

/// Exact Agave `solana_sdk::ed25519_instruction::verify` (0 CU precompile).
/// Supports cross-instruction signature/pubkey/message references via `tx_ix_datas`.
/// An error is the number of Agave's `PrecompileError`.
pub fn verify_ed25519_precompile(data: &[u8], tx_ix_datas: &[&[u8]]) -> Result<(), u64> {
    const INVALID_PUBLIC_KEY: u64 = 0;
    const INVALID_SIGNATURE: u64 = 2;
    const INVALID_DATA_OFFSETS: u64 = 3;
    const INVALID_INSTRUCTION_DATA_SIZE: u64 = 4;
    const OFFSETS_START: usize = 2;
    const OFFSETS_SIZE: usize = 14;
    if data.len() < OFFSETS_START {
        return Err(INVALID_INSTRUCTION_DATA_SIZE);
    }
    let num_sigs = data[0] as usize;
    if num_sigs == 0 && data.len() > OFFSETS_START {
        return Err(INVALID_INSTRUCTION_DATA_SIZE);
    }
    let expected = num_sigs
        .saturating_mul(OFFSETS_SIZE)
        .saturating_add(OFFSETS_START);
    if data.len() < expected {
        return Err(INVALID_INSTRUCTION_DATA_SIZE);
    }
    let get_slice = |ix_idx: u16, offset: u16, size: usize| -> Result<&[u8], u64> {
        let src = if ix_idx == u16::MAX {
            data
        } else {
            tx_ix_datas.get(ix_idx as usize).copied().ok_or(INVALID_DATA_OFFSETS)?
        };
        let start = offset as usize;
        let end = start.saturating_add(size);
        src.get(start..end).ok_or(INVALID_DATA_OFFSETS)
    };
    for i in 0..num_sigs {
        let off = OFFSETS_START + i * OFFSETS_SIZE;
        let sig_offset = u16::from_le_bytes([data[off], data[off + 1]]);
        let sig_ix = u16::from_le_bytes([data[off + 2], data[off + 3]]);
        let pk_offset = u16::from_le_bytes([data[off + 4], data[off + 5]]);
        let pk_ix = u16::from_le_bytes([data[off + 6], data[off + 7]]);
        let msg_offset = u16::from_le_bytes([data[off + 8], data[off + 9]]);
        let msg_size = u16::from_le_bytes([data[off + 10], data[off + 11]]) as usize;
        let msg_ix = u16::from_le_bytes([data[off + 12], data[off + 13]]);

        let sig: [u8; 64] = get_slice(sig_ix, sig_offset, 64)?.try_into().unwrap();
        if sig[63] & 0xE0 != 0 {
            return Err(INVALID_SIGNATURE);
        }
        let pk: [u8; 32] = get_slice(pk_ix, pk_offset, 32)?.try_into().unwrap();
        if !is_on_ed25519_curve(&pk) {
            return Err(INVALID_PUBLIC_KEY);
        }
        let msg_bytes = get_slice(msg_ix, msg_offset, msg_size)?;
        if !ed25519_verify(&pk, &sig, msg_bytes) {
            return Err(INVALID_SIGNATURE);
        }
    }
    Ok(())
}

// ============================================================================
// What a transaction reads from a lookup table (the program itself is `ADDRESS_LOOKUP_TABLE_PROGRAM_ELF`)
// ============================================================================

#[cfg(feature = "litesvm-compat")]
const LOOKUP_TABLE_META_SIZE: usize = 56;

#[cfg(feature = "litesvm-compat")]
struct AltMeta {
    deactivation_slot: u64,
    last_extended_slot: u64,
    last_extended_slot_start_index: u8,
}

#[cfg(feature = "litesvm-compat")]
fn parse_alt_meta(data: &[u8]) -> Result<AltMeta, u64> {
    if data.len() < LOOKUP_TABLE_META_SIZE || (data.len() - LOOKUP_TABLE_META_SIZE) % 32 != 0 {
        return Err(4u64 << 32); // InvalidAccountData
    }
    let disc = u32::from_le_bytes(data[0..4].try_into().unwrap());
    if disc != 1 {
        return Err(4u64 << 32);
    }
    let deactivation_slot = u64::from_le_bytes(data[4..12].try_into().unwrap());
    let last_extended_slot = u64::from_le_bytes(data[12..20].try_into().unwrap());
    let last_extended_slot_start_index = data[20];
    if data[21] > 1 {
        return Err(4u64 << 32); // not an `Option`
    }
    Ok(AltMeta {
        deactivation_slot,
        last_extended_slot,
        last_extended_slot_start_index,
    })
}

/// Whether `slot` has an entry in the data of the `SlotHashes` sysvar.
#[cfg(feature = "litesvm-compat")]
fn is_in_slot_hashes(slot_hashes: &[u8], slot: u64) -> bool {
    let Some((count, entries)) = slot_hashes.split_first_chunk::<8>() else {
        return false;
    };
    let (entries, _) = entries.as_chunks::<40>();
    entries.iter().take(u64::from_le_bytes(*count) as usize).any(|entry| entry[..8] == slot.to_le_bytes())
}

/// The addresses of a lookup table that a transaction may use at `slot`. A deactivated table works
/// in the slot of the deactivation and for as long as that slot is in `SlotHashes`
/// (Agave's `LookupTableMeta::status`).
#[cfg(feature = "litesvm-compat")]
pub(crate) fn active_lookup_addresses<'a>(
    data: &'a [u8],
    slot: u64,
    slot_hashes: &[u8],
) -> Result<&'a [[u8; 32]], ExecError> {
    let meta = parse_alt_meta(data).map_err(|_| ExecError::InvalidAddressLookupTableData)?;
    let deactivated = meta.deactivation_slot;
    if deactivated != u64::MAX && deactivated != slot && !is_in_slot_hashes(slot_hashes, deactivated) {
        return Err(ExecError::AddressLookupTableNotFound);
    }
    let (addresses, _) = data[LOOKUP_TABLE_META_SIZE..].as_chunks::<32>();
    if slot > meta.last_extended_slot {
        return Ok(addresses);
    }
    // What was added in this slot does not count yet.
    addresses
        .get(..meta.last_extended_slot_start_index as usize)
        .ok_or(ExecError::InvalidAddressLookupTableIndex)
}

// ============================================================================
// BPF Loader Upgradeable Builtin (`BPFLoaderUpgradeab1e11111111111111111111111`)
// ============================================================================

const LOADER_V3_UNINIT_SIZE: usize = 4;
const LOADER_V3_BUFFER_META_SIZE: usize = 37;
const LOADER_V3_PROGRAM_SIZE: usize = 36;
const LOADER_V3_PROGRAMDATA_META_SIZE: usize = 45;

enum LoaderV3State {
    Uninitialized,
    Buffer { authority: Option<[u8; 32]> },
    Program { programdata_address: [u8; 32] },
    ProgramData { slot: u64, authority: Option<[u8; 32]> },
}

fn parse_loader_v3_state(data: &[u8]) -> Result<LoaderV3State, u64> {
    if data.len() < 4 {
        return Err(4u64 << 32);
    }
    let disc = u32::from_le_bytes(data[0..4].try_into().unwrap());
    match disc {
        0 => Ok(LoaderV3State::Uninitialized),
        1 => {
            if data.len() < 5 {
                return Err(4u64 << 32);
            }
            let auth = match data[4] {
                0 => None,
                1 => {
                    if data.len() < LOADER_V3_BUFFER_META_SIZE {
                        return Err(4u64 << 32);
                    }
                    let mut k = [0u8; 32];
                    k.copy_from_slice(&data[5..37]);
                    Some(k)
                }
                _ => return Err(4u64 << 32),
            };
            Ok(LoaderV3State::Buffer { authority: auth })
        }
        2 => {
            if data.len() < LOADER_V3_PROGRAM_SIZE {
                return Err(4u64 << 32);
            }
            let mut k = [0u8; 32];
            k.copy_from_slice(&data[4..36]);
            Ok(LoaderV3State::Program {
                programdata_address: k,
            })
        }
        3 => {
            if data.len() < 13 {
                return Err(4u64 << 32);
            }
            let slot = u64::from_le_bytes(data[4..12].try_into().unwrap());
            let auth = match data[12] {
                0 => None,
                1 => {
                    if data.len() < LOADER_V3_PROGRAMDATA_META_SIZE {
                        return Err(4u64 << 32);
                    }
                    let mut k = [0u8; 32];
                    k.copy_from_slice(&data[13..45]);
                    Some(k)
                }
                _ => return Err(4u64 << 32),
            };
            Ok(LoaderV3State::ProgramData {
                slot,
                authority: auth,
            })
        }
        _ => Err(4u64 << 32),
    }
}

/// The programdata account of a program account.
pub(crate) fn programdata_of(program: &crate::memory::RuntimeAccount) -> Option<[u8; 32]> {
    match parse_loader_v3_state(&program.data) {
        Ok(LoaderV3State::Program { programdata_address }) if program.owner == BPF_LOADER_UPGRADEABLE_ID => {
            Some(programdata_address)
        }
        _ => None,
    }
}

/// The code in a programdata account.
pub(crate) fn program_code(programdata: &crate::memory::RuntimeAccount) -> Option<&[u8]> {
    match parse_loader_v3_state(&programdata.data) {
        Ok(LoaderV3State::ProgramData { .. }) if programdata.owner == BPF_LOADER_UPGRADEABLE_ID => {
            programdata.data.get(LOADER_V3_PROGRAMDATA_META_SIZE..)
        }
        _ => None,
    }
}

/// The program that a loader instruction which has succeeded deployed, upgraded, closed or extended.
pub(crate) fn changed_program(accounts: &[InvokeAccount], data: &[u8]) -> Option<[u8; 32]> {
    let (programdata, program) = match data.first()? {
        2 => (1, 2),
        3 | 6 => (0, 1),
        5 => (0, 3),
        _ => return None,
    };
    let program = accounts.get(program)?;
    (programdata_of(&program.account)? == accounts[programdata].key).then_some(program.key)
}

fn write_loader_v3_state(data: &mut [u8], st: &LoaderV3State) -> Result<(), u64> {
    match st {
        LoaderV3State::Uninitialized => {
            if data.len() < LOADER_V3_UNINIT_SIZE {
                return Err(5u64 << 32);
            }
            data[0..4].copy_from_slice(&0u32.to_le_bytes());
        }
        LoaderV3State::Buffer { authority } => {
            let need = if authority.is_some() { LOADER_V3_BUFFER_META_SIZE } else { 5 };
            if data.len() < need {
                return Err(5u64 << 32);
            }
            data[0..4].copy_from_slice(&1u32.to_le_bytes());
            if let Some(k) = authority {
                data[4] = 1;
                data[5..37].copy_from_slice(k);
            } else {
                data[4] = 0;
            }
        }
        LoaderV3State::Program { programdata_address } => {
            if data.len() < LOADER_V3_PROGRAM_SIZE {
                return Err(5u64 << 32);
            }
            data[0..4].copy_from_slice(&2u32.to_le_bytes());
            data[4..36].copy_from_slice(programdata_address);
        }
        LoaderV3State::ProgramData { slot, authority } => {
            let need = if authority.is_some() { LOADER_V3_PROGRAMDATA_META_SIZE } else { 13 };
            if data.len() < need {
                return Err(5u64 << 32);
            }
            data[0..4].copy_from_slice(&3u32.to_le_bytes());
            data[4..12].copy_from_slice(&slot.to_le_bytes());
            if let Some(k) = authority {
                data[12] = 1;
                data[13..45].copy_from_slice(k);
            } else {
                data[12] = 0;
            }
        }
    }
    Ok(())
}

/// `BorrowedInstructionAccount::can_data_be_changed`: only a writable account, and only one that the loader owns.
fn loader_may_change_data(a: &InvokeAccount) -> Result<(), ExecError> {
    if !a.is_writable {
        return Err(ExecError::ReadonlyDataModified);
    }
    if a.account.owner != BPF_LOADER_UPGRADEABLE_ID {
        return Err(ExecError::ExternalAccountDataModified);
    }
    Ok(())
}

/// `BorrowedInstructionAccount::set_lamports`, for the loader.
fn loader_set_lamports(a: &mut InvokeAccount, lamports: u64) -> Result<(), ExecError> {
    if a.account.owner != BPF_LOADER_UPGRADEABLE_ID && lamports < a.account.lamports {
        return Err(ExecError::ExternalAccountLamportSpend);
    }
    if !a.is_writable {
        return Err(ExecError::ReadonlyLamportChange);
    }
    a.account.lamports = lamports;
    Ok(())
}

fn loader_add_lamports(a: &mut InvokeAccount, lamports: u64) -> Result<(), ExecError> {
    let sum = a
        .account
        .lamports
        .checked_add(lamports)
        .ok_or(ExecError::Builtin(BuiltinError::ArithmeticOverflow))?;
    loader_set_lamports(a, sum)
}

fn loader_state(a: &InvokeAccount) -> Result<LoaderV3State, ExecError> {
    parse_loader_v3_state(&a.account.data).map_err(ExecError::from_program_return)
}

fn set_loader_state(a: &mut InvokeAccount, st: &LoaderV3State) -> Result<(), ExecError> {
    loader_may_change_data(a)?;
    write_loader_v3_state(&mut a.account.data, st).map_err(ExecError::from_program_return)
}

/// The authority in the account has to be `given`, and to sign.
fn check_loader_authority(held: Option<[u8; 32]>, given: &InvokeAccount) -> Result<(), ExecError> {
    if held.is_none() {
        return Err(ExecError::Builtin(BuiltinError::Immutable));
    }
    check_upgrade_authority(held, given)
}

/// As `check_loader_authority`, where Agave has no error of its own for an account without authority.
fn check_upgrade_authority(held: Option<[u8; 32]>, given: &InvokeAccount) -> Result<(), ExecError> {
    if held != Some(given.key) {
        return Err(ExecError::Builtin(BuiltinError::IncorrectAuthority));
    }
    if !given.is_signer {
        return Err(ExecError::Builtin(BuiltinError::MissingRequiredSignature));
    }
    Ok(())
}

/// The program bytes in the buffer `buffer`, which `authority` signs for (`Deploy` and `Upgrade`).
fn checked_buffer(buffer: &InvokeAccount, authority: &InvokeAccount) -> Result<Vec<u8>, ExecError> {
    if !buffer.is_writable {
        return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
    }
    if buffer.account.owner != BPF_LOADER_UPGRADEABLE_ID {
        return Err(ExecError::Builtin(BuiltinError::IncorrectProgramId));
    }
    let LoaderV3State::Buffer { authority: held } = loader_state(buffer)? else {
        return Err(ExecError::Builtin(BuiltinError::InvalidArgument));
    };
    check_upgrade_authority(held, authority)?;
    match buffer.account.data.get(LOADER_V3_BUFFER_META_SIZE..) {
        Some(elf) if !elf.is_empty() => Ok(elf.to_vec()),
        _ => Err(ExecError::Builtin(BuiltinError::InvalidAccountData)),
    }
}

/// What is deployed has to be a program that this engine runs (`deploy_program!`), and with SIMD-0706 one that
/// calls only syscalls which can be deployed.
fn check_program(elf: &[u8], simd_0706: bool) -> Result<(), ExecError> {
    parse_elf(elf)
        .and_then(|elf| verify_loaded_elf(&elf))
        .ok()
        .filter(|program| !simd_0706 || syscalls_may_be_deployed(program))
        .map(|_| ())
        .ok_or(ExecError::Builtin(BuiltinError::InvalidAccountData))
}

/// SIMD-0706 looks at every call instruction, also at one that never runs. Before sBPF v3 the calls are not static,
/// and the proposal leaves those programs as they are.
fn syscalls_may_be_deployed(program: &VerifiedProgram) -> bool {
    !program.version.static_syscalls()
        || program
            .insns
            .iter()
            .flatten()
            .all(|insn| !matches!(insn, Insn::CallSyscall { hash } if !may_be_deployed(*hash)))
}

/// The loader's own instructions, in the order of Agave's checks (`solana-bpf-loader-program` 4.3.2,
/// `process_loader_upgradeable_instruction`). Not made here: mainnet's refusal to deploy sBPF v0 to v2.
/// With `simd_0706`, `call_cost` is set if a deployment is refused after its call of the System Program: to what the
/// call has cost, which the instruction pays although it fails.
fn exec_bpf_loader_upgradeable(
    accounts: &mut [InvokeAccount],
    data: &[u8],
    slot: u64,
    rent: &RentData,
    simd_0706: bool,
    call_cost: &mut u64,
) -> Result<u64, ExecError> {
    use BuiltinError::*;
    // What the loader costs, and with a call of the System Program
    const ALONE: u64 = 2_370;
    const WITH_CALL: u64 = ALONE + 150;
    let err = |e: BuiltinError| Err(ExecError::Builtin(e));
    let bad_ix = ExecError::Builtin(InvalidInstructionData);
    let ix_u32 = |at: usize| data.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let ix_u64 = |at: usize| data.get(at..at + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    let disc = ix_u32(0).ok_or(bad_ix.clone())?;
    match disc {
        // 0: InitializeBuffer
        0 => {
            if accounts.len() < 2 {
                return Err(ExecError::MissingAccount);
            }
            if !matches!(loader_state(&accounts[0])?, LoaderV3State::Uninitialized) {
                return err(AccountAlreadyInitialized);
            }
            let authority = Some(accounts[1].key);
            set_loader_state(&mut accounts[0], &LoaderV3State::Buffer { authority })?;
            Ok(ALONE)
        }
        // 1: Write { offset: u32, bytes: Vec<u8> }
        1 => {
            let (offset, len) = ix_u32(4).zip(ix_u64(8)).ok_or(bad_ix.clone())?;
            let bytes = usize::try_from(len)
                .ok()
                .and_then(|len| data[16..].get(..len))
                .ok_or(bad_ix)?;
            if accounts.len() < 2 {
                return Err(ExecError::MissingAccount);
            }
            let LoaderV3State::Buffer { authority } = loader_state(&accounts[0])? else {
                return err(InvalidAccountData);
            };
            check_loader_authority(authority, &accounts[1])?;
            loader_may_change_data(&accounts[0])?;
            let start = LOADER_V3_BUFFER_META_SIZE.saturating_add(offset as usize);
            match accounts[0].account.data.get_mut(start..start.saturating_add(bytes.len())) {
                Some(place) => place.copy_from_slice(bytes),
                None => return err(AccountDataTooSmall),
            }
            Ok(ALONE)
        }
        // 2: DeployWithMaxDataLen { max_data_len: u64 }
        2 => {
            let max_data_len = usize::try_from(ix_u64(4).ok_or(bad_ix)?).unwrap_or(usize::MAX);
            if accounts.len() < 8 {
                return Err(ExecError::MissingAccount);
            }
            if !matches!(loader_state(&accounts[2])?, LoaderV3State::Uninitialized) {
                return err(AccountAlreadyInitialized);
            }
            if accounts[2].account.data.len() < LOADER_V3_PROGRAM_SIZE {
                return err(AccountDataTooSmall);
            }
            if accounts[2].account.lamports < rent.minimum_balance(accounts[2].account.data.len()) {
                return err(AccountNotRentExempt); // Agave: ExecutableAccountNotRentExempt
            }
            let elf = checked_buffer(&accounts[3], &accounts[7])?;
            if max_data_len < elf.len() {
                return err(AccountDataTooSmall);
            }
            let pd_len = LOADER_V3_PROGRAMDATA_META_SIZE.saturating_add(max_data_len);
            if pd_len as u64 > MAX_PERMITTED_DATA_LENGTH {
                return err(InvalidArgument);
            }
            let pd_key = accounts[1].key;
            match find_program_address(&[&accounts[2].key], &BPF_LOADER_UPGRADEABLE_ID) {
                Some((derived, _)) if derived == pd_key => {}
                _ => return err(InvalidArgument),
            }
            // The buffer pays the payer before the payer pays for the programdata account
            let buffer_lamports = accounts[3].account.lamports;
            loader_add_lamports(&mut accounts[0], buffer_lamports)?;
            loader_set_lamports(&mut accounts[3], 0)?;
            // The System Program's `CreateAccount`, called with the payer's signature
            if !accounts[0].is_signer || !accounts[1].is_writable {
                return Err(ExecError::PrivilegeEscalation);
            }
            let new = &accounts[1].account;
            if new.lamports > 0 || !new.data.is_empty() || new.owner != SYSTEM_PROGRAM_ID {
                return Err(ExecError::Custom(0)); // SystemError::AccountAlreadyInUse
            }
            sys_transfer_verified(accounts, 0, 1, rent.minimum_balance(pd_len).max(1))?;
            accounts[1].account.owner = BPF_LOADER_UPGRADEABLE_ID;
            accounts[1].account.data = vec![0u8; pd_len];
            check_program(&elf, simd_0706).inspect_err(|_| {
                if simd_0706 {
                    *call_cost = WITH_CALL - ALONE;
                }
            })?;
            let authority = Some(accounts[7].key);
            set_loader_state(&mut accounts[1], &LoaderV3State::ProgramData { slot, authority })?;
            accounts[1].account.data[LOADER_V3_PROGRAMDATA_META_SIZE..][..elf.len()].copy_from_slice(&elf);
            accounts[3].account.data.truncate(LOADER_V3_BUFFER_META_SIZE);
            set_loader_state(&mut accounts[2], &LoaderV3State::Program { programdata_address: pd_key })?;
            accounts[2].account.executable = true;
            Ok(WITH_CALL)
        }
        // 3: Upgrade
        3 => {
            if accounts.len() < 7 {
                return Err(ExecError::MissingAccount);
            }
            if !accounts[1].is_writable {
                return err(InvalidArgument);
            }
            if accounts[1].account.owner != BPF_LOADER_UPGRADEABLE_ID {
                return err(IncorrectProgramId);
            }
            match loader_state(&accounts[1])? {
                LoaderV3State::Program { programdata_address } if programdata_address == accounts[0].key => {}
                LoaderV3State::Program { .. } => return err(InvalidArgument),
                _ => return err(InvalidAccountData),
            }
            let elf = checked_buffer(&accounts[2], &accounts[6])?;
            let pd_len = accounts[0].account.data.len();
            if pd_len < LOADER_V3_PROGRAMDATA_META_SIZE.saturating_add(elf.len()) {
                return err(AccountDataTooSmall);
            }
            let required = rent.minimum_balance(pd_len).max(1);
            let total = accounts[0]
                .account
                .lamports
                .saturating_add(accounts[2].account.lamports);
            if total < required {
                return err(InsufficientFunds);
            }
            match loader_state(&accounts[0])? {
                LoaderV3State::ProgramData { slot: deployed, .. } if deployed == slot => return err(InvalidArgument),
                LoaderV3State::ProgramData { authority, .. } => check_loader_authority(authority, &accounts[6])?,
                _ => return err(InvalidAccountData),
            }
            check_program(&elf, simd_0706)?;
            let authority = Some(accounts[6].key);
            set_loader_state(&mut accounts[0], &LoaderV3State::ProgramData { slot, authority })?;
            let (code, rest) = accounts[0].account.data[LOADER_V3_PROGRAMDATA_META_SIZE..].split_at_mut(elf.len());
            code.copy_from_slice(&elf);
            rest.fill(0);
            loader_add_lamports(&mut accounts[3], total - required)?;
            loader_set_lamports(&mut accounts[2], 0)?;
            loader_set_lamports(&mut accounts[0], required)?;
            accounts[2].account.data.truncate(LOADER_V3_BUFFER_META_SIZE);
            Ok(ALONE)
        }
        // 4: SetAuthority / 7: SetAuthorityChecked
        4 | 7 => {
            let checked = disc == 7;
            if accounts.len() < if checked { 3 } else { 2 } {
                return Err(ExecError::MissingAccount);
            }
            let new = accounts.get(2).map(|a| a.key);
            let state = loader_state(&accounts[0])?;
            let (held, next) = match state {
                LoaderV3State::Buffer { .. } if new.is_none() => return err(IncorrectAuthority),
                LoaderV3State::Buffer { authority } => (authority, LoaderV3State::Buffer { authority: new }),
                LoaderV3State::ProgramData { slot, authority } => {
                    (authority, LoaderV3State::ProgramData { slot, authority: new })
                }
                _ => return err(InvalidArgument),
            };
            check_loader_authority(held, &accounts[1])?;
            if checked && !accounts[2].is_signer {
                return err(MissingRequiredSignature);
            }
            set_loader_state(&mut accounts[0], &next)?;
            Ok(ALONE)
        }
        // 5: Close
        5 => {
            if accounts.len() < 2 {
                return Err(ExecError::MissingAccount);
            }
            if accounts[0].key == accounts[1].key {
                return err(InvalidArgument);
            }
            let state = loader_state(&accounts[0])?;
            loader_may_change_data(&accounts[0])?;
            let authority = match state {
                LoaderV3State::Uninitialized => None,
                LoaderV3State::Buffer { authority } => {
                    if accounts.len() < 3 {
                        return Err(ExecError::MissingAccount);
                    }
                    Some(authority)
                }
                LoaderV3State::ProgramData { slot: deployed, authority } => {
                    if accounts.len() < 4 {
                        return Err(ExecError::MissingAccount);
                    }
                    if !accounts[3].is_writable {
                        return err(InvalidArgument);
                    }
                    if accounts[3].account.owner != BPF_LOADER_UPGRADEABLE_ID {
                        return err(IncorrectProgramId);
                    }
                    if deployed == slot {
                        return err(InvalidArgument);
                    }
                    match loader_state(&accounts[3])? {
                        LoaderV3State::Program { programdata_address } if programdata_address == accounts[0].key => {}
                        _ => return err(InvalidArgument),
                    }
                    Some(authority)
                }
                LoaderV3State::Program { .. } => return err(InvalidArgument),
            };
            if let Some(held) = authority {
                check_loader_authority(held, &accounts[2])?;
            }
            let lamports = accounts[0].account.lamports;
            loader_add_lamports(&mut accounts[1], lamports)?;
            loader_set_lamports(&mut accounts[0], 0)?;
            accounts[0].account.data.resize(LOADER_V3_UNINIT_SIZE, 0);
            set_loader_state(&mut accounts[0], &LoaderV3State::Uninitialized)?;
            Ok(ALONE)
        }
        // 6: ExtendProgram { additional_bytes: u32 }
        6 => {
            let more = ix_u32(4).ok_or(bad_ix.clone())?;
            if more == 0 {
                return Err(bad_ix);
            }
            if accounts.is_empty() {
                return Err(ExecError::MissingAccount);
            }
            if accounts[0].account.owner != BPF_LOADER_UPGRADEABLE_ID {
                return err(InvalidAccountOwner);
            }
            if !accounts[0].is_writable {
                return err(InvalidArgument);
            }
            if accounts.len() < 2 {
                return Err(ExecError::MissingAccount);
            }
            if !accounts[1].is_writable {
                return err(InvalidArgument);
            }
            if accounts[1].account.owner != BPF_LOADER_UPGRADEABLE_ID {
                return err(InvalidAccountOwner);
            }
            match loader_state(&accounts[1])? {
                LoaderV3State::Program { programdata_address } if programdata_address == accounts[0].key => {}
                LoaderV3State::Program { .. } => return err(InvalidArgument),
                _ => return err(InvalidAccountData),
            }
            let old_len = accounts[0].account.data.len();
            let new_len = old_len.saturating_add(more as usize);
            if new_len as u64 > MAX_PERMITTED_DATA_LENGTH {
                return err(InvalidRealloc);
            }
            // SIMD-0431, active on mainnet: at least 10 KiB, or all the room that is left
            if more < 10_240 && new_len as u64 != MAX_PERMITTED_DATA_LENGTH {
                return err(InvalidArgument);
            }
            let authority = match loader_state(&accounts[0])? {
                LoaderV3State::ProgramData { slot: deployed, .. } if deployed == slot => return err(InvalidArgument),
                LoaderV3State::ProgramData { authority: None, .. } => return err(Immutable),
                LoaderV3State::ProgramData { authority, .. } => authority,
                _ => return err(InvalidAccountData),
            };
            let required = rent
                .minimum_balance(new_len)
                .max(1)
                .saturating_sub(accounts[0].account.lamports);
            if required > 0 {
                if accounts.len() < 4 {
                    return Err(ExecError::MissingAccount);
                }
                // The System Program's `Transfer`, called with the payer's signature
                if !accounts[3].is_signer || !accounts[3].is_writable {
                    return Err(ExecError::PrivilegeEscalation);
                }
                sys_transfer_verified(accounts, 3, 0, required)?;
            }
            accounts[0].account.data.resize(new_len, 0);
            // SIMD-0706 is about deployments and upgrades. Agave and Firedancer extend such a program as before.
            check_program(&accounts[0].account.data[LOADER_V3_PROGRAMDATA_META_SIZE..], false)?;
            set_loader_state(&mut accounts[0], &LoaderV3State::ProgramData { slot, authority })?;
            Ok(if required > 0 { WITH_CALL } else { ALONE })
        }
        _ => Err(bad_ix),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::RuntimeAccount;

    fn mk_acc(key: [u8; 32], lamports: u64, data: Vec<u8>, owner: [u8; 32], signer: bool, writable: bool) -> InvokeAccount {
        InvokeAccount {
            key,
            is_signer: signer,
            is_writable: writable,
            account: RuntimeAccount {
                lamports,
                data,
                owner,
                executable: false,
                rent_epoch: 0,
            },
        }
    }

    #[test]
    fn test_ed25519_precompile_rfc8032() {
        // RFC 8032 test vector 1 (empty message) embedded in Ed25519SigVerify ix
        let pk: [u8; 32] = [
            0xd7, 0x5a, 0x98, 0x01, 0x82, 0xb1, 0x0a, 0xb7, 0xd5, 0x4b, 0xfe, 0xd3, 0xc9, 0x64,
            0x07, 0x3a, 0x0e, 0xe1, 0x72, 0xf3, 0xda, 0xa6, 0x23, 0x25, 0xaf, 0x02, 0x1a, 0x68,
            0xf7, 0x07, 0x51, 0x1a,
        ];
        let sig: [u8; 64] = [
            0xe5, 0x56, 0x43, 0x00, 0xc3, 0x60, 0xac, 0x72, 0x90, 0x86, 0xe2, 0xcc, 0x80, 0x6e,
            0x82, 0x8a, 0x84, 0x87, 0x7f, 0x1e, 0xb8, 0xe5, 0xd9, 0x74, 0xd8, 0x73, 0xe0, 0x65,
            0x22, 0x49, 0x01, 0x55, 0x5f, 0xb8, 0x82, 0x15, 0x90, 0xa3, 0x3b, 0xac, 0xc6, 0x1e,
            0x39, 0x70, 0x1c, 0xf9, 0xb4, 0x6b, 0xd2, 0x5b, 0xf5, 0xf0, 0x59, 0x5b, 0xbe, 0x24,
            0x65, 0x51, 0x41, 0x43, 0x8e, 0x7a, 0x10, 0x0b,
        ];
        let mut ix = vec![1u8, 0u8];
        // sig_off = 16+32 = 48, sig_ix = u16::MAX, pk_off = 16, pk_ix = u16::MAX, msg_off = 112, msg_len = 0, msg_ix = u16::MAX
        ix.extend_from_slice(&48u16.to_le_bytes());
        ix.extend_from_slice(&u16::MAX.to_le_bytes());
        ix.extend_from_slice(&16u16.to_le_bytes());
        ix.extend_from_slice(&u16::MAX.to_le_bytes());
        ix.extend_from_slice(&112u16.to_le_bytes());
        ix.extend_from_slice(&0u16.to_le_bytes());
        ix.extend_from_slice(&u16::MAX.to_le_bytes());
        ix.extend_from_slice(&pk);
        ix.extend_from_slice(&sig);
        let cu = execute_builtin_with_full_context(
            &ED25519_PROGRAM_ID,
            &mut [],
            &ix,
            &[0u8; 32],
            100,
            &RentData::default(),
            &[],
        )
        .unwrap();
        assert_eq!(cu, 0);
        // Corrupt a signature byte -> must fail
        ix[48] ^= 0x01;
        assert!(verify_ed25519_precompile(&ix, &[]).is_err());
    }

    #[test]
    fn test_bpf_loader_upgradeable_buffer_write_close() {
        let buf = [3u8; 32];
        let auth = [4u8; 32];
        let rent = RentData::default();
        let mut accs = vec![
            mk_acc(buf, 2_000_000, vec![0u8; 37 + 64], BPF_LOADER_UPGRADEABLE_ID, false, true),
            mk_acc(auth, 0, vec![], SYSTEM_PROGRAM_ID, true, true),
        ];
        // InitializeBuffer
        let cu = execute_builtin_with_full_context(
            &BPF_LOADER_UPGRADEABLE_ID,
            &mut accs,
            &0u32.to_le_bytes(),
            &[0u8; 32],
            10,
            &rent,
            &[],
        )
        .unwrap();
        assert_eq!(cu, 2_370);
        // Write 8 bytes at offset 4
        let mut w_ix = Vec::new();
        w_ix.extend_from_slice(&1u32.to_le_bytes());
        w_ix.extend_from_slice(&4u32.to_le_bytes());
        w_ix.extend_from_slice(&8u64.to_le_bytes());
        w_ix.extend_from_slice(b"DEADBEAF");
        let cu = execute_builtin_with_full_context(
            &BPF_LOADER_UPGRADEABLE_ID,
            &mut accs,
            &w_ix,
            &[0u8; 32],
            10,
            &rent,
            &[],
        )
        .unwrap();
        assert_eq!(cu, 2_370);
        assert_eq!(&accs[0].account.data[41..49], b"DEADBEAF");
        // Close buffer -> drains lamports to recipient
        let mut close_accs = vec![
            accs[0].clone(),
            mk_acc([9u8; 32], 0, vec![], SYSTEM_PROGRAM_ID, false, true),
            accs[1].clone(),
        ];
        let cu = execute_builtin_with_full_context(
            &BPF_LOADER_UPGRADEABLE_ID,
            &mut close_accs,
            &5u32.to_le_bytes(),
            &[0u8; 32],
            10,
            &rent,
            &[],
        )
        .unwrap();
        assert_eq!(cu, 2_370);
        assert_eq!(close_accs[0].account.lamports, 0);
        assert_eq!(close_accs[1].account.lamports, 2_000_000);
    }

    #[test]
    fn the_bundled_lookup_table_program_is_mainnets() {
        let hash: String = crate::crypto::Sha256::hash_slices(&[ADDRESS_LOOKUP_TABLE_PROGRAM_ELF])
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(hash, "e264e1537c5ee1252aae1fa476c25000b641357bc6af4efab65f314160a99570");
    }
}
