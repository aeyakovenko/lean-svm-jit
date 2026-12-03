//! Succinct, zero-dependency Solana native & SPL built-in programs:
//! - System Program (`11111111111111111111111111111111`)
//! - Compute Budget Program (`ComputeBudget111111111111111111111111111111`)
//!
//! Bundled real mainnet sBPF ELFs automatically deployed by `SvmEngine::new()`:
//! - SPL Token Program (`TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA`): `pinocchio_token_program.so`
//! - SPL Token-2022 Program (`TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb`): `spl_token_2022.so`
//! - Associated Token Account Program (`ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL`): `spl_associated_token_account.so`

use crate::runtime::ExecError;
use crate::memory::InvokeAccount;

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

/// Real Solana mainnet Associated Token Account (`spl_associated_token_account.so`, the program
/// litesvm runs) sBPF ELF binary, automatically deployed at `ATA_PROGRAM_ID` by `SvmEngine::new()`.
pub const ATA_PROGRAM_ELF: &[u8] =
    include_bytes!("../programs/spl_associated_token_account.so");

/// `BPFLoaderUpgradeab1e11111111111111111111111`
pub const BPF_LOADER_UPGRADEABLE_ID: [u8; 32] = [
    2, 168, 246, 145, 78, 136, 161, 176, 226, 16, 21, 62, 247, 99, 174, 43, 0, 194, 185, 61, 22,
    193, 36, 210, 192, 83, 122, 16, 4, 128, 0, 0,
];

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

/// `1nc1nerator11111111111111111111111111111111` (exempt from post-tx rent-exemption checks)
pub const INCINERATOR_ID: [u8; 32] = [
    0, 51, 144, 114, 141, 52, 17, 96, 121, 189, 201, 17, 191, 255, 0, 219, 212, 77, 46, 205, 204,
    247, 156, 166, 225, 0, 56, 225, 0, 0, 0, 0,
];

pub fn is_builtin_program(program_id: &[u8; 32]) -> bool {
    *program_id == SYSTEM_PROGRAM_ID || *program_id == COMPUTE_BUDGET_PROGRAM_ID
}

/// Compute units a builtin consumes before it runs (Agave `declare_process_instruction!`), so a
/// failing instruction consumes them too.
pub const BUILTIN_COMPUTE_UNITS: u64 = 150;

/// Execute a built-in program instruction in place with Agave's errors.
pub fn execute_builtin_checked(
    program_id: &[u8; 32],
    accounts: &mut [InvokeAccount],
    data: &[u8],
) -> Result<(), ExecError> {
    if *program_id == SYSTEM_PROGRAM_ID {
        exec_system_program(accounts, data)
    } else if *program_id == COMPUTE_BUDGET_PROGRAM_ID {
        Ok(())
    } else {
        Err(ExecError::ProgramNotFound)
    }
}

/// Earlier interface: `Ok(compute units)` or the error as a program return code
/// (`InstructionError::Custom` codes as-is, builtin `ProgramError`s as `n << 32`).
pub fn execute_builtin(
    program_id: &[u8; 32],
    accounts: &mut [InvokeAccount],
    data: &[u8],
) -> Result<u64, u64> {
    execute_builtin_checked(program_id, accounts, data)
        .map(|()| BUILTIN_COMPUTE_UNITS)
        .map_err(|e| match e {
            ExecError::Custom(n) => n,
            ExecError::Builtin(b) => builtin_code(b) << 32,
            _ => 1,
        })
}

fn builtin_code(b: crate::runtime::BuiltinError) -> u64 {
    (2..=26).find(|c| ExecError::from_program_return(c << 32) == ExecError::Builtin(b)).unwrap_or(1)
}

// ---------------------------------------------------------------------------------------------
// System program: a port of Agave 4.3 `solana-system-program` (`system_processor.rs`) and the
// account mutation rules of `BorrowedInstructionAccount` that it relies on. Nonce instructions are
// not implemented and fail with `InvalidInstructionData`.

/// `solana_system_interface::MAX_PERMITTED_DATA_LENGTH` (10 MiB).
const MAX_PERMITTED_DATA_LENGTH: u64 = 10 * 1024 * 1024;
/// `MAX_PERMITTED_ACCOUNTS_DATA_ALLOCATIONS_PER_TRANSACTION` (20 MiB), checked per instruction here.
const MAX_ACCOUNT_DATA_GROWTH: i64 = 2 * MAX_PERMITTED_DATA_LENGTH as i64;
/// `solana_address::MAX_SEED_LEN`.
const MAX_SEED_LEN: usize = 32;
const PDA_MARKER: &[u8; 21] = b"ProgramDerivedAddress";

/// `SystemError` codes, returned as `InstructionError::Custom(code)`.
mod system_error {
    pub const ACCOUNT_ALREADY_IN_USE: u64 = 0;
    pub const RESULT_WITH_NEGATIVE_LAMPORTS: u64 = 1;
    pub const INVALID_ACCOUNT_DATA_LENGTH: u64 = 3;
    pub const ADDRESS_WITH_SEED_MISMATCH: u64 = 5;
}

fn program_error(code: u64) -> ExecError {
    ExecError::from_program_return(code << 32)
}
fn missing_signature() -> ExecError { program_error(8) }
fn invalid_instruction_data() -> ExecError { program_error(3) }

/// Bincode reader for `SystemInstruction` (fixed-int, little-endian, trailing bytes allowed).
struct Reader<'a> { data: &'a [u8], at: usize }
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], ExecError> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.data.len()).ok_or_else(invalid_instruction_data)?;
        let s = &self.data[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, ExecError> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, ExecError> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn key(&mut self) -> Result<[u8; 32], ExecError> { Ok(self.take(32)?.try_into().unwrap()) }
    fn string(&mut self) -> Result<&'a str, ExecError> {
        let len = self.u64()?;
        let len = usize::try_from(len).map_err(|_| invalid_instruction_data())?;
        core::str::from_utf8(self.take(len)?).map_err(|_| invalid_instruction_data())
    }
}

/// `Pubkey::create_with_seed`; its `AddressError` is cast to a number as Agave does
/// (`MaxSeedLengthExceeded` = 0, `IllegalOwner` = 2), which reads as `Custom(0)` / `Custom(2)`.
fn create_with_seed(base: &[u8; 32], seed: &str, owner: &[u8; 32]) -> Result<[u8; 32], ExecError> {
    if seed.len() > MAX_SEED_LEN {
        return Err(ExecError::Custom(0));
    }
    if owner[32 - PDA_MARKER.len()..] == PDA_MARKER[..] {
        return Err(ExecError::Custom(2));
    }
    Ok(crate::crypto::Sha256::hash_slices(&[base, seed.as_bytes(), owner]))
}

/// Agave's `Address`: an account key, optionally derived from a base key, a seed and an owner.
struct SeedAddress { address: [u8; 32], base: Option<[u8; 32]> }

impl SeedAddress {
    fn create(address: [u8; 32], with_seed: Option<(&[u8; 32], &str, &[u8; 32])>) -> Result<Self, ExecError> {
        let base = match with_seed {
            Some((base, seed, owner)) => {
                if address != create_with_seed(base, seed, owner)? {
                    return Err(ExecError::Custom(system_error::ADDRESS_WITH_SEED_MISMATCH));
                }
                Some(*base)
            }
            None => None,
        };
        Ok(Self { address, base })
    }
    fn is_signer(&self, accounts: &[InvokeAccount]) -> bool {
        let key = self.base.unwrap_or(self.address);
        accounts.iter().any(|a| a.is_signer && a.key == key)
    }
}

fn need(accounts: &[InvokeAccount], n: usize) -> Result<(), ExecError> {
    if accounts.len() < n { Err(program_error(11)) } else { Ok(()) }
}

fn owned_by_system(a: &InvokeAccount) -> bool {
    a.account.owner == SYSTEM_PROGRAM_ID
}

/// `BorrowedInstructionAccount::set_lamports`.
fn set_lamports(a: &mut InvokeAccount, lamports: u64) -> Result<(), ExecError> {
    if !owned_by_system(a) && lamports < a.account.lamports {
        return Err(ExecError::RuntimeViolation("ExternalAccountLamportSpend"));
    }
    if !a.is_writable {
        return Err(ExecError::RuntimeViolation("ReadonlyLamportChange"));
    }
    a.account.lamports = lamports;
    Ok(())
}

/// `BorrowedInstructionAccount::set_data_length`.
fn set_data_length(a: &mut InvokeAccount, new_len: u64) -> Result<(), ExecError> {
    if new_len > MAX_PERMITTED_DATA_LENGTH {
        return Err(program_error(20)); // InvalidRealloc
    }
    if (new_len as i64).saturating_sub(a.account.data.len() as i64) > MAX_ACCOUNT_DATA_GROWTH {
        return Err(program_error(19)); // MaxAccountsDataAllocationsExceeded
    }
    if !a.is_writable {
        return Err(ExecError::RuntimeViolation("ReadonlyDataModified"));
    }
    if !owned_by_system(a) {
        return Err(ExecError::RuntimeViolation("ExternalAccountDataModified"));
    }
    a.account.data.resize(new_len as usize, 0);
    Ok(())
}

/// `BorrowedInstructionAccount::set_owner`.
fn set_owner(a: &mut InvokeAccount, owner: &[u8; 32]) -> Result<(), ExecError> {
    if !owned_by_system(a) || !a.is_writable || a.account.data.iter().any(|b| *b != 0) {
        return Err(ExecError::RuntimeViolation("ModifiedProgramId"));
    }
    a.account.owner = *owner;
    Ok(())
}

fn allocate(accounts: &mut [InvokeAccount], i: usize, address: &SeedAddress, space: u64) -> Result<(), ExecError> {
    if !address.is_signer(accounts) {
        return Err(missing_signature());
    }
    if !accounts[i].account.data.is_empty() || !owned_by_system(&accounts[i]) {
        return Err(ExecError::Custom(system_error::ACCOUNT_ALREADY_IN_USE));
    }
    if space > MAX_PERMITTED_DATA_LENGTH {
        return Err(ExecError::Custom(system_error::INVALID_ACCOUNT_DATA_LENGTH));
    }
    set_data_length(&mut accounts[i], space)
}

fn assign(accounts: &mut [InvokeAccount], i: usize, address: &SeedAddress, owner: &[u8; 32]) -> Result<(), ExecError> {
    if accounts[i].account.owner == *owner {
        return Ok(());
    }
    if !address.is_signer(accounts) {
        return Err(missing_signature());
    }
    set_owner(&mut accounts[i], owner)
}

fn transfer_verified(accounts: &mut [InvokeAccount], from: usize, to: usize, lamports: u64) -> Result<(), ExecError> {
    if !accounts[from].account.data.is_empty() {
        return Err(program_error(2)); // InvalidArgument: `from` must not carry data
    }
    if lamports > accounts[from].account.lamports {
        return Err(ExecError::Custom(system_error::RESULT_WITH_NEGATIVE_LAMPORTS));
    }
    let debited = accounts[from].account.lamports - lamports;
    set_lamports(&mut accounts[from], debited)?;
    let credited = accounts[to].account.lamports.checked_add(lamports).ok_or_else(|| program_error(24))?;
    set_lamports(&mut accounts[to], credited)
}

fn transfer(accounts: &mut [InvokeAccount], from: usize, to: usize, lamports: u64) -> Result<(), ExecError> {
    if !accounts[from].is_signer {
        return Err(missing_signature());
    }
    transfer_verified(accounts, from, to, lamports)
}

fn create_account(accounts: &mut [InvokeAccount], to_address: &SeedAddress, lamports: u64, space: u64, owner: &[u8; 32]) -> Result<(), ExecError> {
    if accounts[1].account.lamports > 0 {
        return Err(ExecError::Custom(system_error::ACCOUNT_ALREADY_IN_USE));
    }
    allocate(accounts, 1, to_address, space)?;
    assign(accounts, 1, to_address, owner)?;
    transfer(accounts, 0, 1, lamports)
}

fn exec_system_program(accounts: &mut [InvokeAccount], data: &[u8]) -> Result<(), ExecError> {
    let mut r = Reader { data, at: 0 };
    match r.u32()? {
        // CreateAccount { lamports, space, owner }
        0 => {
            let (lamports, space, owner) = (r.u64()?, r.u64()?, r.key()?);
            need(accounts, 2)?;
            let to = SeedAddress::create(accounts[1].key, None)?;
            create_account(accounts, &to, lamports, space, &owner)
        }
        // Assign { owner }
        1 => {
            let owner = r.key()?;
            need(accounts, 1)?;
            let address = SeedAddress::create(accounts[0].key, None)?;
            assign(accounts, 0, &address, &owner)
        }
        // Transfer { lamports }
        2 => {
            let lamports = r.u64()?;
            need(accounts, 2)?;
            transfer(accounts, 0, 1, lamports)
        }
        // CreateAccountWithSeed { base, seed, lamports, space, owner }
        3 => {
            let (base, seed, lamports, space, owner) = (r.key()?, r.string()?, r.u64()?, r.u64()?, r.key()?);
            need(accounts, 2)?;
            let to = SeedAddress::create(accounts[1].key, Some((&base, seed, &owner)))?;
            create_account(accounts, &to, lamports, space, &owner)
        }
        // Allocate { space }
        8 => {
            let space = r.u64()?;
            need(accounts, 1)?;
            let address = SeedAddress::create(accounts[0].key, None)?;
            allocate(accounts, 0, &address, space)
        }
        // AllocateWithSeed { base, seed, space, owner }
        9 => {
            let (base, seed, space, owner) = (r.key()?, r.string()?, r.u64()?, r.key()?);
            need(accounts, 1)?;
            let address = SeedAddress::create(accounts[0].key, Some((&base, seed, &owner)))?;
            allocate(accounts, 0, &address, space)?;
            assign(accounts, 0, &address, &owner)
        }
        // AssignWithSeed { base, seed, owner }
        10 => {
            let (base, seed, owner) = (r.key()?, r.string()?, r.key()?);
            need(accounts, 1)?;
            let address = SeedAddress::create(accounts[0].key, Some((&base, seed, &owner)))?;
            assign(accounts, 0, &address, &owner)
        }
        // TransferWithSeed { lamports, from_seed, from_owner }: [from, base (signer), to]
        11 => {
            let (lamports, seed, owner) = (r.u64()?, r.string()?, r.key()?);
            need(accounts, 3)?;
            if !accounts[1].is_signer {
                return Err(missing_signature());
            }
            if accounts[0].key != create_with_seed(&accounts[1].key, seed, &owner)? {
                return Err(ExecError::Custom(system_error::ADDRESS_WITH_SEED_MISMATCH));
            }
            transfer_verified(accounts, 0, 2, lamports)
        }
        // Nonce instructions (4, 5, 6, 7, 12) and anything unknown.
        _ => Err(invalid_instruction_data()),
    }
}
