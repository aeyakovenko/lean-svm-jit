//! Core zero-dependency Solana SVM execution engine (`SvmEngine`) and drop-in
//! `LiteSVM` API wrapper (`#[cfg(feature = "litesvm-compat")]`).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, OnceLock};

use crate::builtins::{
    changed_program, execute_builtin_typed, is_builtin_program, program_code, programdata_of, ADDRESS_LOOKUP_TABLE_PROGRAM_ELF, ADDRESS_LOOKUP_TABLE_PROGRAM_ID,
    ATA_PROGRAM_ID,
    BPF_LOADER_UPGRADEABLE_ID, COMPUTE_BUDGET_PROGRAM_ID, ED25519_PROGRAM_ID, INCINERATOR_ID,
    PINOCCHIO_TOKEN_PROGRAM_ELF, SPL_ATA_PROGRAM_ELF, SPL_TOKEN_2022_PROGRAM_ELF,
    SPL_TOKEN_2022_PROGRAM_ID, SPL_TOKEN_PROGRAM_ID, SYSTEM_PROGRAM_ID, SYSVAR_CLOCK_ID,
    SYSVAR_OWNER_ID, SYSVAR_RENT_ID, SYSVAR_SLOT_HASHES_ID,
};
use crate::crypto::Sha256;
use crate::jit::{ExitCode, JitContext, JitMode, JitProgram, JitRegion};
use crate::memory::{
    deserialize_parameters, serialize_parameters_into, AccountFault, InputMap, InvokeAccount,
    RuntimeAccount, MAX_CALL_DEPTH, MM_HEAP_START, MM_INPUT_START, MM_STACK_START,
    STACK_FRAME_SIZE,
};
use crate::sbpf::{parse_elf, verify_loaded_elf, verify_program, VerifyError, Version};
use crate::syscalls::{
    base58_encode, base64_encode, syscall_trampoline, ClockData, RentData, SyscallState, SYSCALL_BASE_COST,
    SYSCALL_ERR_COPY_OVERLAPPING, SYSCALL_ERR_MISSING_ACCOUNT, SYSCALL_ERR_UNBALANCED, SYSCALL_ERR_PRIVILEGE,
};

pub const DEFAULT_COMPUTE_BUDGET: u64 = 200_000;
pub const MAX_COMPUTE_BUDGET: u64 = 1_400_000;
pub const DEFAULT_HEAP_SIZE: usize = 32 * 1024;
pub const DEFAULT_FEE_PER_SIG: u64 = 5_000;

/// Agave builtin `ProgramError` codes encoded in the upper 32 bits of `r0`
/// (`code << 32`, with the lower 32 bits zero). Exact 1:1 parity with
/// `solana_program_error::ProgramError` / `solana_instruction_error::InstructionError::from(u64)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BuiltinError {
    InvalidArgument = 2,
    InvalidInstructionData = 3,
    InvalidAccountData = 4,
    AccountDataTooSmall = 5,
    InsufficientFunds = 6,
    IncorrectProgramId = 7,
    MissingRequiredSignature = 8,
    AccountAlreadyInitialized = 9,
    UninitializedAccount = 10,
    NotEnoughAccountKeys = 11,
    AccountBorrowFailed = 12,
    MaxSeedLengthExceeded = 13,
    InvalidSeeds = 14,
    BorshIoError = 15,
    AccountNotRentExempt = 16,
    UnsupportedSysvar = 17,
    IllegalOwner = 18,
    MaxAccountsDataAllocationsExceeded = 19,
    InvalidRealloc = 20,
    MaxInstructionTraceLengthExceeded = 21,
    BuiltinProgramsMustConsumeComputeUnits = 22,
    InvalidAccountOwner = 23,
    ArithmeticOverflow = 24,
    Immutable = 25,
    IncorrectAuthority = 26,
}

/// How deep instructions can nest, the top-level one included.
const MAX_INSTRUCTION_STACK_DEPTH: usize = 5;

/// How many instructions a transaction can run, calls included.
pub(crate) const MAX_INSTRUCTION_TRACE_LENGTH: usize = 64;

/// Instruction execution error (maps cleanly to Solana `TransactionError` / `InstructionError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecError {
    ProgramNotFound,
    /// A program that was closed, or changed by this transaction.
    UnsupportedProgramId,
    InvalidProgram(VerifyError),
    Custom(u64),
    Builtin(BuiltinError),
    InvalidError,
    OutOfCompute,
    DivByZeroOrOverflow,
    AccessViolation,
    CallDepthExceeded,
    InvalidCallTarget,
    ExecutionOverrun,
    SyscallAbort,
    PrivilegeEscalation,
    ReentrancyNotAllowed,
    ModifiedProgramId,
    ExternalAccountLamportSpend,
    ExternalAccountDataModified,
    ReadonlyLamportChange,
    ReadonlyDataModified,
    MissingAccount,
    CopyOverlapping,
    RuntimeViolation(&'static str),
    AccountNotFound,
    InvalidAccountForFee,
    InsufficientFundsForFee,
    InsufficientFundsForRent { account_index: u8 },
    BlockhashNotFound,
    SignatureFailure,
    AlreadyProcessed,
    SanitizeFailure,
    AccountLoadedTwice,
    TooManyAccountLocks,
    AddressLookupTableNotFound,
    InvalidAddressLookupTableOwner,
    InvalidAddressLookupTableData,
    InvalidAddressLookupTableIndex,
    DuplicateInstruction(u8),
    InvalidProgramForExecution,
    ProgramAccountNotFound,
    InvalidLoadedAccountsDataSizeLimit,
    HardwareTrap(crate::x64::HardwareTrap),
}

impl ExecError {
    /// Decode a non-zero sBPF program return value `r0` using exact Agave
    /// `InstructionError::from(u64)` semantics:
    /// - `r0 >> 32 == 0` -> `ExecError::Custom(r0 as u32 as u64)`
    /// - `r0 == 1 << 32` (`CUSTOM_ZERO`) -> `ExecError::Custom(0)`
    /// - `r0 == k << 32` for `k in 2..=26` (low 32 bits must be 0) -> `ExecError::Builtin(..)`
    /// - any other non-zero upper 32 bits (including stray low bits) -> `ExecError::InvalidError`
    pub fn from_program_return(r0: u64) -> Self {
        let hi = (r0 >> 32) as u32;
        let lo = r0 as u32;
        if hi == 0 {
            return Self::Custom(lo as u64);
        }
        if lo != 0 {
            return Self::InvalidError;
        }
        match hi {
            1 => Self::Custom(0),
            2 => Self::Builtin(BuiltinError::InvalidArgument),
            3 => Self::Builtin(BuiltinError::InvalidInstructionData),
            4 => Self::Builtin(BuiltinError::InvalidAccountData),
            5 => Self::Builtin(BuiltinError::AccountDataTooSmall),
            6 => Self::Builtin(BuiltinError::InsufficientFunds),
            7 => Self::Builtin(BuiltinError::IncorrectProgramId),
            8 => Self::Builtin(BuiltinError::MissingRequiredSignature),
            9 => Self::Builtin(BuiltinError::AccountAlreadyInitialized),
            10 => Self::Builtin(BuiltinError::UninitializedAccount),
            11 => Self::Builtin(BuiltinError::NotEnoughAccountKeys),
            12 => Self::Builtin(BuiltinError::AccountBorrowFailed),
            13 => Self::Builtin(BuiltinError::MaxSeedLengthExceeded),
            14 => Self::Builtin(BuiltinError::InvalidSeeds),
            15 => Self::Builtin(BuiltinError::BorshIoError),
            16 => Self::Builtin(BuiltinError::AccountNotRentExempt),
            17 => Self::Builtin(BuiltinError::UnsupportedSysvar),
            18 => Self::Builtin(BuiltinError::IllegalOwner),
            19 => Self::Builtin(BuiltinError::MaxAccountsDataAllocationsExceeded),
            20 => Self::Builtin(BuiltinError::InvalidRealloc),
            21 => Self::Builtin(BuiltinError::MaxInstructionTraceLengthExceeded),
            22 => Self::Builtin(BuiltinError::BuiltinProgramsMustConsumeComputeUnits),
            23 => Self::Builtin(BuiltinError::InvalidAccountOwner),
            24 => Self::Builtin(BuiltinError::ArithmeticOverflow),
            25 => Self::Builtin(BuiltinError::Immutable),
            26 => Self::Builtin(BuiltinError::IncorrectAuthority),
            _ => Self::InvalidError,
        }
    }
}

/// Solana account rent state for Agave-parity transaction rent-transition enforcement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RentState {
    /// `account.lamports == 0`
    Uninitialized,
    /// `0 < account.lamports < rent.minimum_balance(data_size)`
    RentPaying { lamports: u64, data_size: usize },
    /// `account.lamports >= rent.minimum_balance(data_size)`
    RentExempt,
}

impl RentState {
    pub fn from_account(rent: &RentData, lamports: u64, data_size: usize) -> Self {
        if lamports == 0 {
            Self::Uninitialized
        } else if rent.is_exempt(lamports, data_size) {
            Self::RentExempt
        } else {
            Self::RentPaying {
                lamports,
                data_size,
            }
        }
    }

    pub fn transition_allowed(pre: &Self, post: &Self) -> bool {
        match post {
            Self::Uninitialized | Self::RentExempt => true,
            Self::RentPaying {
                lamports: post_lamports,
                data_size: post_data_size,
            } => match pre {
                Self::Uninitialized | Self::RentExempt => false,
                Self::RentPaying {
                    lamports: pre_lamports,
                    data_size: pre_data_size,
                } => post_data_size == pre_data_size && post_lamports <= pre_lamports,
            },
        }
    }
}

/// Pre-execution rent snapshot for a writable transaction account, implementing
/// Agave rent-state enforcement including SIMD-0392 (`relax_post_exec_min_balance_check`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RentStateInfo {
    rent_state: RentState,
    balance: u64,
    data_size: usize,
    owner: [u8; 32],
    relax_post_exec_min_balance_check: bool,
}

impl RentStateInfo {
    pub fn new_pre_exec(
        rent: &RentData,
        balance: u64,
        data_size: usize,
        owner: [u8; 32],
        relax_post_exec_min_balance_check: bool,
    ) -> Self {
        let rent_state = match RentState::from_account(rent, balance, data_size) {
            RentState::RentPaying { .. } if relax_post_exec_min_balance_check => {
                RentState::RentExempt
            }
            s => s,
        };
        Self {
            rent_state,
            balance,
            data_size,
            owner,
            relax_post_exec_min_balance_check,
        }
    }

    pub fn post_exec_rent_state(
        &self,
        rent: &RentData,
        balance: u64,
        data_size: usize,
        owner: [u8; 32],
    ) -> RentState {
        // SIMD-0392: an existing same-owner account that did not grow may remain
        // below the current rent-exempt minimum as long as its balance did not decrease.
        let grandfathered = self.relax_post_exec_min_balance_check
            && self.rent_state == RentState::RentExempt
            && self.owner == owner
            && self.data_size >= data_size
            && balance >= self.balance;
        match RentState::from_account(rent, balance, data_size) {
            RentState::RentPaying { .. } if grandfathered => RentState::RentExempt,
            s => s,
        }
    }

    pub fn rent_state(&self) -> &RentState {
        &self.rent_state
    }
}

/// Verify an account's rent-state transition, exempting the Solana incinerator account.
pub fn check_rent_state_with_account(
    pre_rent_state: &RentState,
    post_rent_state: &RentState,
    pubkey: &[u8; 32],
    account_index: u8,
) -> Result<(), ExecError> {
    if *pubkey != INCINERATOR_ID && !RentState::transition_allowed(pre_rent_state, post_rent_state) {
        Err(ExecError::InsufficientFundsForRent { account_index })
    } else {
        Ok(())
    }
}

/// Cached compiled real mainnet SPL Token (`pinocchio_token_program.so`) instances keyed by
/// `JitMode` so `SvmEngine::new()` deploys the real mainnet sBPF binary with ~0 startup overhead.
fn bundled_ptoken_program(mode: JitMode) -> Arc<JitProgram> {
    static PTOKEN_ONTHEFLY: OnceLock<Arc<JitProgram>> = OnceLock::new();
    static PTOKEN_EAGER: OnceLock<Arc<JitProgram>> = OnceLock::new();
    let slot = match mode {
        JitMode::OnTheFly => &PTOKEN_ONTHEFLY,
        JitMode::Eager => &PTOKEN_EAGER,
    };
    slot.get_or_init(|| {
        let elf = parse_elf(PINOCCHIO_TOKEN_PROGRAM_ELF)
            .expect("bundled pinocchio_token_program.so must be valid ELF");
        let verified = verify_loaded_elf(&elf)
            .expect("bundled pinocchio_token_program.so must pass sBPF verification");
        let jit_prog = JitProgram::new(verified, elf.rodata, elf.rodata_vaddr, mode)
            .expect("bundled pinocchio_token_program.so must JIT-compile cleanly");
        Arc::new(jit_prog)
    })
    .clone()
}

/// Cached compiled real mainnet SPL Token-2022 (`spl_token_2022.so`) instances keyed by
/// `JitMode` so `SvmEngine::new()` deploys the real mainnet sBPF binary with minimal startup cost.
fn bundled_token_2022_program(mode: JitMode) -> Arc<JitProgram> {
    static TOKEN2022_ONTHEFLY: OnceLock<Arc<JitProgram>> = OnceLock::new();
    static TOKEN2022_EAGER: OnceLock<Arc<JitProgram>> = OnceLock::new();
    let slot = match mode {
        JitMode::OnTheFly => &TOKEN2022_ONTHEFLY,
        JitMode::Eager => &TOKEN2022_EAGER,
    };
    slot.get_or_init(|| {
        let elf = parse_elf(SPL_TOKEN_2022_PROGRAM_ELF)
            .expect("bundled spl_token_2022.so must be valid ELF");
        let verified = verify_loaded_elf(&elf)
            .expect("bundled spl_token_2022.so must pass sBPF verification");
        let jit_prog = JitProgram::new(verified, elf.rodata, elf.rodata_vaddr, mode)
            .expect("bundled spl_token_2022.so must JIT-compile cleanly");
        Arc::new(jit_prog)
    })
    .clone()
}

/// Cached compiled real mainnet Associated Token Account (`spl_associated_token_account.so`)
/// instances keyed by `JitMode` so `SvmEngine::new()` deploys the real mainnet sBPF binary
/// identically to SPL Token and Token-2022.
fn bundled_ata_program(mode: JitMode) -> Arc<JitProgram> {
    static ATA_ONTHEFLY: OnceLock<Arc<JitProgram>> = OnceLock::new();
    static ATA_EAGER: OnceLock<Arc<JitProgram>> = OnceLock::new();
    let slot = match mode {
        JitMode::OnTheFly => &ATA_ONTHEFLY,
        JitMode::Eager => &ATA_EAGER,
    };
    slot.get_or_init(|| {
        let elf = parse_elf(SPL_ATA_PROGRAM_ELF)
            .expect("bundled spl_associated_token_account.so must be valid ELF");
        let verified = verify_loaded_elf(&elf)
            .expect("bundled spl_associated_token_account.so must pass sBPF verification");
        let jit_prog = JitProgram::new(verified, elf.rodata, elf.rodata_vaddr, mode)
            .expect("bundled spl_associated_token_account.so must JIT-compile cleanly");
        Arc::new(jit_prog)
    })
    .clone()
}

/// Cached compiled Address Lookup Table program, as [`bundled_ata_program`].
fn bundled_lookup_table_program(mode: JitMode) -> Arc<JitProgram> {
    static TABLE_ONTHEFLY: OnceLock<Arc<JitProgram>> = OnceLock::new();
    static TABLE_EAGER: OnceLock<Arc<JitProgram>> = OnceLock::new();
    let slot = match mode {
        JitMode::OnTheFly => &TABLE_ONTHEFLY,
        JitMode::Eager => &TABLE_EAGER,
    };
    slot.get_or_init(|| {
        let elf = parse_elf(ADDRESS_LOOKUP_TABLE_PROGRAM_ELF)
            .expect("bundled address_lookup_table.so must be valid ELF");
        let verified = verify_loaded_elf(&elf)
            .expect("bundled address_lookup_table.so must pass sBPF verification");
        let jit_prog = JitProgram::new(verified, elf.rodata, elf.rodata_vaddr, mode)
            .expect("bundled address_lookup_table.so must JIT-compile cleanly");
        Arc::new(jit_prog)
    })
    .clone()
}

/// The slots that the `SlotHashes` sysvar keeps, and the length of its account.
const SLOT_HASHES_MAX: usize = 512;
const SLOT_HASHES_LEN: usize = 8 + SLOT_HASHES_MAX * 40;

/// The bytes of the `SlotHashes` sysvar; `entries` from the newest slot to the oldest.
fn slot_hashes_data(entries: &[(u64, [u8; 32])]) -> Vec<u8> {
    let mut data = Vec::with_capacity(SLOT_HASHES_LEN);
    data.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for (slot, hash) in entries {
        data.extend_from_slice(&slot.to_le_bytes());
        data.extend_from_slice(hash);
    }
    data.resize(data.len().max(SLOT_HASHES_LEN), 0);
    data
}

/// Core zero-dependency transaction & program execution engine (usable directly in a validator
/// with `--no-default-features` — zero external Cargo dependencies!).
pub struct SvmEngine {
    pub accounts: HashMap<[u8; 32], RuntimeAccount>,
    pub programs: HashMap<[u8; 32], Arc<JitProgram>>,
    pub jit_mode: JitMode,
    pub clock: ClockData,
    pub rent: RentData,
    pub blockhash: [u8; 32],
    pub blockhash_counter: u64,
    pub compute_budget: u64,
    pub heap_size: usize,
    pub check_sigverify: bool,
    /// SIMD-0392 (`relax_post_exec_min_balance_check`), active by default on mainnet / Agave 4.x.
    pub relax_post_exec_min_balance_check: bool,
    /// SIMD-0706, in review and not active on any cluster, so off by default. With it, an sBPF v3 program that
    /// calls `sol_alloc_free_` or a system call Solana does not have is not deployed and is no upgrade, and each
    /// `sol_alloc_free_` of any program costs 100 CU.
    pub reject_invalid_syscalls: bool,
    /// Programs that this transaction deployed, upgraded, extended or closed.
    changed_programs: Vec<[u8; 32]>,
    custom_spl_token: bool,
    custom_spl_token_2022: bool,
    custom_ata: bool,
    custom_lookup_table: bool,
    /// What `sol_get_sysvar` gives for `SlotHashes`: the data of its account.
    slot_hashes: Option<Arc<[u8]>>,
    stack_pool: Vec<Vec<u8>>,
    heap_pool: Vec<Vec<u8>>,
    input_pool: Vec<Vec<u8>>,
    /// The program of each running instruction, the top-level one first.
    running: Vec<[u8; 32]>,
    /// How many instructions of the transaction have started, calls included.
    started: usize,
}

impl Default for SvmEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl SvmEngine {
    pub fn new() -> Self {
        let mut engine = Self {
            accounts: HashMap::new(),
            programs: HashMap::new(),
            jit_mode: JitMode::OnTheFly,
            clock: ClockData::default(),
            rent: RentData::default(),
            blockhash: [0u8; 32],
            blockhash_counter: 1,
            compute_budget: DEFAULT_COMPUTE_BUDGET,
            heap_size: DEFAULT_HEAP_SIZE,
            check_sigverify: false,
            relax_post_exec_min_balance_check: true,
            reject_invalid_syscalls: false,
            changed_programs: Vec::new(),
            custom_spl_token: false,
            custom_spl_token_2022: false,
            custom_ata: false,
            custom_lookup_table: false,
            slot_hashes: None,
            stack_pool: Vec::new(),
            heap_pool: Vec::new(),
            input_pool: Vec::new(),
            running: Vec::new(),
            started: 0,
        };
        engine.blockhash = Sha256::hash_slices(&[b"lean-svm-jit-genesis-blockhash"]);
        engine.sync_sysvar_accounts();
        engine.set_slot_hashes(slot_hashes_data(&[(engine.clock.slot, engine.blockhash)]));
        engine.install_bundled_spl_token(engine.jit_mode);
        engine.install_bundled_spl_token_2022(engine.jit_mode);
        engine.install_bundled_ata(engine.jit_mode);
        engine.install_bundled_lookup_table(engine.jit_mode);
        engine
    }

    pub fn with_jit_mode(mut self, mode: JitMode) -> Self {
        self.set_jit_mode(mode);
        self
    }

    pub fn set_jit_mode(&mut self, mode: JitMode) {
        if self.jit_mode != mode {
            self.jit_mode = mode;
            if !self.custom_spl_token {
                self.programs
                    .insert(SPL_TOKEN_PROGRAM_ID, bundled_ptoken_program(mode));
            }
            if !self.custom_spl_token_2022 {
                self.programs
                    .insert(SPL_TOKEN_2022_PROGRAM_ID, bundled_token_2022_program(mode));
            }
            if !self.custom_ata {
                self.programs
                    .insert(ATA_PROGRAM_ID, bundled_ata_program(mode));
            }
            if !self.custom_lookup_table {
                self.programs
                    .insert(ADDRESS_LOOKUP_TABLE_PROGRAM_ID, bundled_lookup_table_program(mode));
            }
        }
    }

    fn install_bundled_spl_token(&mut self, mode: JitMode) {
        self.programs
            .insert(SPL_TOKEN_PROGRAM_ID, bundled_ptoken_program(mode));
        let mut prog_acc_data = [0u8; 36];
        prog_acc_data[0..4].copy_from_slice(&2u32.to_le_bytes());
        let pd_hash = Sha256::hash_slices(&[b"programdata", &SPL_TOKEN_PROGRAM_ID]);
        prog_acc_data[4..36].copy_from_slice(&pd_hash);
        self.accounts.insert(
            SPL_TOKEN_PROGRAM_ID,
            RuntimeAccount {
                lamports: self.rent.minimum_balance(36).max(1),
                data: prog_acc_data.to_vec(),
                owner: BPF_LOADER_UPGRADEABLE_ID,
                executable: true,
                rent_epoch: 0,
            },
        );
    }

    fn install_bundled_spl_token_2022(&mut self, mode: JitMode) {
        self.programs
            .insert(SPL_TOKEN_2022_PROGRAM_ID, bundled_token_2022_program(mode));
        let mut prog_acc_data = [0u8; 36];
        prog_acc_data[0..4].copy_from_slice(&2u32.to_le_bytes());
        let pd_hash = Sha256::hash_slices(&[b"programdata", &SPL_TOKEN_2022_PROGRAM_ID]);
        prog_acc_data[4..36].copy_from_slice(&pd_hash);
        self.accounts.insert(
            SPL_TOKEN_2022_PROGRAM_ID,
            RuntimeAccount {
                lamports: self.rent.minimum_balance(36).max(1),
                data: prog_acc_data.to_vec(),
                owner: BPF_LOADER_UPGRADEABLE_ID,
                executable: true,
                rent_epoch: 0,
            },
        );
    }

    fn install_bundled_ata(&mut self, mode: JitMode) {
        self.programs
            .insert(ATA_PROGRAM_ID, bundled_ata_program(mode));
        let mut prog_acc_data = [0u8; 36];
        prog_acc_data[0..4].copy_from_slice(&2u32.to_le_bytes());
        let pd_hash = Sha256::hash_slices(&[b"programdata", &ATA_PROGRAM_ID]);
        prog_acc_data[4..36].copy_from_slice(&pd_hash);
        self.accounts.insert(
            ATA_PROGRAM_ID,
            RuntimeAccount {
                lamports: self.rent.minimum_balance(36).max(1),
                data: prog_acc_data.to_vec(),
                owner: BPF_LOADER_UPGRADEABLE_ID,
                executable: true,
                rent_epoch: 0,
            },
        );
    }

    fn install_bundled_lookup_table(&mut self, mode: JitMode) {
        self.programs
            .insert(ADDRESS_LOOKUP_TABLE_PROGRAM_ID, bundled_lookup_table_program(mode));
        let mut prog_acc_data = [0u8; 36];
        prog_acc_data[0..4].copy_from_slice(&2u32.to_le_bytes());
        let pd_hash = Sha256::hash_slices(&[b"programdata", &ADDRESS_LOOKUP_TABLE_PROGRAM_ID]);
        prog_acc_data[4..36].copy_from_slice(&pd_hash);
        self.accounts.insert(
            ADDRESS_LOOKUP_TABLE_PROGRAM_ID,
            RuntimeAccount {
                lamports: self.rent.minimum_balance(36).max(1),
                data: prog_acc_data.to_vec(),
                owner: BPF_LOADER_UPGRADEABLE_ID,
                executable: true,
                rent_epoch: 0,
            },
        );
    }

    /// Replace the Rent sysvar.
    pub fn set_rent(&mut self, rent: RentData) {
        self.rent = rent;
        self.sync_sysvar_accounts();
    }

    fn sync_sysvar_accounts(&mut self) {
        self.accounts.insert(
            SYSTEM_PROGRAM_ID,
            RuntimeAccount {
                lamports: 1,
                data: b"system_program".to_vec(),
                owner: [0xFFu8; 32],
                executable: true,
                rent_epoch: 0,
            },
        );
        self.accounts.insert(
            SYSVAR_CLOCK_ID,
            RuntimeAccount {
                lamports: 1,
                data: self.clock.to_bytes().to_vec(),
                owner: SYSVAR_OWNER_ID,
                executable: false,
                rent_epoch: 0,
            },
        );
        self.accounts.insert(
            SYSVAR_RENT_ID,
            RuntimeAccount {
                lamports: 1,
                data: self.rent.to_bytes().to_vec(),
                owner: SYSVAR_OWNER_ID,
                executable: false,
                rent_epoch: 0,
            },
        );
    }

    pub fn expire_blockhash(&mut self) {
        self.blockhash_counter += 1;
        self.blockhash = Sha256::hash_slices(&[
            b"lean-svm-jit-blockhash",
            &self.blockhash_counter.to_le_bytes(),
        ]);
    }

    /// Sets the clock's slot. Forward, `SlotHashes` also gets a hash for each slot passed, as on
    /// `litesvm`: during slot `s` it holds `s - 1` down to `s - 512`.
    pub fn warp_to_slot(&mut self, slot: u64) {
        let old = self.clock.slot;
        self.clock.slot = slot;
        self.sync_sysvar_accounts();
        if slot > old {
            self.advance_slot_hashes(old, slot);
        }
    }

    /// Replace the `SlotHashes` sysvar. `data` is the data of its account.
    pub fn set_slot_hashes(&mut self, data: Vec<u8>) {
        self.slot_hashes = Some(data.as_slice().into());
        self.accounts.insert(
            SYSVAR_SLOT_HASHES_ID,
            RuntimeAccount {
                lamports: 1,
                data,
                owner: SYSVAR_OWNER_ID,
                executable: false,
                rent_epoch: 0,
            },
        );
    }

    /// The data of the `SlotHashes` sysvar, empty if there is none.
    #[cfg(feature = "litesvm-compat")]
    pub(crate) fn slot_hashes(&self) -> &[u8] {
        self.slot_hashes.as_deref().unwrap_or_default()
    }

    fn advance_slot_hashes(&mut self, old: u64, new: u64) {
        let Some(data) = &self.slot_hashes else {
            return;
        };
        let count = data.get(..8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()) as usize);
        let held = data.get(8..).unwrap_or_default().chunks_exact(40).take(count);
        let entry = |e: &[u8]| {
            let slot = u64::from_le_bytes(e[..8].try_into().unwrap());
            (slot, <[u8; 32]>::try_from(&e[8..]).unwrap())
        };
        let mut hash = held.clone().next().map_or(self.blockhash, |e| entry(e).1);
        let mut entries: BTreeMap<u64, [u8; 32]> = held.map(entry).collect();
        for slot in new.saturating_sub(SLOT_HASHES_MAX as u64).max(old)..new {
            hash = Sha256::hash_slices(&[&hash]);
            entries.insert(slot, hash);
        }
        let entries: Vec<_> = entries.into_iter().rev().take(SLOT_HASHES_MAX).collect();
        self.set_slot_hashes(slot_hashes_data(&entries));
    }

    fn compile_program(&mut self, program_id: [u8; 32], elf_bytes: &[u8]) -> Result<(), ExecError> {
        let elf = parse_elf(elf_bytes).map_err(ExecError::InvalidProgram)?;
        let verified = verify_loaded_elf(&elf)
            .map_err(ExecError::InvalidProgram)?;
        let jit_prog = JitProgram::new(verified, elf.rodata, elf.rodata_vaddr, self.jit_mode)
            .map_err(ExecError::RuntimeViolation)?;
        if program_id == SPL_TOKEN_PROGRAM_ID {
            self.custom_spl_token = true;
        } else if program_id == SPL_TOKEN_2022_PROGRAM_ID {
            self.custom_spl_token_2022 = true;
        } else if program_id == ATA_PROGRAM_ID {
            self.custom_ata = true;
        } else if program_id == ADDRESS_LOOKUP_TABLE_PROGRAM_ID {
            self.custom_lookup_table = true;
        }
        self.programs.insert(program_id, Arc::new(jit_prog));
        Ok(())
    }

    /// After a transaction that changed programs is committed: runs the code that their accounts now have.
    /// On mainnet it runs from the next slot on; here at once, as on `litesvm`.
    fn reload_changed_programs(&mut self) {
        for id in std::mem::take(&mut self.changed_programs) {
            self.programs.remove(&id);
            let programdata = self.accounts.get(&id).and_then(programdata_of);
            let code = programdata
                .and_then(|key| self.accounts.get(&key))
                .and_then(program_code)
                .map(<[u8]>::to_vec);
            if let Some(code) = code {
                // The loader has checked it. A program that does not compile is not there.
                let _ = self.compile_program(id, &code);
            }
        }
    }

    /// Deploy a compiled sBPF `.so` ELF program under `program_id`.
    /// Verifies the ELF & bytecode statically; compiles eagerly or lazily according to `self.jit_mode`.
    pub fn add_program_bytes(&mut self, program_id: [u8; 32], elf_bytes: &[u8]) -> Result<(), ExecError> {
        self.compile_program(program_id, elf_bytes)?;
        // Standard BPFLoaderUpgradeable Program account (36 bytes: tag=2 + programdata pubkey)
        let mut prog_acc_data = [0u8; 36];
        prog_acc_data[0..4].copy_from_slice(&2u32.to_le_bytes());
        let pd_hash = Sha256::hash_slices(&[b"programdata", &program_id]);
        prog_acc_data[4..36].copy_from_slice(&pd_hash);
        self.accounts.insert(
            program_id,
            RuntimeAccount {
                lamports: self.rent.minimum_balance(36).max(1),
                data: prog_acc_data.to_vec(),
                owner: BPF_LOADER_UPGRADEABLE_ID,
                executable: true,
                rent_epoch: 0,
            },
        );
        Ok(())
    }

    /// Deploy raw verified sBPF `.text` bytecode directly (used by differential fuzzers & unit tests).
    pub fn add_raw_program(
        &mut self,
        program_id: [u8; 32],
        version: Version,
        text: &[u8],
        rodata: Vec<u8>,
    ) -> Result<(), ExecError> {
        let verified = verify_program(version, text, 0).map_err(ExecError::InvalidProgram)?;
        let rodata_vaddr = if version.lower_rodata_vaddr() {
            0
        } else {
            0x1_0000_0000
        };
        let jit_prog = JitProgram::new(verified, rodata, rodata_vaddr, self.jit_mode)
            .map_err(ExecError::RuntimeViolation)?;
        if program_id == SPL_TOKEN_PROGRAM_ID {
            self.custom_spl_token = true;
        } else if program_id == SPL_TOKEN_2022_PROGRAM_ID {
            self.custom_spl_token_2022 = true;
        } else if program_id == ATA_PROGRAM_ID {
            self.custom_ata = true;
        } else if program_id == ADDRESS_LOOKUP_TABLE_PROGRAM_ID {
            self.custom_lookup_table = true;
        }
        self.programs.insert(program_id, Arc::new(jit_prog));
        self.accounts.insert(
            program_id,
            RuntimeAccount {
                lamports: 1,
                data: text.to_vec(),
                owner: BPF_LOADER_UPGRADEABLE_ID,
                executable: true,
                rent_epoch: 0,
            },
        );
        Ok(())
    }

    /// Execute a single raw instruction, as the only one of its transaction.
    #[allow(clippy::too_many_arguments)]
    pub fn invoke_instruction(
        &mut self,
        program_id: &[u8; 32],
        ix_data: &[u8],
        accounts: &mut [InvokeAccount],
        cu_remaining: &mut i64,
        logs: &mut Vec<String>,
        return_data: &mut ([u8; 32], Vec<u8>),
        stack_height: usize,
    ) -> Result<(), ExecError> {
        self.started = 0;
        self.run_instruction(program_id, ix_data, accounts, cu_remaining, logs, return_data, stack_height)
    }

    /// Counts an instruction of the transaction that starts.
    fn start_instruction(&mut self) -> Result<(), ExecError> {
        if self.started >= MAX_INSTRUCTION_TRACE_LENGTH {
            return Err(ExecError::Builtin(BuiltinError::MaxInstructionTraceLengthExceeded));
        }
        self.started += 1;
        Ok(())
    }

    /// Execute the next instruction of the transaction (top-level or CPI).
    #[allow(clippy::too_many_arguments)]
    fn run_instruction(
        &mut self,
        program_id: &[u8; 32],
        ix_data: &[u8],
        accounts: &mut [InvokeAccount],
        cu_remaining: &mut i64,
        logs: &mut Vec<String>,
        return_data: &mut ([u8; 32], Vec<u8>),
        stack_height: usize,
    ) -> Result<(), ExecError> {
        // Agave `InvokeContext::push`: a program can call itself, but not one that waits for its own
        // call to return. What is at this level or below it is left from calls that have ended.
        self.running.truncate(stack_height.saturating_sub(1));
        if self.running.last() != Some(program_id) && self.running.contains(program_id) {
            return Err(ExecError::ReentrancyNotAllowed);
        }
        self.start_instruction()?;
        if stack_height > MAX_INSTRUCTION_STACK_DEPTH {
            return Err(ExecError::CallDepthExceeded);
        }
        self.running.push(*program_id);
        // Solana clears return data at the start of every instruction / CPI invocation
        return_data.1.clear();
        // Built-in programs (System, ComputeBudget, Token-2022/ATA fallbacks) when no ELF is deployed.
        // Handles duplicate instruction account keys cleanly (0 heap allocs on the non-duplicate fast path!).
        if !self.programs.contains_key(program_id) && is_builtin_program(program_id) {
            let mut has_dup = false;
            'dup_scan: for i in 1..accounts.len() {
                for j in 0..i {
                    if accounts[j].key == accounts[i].key {
                        has_dup = true;
                        break 'dup_scan;
                    }
                }
            }
            let pre_snap: Option<Vec<RuntimeAccount>> = if has_dup {
                // Union signer/writable privileges across duplicate occurrences before execution
                // (matches Agave `TransactionContext` account privilege deduplication).
                for i in 0..accounts.len() {
                    let k = accounts[i].key;
                    let any_signer = accounts.iter().any(|a| a.key == k && a.is_signer);
                    let any_writable = accounts.iter().any(|a| a.key == k && a.is_writable);
                    accounts[i].is_signer = any_signer;
                    accounts[i].is_writable = any_writable;
                }
                Some(accounts.iter().map(|a| a.account.clone()).collect())
            } else {
                None
            };
            // Defensive pre-builtin snapshot: exact unique-account lamport total and read-only
            // account states, verified post-builtin so no builtin can ever mint/burn lamports or
            // mutate a read-only account.
            let mut pre_lamports_sum: u128 = 0;
            let mut ro_pre_snaps: Vec<(usize, RuntimeAccount)> = Vec::new();
            for i in 0..accounts.len() {
                let k = accounts[i].key;
                if accounts[..i].iter().any(|prev| prev.key == k) {
                    continue;
                }
                pre_lamports_sum += accounts[i].account.lamports as u128;
                if !accounts[i].is_writable {
                    ro_pre_snaps.push((i, accounts[i].account.clone()));
                }
            }
            let pre_cost = if *program_id == SYSTEM_PROGRAM_ID || *program_id == COMPUTE_BUDGET_PROGRAM_ID {
                150u64
            } else if *program_id == BPF_LOADER_UPGRADEABLE_ID {
                2_370u64
            } else if *program_id == ED25519_PROGRAM_ID {
                0u64
            } else {
                0u64
            };
            if pre_cost > 0 {
                *cu_remaining -= pre_cost as i64;
                if *cu_remaining < 0 {
                    *cu_remaining = 0;
                    return Err(ExecError::OutOfCompute);
                }
            }
            let cost = execute_builtin_typed(
                program_id,
                accounts,
                ix_data,
                &self.blockhash,
                self.clock.slot,
                &self.rent,
                &[],
                self.reject_invalid_syscalls,
            )?;
            if let Some(pre) = pre_snap {
                // Merge net lamport deltas and data/owner updates across duplicate positions so
                // untouched duplicate copies can never clobber mutated earlier copies on writeback.
                for first in 0..accounts.len() {
                    let k = accounts[first].key;
                    if accounts[..first].iter().any(|prev| prev.key == k) {
                        continue;
                    }
                    let mut net_delta: i128 = 0;
                    let mut data_src = first;
                    let mut owner_src = first;
                    let mut dup_count = 0usize;
                    for p in first..accounts.len() {
                        if accounts[p].key == k {
                            dup_count += 1;
                            net_delta += (accounts[p].account.lamports as i128)
                                - (pre[p].lamports as i128);
                            if accounts[p].account.data != pre[p].data {
                                data_src = p;
                            }
                            if accounts[p].account.owner != pre[p].owner {
                                owner_src = p;
                            }
                        }
                    }
                    if dup_count > 1 {
                        let final_lamports = ((pre[first].lamports as i128) + net_delta)
                            .clamp(0, u64::MAX as i128) as u64;
                        let final_data = accounts[data_src].account.data.clone();
                        let final_owner = accounts[owner_src].account.owner;
                        for p in first..accounts.len() {
                            if accounts[p].key == k {
                                accounts[p].account.lamports = final_lamports;
                                accounts[p].account.data = final_data.clone();
                                accounts[p].account.owner = final_owner;
                            }
                        }
                    }
                }
            }
            // Enforce post-builtin read-only immutability and exact lamport conservation.
            for (idx, pre_ro) in &ro_pre_snaps {
                let post_ro = &accounts[*idx].account;
                if post_ro.lamports != pre_ro.lamports
                    || post_ro.owner != pre_ro.owner
                    || post_ro.executable != pre_ro.executable
                    || post_ro.data != pre_ro.data
                {
                    return Err(ExecError::RuntimeViolation(
                        "builtin mutated read-only account",
                    ));
                }
            }
            let mut post_lamports_sum: u128 = 0;
            for i in 0..accounts.len() {
                let k = accounts[i].key;
                if accounts[..i].iter().any(|prev| prev.key == k) {
                    continue;
                }
                post_lamports_sum += accounts[i].account.lamports as u128;
            }
            if post_lamports_sum != pre_lamports_sum {
                return Err(ExecError::RuntimeViolation(
                    "builtin violated lamport conservation",
                ));
            }
            if *program_id == BPF_LOADER_UPGRADEABLE_ID {
                self.changed_programs.extend(changed_program(accounts, ix_data));
            }
            let rem_cost = cost.saturating_sub(pre_cost);
            if rem_cost > 0 {
                *cu_remaining -= rem_cost as i64;
                if *cu_remaining < 0 {
                    return Err(ExecError::OutOfCompute);
                }
            }
            return Ok(());
        }

        if self.changed_programs.contains(program_id) || self.is_closed(program_id) {
            return Err(ExecError::UnsupportedProgramId);
        }
        // Clone Arc handle so re-entrant self-CPI (e.g. Anchor `emit_cpi!`) finds the program live!
        let jit_prog = self
            .programs
            .get(program_id)
            .cloned()
            .ok_or(ExecError::ProgramNotFound)?;

        self.run_jit_program(
            program_id,
            &jit_prog,
            ix_data,
            accounts,
            cu_remaining,
            logs,
            return_data,
            stack_height,
        )
    }

    /// Whether this is a program account of the loader that has no code any more.
    fn is_closed(&self, program_id: &[u8; 32]) -> bool {
        !self.programs.contains_key(program_id)
            && self
                .accounts
                .get(program_id)
                .is_some_and(|a| a.executable && programdata_of(a).is_some())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_jit_program(
        &mut self,
        program_id: &[u8; 32],
        jit_prog: &JitProgram,
        ix_data: &[u8],
        accounts: &mut [InvokeAccount],
        cu_remaining: &mut i64,
        logs: &mut Vec<String>,
        return_data: &mut ([u8; 32], Vec<u8>),
        stack_height: usize,
    ) -> Result<(), ExecError> {
        // Exact Agave 4.4.1 `DEFAULT_HEAP_COST = 8` CU per additional 32 KiB heap page above 32 KiB
        if self.heap_size > DEFAULT_HEAP_SIZE {
            let extra_pages = (self.heap_size - DEFAULT_HEAP_SIZE).div_ceil(DEFAULT_HEAP_SIZE);
            let heap_cu = (extra_pages as i64) * 8;
            *cu_remaining -= heap_cu;
            if *cu_remaining < 0 {
                return Err(ExecError::OutOfCompute);
            }
        }

        let pooled_in = self.input_pool.pop().unwrap_or_default();
        let mut ser = serialize_parameters_into(pooled_in, program_id, accounts, ix_data);

        // Allocate stack & heap regions
        let stack_bytes = MAX_CALL_DEPTH * STACK_FRAME_SIZE;
        let mut stack_buf = match self.stack_pool.pop() {
            Some(buf) if buf.len() == stack_bytes => buf, // cleared after its last use
            _ => vec![0u8; stack_bytes],
        };
        debug_assert!(stack_buf.iter().all(|&b| b == 0));
        let mut heap_buf = match self.heap_pool.pop() {
            Some(mut buf) if buf.len() == self.heap_size => {
                buf.fill(0);
                buf
            }
            _ => vec![0u8; self.heap_size],
        };

        let mut ctx = JitContext::default();
        ctx.cu_remaining = *cu_remaining;
        ctx.regs[1] = MM_INPUT_START;
        // SIMD-0321: pass instruction data virtual address in `r2`
        ctx.regs[2] = ser.instruction_data_vaddr;
        // Initial frame pointer `r10`: top of first frame (`MM_STACK_START + STACK_FRAME_SIZE`)
        // v1 and v2 use the stack from its end
        let from_the_end = jit_prog.verified.version.manual_stack_frame_bump();
        ctx.regs[10] = if from_the_end {
            MM_STACK_START + stack_bytes as u64
        } else {
            MM_STACK_START + STACK_FRAME_SIZE as u64
        };

        let first_input_region =
            InputMap::split(program_id, &mut ser, accounts, &jit_prog.verified.insns);
        ctx.regions = [
            JitRegion {
                vaddr: MM_STACK_START,
                len: if from_the_end { stack_bytes as u64 } else { ser.start_stack(stack_bytes) },
                host_ptr: stack_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            first_input_region,
            JitRegion {
                vaddr: MM_HEAP_START,
                len: heap_buf.len() as u64,
                host_ptr: heap_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: jit_prog.rodata_vaddr,
                len: jit_prog.rodata.len() as u64,
                host_ptr: if jit_prog.rodata.is_empty() {
                    0
                } else {
                    jit_prog.rodata.as_ptr() as u64
                },
                writable: 0,
            },
        ];
        ctx.stack_bias = ctx.regions[0].host_ptr.wrapping_sub(ctx.regions[0].vaddr);
        ctx.input_is_split = 1;

        let clock = self.clock;
        let rent = self.rent;
        let slot_hashes = self.slot_hashes.clone();

        let mut cpi_exec_err: Option<ExecError> = None;
        let alloc_free_cost = if self.reject_invalid_syscalls { SYSCALL_BASE_COST } else { 0 };
        let mut cpi_closure = |callee_pid: &[u8; 32],
                               callee_data: &[u8],
                               cpi_metas: &[([u8; 32], bool, bool)],
                               _pda_signers: &[[u8; 32]],
                               caller_accs: &mut [InvokeAccount],
                               cu_rem: &mut i64,
                               cpi_logs: &mut Vec<String>,
                               cpi_ret: &mut ([u8; 32], Vec<u8>),
                               next_height: usize|
         -> Result<(), u64> {
            // Assemble callee accounts from caller accounts with privilege checks
            let mut callee_accs = Vec::with_capacity(cpi_metas.len());
            let mut back_map: Vec<usize> = Vec::with_capacity(cpi_metas.len());

            for &(pk, req_signer, req_writable) in cpi_metas {
                if let Some(pos) = caller_accs.iter().position(|a| a.key == pk) {
                    // The syscall has checked presence and privileges.
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: req_signer,
                        is_writable: req_writable,
                        account: caller_accs[pos].account.clone(),
                    });
                    back_map.push(pos);
                } else {
                    cpi_exec_err = Some(ExecError::MissingAccount);
                    return Err(1);
                }
            }

            // Exact Agave 4.x CPI per-unique-account data translation cost: `data.len() / 250`
            let mut seen_pks: Vec<[u8; 32]> = Vec::with_capacity(callee_accs.len());
            for acc in &callee_accs {
                if !seen_pks.contains(&acc.key) {
                    seen_pks.push(acc.key);
                    let cost = (acc.account.data.len() as i64) / 250;
                    *cu_rem -= cost;
                    if *cu_rem < 0 {
                        return Err(1);
                    }
                }
            }

            let res = self.run_instruction(
                callee_pid,
                callee_data,
                &mut callee_accs,
                cu_rem,
                cpi_logs,
                cpi_ret,
                next_height,
            );
            match res {
                Ok(()) => {
                    // Deduplicate writeback by unique pubkey (all duplicate slots in `callee_accs`
                    // are already synchronized by `deserialize_parameters` or builtin duplicate-merge).
                    for i in 0..back_map.len() {
                        let pk = callee_accs[i].key;
                        if callee_accs[..i].iter().any(|prev| prev.key == pk) {
                            continue;
                        }
                        if callee_accs.iter().any(|a| a.key == pk && a.is_writable) {
                            for ca in caller_accs.iter_mut() {
                                if ca.key == pk {
                                    ca.account = callee_accs[i].account.clone();
                                }
                            }
                        }
                    }
                    Ok(())
                }
                Err(other) => {
                    cpi_exec_err = Some(other);
                    Err(1)
                }
            }
        };

        let mut syscall_state = SyscallState {
            program_id: *program_id,
            stack_height,
            clock,
            rent,
            slot_hashes,
            logs,
            return_data,
            caller_accounts: accounts,
            ser_input: &mut ser,
            cpi_cb: &mut cpi_closure,
            custom_error: None,
            heap_pos: 0,
            alloc_free_cost,
        };
        ctx.user_data = &mut syscall_state as *mut SyscallState<'_> as *mut std::ffi::c_void;

        let exit_res = unsafe { jit_prog.run(&mut ctx, syscall_trampoline) };
        *cu_remaining = ctx.cu_remaining;

        let custom_err = syscall_state.custom_error;
        drop(syscall_state);
        // All that the program can have written: where its checked accesses got, and the frames of its calls, whose
        // accesses at a fixed place below `r10` are not checked. Each call keeps the caller's `r10`, which is never 0.
        let used = if from_the_end {
            stack_bytes
        } else {
            let calls = ctx.frames.iter().take_while(|f| f.saved_r10 != 0).count();
            ser.stack_lent().max((calls + 1) * STACK_FRAME_SIZE).min(stack_bytes)
        };
        stack_buf[..used].fill(0);
        debug_assert!(stack_buf.iter().all(|&b| b == 0));
        self.stack_pool.push(stack_buf);
        self.heap_pool.push(heap_buf);

        let exit_code = match exit_res {
            Ok(ec) => ec,
            Err(trap) => {
                self.input_pool.push(ser.buffer);
                return Err(ExecError::HardwareTrap(trap));
            }
        };
        // Exact Agave 4.3.2 `vm.rs`: log non-empty return data under the exiting `program_id`
        // unconditionally after VM execution (both Ok and Err!).
        if !return_data.1.is_empty() {
            logs.push(format!(
                "Program return: {} {}",
                base58_encode(program_id),
                base64_encode(&return_data.1)
            ));
        }
        let out = match exit_code {
            ExitCode::Ok => {
                if ctx.regs[0] != 0 {
                    Err(ExecError::from_program_return(ctx.regs[0]))
                } else {
                    deserialize_parameters(program_id, &ser, accounts)
                        .map_err(ExecError::RuntimeViolation)
                }
            }
            ExitCode::OutOfCompute => {
                *cu_remaining = 0;
                Err(ExecError::OutOfCompute)
            }
            ExitCode::DivByZeroOrOverflow => {
                *cu_remaining = 0;
                Err(ExecError::DivByZeroOrOverflow)
            }
            ExitCode::AccessViolation => {
                // A syscall that fails costs what it has cost so far, a program fault everything.
                if !ser.syscall_refused() {
                    *cu_remaining = 0;
                }
                Err(match ser.account_fault() {
                    None => ExecError::AccessViolation,
                    Some(AccountFault::ReadonlyDataModified) => ExecError::ReadonlyDataModified,
                    Some(AccountFault::ExternalAccountDataModified) => {
                        ExecError::ExternalAccountDataModified
                    }
                    Some(AccountFault::AccountDataTooSmall) => {
                        ExecError::Builtin(BuiltinError::AccountDataTooSmall)
                    }
                    Some(AccountFault::InvalidRealloc) => {
                        ExecError::Builtin(BuiltinError::InvalidRealloc)
                    }
                })
            }
            ExitCode::CallDepthExceeded => {
                *cu_remaining = 0;
                Err(ExecError::CallDepthExceeded)
            }
            ExitCode::InvalidCallTarget => {
                *cu_remaining = 0;
                Err(ExecError::InvalidCallTarget)
            }
            ExitCode::ExecutionOverrun => {
                *cu_remaining = 0;
                Err(ExecError::ExecutionOverrun)
            }
            ExitCode::SyscallAbort => {
                if let Some(e) = cpi_exec_err {
                    Err(e)
                } else if custom_err == Some(SYSCALL_ERR_COPY_OVERLAPPING) {
                    Err(ExecError::CopyOverlapping)
                } else if custom_err == Some(SYSCALL_ERR_MISSING_ACCOUNT) {
                    Err(ExecError::MissingAccount)
                } else if custom_err == Some(SYSCALL_ERR_PRIVILEGE) {
                    Err(ExecError::PrivilegeEscalation)
                } else if custom_err == Some(SYSCALL_ERR_UNBALANCED) {
                    Err(ExecError::RuntimeViolation("UnbalancedInstruction"))
                } else if let Some(c) = custom_err {
                    Err(ExecError::from_program_return(c))
                } else {
                    Err(ExecError::SyscallAbort)
                }
            }
        };
        self.input_pool.push(ser.buffer);
        out
    }

    pub fn add_program_from_file_raw(
        &mut self,
        program_id: [u8; 32],
        path: impl AsRef<Path>,
    ) -> Result<(), ExecError> {
        let bytes = std::fs::read(path).map_err(|_| ExecError::ProgramNotFound)?;
        self.add_program_bytes(program_id, &bytes)
    }
}

// ============================================================================
// Drop-in `LiteSVM` API (`#[cfg(feature = "litesvm-compat")]`)
// ============================================================================

#[cfg(feature = "litesvm-compat")]
pub mod compat {
    use super::*;
    use crate::builtins::{is_builtin_program, verify_ed25519_precompile, SYSVAR_INSTRUCTIONS_ID};
    use crate::transaction;
    use crate::builtins::SYSTEM_PROGRAM_ID;
    use solana_account::Account;
    use solana_address::Address;
    use solana_clock::Clock;
    use solana_message::Hash;
    use solana_transaction::versioned::VersionedTransaction;
    use solana_transaction::Transaction;

    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    pub struct ReturnData {
        pub program_id: Address,
        pub data: Vec<u8>,
    }

    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    pub struct TransactionMetadata {
        pub logs: Vec<String>,
        pub compute_units_consumed: u64,
        pub return_data: ReturnData,
        pub fee: u64,
    }

    impl TransactionMetadata {
        pub fn pretty_logs(&self) -> String {
            self.logs.join("\n")
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct FailedTransactionMetadata {
        pub err: ExecError,
        pub meta: TransactionMetadata,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct SimulatedTransactionInfo {
        pub meta: TransactionMetadata,
        pub post_accounts: Vec<(Address, Account)>,
    }

    pub type TransactionResult = Result<TransactionMetadata, FailedTransactionMetadata>;

    /// Trait for `get_sysvar` / `set_sysvar` drop-in compatibility.
    pub trait SvmSysvar: Sized {
        fn get_from(engine: &SvmEngine) -> Self;
        fn set_on(engine: &mut SvmEngine, val: &Self);
    }

    impl SvmSysvar for Clock {
        fn get_from(engine: &SvmEngine) -> Self {
            Clock {
                slot: engine.clock.slot,
                epoch_start_timestamp: engine.clock.epoch_start_timestamp,
                epoch: engine.clock.epoch,
                leader_schedule_epoch: engine.clock.leader_schedule_epoch,
                unix_timestamp: engine.clock.unix_timestamp,
            }
        }
        fn set_on(engine: &mut SvmEngine, val: &Self) {
            engine.clock = ClockData {
                slot: val.slot,
                epoch_start_timestamp: val.epoch_start_timestamp,
                epoch: val.epoch,
                leader_schedule_epoch: val.leader_schedule_epoch,
                unix_timestamp: val.unix_timestamp,
            };
            engine.sync_sysvar_accounts();
        }
    }

    fn to_runtime_account(a: Account) -> RuntimeAccount {
        RuntimeAccount {
            lamports: a.lamports,
            data: a.data,
            owner: a.owner.to_bytes(),
            executable: a.executable,
            rent_epoch: a.rent_epoch,
        }
    }

    fn from_runtime_account(a: &RuntimeAccount) -> Account {
        Account {
            lamports: a.lamports,
            data: a.data.clone(),
            owner: Address::new_from_array(a.owner),
            executable: a.executable,
            rent_epoch: a.rent_epoch,
        }
    }

    /// Drop-in replacement for `litesvm::LiteSVM`, powered by the Lean-4-verified
    /// zero-dependency sBPF → x86-64 JIT compiler!
    pub struct LiteSVM {
        pub engine: SvmEngine,
        sigverify: bool,
        blockhash_check: bool,
        /// Set by `with_compute_budget`; replaces every transaction's own limit, as in `litesvm`.
        compute_unit_override: Option<u64>,
        /// Message hashes of the last transactions that executed, oldest first. Not signatures: a
        /// signer can make a second valid signature for the same message.
        history: std::collections::VecDeque<[u8; 32]>,
    }

    impl Default for LiteSVM {
        fn default() -> Self {
            Self::new()
        }
    }

    impl LiteSVM {
        pub fn new() -> Self {
            Self {
                engine: SvmEngine::new(),
                sigverify: true,
                blockhash_check: true,
                compute_unit_override: None,
                history: Default::default(),
            }
        }

        /// Signature verification and the replay check (on by default, as in `litesvm`).
        pub fn with_sigverify(mut self, sigverify: bool) -> Self {
            self.sigverify = sigverify;
            self
        }

        /// The recent-blockhash check (on by default, as in `litesvm`).
        pub fn with_blockhash_check(mut self, check: bool) -> Self {
            self.blockhash_check = check;
            self
        }

        pub fn with_jit_mode(mut self, mode: JitMode) -> Self {
            self.engine.set_jit_mode(mode);
            self
        }

        pub fn with_compute_budget(mut self, max_cu: u64) -> Self {
            self.engine.compute_budget = max_cu;
            self.compute_unit_override = Some(max_cu);
            self
        }

        pub fn add_program(&mut self, program_id: Address, elf_bytes: &[u8]) -> Result<(), ExecError> {
            self.engine.add_program_bytes(program_id.to_bytes(), elf_bytes)
        }

        pub fn add_program_from_file(
            &mut self,
            program_id: Address,
            path: impl AsRef<Path>,
        ) -> Result<(), ExecError> {
            self.engine
                .add_program_from_file_raw(program_id.to_bytes(), path)
        }

        pub fn set_account(&mut self, pubkey: Address, account: Account) -> Result<(), ExecError> {
            self.store_account(pubkey.to_bytes(), to_runtime_account(account));
            Ok(())
        }

        /// A failed transaction pays its fee and uses up its durable nonce, or it could run again later.
        fn commit_failure(&mut self, payer_key: [u8; 32], fee: u64, nonce: Option<[u8; 32]>) {
            if let Some(mut payer) = self.engine.accounts.remove(&payer_key) {
                payer.lamports = payer.lamports.saturating_sub(fee);
                self.store_account(payer_key, payer);
            }
            if let Some(account) = nonce.and_then(|key| self.engine.accounts.get_mut(&key)) {
                crate::builtins::advance_nonce(&mut account.data, &self.engine.blockhash);
            }
        }

        /// Remembers a message that was charged, so that it is not taken twice.
        fn record(&mut self, message_hash: [u8; 32]) {
            if self.history.len() == transaction::HISTORY_CAPACITY {
                self.history.pop_front();
            }
            self.history.push_back(message_hash);
        }

        /// Agave keeps no account with zero lamports, whatever data or owner it still has.
        fn store_account(&mut self, key: [u8; 32], account: RuntimeAccount) {
            if key == SYSVAR_SLOT_HASHES_ID {
                self.engine.slot_hashes = (account.lamports != 0).then(|| account.data.as_slice().into());
            }
            if account.lamports == 0 {
                self.engine.accounts.remove(&key);
            } else {
                self.engine.accounts.insert(key, account);
            }
        }

        pub fn get_account(&self, pubkey: &Address) -> Option<Account> {
            self.engine
                .accounts
                .get(&pubkey.to_bytes())
                .map(from_runtime_account)
        }

        pub fn airdrop(&mut self, pubkey: &Address, lamports: u64) -> TransactionResult {
            let entry = self
                .engine
                .accounts
                .entry(pubkey.to_bytes())
                .or_insert_with(|| RuntimeAccount {
                    lamports: 0,
                    data: Vec::new(),
                    owner: SYSTEM_PROGRAM_ID,
                    executable: false,
                    rent_epoch: 0,
                });
            entry.lamports = entry.lamports.saturating_add(lamports);
            Ok(TransactionMetadata::default())
        }

        pub fn get_sysvar<T: SvmSysvar>(&self) -> T {
            T::get_from(&self.engine)
        }

        pub fn set_sysvar<T: SvmSysvar>(&mut self, sysvar: &T) {
            T::set_on(&mut self.engine, sysvar);
        }

        pub fn warp_to_slot(&mut self, slot: u64) {
            self.engine.warp_to_slot(slot);
        }

        pub fn latest_blockhash(&self) -> Hash {
            Hash::new_from_array(self.engine.blockhash)
        }

        pub fn expire_blockhash(&mut self) {
            self.engine.expire_blockhash();
        }

        pub fn send_transaction(&mut self, tx: impl Into<VersionedTransaction>) -> TransactionResult {
            self.process_tx(tx.into(), true).map(|info| info.meta)
        }

        pub fn simulate_transaction(
            &mut self,
            tx: impl Into<VersionedTransaction>,
        ) -> Result<SimulatedTransactionInfo, FailedTransactionMetadata> {
            self.process_tx(tx.into(), false)
        }

        pub fn send_legacy_transaction(&mut self, tx: Transaction) -> TransactionResult {
            self.send_transaction(VersionedTransaction::from(tx))
        }

        fn process_tx(
            &mut self,
            tx: VersionedTransaction,
            commit: bool,
        ) -> Result<SimulatedTransactionInfo, FailedTransactionMetadata> {
            let result = self.run_tx(tx, commit);
            if commit && result.is_ok() {
                self.engine.reload_changed_programs();
            }
            self.engine.changed_programs.clear();
            result
        }

        fn run_tx(
            &mut self,
            tx: VersionedTransaction,
            commit: bool,
        ) -> Result<SimulatedTransactionInfo, FailedTransactionMetadata> {
            // Everything checked here fails without executing, so no fee is charged.
            let rejected = |err| FailedTransactionMetadata {
                err,
                meta: TransactionMetadata::default(),
            };
            let accounts = transaction::check_form(&tx, &self.engine).map_err(rejected)?;
            if self.sigverify {
                transaction::verify_signatures(&tx).map_err(rejected)?;
            }
            let nonce = if self.blockhash_check {
                transaction::check_blockhash(&tx, &self.engine).map_err(rejected)?
            } else {
                None
            };
            let msg = &tx.message;
            let budget = transaction::compute_budget(&tx).map_err(rejected)?;
            let message_hash = Sha256::hash_slices(&[&msg.serialize()]);
            if self.sigverify && self.history.contains(&message_hash) {
                return Err(rejected(ExecError::AlreadyProcessed));
            }
            let fee = transaction::fee(&tx, &budget);
            let instructions_at =
                accounts.keys.iter().position(|k| k.to_bytes() == SYSVAR_INSTRUCTIONS_ID);
            let instructions_data = match instructions_at {
                Some(_) => transaction::instructions_sysvar(msg, &accounts)
                    .ok_or_else(|| rejected(ExecError::SanitizeFailure))?,
                None => Vec::new(),
            };
            let transaction::Accounts { keys, writable } = accounts;
            let payer_key = keys[0].to_bytes();

            // Snapshot accounts for atomic rollback on instruction error or simulation
            let mut working: Vec<(Address, RuntimeAccount)> = keys
                .iter()
                .map(|k| {
                    let acc = self
                        .engine
                        .accounts
                        .get(&k.to_bytes())
                        .cloned()
                        .unwrap_or_default();
                    (*k, acc)
                })
                .collect();
            if let Some(at) = instructions_at {
                working[at].1 = RuntimeAccount {
                    data: instructions_data,
                    owner: SYSVAR_OWNER_ID,
                    ..Default::default()
                };
            }

            let rent = self.engine.rent;
            transaction::check_fee_payer(&working[0].1, fee, &rent).map_err(rejected)?;
            let relax_rent = self.engine.relax_post_exec_min_balance_check;
            let payer_pre_fee_rent = RentStateInfo::new_pre_exec(
                &rent,
                working[0].1.lamports,
                working[0].1.data.len(),
                working[0].1.owner,
                relax_rent,
            );
            working[0].1.lamports -= fee;
            let payer_post_fee_rent = payer_pre_fee_rent.post_exec_rent_state(
                &rent,
                working[0].1.lamports,
                working[0].1.data.len(),
                working[0].1.owner,
            );
            if let Err(err) = check_rent_state_with_account(
                payer_pre_fee_rent.rent_state(),
                &payer_post_fee_rent,
                &payer_key,
                0,
            ) {
                return Err(FailedTransactionMetadata {
                    err,
                    meta: TransactionMetadata::default(),
                });
            }

            // A program that cannot be loaded fails the transaction after the fee payer was
            // accepted, so the fee is still paid:
            // https://github.com/anza-xyz/agave/blob/v4.3.2/svm/src/account_loader.rs#L606-L616
            for ci in msg.instructions() {
                let program = keys[ci.program_id_index as usize].to_bytes();
                if !is_builtin_program(&program)
                    && !self.engine.programs.contains_key(&program)
                    && !self.engine.is_closed(&program)
                {
                    let err = if self.engine.accounts.contains_key(&program) {
                        ExecError::InvalidProgramForExecution
                    } else {
                        ExecError::ProgramAccountNotFound
                    };
                    if commit {
                        self.record(message_hash);
                        self.commit_failure(payer_key, fee, nonce);
                    }
                    return Err(FailedTransactionMetadata {
                        err,
                        meta: TransactionMetadata { fee, ..Default::default() },
                    });
                }
            }

            // Snapshot pre-exec rent state for every account (fee payer post-fee, all others pre-tx),
            // matching Agave / LiteSVM `pre_rent_state_infos`.
            let pre_rent_states: Vec<RentStateInfo> = working
                .iter()
                .map(|(_, acc)| {
                    RentStateInfo::new_pre_exec(
                        &rent,
                        acc.lamports,
                        acc.data.len(),
                        acc.owner,
                        relax_rent,
                    )
                })
                .collect();

            let compiled_ixs = msg.instructions();
            let cu_budget = self
                .compute_unit_override
                .unwrap_or(budget.compute_unit_limit);
            let heap_size = budget.heap_size.unwrap_or(self.engine.heap_size);
            let old_heap = self.engine.heap_size;
            self.engine.heap_size = heap_size;

            let mut cu_remaining = cu_budget as i64;
            let mut logs = Vec::new();
            let mut return_data = ([0u8; 32], Vec::new());

            // From here on the transaction has executed, whatever its result.
            if commit {
                self.record(message_hash);
            }

            self.engine.started = 0;
            for (index, ci) in compiled_ixs.iter().enumerate() {
                if let Some(at) = instructions_at {
                    let data = &mut working[at].1.data;
                    let end = data.len() - 2;
                    data[end..].copy_from_slice(&(index as u16).to_le_bytes());
                }
                let prog_id = keys[ci.program_id_index as usize].to_bytes();
                let mut ix_accs: Vec<InvokeAccount> = ci
                    .accounts
                    .iter()
                    .map(|&idx| {
                        let i = idx as usize;
                        InvokeAccount {
                            key: keys[i].to_bytes(),
                            is_signer: msg.is_signer(i),
                            is_writable: writable[i],
                            account: working[i].1.clone(),
                        }
                    })
                    .collect();

                let res = if prog_id == ED25519_PROGRAM_ID {
                    // Like on mainnet a bad signature fails the instruction, so the fee is paid.
                    return_data.1.clear();
                    let datas: Vec<&[u8]> = compiled_ixs.iter().map(|ix| &ix.data[..]).collect();
                    self.engine.start_instruction().and_then(|()| {
                        verify_ed25519_precompile(&ci.data, &datas).map_err(ExecError::from_program_return)
                    })
                } else {
                    self.engine.run_instruction(
                        &prog_id,
                        &ci.data,
                        &mut ix_accs,
                        &mut cu_remaining,
                        &mut logs,
                        &mut return_data,
                        1,
                    )
                };

                match res {
                    Ok(()) => {
                        // Deduplicate writeback by unique account index (all duplicate slots in
                        // `ix_accs` are already synchronized by `deserialize_parameters` or
                        // builtin duplicate-merge, so an untouched duplicate can never clobber
                        // an earlier mutated copy).
                        for (pos, &idx) in ci.accounts.iter().enumerate() {
                            if ci.accounts[..pos].contains(&idx) {
                                continue;
                            }
                            let i = idx as usize;
                            let any_writable = ci
                                .accounts
                                .iter()
                                .enumerate()
                                .any(|(p, &k)| k == idx && ix_accs[p].is_writable);
                            if any_writable {
                                working[i].1 = ix_accs[pos].account.clone();
                            }
                        }
                    }
                    Err(err) => {
                        self.engine.heap_size = old_heap;
                        let consumed = (cu_budget as i64 - cu_remaining).max(0) as u64;
                        // Even on failed tx, fee payer pays fee if committed (Agave semantics)
                        if commit {
                            self.commit_failure(payer_key, fee, nonce);
                        }
                        return Err(FailedTransactionMetadata {
                            err,
                            meta: TransactionMetadata {
                                logs,
                                compute_units_consumed: consumed,
                                return_data: ReturnData {
                                    program_id: Address::new_from_array(return_data.0),
                                    data: return_data.1,
                                },
                                fee,
                            },
                        });
                    }
                }
            }

            self.engine.heap_size = old_heap;
            let consumed = (cu_budget as i64 - cu_remaining).max(0) as u64;

            // Agave post-execution rent-state check over every writable account in tx account-index order
            // (exempting the Solana incinerator). On violation, roll back account mutations while
            // preserving fee withdrawal (when `commit`), logs, and compute units consumed.
            for (idx, (key, acc)) in working.iter().enumerate() {
                if !writable[idx] {
                    continue;
                }
                let post_rent = pre_rent_states[idx].post_exec_rent_state(
                    &rent,
                    acc.lamports,
                    acc.data.len(),
                    acc.owner,
                );
                if let Err(err) = check_rent_state_with_account(
                    pre_rent_states[idx].rent_state(),
                    &post_rent,
                    &key.to_bytes(),
                    idx as u8,
                ) {
                    if commit {
                        self.commit_failure(payer_key, fee, nonce);
                    }
                    return Err(FailedTransactionMetadata {
                        err,
                        meta: TransactionMetadata {
                            logs,
                            compute_units_consumed: consumed,
                            return_data: ReturnData {
                                program_id: Address::new_from_array(return_data.0),
                                data: return_data.1,
                            },
                            fee,
                        },
                    });
                }
            }

            let post_accounts: Vec<(Address, Account)> = working
                .iter()
                .map(|(k, a)| (*k, from_runtime_account(a)))
                .collect();

            if commit {
                for (k, acc) in working {
                    // The Instructions sysvar is of this transaction only.
                    if k.to_bytes() == SYSVAR_INSTRUCTIONS_ID {
                        continue;
                    }
                    self.store_account(k.to_bytes(), acc);
                }
            }

            Ok(SimulatedTransactionInfo {
                meta: TransactionMetadata {
                    logs,
                    compute_units_consumed: consumed,
                    return_data: ReturnData {
                        program_id: Address::new_from_array(return_data.0),
                        data: return_data.1,
                    },
                    fee,
                },
                post_accounts,
            })
        }
    }
}

#[cfg(test)]
mod concurrency_tests {
    use super::*;
    use crate::jit::CompiledUnit;
    use crate::sbpf_jit::SbpfCompiledProgram;
    use std::sync::Barrier;

    fn assert_send<T: Send>() {}
    fn assert_send_sync<T: Send + Sync>() {}

    /// Compile-time regression guard ensuring core JIT buffers, compiled programs, and engines
    /// remain `Send + Sync` (or `Send`) identically across `x86_64` and `aarch64`.
    #[test]
    fn compile_time_send_sync_guards() {
        assert_send_sync::<CompiledUnit>();
        assert_send_sync::<JitProgram>();
        assert_send_sync::<SbpfCompiledProgram>();
        assert_send_sync::<SvmEngine>();
        assert_send::<crate::x64::DualMappedLazyArena>();
        #[cfg(feature = "litesvm-compat")]
        assert_send_sync::<compat::LiteSVM>();
        #[cfg(all(target_arch = "x86_64", unix))]
        {
            assert_send_sync::<crate::x64::NativeCodeBuffer>();
            assert_send::<crate::x64::NativeArena>();
            assert_send::<crate::x64::FixedNativeArena>();
            assert_send::<crate::x64::MonotonicLazyArena>();
        }
    }

    /// Verify that bundled SPL Token, Token-2022, and ATA `Arc<JitProgram>` caches are shared
    /// process-wide across threads (zero per-thread mmap/compile duplication) and execute
    /// concurrently without data races or W^X faults in both `OnTheFly` and `Eager` modes.
    #[test]
    fn bundled_programs_shared_and_concurrent_across_threads() {
        for mode in [JitMode::OnTheFly, JitMode::Eager] {
            let main_engine = SvmEngine::new().with_jit_mode(mode);
            let main_token = Arc::clone(&main_engine.programs[&SPL_TOKEN_PROGRAM_ID]);
            let main_t22 = Arc::clone(&main_engine.programs[&SPL_TOKEN_2022_PROGRAM_ID]);
            let main_ata = Arc::clone(&main_engine.programs[&ATA_PROGRAM_ID]);

            // Verify `SvmEngine` can be moved across threads (`Send`).
            let moved = std::thread::spawn(move || {
                assert!(main_engine.programs.contains_key(&SPL_TOKEN_PROGRAM_ID));
                main_engine
            })
            .join()
            .expect("moving SvmEngine across threads must succeed");
            drop(moved);

            let barrier = Arc::new(Barrier::new(8));
            let mut handles = Vec::with_capacity(8);
            for tid in 0..8usize {
                let b = Arc::clone(&barrier);
                let ref_token = Arc::clone(&main_token);
                let ref_t22 = Arc::clone(&main_t22);
                let ref_ata = Arc::clone(&main_ata);
                handles.push(std::thread::spawn(move || {
                    b.wait();
                    let mut eng = SvmEngine::new().with_jit_mode(mode);
                    assert!(Arc::ptr_eq(&eng.programs[&SPL_TOKEN_PROGRAM_ID], &ref_token));
                    assert!(Arc::ptr_eq(&eng.programs[&SPL_TOKEN_2022_PROGRAM_ID], &ref_t22));
                    assert!(Arc::ptr_eq(&eng.programs[&ATA_PROGRAM_ID], &ref_ata));

                    // Execute real mainnet `pinocchio_token_program.so` (`InitializeMint2`)
                    // concurrently across all 8 threads sharing the exact same `Arc<JitProgram>`.
                    let mut mint_key = [0u8; 32];
                    mint_key[0] = (tid + 1) as u8;
                    let authority = [0x42u8; 32];
                    let mut ix_data = Vec::with_capacity(35);
                    ix_data.push(20u8); // InitializeMint2
                    ix_data.push(6u8); // decimals
                    ix_data.extend_from_slice(&authority);
                    ix_data.push(0u8); // no freeze authority

                    for iter in 0..4usize {
                        let mut accounts = vec![InvokeAccount {
                            key: mint_key,
                            is_signer: false,
                            is_writable: true,
                            account: RuntimeAccount {
                                lamports: 1_000_000_000,
                                data: vec![0u8; 82],
                                owner: SPL_TOKEN_PROGRAM_ID,
                                executable: false,
                                rent_epoch: 0,
                            },
                        }];
                        let mut cu = DEFAULT_COMPUTE_BUDGET as i64;
                        let mut logs = Vec::new();
                        let mut return_data = ([0u8; 32], Vec::new());
                        eng.invoke_instruction(
                            &SPL_TOKEN_PROGRAM_ID,
                            &ix_data,
                            &mut accounts,
                            &mut cu,
                            &mut logs,
                            &mut return_data,
                            1,
                        )
                        .unwrap_or_else(|e| {
                            panic!("mode={mode:?} tid={tid} iter={iter} InitializeMint2 failed: {e:?}")
                        });
                        // Mint initialized flag at byte 45 == 1, decimals at byte 44 == 6.
                        assert_eq!(accounts[0].account.data[44], 6);
                        assert_eq!(accounts[0].account.data[45], 1);
                    }
                }));
            }
            for h in handles {
                h.join().expect("worker thread panicked");
            }
        }
    }

    /// Stress-test concurrent cold trace compilation & execution of a single shared
    /// `Arc<JitProgram>` across 8 threads hitting 16 distinct branch targets simultaneously.
    #[test]
    fn jit_program_concurrent_cold_and_warm_branches() {
        fn enc(op: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
            let mut b = [0u8; 8];
            b[0] = op;
            b[1] = (dst & 0x0f) | ((src & 0x0f) << 4);
            b[2..4].copy_from_slice(&off.to_le_bytes());
            b[4..8].copy_from_slice(&imm.to_le_bytes());
            b
        }

        // Program reads 1-byte selector `sel = input[16]` (serialized 0-account input has
        // `ix_data_len` at offset 8 and `ix_data[0]` at offset 16) and dispatches across
        // 16 distinct basic blocks, each computing a unique arithmetic check and returning
        // `0` if `sel == branch_idx` else `1`.
        const N_BRANCHES: usize = 16;
        let mut text = Vec::new();
        // PC 0: r2 = *(u8 *)(r1 + 16)
        text.extend_from_slice(&enc(0x71, 2, 1, 16, 0));
        // PC 1..=N_BRANCHES: if r2 == k -> jump to branch_k (each branch is 3 insns at base + 3*k)
        // Base of branches = 1 + N_BRANCHES + 2 (2 insns for fallback error return).
        let branches_base = 1 + N_BRANCHES + 2;
        for k in 0..N_BRANCHES {
            let cur_pc = 1 + k;
            let target_pc = branches_base + 3 * k;
            let rel_off = (target_pc as isize - (cur_pc as isize + 1)) as i16;
            text.extend_from_slice(&enc(0x15, 2, 0, rel_off, k as i32)); // jeq r2, k, +rel
        }
        // Fallback: return 99
        text.extend_from_slice(&enc(0xb7, 0, 0, 0, 99));
        text.extend_from_slice(&enc(0x95, 0, 0, 0, 0));
        // 16 distinct basic blocks: compute r0 = r2 ^ k (must be 0!), exit.
        for k in 0..N_BRANCHES {
            text.extend_from_slice(&enc(0xbf, 0, 2, 0, 0)); // mov64 r0, r2
            text.extend_from_slice(&enc(0xa7, 0, 0, 0, k as i32)); // xor64 r0, k
            text.extend_from_slice(&enc(0x95, 0, 0, 0, 0)); // exit
        }

        let verified = verify_program(Version::V3, &text, 0).expect("valid sBPF v3 program");
        let prog_id = [0x99u8; 32];

        for mode in [JitMode::OnTheFly, JitMode::Eager] {
            let shared_prog =
                Arc::new(JitProgram::new(verified.clone(), Vec::new(), 0, mode).expect("JIT init"));
            let barrier = Arc::new(Barrier::new(8));
            let mut handles = Vec::with_capacity(8);
            for tid in 0..8usize {
                let p = Arc::clone(&shared_prog);
                let b = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    let mut eng = SvmEngine::new().with_jit_mode(mode);
                    eng.programs.insert(prog_id, p);
                    b.wait();
                    for round in 0..32usize {
                        let sel = ((tid * 5 + round * 3) % N_BRANCHES) as u8;
                        let mut cu = 50_000i64;
                        let mut logs = Vec::new();
                        let mut ret = ([0u8; 32], Vec::new());
                        eng.invoke_instruction(
                            &prog_id,
                            &[sel],
                            &mut [],
                            &mut cu,
                            &mut logs,
                            &mut ret,
                            1,
                        )
                        .unwrap_or_else(|e| {
                            panic!("mode={mode:?} tid={tid} round={round} sel={sel} failed: {e:?}")
                        });
                    }
                }));
            }
            for h in handles {
                h.join().expect("branch worker panicked");
            }
            // Exercise `clear_lazy_cache()` after all threads exit (`active_depth == 0`) and re-run.
            shared_prog.clear_lazy_cache();
            let mut eng = SvmEngine::new().with_jit_mode(mode);
            eng.programs.insert(prog_id, shared_prog);
            let mut cu = 50_000i64;
            let mut logs = Vec::new();
            let mut ret = ([0u8; 32], Vec::new());
            eng.invoke_instruction(&prog_id, &[7u8], &mut [], &mut cu, &mut logs, &mut ret, 1)
                .expect("post-clear re-execution must succeed");
        }
    }
}
