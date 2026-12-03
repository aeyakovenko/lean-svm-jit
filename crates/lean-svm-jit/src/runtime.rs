//! Core zero-dependency Solana SVM execution engine (`SvmEngine`) and drop-in
//! `LiteSVM` API wrapper (`#[cfg(feature = "litesvm-compat")]`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use crate::builtins::{
    execute_builtin_checked, is_builtin_program, ATA_PROGRAM_ELF, ATA_PROGRAM_ID, BPF_LOADER_UPGRADEABLE_ID,
    BUILTIN_COMPUTE_UNITS, COMPUTE_BUDGET_PROGRAM_ID,
    INCINERATOR_ID, PINOCCHIO_TOKEN_PROGRAM_ELF, SPL_TOKEN_2022_PROGRAM_ELF,
    SPL_TOKEN_2022_PROGRAM_ID, SPL_TOKEN_PROGRAM_ID, SYSTEM_PROGRAM_ID, SYSVAR_CLOCK_ID,
    SYSVAR_RENT_ID,
};
use crate::crypto::Sha256;
use crate::jit::{ExitCode, JitContext, JitMode, JitProgram, JitRegion};
use crate::memory::{
    deserialize_parameters, serialize_parameters_into, InvokeAccount, RuntimeAccount,
    MAX_CALL_DEPTH, MM_HEAP_START, MM_INPUT_START, MM_STACK_START, STACK_FRAME_SIZE,
};
use crate::sbpf::{parse_elf, verify_loaded_elf, verify_program, VerifyError, Version};
use crate::syscalls::{syscall_trampoline, ClockData, RentData, SyscallState};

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

/// Instruction execution error (maps cleanly to Solana `TransactionError` / `InstructionError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecError {
    ProgramNotFound,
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
    RuntimeViolation(&'static str),
    InsufficientFundsForFee,
    InsufficientFundsForRent { account_index: u8 },
    BlockhashNotFound,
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

/// Cached compiled real mainnet Associated Token Account program (`spl_associated_token_account.so`)
/// instances keyed by `JitMode`.
fn bundled_ata_program(mode: JitMode) -> Arc<JitProgram> {
    static ATA_ONTHEFLY: OnceLock<Arc<JitProgram>> = OnceLock::new();
    static ATA_EAGER: OnceLock<Arc<JitProgram>> = OnceLock::new();
    let slot = match mode {
        JitMode::OnTheFly => &ATA_ONTHEFLY,
        JitMode::Eager => &ATA_EAGER,
    };
    slot.get_or_init(|| {
        let elf = parse_elf(ATA_PROGRAM_ELF)
            .expect("bundled spl_associated_token_account.so must be valid ELF");
        let verified = verify_loaded_elf(&elf)
            .expect("bundled spl_associated_token_account.so must pass sBPF verification");
        let jit_prog = JitProgram::new(verified, elf.rodata, elf.rodata_vaddr, mode)
            .expect("bundled spl_associated_token_account.so must JIT-compile cleanly");
        Arc::new(jit_prog)
    })
    .clone()
}

/// Base58 (Bitcoin alphabet) of a 32-byte key, as `Pubkey`'s `Display`.
fn base58(bytes: &[u8; 32]) -> String {
    const ALPHABET: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    let mut digits: Vec<u8> = Vec::with_capacity(44);
    for &byte in bytes {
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
    let zeros = bytes.iter().take_while(|b| **b == 0).count();
    let mut out = String::with_capacity(zeros + digits.len());
    out.extend(std::iter::repeat('1').take(zeros));
    out.extend(digits.iter().rev().map(|d| ALPHABET[*d as usize] as char));
    out
}

/// Standard base64 with padding (`BASE64_STANDARD`).
fn base64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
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
    custom_spl_token: bool,
    custom_spl_token_2022: bool,
    custom_ata: bool,
    stack_pool: Vec<Vec<u8>>,
    heap_pool: Vec<Vec<u8>>,
    input_pool: Vec<Vec<u8>>,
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
            custom_spl_token: false,
            custom_spl_token_2022: false,
            custom_ata: false,
            stack_pool: Vec::new(),
            heap_pool: Vec::new(),
            input_pool: Vec::new(),
        };
        engine.blockhash = Sha256::hash_slices(&[b"lean-svm-jit-genesis-blockhash"]);
        engine.sync_sysvar_accounts();
        engine.install_bundled_spl_token(engine.jit_mode);
        engine.install_bundled_spl_token_2022(engine.jit_mode);
        engine.install_bundled_ata(engine.jit_mode);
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
                self.programs.insert(ATA_PROGRAM_ID, bundled_ata_program(mode));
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
                owner: [0u8; 32],
                executable: false,
                rent_epoch: 0,
            },
        );
        self.accounts.insert(
            SYSVAR_RENT_ID,
            RuntimeAccount {
                lamports: 1,
                data: self.rent.to_bytes().to_vec(),
                owner: [0u8; 32],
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

    pub fn warp_to_slot(&mut self, slot: u64) {
        self.clock.slot = slot;
        self.sync_sysvar_accounts();
    }

    /// Deploy a compiled sBPF `.so` ELF program under `program_id`.
    /// Verifies the ELF & bytecode statically; compiles eagerly or lazily according to `self.jit_mode`.
    pub fn add_program_bytes(&mut self, program_id: [u8; 32], elf_bytes: &[u8]) -> Result<(), ExecError> {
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
        }
        self.programs.insert(program_id, Arc::new(jit_prog));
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

    /// Execute a single raw instruction (top-level or CPI).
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
            // Agave consumes a builtin's compute units before it runs, so failures consume them too.
            *cu_remaining -= BUILTIN_COMPUTE_UNITS as i64;
            if *cu_remaining < 0 {
                return Err(ExecError::OutOfCompute);
            }
            execute_builtin_checked(program_id, accounts, ix_data)?;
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
            return Ok(());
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
        let pooled_in = self.input_pool.pop().unwrap_or_default();
        let mut ser = serialize_parameters_into(pooled_in, program_id, accounts, ix_data);

        // Allocate stack & heap regions
        let frame_mult = if jit_prog.verified.version.stack_frame_gaps() {
            2
        } else {
            1
        };
        let stack_bytes = MAX_CALL_DEPTH * STACK_FRAME_SIZE * frame_mult;
        let mut stack_buf = match self.stack_pool.pop() {
            Some(mut buf) if buf.len() == stack_bytes => {
                buf.fill(0);
                buf
            }
            _ => vec![0u8; stack_bytes],
        };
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
        // Initial frame pointer `r10`: top of first frame (`MM_STACK_START + STACK_FRAME_SIZE`)
        ctx.regs[10] = if jit_prog.verified.version.manual_stack_frame_bump() {
            MM_STACK_START + stack_bytes as u64
        } else {
            MM_STACK_START + STACK_FRAME_SIZE as u64
        };

        ctx.regions = [
            JitRegion {
                vaddr: MM_STACK_START,
                len: stack_buf.len() as u64,
                host_ptr: stack_buf.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_INPUT_START,
                len: ser.buffer.len() as u64,
                host_ptr: ser.buffer.as_mut_ptr() as u64,
                writable: 1,
            },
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

        let clock = self.clock;
        let rent = self.rent;

        let mut cpi_exec_err: Option<ExecError> = None;
        let mut cpi_closure = |callee_pid: &[u8; 32],
                               callee_data: &[u8],
                               cpi_metas: &[([u8; 32], bool, bool)],
                               pda_signers: &[[u8; 32]],
                               caller_accs: &mut [InvokeAccount],
                               cu_rem: &mut i64,
                               cpi_logs: &mut Vec<String>,
                               cpi_ret: &mut ([u8; 32], Vec<u8>),
                               next_height: usize|
         -> Result<(), u64> {
            // Assemble callee accounts from caller accounts with privilege checks
            let mut callee_accs = Vec::with_capacity(cpi_metas.len());
            let mut back_map: Vec<Option<usize>> = Vec::with_capacity(cpi_metas.len());

            for &(pk, req_signer, req_writable) in cpi_metas {
                if let Some(pos) = caller_accs.iter().position(|a| a.key == pk) {
                    let caller_any_signer = caller_accs.iter().any(|a| a.key == pk && a.is_signer);
                    let caller_any_writable = caller_accs.iter().any(|a| a.key == pk && a.is_writable);
                    let is_pda_signer = pda_signers.contains(&pk);
                    let eff_signer = caller_any_signer || is_pda_signer;
                    if (req_signer && !eff_signer) || (req_writable && !caller_any_writable) {
                        // Agave aborts the caller with InstructionError::PrivilegeEscalation.
                        cpi_exec_err = Some(ExecError::RuntimeViolation("PrivilegeEscalation"));
                        return Err(1);
                    }
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: req_signer,
                        is_writable: req_writable,
                        account: caller_accs[pos].account.clone(),
                    });
                    back_map.push(Some(pos));
                } else {
                    // Check if it's a read-only program or sysvar in `self.accounts`
                    let acc = self.accounts.get(&pk).cloned().unwrap_or_default();
                    if req_signer || req_writable {
                        return Err(8);
                    }
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: false,
                        is_writable: false,
                        account: acc,
                    });
                    back_map.push(None);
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

            let res = self.invoke_instruction(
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
                    for (i, mapped) in back_map.iter().enumerate() {
                        if mapped.is_some() {
                            let pk = callee_accs[i].key;
                            if callee_accs[..i].iter().any(|prev| prev.key == pk) {
                                continue;
                            }
                            let any_writable =
                                callee_accs.iter().any(|a| a.key == pk && a.is_writable);
                            if any_writable {
                                for ca in caller_accs.iter_mut() {
                                    if ca.key == pk {
                                        ca.account = callee_accs[i].account.clone();
                                    }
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
            logs,
            return_data,
            caller_accounts: accounts,
            ser_input: &mut ser,
            cpi_cb: &mut cpi_closure,
            custom_error: None,
            heap_pos: 0,
        };
        ctx.user_data = &mut syscall_state as *mut SyscallState<'_> as *mut std::ffi::c_void;

        let exit_res = unsafe { jit_prog.run(&mut ctx, syscall_trampoline) };
        *cu_remaining = ctx.cu_remaining;

        let custom_err = syscall_state.custom_error;
        drop(syscall_state);
        self.stack_pool.push(stack_buf);
        self.heap_pool.push(heap_buf);

        let exit_code = match exit_res {
            Ok(ec) => ec,
            Err(trap) => {
                self.input_pool.push(ser.buffer);
                return Err(ExecError::HardwareTrap(trap));
            }
        };
        // Like Agave (program-runtime vm.rs), log non-empty return data after every program run,
        // successful or not, under the program that just ran.
        if !return_data.1.is_empty() {
            logs.push(format!("Program return: {} {}", base58(program_id), base64(&return_data.1)));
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
                *cu_remaining = 0;
                Err(ExecError::AccessViolation)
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

    /// Parse ComputeBudget instructions in a transaction to get its effective CU limit & heap size.
    pub fn parse_compute_budget_ixs(&self, ixs: &[(&[u8; 32], &[u8])]) -> (u64, usize) {
        let mut cu_limit = self.compute_budget;
        let mut heap = self.heap_size;
        for &(pid, data) in ixs {
            if *pid == COMPUTE_BUDGET_PROGRAM_ID && !data.is_empty() {
                match data[0] {
                    // RequestHeapFrame (u32 LE)
                    1 if data.len() >= 5 => {
                        let req = u32::from_le_bytes(data[1..5].try_into().unwrap()) as usize;
                        if req >= 32 * 1024 && req <= 256 * 1024 && req % 1024 == 0 {
                            heap = req;
                        }
                    }
                    // SetComputeUnitLimit (u32 LE)
                    2 if data.len() >= 5 => {
                        let req = u32::from_le_bytes(data[1..5].try_into().unwrap()) as u64;
                        cu_limit = req.min(MAX_COMPUTE_BUDGET);
                    }
                    _ => {}
                }
            }
        }
        (cu_limit, heap)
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
            }
        }

        pub fn with_jit_mode(mut self, mode: JitMode) -> Self {
            self.engine.set_jit_mode(mode);
            self
        }

        pub fn with_compute_budget(mut self, max_cu: u64) -> Self {
            self.engine.compute_budget = max_cu;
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
            self.engine
                .accounts
                .insert(pubkey.to_bytes(), to_runtime_account(account));
            Ok(())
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
            let msg = &tx.message;
            let keys: &[Address] = msg.static_account_keys();
            let num_sigs = tx.signatures.len() as u64;
            let fee = num_sigs.max(1) * DEFAULT_FEE_PER_SIG;

            // Fee payer is account 0
            if keys.is_empty() {
                return Err(FailedTransactionMetadata {
                    err: ExecError::RuntimeViolation("empty account keys"),
                    meta: TransactionMetadata::default(),
                });
            }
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

            if working[0].1.lamports < fee {
                return Err(FailedTransactionMetadata {
                    err: ExecError::InsufficientFundsForFee,
                    meta: TransactionMetadata::default(),
                });
            }
            let rent = self.engine.rent;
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
            let ix_slices: Vec<([u8; 32], &[u8])> = compiled_ixs
                .iter()
                .map(|ci| (keys[ci.program_id_index as usize].to_bytes(), ci.data.as_slice()))
                .collect();
            let ix_ref_slices: Vec<(&[u8; 32], &[u8])> =
                ix_slices.iter().map(|(p, d)| (p, *d)).collect();
            let (cu_budget, heap_size) = self.engine.parse_compute_budget_ixs(&ix_ref_slices);
            let old_heap = self.engine.heap_size;
            self.engine.heap_size = heap_size;

            let mut cu_remaining = cu_budget as i64;
            let mut logs = Vec::new();
            let mut return_data = ([0u8; 32], Vec::new());

            for ci in compiled_ixs {
                let prog_id = keys[ci.program_id_index as usize].to_bytes();
                let mut ix_accs: Vec<InvokeAccount> = ci
                    .accounts
                    .iter()
                    .map(|&idx| {
                        let i = idx as usize;
                        InvokeAccount {
                            key: keys[i].to_bytes(),
                            is_signer: msg.is_signer(i),
                            is_writable: msg.is_maybe_writable_with_reserved_addresses(
                                i,
                                None::<&std::collections::HashSet<Address>>,
                            ),
                            account: working[i].1.clone(),
                        }
                    })
                    .collect();

                let res = self.engine.invoke_instruction(
                    &prog_id,
                    &ci.data,
                    &mut ix_accs,
                    &mut cu_remaining,
                    &mut logs,
                    &mut return_data,
                    1,
                );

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
                            if let Some(payer) = self.engine.accounts.get_mut(&payer_key) {
                                payer.lamports = payer.lamports.saturating_sub(fee);
                            }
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
                let is_writable = msg.is_maybe_writable_with_reserved_addresses(
                    idx,
                    None::<&std::collections::HashSet<Address>>,
                );
                if !is_writable {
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
                        if let Some(payer) = self.engine.accounts.get_mut(&payer_key) {
                            payer.lamports = payer.lamports.saturating_sub(fee);
                        }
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
                    if acc.lamports == 0 && acc.data.is_empty() && !acc.executable {
                        self.engine.accounts.remove(&k.to_bytes());
                    } else {
                        self.engine.accounts.insert(k.to_bytes(), acc);
                    }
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
