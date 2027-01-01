//! Clean-room differential test suite proving 1-for-1 Agave / `litesvm 0.18.5` parity for:
//! 1. **System Program** (`11111111111111111111111111111111`):
//!    - `CreateAccount`, `Transfer`, `Assign`, `Allocate`, `CreateAccountWithSeed`,
//!      `AllocateWithSeed`, `AssignWithSeed`, `TransferWithSeed`, `CreateAccountAllowPrefund`,
//!      plus truncated/unknown/nonce `InvalidInstructionData` and upfront 150 CU metering.
//! 2. **Classic SPL Token ATA** (`ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL` + `p-token`):
//!    - `Create` (`[0]` & `[]`), `CreateIdempotent` (`[1]`), pre-funded below/exact/above rent,
//!      already-exists, duplicate `funder == wallet`, unsigned funder & read-only funder (`PrivilegeEscalation`).
//! 3. **Token-2022 ATA** (`ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL` + `spl_token_2022.so`):
//!    - `Create` & `CreateIdempotent` verifying `ImmutableOwner` TLV extension bytes, exact
//!      lamports, exact CU, and exact `Program log:` / `Program return:` logs.
//!
//! Every test runs in BOTH `JitMode::OnTheFly` and `JitMode::Eager`, asserting identical:
//! - outcome (`Ok` vs `Err`)
//! - exact `InstructionError` / `SystemError` / `ProgramError` code
//! - exact compute units consumed (on BOTH `Ok` AND `Err`)
//! - exact program logs (`Program log:`, `Program return:`, `Program data:`, `Program consumption:`)
//! - bit-exact account lamports, owner, executable flag, and data bytes.

use lean_svm_jit::builtins::{
    ATA_PROGRAM_ID, COMPUTE_BUDGET_PROGRAM_ID, SPL_TOKEN_2022_PROGRAM_ID, SPL_TOKEN_PROGRAM_ID,
    SYSTEM_PROGRAM_ID,
};
use lean_svm_jit::crypto::{find_program_address, Sha256};
use lean_svm_jit::{BuiltinError, ExecError, JitMode, LiteSVM as JitLiteSVM};
use litesvm::LiteSVM as RefLiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::Message;
use solana_signer::Signer;
use solana_transaction::Transaction;

const MINT_RENT: u64 = 1_461_600;
fn classic_ata_rent() -> u64 {
    RefLiteSVM::new().minimum_balance_for_rent_exemption(165)
}
/// 170 bytes with the ImmutableOwner extension.
fn token22_ata_rent() -> u64 {
    RefLiteSVM::new().minimum_balance_for_rent_exemption(170)
}
const FEE_PER_SIG: u64 = 5_000;

fn sys_pid() -> Address {
    Address::new_from_array(SYSTEM_PROGRAM_ID)
}

fn token_pid() -> Address {
    Address::new_from_array(SPL_TOKEN_PROGRAM_ID)
}

fn token22_pid() -> Address {
    Address::new_from_array(SPL_TOKEN_2022_PROGRAM_ID)
}

fn ata_pid() -> Address {
    Address::new_from_array(ATA_PROGRAM_ID)
}

fn cb_pid() -> Address {
    Address::new_from_array(COMPUTE_BUDGET_PROGRAM_ID)
}

fn derive_with_seed(base: &Address, seed: &str, owner: &Address) -> Address {
    Address::new_from_array(Sha256::hash_slices(&[
        base.as_ref(),
        seed.as_bytes(),
        owner.as_ref(),
    ]))
}

fn derive_ata(wallet: &Address, mint: &Address, token_program: &Address) -> Address {
    let (bytes, _) = find_program_address(
        &[wallet.as_ref(), token_program.as_ref(), mint.as_ref()],
        &ATA_PROGRAM_ID,
    )
    .expect("valid ATA PDA");
    Address::new_from_array(bytes)
}

/// Extract program-emitted log lines (`Program log:`, `Program return:`, `Program data:`,
/// `Program consumption:`, `Program panicked:`) from LiteSVM logs so we assert exact 1:1
/// parity against `lean-svm-jit`'s zero-overhead program log vector.
fn program_logs_only(logs: &[String]) -> Vec<String> {
    logs.iter()
        .filter(|l| {
            l.starts_with("Program log: ")
                || l.starts_with("Program return: ")
                || l.starts_with("Program data: ")
                || l.starts_with("Program consumption: ")
                || l.starts_with("Program panicked: ")
        })
        .cloned()
        .collect()
}

/// Canonical `InstructionError` Debug name corresponding to `ExecError`.
fn expected_ref_err_variant(err: &ExecError) -> String {
    match err {
        ExecError::Custom(c) => format!("Custom({c})"),
        ExecError::InvalidError => "InvalidError".to_string(),
        ExecError::OutOfCompute => "ComputationalBudgetExceeded".to_string(),
        ExecError::PrivilegeEscalation => "PrivilegeEscalation".to_string(),
        ExecError::ModifiedProgramId => "ModifiedProgramId".to_string(),
        ExecError::ExternalAccountLamportSpend => "ExternalAccountLamportSpend".to_string(),
        ExecError::ExternalAccountDataModified => "ExternalAccountDataModified".to_string(),
        ExecError::ReadonlyLamportChange => "ReadonlyLamportChange".to_string(),
        ExecError::ReadonlyDataModified => "ReadonlyDataModified".to_string(),
        ExecError::MissingAccount => "MissingAccount".to_string(),
        ExecError::InsufficientFundsForRent { account_index } => {
            return format!("InsufficientFundsForRent {{ account_index: {account_index} }}");
        }
        ExecError::Builtin(b) => match b {
            BuiltinError::InvalidArgument => "InvalidArgument",
            BuiltinError::InvalidInstructionData => "InvalidInstructionData",
            BuiltinError::InvalidAccountData => "InvalidAccountData",
            BuiltinError::AccountDataTooSmall => "AccountDataTooSmall",
            BuiltinError::InsufficientFunds => "InsufficientFunds",
            BuiltinError::IncorrectProgramId => "IncorrectProgramId",
            BuiltinError::MissingRequiredSignature => "MissingRequiredSignature",
            BuiltinError::AccountAlreadyInitialized => "AccountAlreadyInitialized",
            BuiltinError::UninitializedAccount => "UninitializedAccount",
            BuiltinError::NotEnoughAccountKeys => "NotEnoughAccountKeys",
            BuiltinError::AccountBorrowFailed => "AccountBorrowFailed",
            BuiltinError::MaxSeedLengthExceeded => "MaxSeedLengthExceeded",
            BuiltinError::InvalidSeeds => "InvalidSeeds",
            BuiltinError::BorshIoError => "BorshIoError",
            BuiltinError::AccountNotRentExempt => "AccountNotRentExempt",
            BuiltinError::UnsupportedSysvar => "UnsupportedSysvar",
            BuiltinError::IllegalOwner => "IllegalOwner",
            BuiltinError::MaxAccountsDataAllocationsExceeded => {
                "MaxAccountsDataAllocationsExceeded"
            }
            BuiltinError::InvalidRealloc => "InvalidRealloc",
            BuiltinError::MaxInstructionTraceLengthExceeded => {
                "MaxInstructionTraceLengthExceeded"
            }
            BuiltinError::BuiltinProgramsMustConsumeComputeUnits => {
                "BuiltinProgramsMustConsumeComputeUnits"
            }
            BuiltinError::InvalidAccountOwner => "InvalidAccountOwner",
            BuiltinError::ArithmeticOverflow => "ArithmeticOverflow",
            BuiltinError::Immutable => "Immutable",
            BuiltinError::IncorrectAuthority => "IncorrectAuthority",
        }
        .to_string(),
        other => panic!("unmapped ExecError variant in diff test: {other:?}"),
    }
}

// ---- Instruction builders ----

fn ix_set_cu_limit(limit: u32) -> Instruction {
    let mut data = Vec::with_capacity(5);
    data.push(2); // SetComputeUnitLimit
    data.extend_from_slice(&limit.to_le_bytes());
    Instruction {
        program_id: cb_pid(),
        accounts: vec![],
        data,
    }
}

fn ix_sys_create_account(
    from: Address,
    from_signer: bool,
    from_writable: bool,
    to: Address,
    to_signer: bool,
    to_writable: bool,
    lamports: u64,
    space: u64,
    owner: Address,
) -> Instruction {
    let mut data = Vec::with_capacity(52);
    data.extend_from_slice(&0u32.to_le_bytes());
    data.extend_from_slice(&lamports.to_le_bytes());
    data.extend_from_slice(&space.to_le_bytes());
    data.extend_from_slice(owner.as_ref());
    Instruction {
        program_id: sys_pid(),
        accounts: vec![
            if from_writable {
                AccountMeta::new(from, from_signer)
            } else {
                AccountMeta::new_readonly(from, from_signer)
            },
            if to_writable {
                AccountMeta::new(to, to_signer)
            } else {
                AccountMeta::new_readonly(to, to_signer)
            },
        ],
        data,
    }
}

fn ix_sys_assign(acc: Address, signer: bool, writable: bool, owner: Address) -> Instruction {
    let mut data = Vec::with_capacity(36);
    data.extend_from_slice(&1u32.to_le_bytes());
    data.extend_from_slice(owner.as_ref());
    Instruction {
        program_id: sys_pid(),
        accounts: vec![if writable {
            AccountMeta::new(acc, signer)
        } else {
            AccountMeta::new_readonly(acc, signer)
        }],
        data,
    }
}

fn ix_sys_transfer(
    from: Address,
    from_signer: bool,
    from_writable: bool,
    to: Address,
    to_writable: bool,
    lamports: u64,
) -> Instruction {
    let mut data = Vec::with_capacity(12);
    data.extend_from_slice(&2u32.to_le_bytes());
    data.extend_from_slice(&lamports.to_le_bytes());
    Instruction {
        program_id: sys_pid(),
        accounts: vec![
            if from_writable {
                AccountMeta::new(from, from_signer)
            } else {
                AccountMeta::new_readonly(from, from_signer)
            },
            if to_writable {
                AccountMeta::new(to, false)
            } else {
                AccountMeta::new_readonly(to, false)
            },
        ],
        data,
    }
}

fn ix_sys_create_account_with_seed(
    from: Address,
    to: Address,
    base: Address,
    base_signer: bool,
    include_base_meta: bool,
    seed: &str,
    lamports: u64,
    space: u64,
    owner: Address,
) -> Instruction {
    let mut data = Vec::with_capacity(92 + seed.len());
    data.extend_from_slice(&3u32.to_le_bytes());
    data.extend_from_slice(base.as_ref());
    data.extend_from_slice(&(seed.len() as u64).to_le_bytes());
    data.extend_from_slice(seed.as_bytes());
    data.extend_from_slice(&lamports.to_le_bytes());
    data.extend_from_slice(&space.to_le_bytes());
    data.extend_from_slice(owner.as_ref());
    let mut accounts = vec![AccountMeta::new(from, true), AccountMeta::new(to, false)];
    if include_base_meta {
        accounts.push(AccountMeta::new_readonly(base, base_signer));
    }
    Instruction {
        program_id: sys_pid(),
        accounts,
        data,
    }
}

fn ix_sys_allocate(acc: Address, signer: bool, writable: bool, space: u64) -> Instruction {
    let mut data = Vec::with_capacity(12);
    data.extend_from_slice(&8u32.to_le_bytes());
    data.extend_from_slice(&space.to_le_bytes());
    Instruction {
        program_id: sys_pid(),
        accounts: vec![if writable {
            AccountMeta::new(acc, signer)
        } else {
            AccountMeta::new_readonly(acc, signer)
        }],
        data,
    }
}

fn ix_sys_allocate_with_seed(
    acc: Address,
    acc_writable: bool,
    base: Address,
    base_signer: bool,
    seed: &str,
    space: u64,
    owner: Address,
) -> Instruction {
    let mut data = Vec::with_capacity(84 + seed.len());
    data.extend_from_slice(&9u32.to_le_bytes());
    data.extend_from_slice(base.as_ref());
    data.extend_from_slice(&(seed.len() as u64).to_le_bytes());
    data.extend_from_slice(seed.as_bytes());
    data.extend_from_slice(&space.to_le_bytes());
    data.extend_from_slice(owner.as_ref());
    Instruction {
        program_id: sys_pid(),
        accounts: vec![
            if acc_writable {
                AccountMeta::new(acc, false)
            } else {
                AccountMeta::new_readonly(acc, false)
            },
            AccountMeta::new_readonly(base, base_signer),
        ],
        data,
    }
}

fn ix_sys_assign_with_seed(
    acc: Address,
    acc_writable: bool,
    base: Address,
    base_signer: bool,
    seed: &str,
    owner: Address,
) -> Instruction {
    let mut data = Vec::with_capacity(76 + seed.len());
    data.extend_from_slice(&10u32.to_le_bytes());
    data.extend_from_slice(base.as_ref());
    data.extend_from_slice(&(seed.len() as u64).to_le_bytes());
    data.extend_from_slice(seed.as_bytes());
    data.extend_from_slice(owner.as_ref());
    Instruction {
        program_id: sys_pid(),
        accounts: vec![
            if acc_writable {
                AccountMeta::new(acc, false)
            } else {
                AccountMeta::new_readonly(acc, false)
            },
            AccountMeta::new_readonly(base, base_signer),
        ],
        data,
    }
}

fn ix_sys_transfer_with_seed(
    from: Address,
    from_writable: bool,
    base: Address,
    base_signer: bool,
    to: Address,
    to_writable: bool,
    lamports: u64,
    from_seed: &str,
    from_owner: Address,
) -> Instruction {
    let mut data = Vec::with_capacity(52 + from_seed.len());
    data.extend_from_slice(&11u32.to_le_bytes());
    data.extend_from_slice(&lamports.to_le_bytes());
    data.extend_from_slice(&(from_seed.len() as u64).to_le_bytes());
    data.extend_from_slice(from_seed.as_bytes());
    data.extend_from_slice(from_owner.as_ref());
    Instruction {
        program_id: sys_pid(),
        accounts: vec![
            if from_writable {
                AccountMeta::new(from, false)
            } else {
                AccountMeta::new_readonly(from, false)
            },
            AccountMeta::new_readonly(base, base_signer),
            if to_writable {
                AccountMeta::new(to, false)
            } else {
                AccountMeta::new_readonly(to, false)
            },
        ],
        data,
    }
}

fn ix_sys_create_account_allow_prefund(
    to: Address,
    to_signer: bool,
    from: Option<(Address, bool)>,
    lamports: u64,
    space: u64,
    owner: Address,
) -> Instruction {
    let mut data = Vec::with_capacity(52);
    data.extend_from_slice(&13u32.to_le_bytes());
    data.extend_from_slice(&lamports.to_le_bytes());
    data.extend_from_slice(&space.to_le_bytes());
    data.extend_from_slice(owner.as_ref());
    let mut accounts = vec![AccountMeta::new(to, to_signer)];
    if let Some((f, f_signer)) = from {
        accounts.push(AccountMeta::new(f, f_signer));
    }
    Instruction {
        program_id: sys_pid(),
        accounts,
        data,
    }
}

fn ix_init_mint2(token_program: Address, mint: Address, decimals: u8, mint_auth: Address) -> Instruction {
    let mut data = Vec::with_capacity(35);
    data.push(20); // InitializeMint2
    data.push(decimals);
    data.extend_from_slice(mint_auth.as_ref());
    data.push(0); // no freeze authority
    Instruction {
        program_id: token_program,
        accounts: vec![AccountMeta::new(mint, false)],
        data,
    }
}

fn ix_ata(
    funder: Address,
    funder_signer: bool,
    funder_writable: bool,
    ata: Address,
    wallet: Address,
    mint: Address,
    token_program: Address,
    data: Vec<u8>,
) -> Instruction {
    Instruction {
        program_id: ata_pid(),
        accounts: vec![
            if funder_writable {
                AccountMeta::new(funder, funder_signer)
            } else {
                AccountMeta::new_readonly(funder, funder_signer)
            },
            AccountMeta::new(ata, false),
            AccountMeta::new_readonly(wallet, false),
            AccountMeta::new_readonly(mint, false),
            AccountMeta::new_readonly(sys_pid(), false),
            AccountMeta::new_readonly(token_program, false),
        ],
        data,
    }
}

// ---- Dual-VM Harness ----

struct DualHarness {
    mode: JitMode,
    ref_svm: RefLiteSVM,
    jit_svm: JitLiteSVM,
    payer: Keypair,
}

impl DualHarness {
    fn new(mode: JitMode) -> Self {
        let payer = Keypair::new();
        let mut ref_svm = RefLiteSVM::new();
        let mut jit_svm = JitLiteSVM::new().with_jit_mode(mode);
        jit_svm.engine.set_rent(lean_svm_jit::syscalls::RentData {
            lamports_per_byte_year: ref_svm.minimum_balance_for_rent_exemption(0) / 128, // litesvm's
            ..Default::default()
        });
        ref_svm.airdrop(&payer.pubkey(), 100_000_000_000).unwrap();
        jit_svm.airdrop(&payer.pubkey(), 100_000_000_000).unwrap();
        Self {
            mode,
            ref_svm,
            jit_svm,
            payer,
        }
    }

    fn set_both(&mut self, pk: Address, acc: Account) {
        self.ref_svm.set_account(pk, acc.clone()).unwrap();
        self.jit_svm.set_account(pk, acc).unwrap();
    }

    /// Execute identical transaction on BOTH `litesvm 0.18.5` and `lean-svm-jit`, asserting:
    /// 1. Exact Ok vs Err outcome.
    /// 2. Exact `InstructionError` / `SystemError` / `ProgramError` variant match on Err.
    /// 3. Exact compute units consumed on BOTH Ok AND Err!
    /// 4. Exact program logs (`Program log:`, `Program return:`, `Program data:`, etc.)!
    /// 5. Bit-exact account state (lamports, owner, executable, data) on payer + all watched accounts.
    fn run(
        &mut self,
        label: &str,
        ixs: &[Instruction],
        extra_signers: &[&Keypair],
        watch: &[Address],
    ) -> Result<(u64, Vec<String>), ExecError> {
        let mut signers: Vec<&Keypair> = vec![&self.payer];
        for s in extra_signers {
            if s.pubkey() != self.payer.pubkey() {
                signers.push(s);
            }
        }
        self.ref_svm.expire_blockhash();
        self.jit_svm.expire_blockhash();
        let msg = Message::new(ixs, Some(&self.payer.pubkey()));
        let ref_tx = Transaction::new(&signers, msg.clone(), self.ref_svm.latest_blockhash());
        let jit_tx = Transaction::new(&signers, msg, self.jit_svm.latest_blockhash());

        let r_res = self.ref_svm.send_transaction(ref_tx);
        let j_res = self.jit_svm.send_transaction(jit_tx);

        let tag = format!("[{:?} | {label}]", self.mode);
        let out = match (&r_res, &j_res) {
            (Ok(rm), Ok(jm)) => {
                assert_eq!(
                    jm.compute_units_consumed, rm.compute_units_consumed,
                    "{tag} CU mismatch on Ok: jit={} vs ref={}\nref logs: {:?}\njit logs: {:?}",
                    jm.compute_units_consumed, rm.compute_units_consumed, rm.logs, jm.logs
                );
                let ref_prog_logs = program_logs_only(&rm.logs);
                let jit_prog_logs = program_logs_only(&jm.logs);
                assert_eq!(
                    jit_prog_logs, ref_prog_logs,
                    "{tag} program logs mismatch on Ok!\nref full logs: {:?}\njit logs: {:?}",
                    rm.logs, jm.logs
                );
                Ok((jm.compute_units_consumed, jm.logs.clone()))
            }
            (Err(re), Err(je)) => {
                let ref_err_str = format!("{:?}", re.err);
                let expected = expected_ref_err_variant(&je.err);
                assert!(
                    ref_err_str.contains(&expected),
                    "{tag} error code mismatch!\n  jit: {:?} (expected ref to contain `{expected}`)\n  ref: {ref_err_str}\n  ref logs: {:?}\n  jit logs: {:?}",
                    je.err, re.meta.logs, je.meta.logs
                );
                assert_eq!(
                    je.meta.compute_units_consumed, re.meta.compute_units_consumed,
                    "{tag} CU mismatch on Err({:?}): jit={} vs ref={}\nref logs: {:?}\njit logs: {:?}",
                    je.err, je.meta.compute_units_consumed, re.meta.compute_units_consumed, re.meta.logs, je.meta.logs
                );
                let ref_prog_logs = program_logs_only(&re.meta.logs);
                let jit_prog_logs = program_logs_only(&je.meta.logs);
                assert_eq!(
                    jit_prog_logs, ref_prog_logs,
                    "{tag} program logs mismatch on Err({:?})!\nref full logs: {:?}\njit logs: {:?}",
                    je.err, re.meta.logs, je.meta.logs
                );
                Err(je.err.clone())
            }
            (Ok(rm), Err(je)) => panic!(
                "{tag} DIVERGENCE: ref=Ok(cu={}) vs jit=Err({:?})\nref logs: {:?}\njit logs: {:?}",
                rm.compute_units_consumed, je.err, rm.logs, je.meta.logs
            ),
            (Err(re), Ok(jm)) => panic!(
                "{tag} DIVERGENCE: ref=Err({:?}) vs jit=Ok(cu={})\nref logs: {:?}\njit logs: {:?}",
                re.err, jm.compute_units_consumed, re.meta.logs, jm.logs
            ),
        };

        // Bit-exact account parity on payer + every watched account
        for &pk in std::iter::once(&self.payer.pubkey()).chain(watch.iter()) {
            let norm = |a: Option<Account>| -> Option<(u64, Vec<u8>, Address, bool)> {
                match a {
                    None => None,
                    Some(acc) if acc.lamports == 0 && acc.data.is_empty() && !acc.executable => {
                        None
                    }
                    Some(acc) => Some((acc.lamports, acc.data, acc.owner, acc.executable)),
                }
            };
            let r_acc = norm(self.ref_svm.get_account(&pk));
            let j_acc = norm(self.jit_svm.get_account(&pk));
            assert_eq!(j_acc, r_acc, "{tag} account state mismatch on {pk}");
        }

        out
    }
}

// ============================================================================
// 1. System Program Exhaustive Diff Parity (Eager & OnTheFly)
// ============================================================================

fn run_system_program_diff(mode: JitMode) {
    let mut h = DualHarness::new(mode);
    let payer_pk = h.payer.pubkey();
    let custom_prog = Address::new_from_array([0x55; 32]);

    // ---- 1. CreateAccount ----
    let acc1 = Keypair::new();
    let (cu, _) = h
        .run(
            "CreateAccount/ok",
            &[ix_sys_create_account(
                payer_pk,
                true,
                true,
                acc1.pubkey(),
                true,
                true,
                5_000_000,
                128,
                custom_prog,
            )],
            &[&acc1],
            &[acc1.pubkey()],
        )
        .expect("CreateAccount ok");
    assert_eq!(cu, 150);

    // Already in use (non-zero lamports + data + owner)
    let err = h
        .run(
            "CreateAccount/already_in_use_existing",
            &[ix_sys_create_account(
                payer_pk,
                true,
                true,
                acc1.pubkey(),
                true,
                true,
                5_000_000,
                64,
                custom_prog,
            )],
            &[&acc1],
            &[acc1.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(0));

    // Pre-funded 0-data system account -> AccountAlreadyInUse (Custom(0))
    let prefunded = Keypair::new();
    h.set_both(
        prefunded.pubkey(),
        Account {
            lamports: 1_000_000,
            data: vec![],
            owner: sys_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    let err = h
        .run(
            "CreateAccount/already_in_use_prefunded",
            &[ix_sys_create_account(
                payer_pk,
                true,
                true,
                prefunded.pubkey(),
                true,
                true,
                1_000_000,
                16,
                custom_prog,
            )],
            &[&prefunded],
            &[prefunded.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(0));

    // Overdraft -> SystemError::ResultWithNegativeLamports (Custom(1))
    let rich_to = Keypair::new();
    let err = h
        .run(
            "CreateAccount/overdraft",
            &[ix_sys_create_account(
                payer_pk,
                true,
                true,
                rich_to.pubkey(),
                true,
                true,
                u64::MAX / 2,
                0,
                sys_pid(),
            )],
            &[&rich_to],
            &[rich_to.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(1));

    // > 10 MiB space -> SystemError::InvalidAccountDataLength (Custom(3))
    let huge_to = Keypair::new();
    let err = h
        .run(
            "CreateAccount/space_gt_10mib",
            &[ix_sys_create_account(
                payer_pk,
                true,
                true,
                huge_to.pubkey(),
                true,
                true,
                5_000_000,
                10 * 1024 * 1024 + 1,
                custom_prog,
            )],
            &[&huge_to],
            &[huge_to.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(3));

    // Unsigned `to` -> MissingRequiredSignature
    let unsigned_to = Keypair::new();
    let err = h
        .run(
            "CreateAccount/unsigned_to",
            &[ix_sys_create_account(
                payer_pk,
                true,
                true,
                unsigned_to.pubkey(),
                false,
                true,
                5_000_000,
                16,
                custom_prog,
            )],
            &[],
            &[unsigned_to.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::MissingRequiredSignature));

    // Read-only `to` -> ReadonlyDataModified
    let ro_to = Keypair::new();
    let err = h
        .run(
            "CreateAccount/readonly_to",
            &[ix_sys_create_account(
                payer_pk,
                true,
                true,
                ro_to.pubkey(),
                true,
                false,
                5_000_000,
                16,
                custom_prog,
            )],
            &[&ro_to],
            &[ro_to.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ReadonlyDataModified);

    // Separate funder edge cases on CreateAccount: unsigned, readonly, with data, non-system owner
    let sep_funder = Keypair::new();
    h.set_both(
        sep_funder.pubkey(),
        Account {
            lamports: 10_000_000,
            data: vec![],
            owner: sys_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    let fresh_to = Keypair::new();
    let err = h
        .run(
            "CreateAccount/unsigned_from",
            &[ix_sys_create_account(
                sep_funder.pubkey(),
                false,
                true,
                fresh_to.pubkey(),
                true,
                true,
                1_000_000,
                16,
                custom_prog,
            )],
            &[&fresh_to],
            &[sep_funder.pubkey(), fresh_to.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::MissingRequiredSignature));

    let err = h
        .run(
            "CreateAccount/readonly_from",
            &[ix_sys_create_account(
                sep_funder.pubkey(),
                true,
                false,
                fresh_to.pubkey(),
                true,
                true,
                1_000_000,
                16,
                custom_prog,
            )],
            &[&sep_funder, &fresh_to],
            &[sep_funder.pubkey(), fresh_to.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ReadonlyLamportChange);

    let data_funder = Keypair::new();
    h.set_both(
        data_funder.pubkey(),
        Account {
            lamports: 10_000_000,
            data: vec![7u8; 8],
            owner: sys_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    let err = h
        .run(
            "CreateAccount/from_with_data",
            &[ix_sys_create_account(
                data_funder.pubkey(),
                true,
                true,
                fresh_to.pubkey(),
                true,
                true,
                1_000_000,
                16,
                custom_prog,
            )],
            &[&data_funder, &fresh_to],
            &[data_funder.pubkey(), fresh_to.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::InvalidArgument));

    let ext_funder = Keypair::new();
    h.set_both(
        ext_funder.pubkey(),
        Account {
            lamports: 10_000_000,
            data: vec![],
            owner: custom_prog,
            executable: false,
            rent_epoch: 0,
        },
    );
    let err = h
        .run(
            "CreateAccount/non_system_from",
            &[ix_sys_create_account(
                ext_funder.pubkey(),
                true,
                true,
                fresh_to.pubkey(),
                true,
                true,
                1_000_000,
                16,
                custom_prog,
            )],
            &[&ext_funder, &fresh_to],
            &[ext_funder.pubkey(), fresh_to.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ExternalAccountLamportSpend);

    // ---- 2. Transfer ----
    let dst = Keypair::new();
    let (cu, _) = h
        .run(
            "Transfer/ok",
            &[ix_sys_transfer(payer_pk, true, true, dst.pubkey(), true, 10_000_000)],
            &[],
            &[dst.pubkey()],
        )
        .expect("Transfer ok");
    assert_eq!(cu, 150);

    // Self-transfer (duplicate account)
    let (cu, _) = h
        .run(
            "Transfer/self_transfer",
            &[ix_sys_transfer(payer_pk, true, true, payer_pk, true, 1_000_000)],
            &[],
            &[],
        )
        .expect("self transfer ok");
    assert_eq!(cu, 150);

    // Overdraft -> Custom(1)
    let err = h
        .run(
            "Transfer/overdraft",
            &[ix_sys_transfer(dst.pubkey(), true, true, payer_pk, true, 20_000_000)],
            &[&dst],
            &[dst.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(1));

    // Non-empty data on `from` -> InvalidArgument
    let data_from = Keypair::new();
    h.set_both(
        data_from.pubkey(),
        Account {
            lamports: 10_000_000,
            data: vec![1, 2, 3, 4],
            owner: sys_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    let err = h
        .run(
            "Transfer/from_with_data",
            &[ix_sys_transfer(data_from.pubkey(), true, true, dst.pubkey(), true, 100)],
            &[&data_from],
            &[data_from.pubkey(), dst.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::InvalidArgument));

    // Read-only dest -> ReadonlyLamportChange (both >0 and 0 lamports!)
    let err = h
        .run(
            "Transfer/readonly_dest",
            &[ix_sys_transfer(payer_pk, true, true, dst.pubkey(), false, 1_000)],
            &[],
            &[dst.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ReadonlyLamportChange);

    let err = h
        .run(
            "Transfer/readonly_dest_zero",
            &[ix_sys_transfer(payer_pk, true, true, dst.pubkey(), false, 0)],
            &[],
            &[dst.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ReadonlyLamportChange);

    // Read-only `from` (separate signer) -> ReadonlyLamportChange
    let err = h
        .run(
            "Transfer/readonly_from",
            &[ix_sys_transfer(dst.pubkey(), true, false, payer_pk, true, 1_000)],
            &[&dst],
            &[dst.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ReadonlyLamportChange);

    // Unsigned `from` -> MissingRequiredSignature
    let err = h
        .run(
            "Transfer/unsigned_from",
            &[ix_sys_transfer(dst.pubkey(), false, true, payer_pk, true, 1_000)],
            &[],
            &[dst.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::MissingRequiredSignature));

    // Non-system-owned 0-data `from` -> ExternalAccountLamportSpend on >0, Ok on 0!
    let ext_from = Keypair::new();
    h.set_both(
        ext_from.pubkey(),
        Account {
            lamports: 10_000_000,
            data: vec![],
            owner: custom_prog,
            executable: false,
            rent_epoch: 0,
        },
    );
    let err = h
        .run(
            "Transfer/non_system_owner_gt0",
            &[ix_sys_transfer(ext_from.pubkey(), true, true, dst.pubkey(), true, 1_000)],
            &[&ext_from],
            &[ext_from.pubkey(), dst.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ExternalAccountLamportSpend);

    h.run(
        "Transfer/non_system_owner_zero",
        &[ix_sys_transfer(ext_from.pubkey(), true, true, dst.pubkey(), true, 0)],
        &[&ext_from],
        &[ext_from.pubkey(), dst.pubkey()],
    )
    .expect("0-lamport transfer from non-system owner succeeds in Agave");

    // ---- 3. Assign ----
    let assign_acc = Keypair::new();
    h.set_both(
        assign_acc.pubkey(),
        Account {
            lamports: 5_000_000,
            data: vec![],
            owner: sys_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    // Unsigned assign -> MissingRequiredSignature
    let err = h
        .run(
            "Assign/unsigned",
            &[ix_sys_assign(assign_acc.pubkey(), false, true, custom_prog)],
            &[],
            &[assign_acc.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::MissingRequiredSignature));

    // Read-only assign -> ModifiedProgramId
    let err = h
        .run(
            "Assign/readonly",
            &[ix_sys_assign(assign_acc.pubkey(), true, false, custom_prog)],
            &[&assign_acc],
            &[assign_acc.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ModifiedProgramId);

    // Valid assign
    h.run(
        "Assign/ok",
        &[ix_sys_assign(assign_acc.pubkey(), true, true, custom_prog)],
        &[&assign_acc],
        &[assign_acc.pubkey()],
    )
    .expect("Assign ok");

    // Re-assign to SAME owner (even unsigned + readonly) -> Ok no-op!
    h.run(
        "Assign/same_owner_noop",
        &[ix_sys_assign(assign_acc.pubkey(), false, false, custom_prog)],
        &[],
        &[assign_acc.pubkey()],
    )
    .expect("Assign same owner noop");

    // Re-assign non-system-owned account to different owner -> ModifiedProgramId
    let other_prog = Address::new_from_array([0x66; 32]);
    let err = h
        .run(
            "Assign/non_system_owner",
            &[ix_sys_assign(assign_acc.pubkey(), true, true, other_prog)],
            &[&assign_acc],
            &[assign_acc.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ModifiedProgramId);

    // Assign system account with non-zero data -> ModifiedProgramId
    let err = h
        .run(
            "Assign/non_zero_data",
            &[ix_sys_assign(data_from.pubkey(), true, true, custom_prog)],
            &[&data_from],
            &[data_from.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ModifiedProgramId);

    // ---- 4. Allocate ----
    let alloc_acc = Keypair::new();
    h.set_both(
        alloc_acc.pubkey(),
        Account {
            lamports: 10_000_000,
            data: vec![],
            owner: sys_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    // Unsigned -> MissingRequiredSignature
    let err = h
        .run(
            "Allocate/unsigned",
            &[ix_sys_allocate(alloc_acc.pubkey(), false, true, 64)],
            &[],
            &[alloc_acc.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::MissingRequiredSignature));

    // > 10 MiB -> Custom(3)
    let err = h
        .run(
            "Allocate/gt_10mib",
            &[ix_sys_allocate(alloc_acc.pubkey(), true, true, 10 * 1024 * 1024 + 1)],
            &[&alloc_acc],
            &[alloc_acc.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(3));

    // Read-only -> ReadonlyDataModified
    let err = h
        .run(
            "Allocate/readonly",
            &[ix_sys_allocate(alloc_acc.pubkey(), true, false, 64)],
            &[&alloc_acc],
            &[alloc_acc.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::ReadonlyDataModified);

    // Valid allocate
    h.run(
        "Allocate/ok",
        &[ix_sys_allocate(alloc_acc.pubkey(), true, true, 64)],
        &[&alloc_acc],
        &[alloc_acc.pubkey()],
    )
    .expect("Allocate ok");

    // Re-allocate already-allocated account -> Custom(0) AccountAlreadyInUse
    let err = h
        .run(
            "Allocate/already_in_use",
            &[ix_sys_allocate(alloc_acc.pubkey(), true, true, 128)],
            &[&alloc_acc],
            &[alloc_acc.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(0));

    // Allocate non-system-owned account -> Custom(0) AccountAlreadyInUse
    let err = h
        .run(
            "Allocate/non_system_owner",
            &[ix_sys_allocate(ext_from.pubkey(), true, true, 16)],
            &[&ext_from],
            &[ext_from.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(0));

    // ---- 5. CreateAccountWithSeed ----
    let base_kp = Keypair::new();
    let seed_ok = "vault-seed-1";
    let derived_sys = derive_with_seed(&base_kp.pubkey(), seed_ok, &sys_pid());

    // > 32 byte seed -> Agave maps PubkeyError::MaxSeedLengthExceeded (0) -> Custom(0)!
    let long_seed = "a".repeat(33);
    let err = h
        .run(
            "CreateAccountWithSeed/seed_gt_32",
            &[ix_sys_create_account_with_seed(
                payer_pk,
                derived_sys,
                base_kp.pubkey(),
                true,
                true,
                &long_seed,
                5_000_000,
                0,
                sys_pid(),
            )],
            &[&base_kp],
            &[derived_sys],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(0));

    // Owner ending in `ProgramDerivedAddress` -> Agave maps PubkeyError::IllegalOwner (2) -> Custom(2)!
    let mut pda_marker_owner = [0u8; 32];
    pda_marker_owner[11..32].copy_from_slice(b"ProgramDerivedAddress");
    let err = h
        .run(
            "CreateAccountWithSeed/illegal_owner_pda_marker",
            &[ix_sys_create_account_with_seed(
                payer_pk,
                derived_sys,
                base_kp.pubkey(),
                true,
                true,
                seed_ok,
                5_000_000,
                0,
                Address::new_from_array(pda_marker_owner),
            )],
            &[&base_kp],
            &[derived_sys],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(2));

    // Bad derived address -> SystemError::AddressWithSeedMismatch (Custom(5))
    let wrong_addr = Keypair::new().pubkey();
    let err = h
        .run(
            "CreateAccountWithSeed/bad_derived_addr",
            &[ix_sys_create_account_with_seed(
                payer_pk,
                wrong_addr,
                base_kp.pubkey(),
                true,
                true,
                seed_ok,
                5_000_000,
                0,
                sys_pid(),
            )],
            &[&base_kp],
            &[wrong_addr],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(5));

    // Bad base signer -> MissingRequiredSignature
    let err = h
        .run(
            "CreateAccountWithSeed/bad_base_signer",
            &[ix_sys_create_account_with_seed(
                payer_pk,
                derived_sys,
                base_kp.pubkey(),
                false,
                true,
                seed_ok,
                5_000_000,
                0,
                sys_pid(),
            )],
            &[],
            &[derived_sys],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::MissingRequiredSignature));

    // Valid CreateAccountWithSeed (space=0, owner=system so TransferWithSeed works next!)
    h.run(
        "CreateAccountWithSeed/ok",
        &[ix_sys_create_account_with_seed(
            payer_pk,
            derived_sys,
            base_kp.pubkey(),
            true,
            true,
            seed_ok,
            5_000_000,
            0,
            sys_pid(),
        )],
        &[&base_kp],
        &[derived_sys],
    )
    .expect("CreateAccountWithSeed ok");

    // ---- 6. TransferWithSeed ----
    // Bad base signer -> MissingRequiredSignature
    let err = h
        .run(
            "TransferWithSeed/bad_base_signer",
            &[ix_sys_transfer_with_seed(
                derived_sys,
                true,
                base_kp.pubkey(),
                false,
                dst.pubkey(),
                true,
                1_000_000,
                seed_ok,
                sys_pid(),
            )],
            &[],
            &[derived_sys, dst.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::MissingRequiredSignature));

    // Seed > 32B -> Custom(0)
    let err = h
        .run(
            "TransferWithSeed/seed_gt_32",
            &[ix_sys_transfer_with_seed(
                derived_sys,
                true,
                base_kp.pubkey(),
                true,
                dst.pubkey(),
                true,
                1_000_000,
                &long_seed,
                sys_pid(),
            )],
            &[&base_kp],
            &[derived_sys, dst.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(0));

    // Bad derived address -> Custom(5)
    let err = h
        .run(
            "TransferWithSeed/bad_derived_addr",
            &[ix_sys_transfer_with_seed(
                wrong_addr,
                true,
                base_kp.pubkey(),
                true,
                dst.pubkey(),
                true,
                1_000_000,
                seed_ok,
                sys_pid(),
            )],
            &[&base_kp],
            &[wrong_addr, dst.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(5));

    // Valid TransferWithSeed
    h.run(
        "TransferWithSeed/ok",
        &[ix_sys_transfer_with_seed(
            derived_sys,
            true,
            base_kp.pubkey(),
            true,
            dst.pubkey(),
            true,
            1_000_000,
            seed_ok,
            sys_pid(),
        )],
        &[&base_kp],
        &[derived_sys, dst.pubkey()],
    )
    .expect("TransferWithSeed ok");

    // ---- 7. AllocateWithSeed ----
    let alloc_seed = "alloc-seed";
    let derived_alloc = derive_with_seed(&base_kp.pubkey(), alloc_seed, &custom_prog);
    h.set_both(
        derived_alloc,
        Account {
            lamports: 10_000_000,
            data: vec![],
            owner: sys_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    // Seed > 32B -> Custom(0)
    let err = h
        .run(
            "AllocateWithSeed/seed_gt_32",
            &[ix_sys_allocate_with_seed(
                derived_alloc,
                true,
                base_kp.pubkey(),
                true,
                &long_seed,
                64,
                custom_prog,
            )],
            &[&base_kp],
            &[derived_alloc],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(0));

    // Bad derived address -> Custom(5)
    let err = h
        .run(
            "AllocateWithSeed/bad_derived_addr",
            &[ix_sys_allocate_with_seed(
                wrong_addr,
                true,
                base_kp.pubkey(),
                true,
                alloc_seed,
                64,
                custom_prog,
            )],
            &[&base_kp],
            &[wrong_addr],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(5));

    // Bad base signer -> MissingRequiredSignature
    let err = h
        .run(
            "AllocateWithSeed/bad_base_signer",
            &[ix_sys_allocate_with_seed(
                derived_alloc,
                true,
                base_kp.pubkey(),
                false,
                alloc_seed,
                64,
                custom_prog,
            )],
            &[],
            &[derived_alloc],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::MissingRequiredSignature));

    // Valid AllocateWithSeed (allocates 64 bytes AND assigns to custom_prog!)
    h.run(
        "AllocateWithSeed/ok",
        &[ix_sys_allocate_with_seed(
            derived_alloc,
            true,
            base_kp.pubkey(),
            true,
            alloc_seed,
            64,
            custom_prog,
        )],
        &[&base_kp],
        &[derived_alloc],
    )
    .expect("AllocateWithSeed ok");

    // ---- 8. AssignWithSeed ----
    let assign_seed = "assign-seed";
    let derived_assign = derive_with_seed(&base_kp.pubkey(), assign_seed, &custom_prog);
    h.set_both(
        derived_assign,
        Account {
            lamports: 5_000_000,
            data: vec![],
            owner: sys_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    // Seed > 32B -> Custom(0)
    let err = h
        .run(
            "AssignWithSeed/seed_gt_32",
            &[ix_sys_assign_with_seed(
                derived_assign,
                true,
                base_kp.pubkey(),
                true,
                &long_seed,
                custom_prog,
            )],
            &[&base_kp],
            &[derived_assign],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(0));

    // Bad derived address -> Custom(5)
    let err = h
        .run(
            "AssignWithSeed/bad_derived_addr",
            &[ix_sys_assign_with_seed(
                wrong_addr,
                true,
                base_kp.pubkey(),
                true,
                assign_seed,
                custom_prog,
            )],
            &[&base_kp],
            &[wrong_addr],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Custom(5));

    // Bad base signer -> MissingRequiredSignature
    let err = h
        .run(
            "AssignWithSeed/bad_base_signer",
            &[ix_sys_assign_with_seed(
                derived_assign,
                true,
                base_kp.pubkey(),
                false,
                assign_seed,
                custom_prog,
            )],
            &[],
            &[derived_assign],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::MissingRequiredSignature));

    // Valid AssignWithSeed
    h.run(
        "AssignWithSeed/ok",
        &[ix_sys_assign_with_seed(
            derived_assign,
            true,
            base_kp.pubkey(),
            true,
            assign_seed,
            custom_prog,
        )],
        &[&base_kp],
        &[derived_assign],
    )
    .expect("AssignWithSeed ok");

    // ---- 9. CreateAccountAllowPrefund (SIMD-0312, active in LiteSVM 0.18.5) ----
    let pf_acc = Keypair::new();
    h.set_both(
        pf_acc.pubkey(),
        Account {
            lamports: 1_000_000,
            data: vec![],
            owner: sys_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    h.run(
        "CreateAccountAllowPrefund/ok",
        &[ix_sys_create_account_allow_prefund(
            pf_acc.pubkey(),
            true,
            Some((payer_pk, true)),
            2_000_000,
            32,
            custom_prog,
        )],
        &[&pf_acc],
        &[pf_acc.pubkey()],
    )
    .expect("CreateAccountAllowPrefund ok");

    // ---- 10. InvalidInstructionData (truncated, unknown disc, truncated nonce), MissingAccount, & CU ----
    for (name, bad_data) in [
        ("empty", vec![]),
        ("short_disc", vec![0, 1, 2]),
        ("unknown_disc_99", 99u32.to_le_bytes().to_vec()),
        ("truncated_create", 0u32.to_le_bytes().to_vec()),
        ("truncated_transfer", 2u32.to_le_bytes().to_vec()),
        ("truncated_withdraw_nonce", 5u32.to_le_bytes().to_vec()),
        ("truncated_init_nonce", 6u32.to_le_bytes().to_vec()),
        ("truncated_auth_nonce", 7u32.to_le_bytes().to_vec()),
    ] {
        let err = h
            .run(
                &format!("System/InvalidInstructionData/{name}"),
                &[Instruction {
                    program_id: sys_pid(),
                    accounts: vec![AccountMeta::new(payer_pk, true)],
                    data: bad_data,
                }],
                &[],
                &[],
            )
            .unwrap_err();
        assert_eq!(err, ExecError::Builtin(BuiltinError::InvalidInstructionData));
    }

    // MissingAccount
    let err = h
        .run(
            "Transfer/missing_account",
            &[Instruction {
                program_id: sys_pid(),
                accounts: vec![AccountMeta::new(payer_pk, true)],
                data: {
                    let mut d = 2u32.to_le_bytes().to_vec();
                    d.extend_from_slice(&100u64.to_le_bytes());
                    d
                },
            }],
            &[],
            &[],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::MissingAccount);

    // OutOfCompute when CU limit < 150 (after ComputeBudget 150 CU, total limit 200 leaves 50 < 150!)
    let err = h
        .run(
            "System/out_of_compute",
            &[
                ix_set_cu_limit(200),
                ix_sys_transfer(payer_pk, true, true, dst.pubkey(), true, 100),
            ],
            &[],
            &[dst.pubkey()],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::OutOfCompute);
}

// ============================================================================
// 2. Classic SPL Token ATA Diff Parity (Eager & OnTheFly)
// ============================================================================

fn run_classic_ata_diff(mode: JitMode) {
    let mut h = DualHarness::new(mode);
    let payer_pk = h.payer.pubkey();

    // Initialize SPL Token mint
    let mint = Keypair::new();
    h.set_both(
        mint.pubkey(),
        Account {
            lamports: MINT_RENT,
            data: vec![0u8; 82],
            owner: token_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    h.run(
        "ClassicATA/setup_mint",
        &[ix_init_mint2(token_pid(), mint.pubkey(), 6, payer_pk)],
        &[],
        &[mint.pubkey()],
    )
    .expect("init mint");

    // 1. Fresh Create (data = [0]): exact 165B, the rent of 165B, exact CU & logs!
    let w1 = Keypair::new().pubkey();
    let ata1 = derive_ata(&w1, &mint.pubkey(), &token_pid());
    let (cu, logs) = h
        .run(
            "ClassicATA/Create_fresh",
            &[ix_ata(payer_pk, true, true, ata1, w1, mint.pubkey(), token_pid(), vec![0])],
            &[],
            &[ata1],
        )
        .expect("Create fresh ATA");
    let acc1 = h.jit_svm.get_account(&ata1).unwrap();
    assert_eq!(acc1.data.len(), 165);
    assert_eq!(acc1.lamports, classic_ata_rent());
    assert_eq!(acc1.owner, token_pid());
    assert!(logs.iter().any(|l| l == "Program log: Create"), "expected Create log: {logs:?}");
    println!("  [{mode:?}] ClassicATA/Create fresh: cu={cu}, lamports={}, bytes={}", acc1.lamports, acc1.data.len());

    // 2. Create on already-existing ATA -> fails identically!
    h.run(
        "ClassicATA/Create_already_exists",
        &[ix_ata(payer_pk, true, true, ata1, w1, mint.pubkey(), token_pid(), vec![0])],
        &[],
        &[ata1],
    )
    .unwrap_err();

    // 3. CreateIdempotent on already-existing ATA -> succeeds idempotently (exact CU & logs!)
    h.run(
        "ClassicATA/CreateIdempotent_existing",
        &[ix_ata(payer_pk, true, true, ata1, w1, mint.pubkey(), token_pid(), vec![1])],
        &[],
        &[ata1],
    )
    .expect("CreateIdempotent existing");

    // 4. Legacy empty data = [] (Create)
    let w_empty = Keypair::new().pubkey();
    let ata_empty = derive_ata(&w_empty, &mint.pubkey(), &token_pid());
    h.run(
        "ClassicATA/Create_empty_data",
        &[ix_ata(
            payer_pk,
            true,
            true,
            ata_empty,
            w_empty,
            mint.pubkey(),
            token_pid(),
            vec![],
        )],
        &[],
        &[ata_empty],
    )
    .expect("Create empty data");
    assert_eq!(h.jit_svm.get_account(&ata_empty).unwrap().lamports, classic_ata_rent());

    // 5. CreateIdempotent on fresh ATA
    let w_idem = Keypair::new().pubkey();
    let ata_idem = derive_ata(&w_idem, &mint.pubkey(), &token_pid());
    let (_, idem_logs) = h
        .run(
            "ClassicATA/CreateIdempotent_fresh",
            &[ix_ata(
                payer_pk,
                true,
                true,
                ata_idem,
                w_idem,
                mint.pubkey(),
                token_pid(),
                vec![1],
            )],
            &[],
            &[ata_idem],
        )
        .expect("CreateIdempotent fresh");
    assert!(
        idem_logs.iter().any(|l| l == "Program log: CreateIdempotent"),
        "expected CreateIdempotent log: {idem_logs:?}"
    );
    assert_eq!(h.jit_svm.get_account(&ata_idem).unwrap().lamports, classic_ata_rent());

    // 6. Pre-funded ATA: below rent, exact rent, above rent!
    for (label, prefund, expected_final) in [
        ("below_rent", 500_000u64, classic_ata_rent()),
        ("exact_rent", classic_ata_rent(), classic_ata_rent()),
        ("above_rent", classic_ata_rent() + 2_000_000, classic_ata_rent() + 2_000_000),
    ] {
        let w = Keypair::new().pubkey();
        let ata = derive_ata(&w, &mint.pubkey(), &token_pid());
        h.set_both(
            ata,
            Account {
                lamports: prefund,
                data: vec![],
                owner: sys_pid(),
                executable: false,
                rent_epoch: 0,
            },
        );
        h.run(
            &format!("ClassicATA/Create_prefunded_{label}"),
            &[ix_ata(payer_pk, true, true, ata, w, mint.pubkey(), token_pid(), vec![0])],
            &[],
            &[ata],
        )
        .expect("prefunded Create ok");
        let acc = h.jit_svm.get_account(&ata).unwrap();
        assert_eq!(acc.lamports, expected_final);
        assert_eq!(acc.data.len(), 165);
        assert_eq!(acc.owner, token_pid());
    }

    // 7. Duplicate account `funder == wallet`
    let ata_self = derive_ata(&payer_pk, &mint.pubkey(), &token_pid());
    let payer_before = h.jit_svm.get_account(&payer_pk).unwrap().lamports;
    h.run(
        "ClassicATA/Create_dup_funder_eq_wallet",
        &[ix_ata(
            payer_pk,
            true,
            true,
            ata_self,
            payer_pk,
            mint.pubkey(),
            token_pid(),
            vec![0],
        )],
        &[],
        &[ata_self],
    )
    .expect("dup funder==wallet Create ok");
    assert_eq!(
        h.jit_svm.get_account(&payer_pk).unwrap().lamports,
        payer_before - FEE_PER_SIG - classic_ata_rent()
    );

    // 8. Unsigned funder -> PrivilegeEscalation!
    let other_funder = Keypair::new();
    h.set_both(
        other_funder.pubkey(),
        Account {
            lamports: 10_000_000,
            data: vec![],
            owner: sys_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    let w_unsig = Keypair::new().pubkey();
    let ata_unsig = derive_ata(&w_unsig, &mint.pubkey(), &token_pid());
    let err = h
        .run(
            "ClassicATA/Create_unsigned_funder",
            &[ix_ata(
                other_funder.pubkey(),
                false,
                true,
                ata_unsig,
                w_unsig,
                mint.pubkey(),
                token_pid(),
                vec![0],
            )],
            &[],
            &[other_funder.pubkey(), ata_unsig],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::PrivilegeEscalation);

    // 9. Read-only signer funder -> PrivilegeEscalation!
    let err = h
        .run(
            "ClassicATA/Create_readonly_funder",
            &[ix_ata(
                other_funder.pubkey(),
                true,
                false,
                ata_unsig,
                w_unsig,
                mint.pubkey(),
                token_pid(),
                vec![0],
            )],
            &[&other_funder],
            &[other_funder.pubkey(), ata_unsig],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::PrivilegeEscalation);
}

// ============================================================================
// 3. Token-2022 ATA Diff Parity (with ImmutableOwner Extension!)
// ============================================================================

fn run_token2022_ata_diff(mode: JitMode) {
    let mut h = DualHarness::new(mode);
    let payer_pk = h.payer.pubkey();

    // Initialize Token-2022 mint
    let mint = Keypair::new();
    h.set_both(
        mint.pubkey(),
        Account {
            lamports: MINT_RENT,
            data: vec![0u8; 82],
            owner: token22_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    h.run(
        "Token2022ATA/setup_mint",
        &[ix_init_mint2(token22_pid(), mint.pubkey(), 9, payer_pk)],
        &[],
        &[mint.pubkey()],
    )
    .expect("init Token-2022 mint");

    // 1. Fresh Token-2022 ATA `Create`: verifies 170B (165B + AccountType(2) + ImmutableOwner TLV),
    //    the rent of 170B, exact CU, and exact `Program return:` + `Program log:`!
    let w1 = Keypair::new().pubkey();
    let ata1 = derive_ata(&w1, &mint.pubkey(), &token22_pid());
    let (cu, logs) = h
        .run(
            "Token2022ATA/Create_fresh",
            &[ix_ata(
                payer_pk,
                true,
                true,
                ata1,
                w1,
                mint.pubkey(),
                token22_pid(),
                vec![0],
            )],
            &[],
            &[ata1],
        )
        .expect("Create Token-2022 ATA");
    let acc1 = h.jit_svm.get_account(&ata1).unwrap();
    assert_eq!(acc1.owner, token22_pid());
    assert_eq!(acc1.lamports, token22_ata_rent());
    assert_eq!(acc1.data.len(), 170);
    // Token-2022 TLV footer: byte 165 = AccountType::Account (2),
    // bytes 166..168 = ExtensionType::ImmutableOwner (7u16 LE), bytes 168..170 = length (0u16 LE)
    assert_eq!(acc1.data[165], 2, "AccountType::Account");
    assert_eq!(&acc1.data[166..170], &[7, 0, 0, 0], "ImmutableOwner TLV");
    assert!(
        logs.iter().any(|l| l.starts_with("Program return: TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb ")),
        "expected Token-2022 Program return log for GetAccountDataSize: {logs:?}"
    );
    assert!(
        logs.iter().any(|l| l == "Program log: Instruction: InitializeImmutableOwner"),
        "expected InitializeImmutableOwner log: {logs:?}"
    );
    println!(
        "  [{mode:?}] Token2022ATA/Create fresh: cu={cu}, lamports={}, bytes={}, TLV={:?}",
        acc1.lamports,
        acc1.data.len(),
        &acc1.data[165..170]
    );

    // 2. Token-2022 ATA `Create` when already exists -> fails identically!
    h.run(
        "Token2022ATA/Create_already_exists",
        &[ix_ata(
            payer_pk,
            true,
            true,
            ata1,
            w1,
            mint.pubkey(),
            token22_pid(),
            vec![0],
        )],
        &[],
        &[ata1],
    )
    .unwrap_err();

    // 3. Token-2022 ATA `CreateIdempotent` on existing ATA -> succeeds identically!
    h.run(
        "Token2022ATA/CreateIdempotent_existing",
        &[ix_ata(
            payer_pk,
            true,
            true,
            ata1,
            w1,
            mint.pubkey(),
            token22_pid(),
            vec![1],
        )],
        &[],
        &[ata1],
    )
    .expect("CreateIdempotent existing Token-2022 ATA");

    // 4. Token-2022 ATA `CreateIdempotent` on fresh ATA -> creates 170B ImmutableOwner ATA!
    let w2 = Keypair::new().pubkey();
    let ata2 = derive_ata(&w2, &mint.pubkey(), &token22_pid());
    h.run(
        "Token2022ATA/CreateIdempotent_fresh",
        &[ix_ata(
            payer_pk,
            true,
            true,
            ata2,
            w2,
            mint.pubkey(),
            token22_pid(),
            vec![1],
        )],
        &[],
        &[ata2],
    )
    .expect("CreateIdempotent fresh Token-2022 ATA");
    let acc2 = h.jit_svm.get_account(&ata2).unwrap();
    assert_eq!(acc2.data.len(), 170);
    assert_eq!(acc2.lamports, token22_ata_rent());
    assert_eq!(&acc2.data[165..170], &[2, 7, 0, 0, 0]);

    // 5. Pre-funded Token-2022 ATA (below / exact / above rent)
    for (label, prefund, expected_final) in [
        ("below_rent", 400_000u64, token22_ata_rent()),
        ("exact_rent", token22_ata_rent(), token22_ata_rent()),
        ("above_rent", token22_ata_rent() + 500_000, token22_ata_rent() + 500_000),
    ] {
        let w = Keypair::new().pubkey();
        let ata = derive_ata(&w, &mint.pubkey(), &token22_pid());
        h.set_both(
            ata,
            Account {
                lamports: prefund,
                data: vec![],
                owner: sys_pid(),
                executable: false,
                rent_epoch: 0,
            },
        );
        h.run(
            &format!("Token2022ATA/Create_prefunded_{label}"),
            &[ix_ata(
                payer_pk,
                true,
                true,
                ata,
                w,
                mint.pubkey(),
                token22_pid(),
                vec![0],
            )],
            &[],
            &[ata],
        )
        .expect("prefunded Token-2022 Create ok");
        let acc = h.jit_svm.get_account(&ata).unwrap();
        assert_eq!(acc.lamports, expected_final);
        assert_eq!(acc.data.len(), 170);
        assert_eq!(&acc.data[165..170], &[2, 7, 0, 0, 0]);
    }

    // 6. Unsigned & read-only funder on Token-2022 ATA -> PrivilegeEscalation!
    let other_funder = Keypair::new();
    h.set_both(
        other_funder.pubkey(),
        Account {
            lamports: 10_000_000,
            data: vec![],
            owner: sys_pid(),
            executable: false,
            rent_epoch: 0,
        },
    );
    let w3 = Keypair::new().pubkey();
    let ata3 = derive_ata(&w3, &mint.pubkey(), &token22_pid());
    let err = h
        .run(
            "Token2022ATA/Create_unsigned_funder",
            &[ix_ata(
                other_funder.pubkey(),
                false,
                true,
                ata3,
                w3,
                mint.pubkey(),
                token22_pid(),
                vec![0],
            )],
            &[],
            &[other_funder.pubkey(), ata3],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::PrivilegeEscalation);

    let err = h
        .run(
            "Token2022ATA/Create_readonly_funder",
            &[ix_ata(
                other_funder.pubkey(),
                true,
                false,
                ata3,
                w3,
                mint.pubkey(),
                token22_pid(),
                vec![0],
            )],
            &[&other_funder],
            &[other_funder.pubkey(), ata3],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::PrivilegeEscalation);

    // 7. Invalid instruction byte -> InvalidInstructionData
    let err = h
        .run(
            "Token2022ATA/invalid_ix_byte",
            &[ix_ata(
                payer_pk,
                true,
                true,
                ata3,
                w3,
                mint.pubkey(),
                token22_pid(),
                vec![99],
            )],
            &[],
            &[ata3],
        )
        .unwrap_err();
    assert_eq!(err, ExecError::Builtin(BuiltinError::InvalidInstructionData));

    // 8. Duplicate `funder == wallet` on Token-2022 ATA
    let ata_self22 = derive_ata(&payer_pk, &mint.pubkey(), &token22_pid());
    let payer_before = h.jit_svm.get_account(&payer_pk).unwrap().lamports;
    h.run(
        "Token2022ATA/Create_dup_funder_eq_wallet",
        &[ix_ata(
            payer_pk,
            true,
            true,
            ata_self22,
            payer_pk,
            mint.pubkey(),
            token22_pid(),
            vec![0],
        )],
        &[],
        &[ata_self22],
    )
    .expect("dup funder==wallet Token-2022 ATA ok");
    assert_eq!(
        h.jit_svm.get_account(&payer_pk).unwrap().lamports,
        payer_before - FEE_PER_SIG - token22_ata_rent()
    );
}

#[test]
fn system_program_litesvm_diff_eager_and_onthefly() {
    for mode in [JitMode::OnTheFly, JitMode::Eager] {
        run_system_program_diff(mode);
        println!("[SYSTEM DIFF ({mode:?})] ALL System Program scenarios 100% EXACT MATCH vs litesvm 0.18.5!");
    }
}

#[test]
fn classic_spl_token_ata_litesvm_diff_eager_and_onthefly() {
    for mode in [JitMode::OnTheFly, JitMode::Eager] {
        run_classic_ata_diff(mode);
        println!("[CLASSIC ATA DIFF ({mode:?})] ALL Classic SPL Token ATA scenarios 100% EXACT MATCH vs litesvm 0.18.5!");
    }
}

#[test]
fn token_2022_ata_litesvm_diff_eager_and_onthefly() {
    for mode in [JitMode::OnTheFly, JitMode::Eager] {
        run_token2022_ata_diff(mode);
        println!("[TOKEN-2022 ATA DIFF ({mode:?})] ALL Token-2022 ATA (ImmutableOwner) scenarios 100% EXACT MATCH vs litesvm 0.18.5!");
    }
}
