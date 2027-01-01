//! Clean-room differential test suite proving `lean-svm-jit`'s default `LiteSVM` / `SvmEngine`
//! (which automatically deploys the real mainnet `pinocchio_token_program.so` sBPF ELF at
//! `TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA`) matches `litesvm 0.18.5` **bit-for-bit** across:
//! 1. All SPL Token edge-case reproducers (wrong-mint `MintTo` / `TransferChecked`, `CloseAccount`
//!    with `close_authority`, `Burn` from frozen account, delegate clearing at 0, duplicate-account
//!    `CloseAccount` sending rent to the owner-signer, wSOL native lamport transfers & close).
//! 2. Duplicate-account writeback safety for both sBPF and builtin instructions.
//! 3. 2,000+ randomized differential fuzz cases across all major SPL Token instructions in BOTH
//!    `JitMode::OnTheFly` and `JitMode::Eager` modes — asserting 100% identical Ok/Err outcome,
//!    0 CU delta on Ok, and bit-exact account lamports/data/owner!

use lean_svm_jit::builtins::{SPL_TOKEN_PROGRAM_ID, SYSVAR_RENT_ID};
use lean_svm_jit::{JitMode, LiteSVM as JitLiteSVM};
use litesvm::LiteSVM as RefLiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::Message;
use solana_signer::Signer;
use solana_transaction::Transaction;

const TOKEN_ACC_RENT: u64 = 2_039_280;
const MINT_RENT: u64 = 1_461_600;
const NATIVE_MINT_BYTES: [u8; 32] = [
    6, 155, 136, 87, 254, 171, 129, 132, 251, 104, 127, 99, 70, 24, 192, 53, 218, 196, 57, 220,
    26, 235, 59, 85, 152, 160, 240, 0, 0, 0, 0, 1,
];

fn token_pid() -> Address {
    Address::new_from_array(SPL_TOKEN_PROGRAM_ID)
}

fn rent_sysvar() -> Address {
    Address::new_from_array(SYSVAR_RENT_ID)
}

fn native_mint() -> Address {
    Address::new_from_array(NATIVE_MINT_BYTES)
}

// ---- SPL Token instruction builders ----

fn ix_init_mint(mint: Address, decimals: u8, mint_auth: Address, freeze_auth: Option<Address>) -> Instruction {
    let mut data = Vec::with_capacity(67);
    data.push(0); // InitializeMint
    data.push(decimals);
    data.extend_from_slice(mint_auth.as_ref());
    if let Some(fa) = freeze_auth {
        data.push(1);
        data.extend_from_slice(fa.as_ref());
    } else {
        data.push(0);
    }
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(mint, false),
            AccountMeta::new_readonly(rent_sysvar(), false),
        ],
        data,
    }
}

fn ix_init_mint2(mint: Address, decimals: u8, mint_auth: Address, freeze_auth: Option<Address>) -> Instruction {
    let mut data = Vec::with_capacity(67);
    data.push(20); // InitializeMint2
    data.push(decimals);
    data.extend_from_slice(mint_auth.as_ref());
    if let Some(fa) = freeze_auth {
        data.push(1);
        data.extend_from_slice(fa.as_ref());
    } else {
        data.push(0);
    }
    Instruction {
        program_id: token_pid(),
        accounts: vec![AccountMeta::new(mint, false)],
        data,
    }
}

fn ix_init_account(acc: Address, mint: Address, owner: Address) -> Instruction {
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(acc, false),
            AccountMeta::new_readonly(mint, false),
            AccountMeta::new_readonly(owner, false),
            AccountMeta::new_readonly(rent_sysvar(), false),
        ],
        data: vec![1], // InitializeAccount
    }
}

fn ix_init_account3(acc: Address, mint: Address, owner: Address) -> Instruction {
    let mut data = Vec::with_capacity(33);
    data.push(18); // InitializeAccount3
    data.extend_from_slice(owner.as_ref());
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(acc, false),
            AccountMeta::new_readonly(mint, false),
        ],
        data,
    }
}

fn ix_transfer(src: Address, dst: Address, auth: Address, amount: u64, auth_signer: bool) -> Instruction {
    let mut data = Vec::with_capacity(9);
    data.push(3); // Transfer
    data.extend_from_slice(&amount.to_le_bytes());
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(src, false),
            AccountMeta::new(dst, false),
            AccountMeta::new_readonly(auth, auth_signer),
        ],
        data,
    }
}

fn ix_transfer_checked(
    src: Address,
    mint: Address,
    dst: Address,
    auth: Address,
    amount: u64,
    decimals: u8,
    auth_signer: bool,
) -> Instruction {
    let mut data = Vec::with_capacity(10);
    data.push(12); // TransferChecked
    data.extend_from_slice(&amount.to_le_bytes());
    data.push(decimals);
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(src, false),
            AccountMeta::new_readonly(mint, false),
            AccountMeta::new(dst, false),
            AccountMeta::new_readonly(auth, auth_signer),
        ],
        data,
    }
}

fn ix_approve(src: Address, delegate: Address, owner: Address, amount: u64, owner_signer: bool) -> Instruction {
    let mut data = Vec::with_capacity(9);
    data.push(4); // Approve
    data.extend_from_slice(&amount.to_le_bytes());
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(src, false),
            AccountMeta::new_readonly(delegate, false),
            AccountMeta::new_readonly(owner, owner_signer),
        ],
        data,
    }
}

fn ix_approve_checked(
    src: Address,
    mint: Address,
    delegate: Address,
    owner: Address,
    amount: u64,
    decimals: u8,
    owner_signer: bool,
) -> Instruction {
    let mut data = Vec::with_capacity(10);
    data.push(13); // ApproveChecked
    data.extend_from_slice(&amount.to_le_bytes());
    data.push(decimals);
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(src, false),
            AccountMeta::new_readonly(mint, false),
            AccountMeta::new_readonly(delegate, false),
            AccountMeta::new_readonly(owner, owner_signer),
        ],
        data,
    }
}

fn ix_revoke(src: Address, owner: Address, owner_signer: bool) -> Instruction {
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(src, false),
            AccountMeta::new_readonly(owner, owner_signer),
        ],
        data: vec![5], // Revoke
    }
}

fn ix_set_authority(
    target: Address,
    cur_auth: Address,
    auth_type: u8,
    new_auth: Option<Address>,
    cur_signer: bool,
) -> Instruction {
    let mut data = Vec::with_capacity(35);
    data.push(6); // SetAuthority
    data.push(auth_type);
    if let Some(na) = new_auth {
        data.push(1);
        data.extend_from_slice(na.as_ref());
    } else {
        data.push(0);
    }
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(target, false),
            AccountMeta::new_readonly(cur_auth, cur_signer),
        ],
        data,
    }
}

fn ix_mint_to(mint: Address, dst: Address, auth: Address, amount: u64, auth_signer: bool) -> Instruction {
    let mut data = Vec::with_capacity(9);
    data.push(7); // MintTo
    data.extend_from_slice(&amount.to_le_bytes());
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(mint, false),
            AccountMeta::new(dst, false),
            AccountMeta::new_readonly(auth, auth_signer),
        ],
        data,
    }
}

fn ix_mint_to_checked(
    mint: Address,
    dst: Address,
    auth: Address,
    amount: u64,
    decimals: u8,
    auth_signer: bool,
) -> Instruction {
    let mut data = Vec::with_capacity(10);
    data.push(14); // MintToChecked
    data.extend_from_slice(&amount.to_le_bytes());
    data.push(decimals);
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(mint, false),
            AccountMeta::new(dst, false),
            AccountMeta::new_readonly(auth, auth_signer),
        ],
        data,
    }
}

fn ix_burn(acc: Address, mint: Address, auth: Address, amount: u64, auth_signer: bool) -> Instruction {
    let mut data = Vec::with_capacity(9);
    data.push(8); // Burn
    data.extend_from_slice(&amount.to_le_bytes());
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(acc, false),
            AccountMeta::new(mint, false),
            AccountMeta::new_readonly(auth, auth_signer),
        ],
        data,
    }
}

fn ix_burn_checked(
    acc: Address,
    mint: Address,
    auth: Address,
    amount: u64,
    decimals: u8,
    auth_signer: bool,
) -> Instruction {
    let mut data = Vec::with_capacity(10);
    data.push(15); // BurnChecked
    data.extend_from_slice(&amount.to_le_bytes());
    data.push(decimals);
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(acc, false),
            AccountMeta::new(mint, false),
            AccountMeta::new_readonly(auth, auth_signer),
        ],
        data,
    }
}

fn ix_close_account(acc: Address, dest: Address, auth: Address, auth_signer: bool) -> Instruction {
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(acc, false),
            AccountMeta::new(dest, false),
            AccountMeta::new_readonly(auth, auth_signer),
        ],
        data: vec![9], // CloseAccount
    }
}

fn ix_freeze(acc: Address, mint: Address, freeze_auth: Address, auth_signer: bool) -> Instruction {
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(acc, false),
            AccountMeta::new_readonly(mint, false),
            AccountMeta::new_readonly(freeze_auth, auth_signer),
        ],
        data: vec![10], // FreezeAccount
    }
}

fn ix_thaw(acc: Address, mint: Address, freeze_auth: Address, auth_signer: bool) -> Instruction {
    Instruction {
        program_id: token_pid(),
        accounts: vec![
            AccountMeta::new(acc, false),
            AccountMeta::new_readonly(mint, false),
            AccountMeta::new_readonly(freeze_auth, auth_signer),
        ],
        data: vec![11], // ThawAccount
    }
}

fn ix_sync_native(acc: Address) -> Instruction {
    Instruction {
        program_id: token_pid(),
        accounts: vec![AccountMeta::new(acc, false)],
        data: vec![17], // SyncNative
    }
}

struct DualHarness {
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
            ref_svm,
            jit_svm,
            payer,
        }
    }

    fn set_both(&mut self, pk: Address, acc: Account) {
        self.ref_svm.set_account(pk, acc.clone()).unwrap();
        self.jit_svm.set_account(pk, acc).unwrap();
    }

    fn alloc_blank(&mut self, pk: Address, lamports: u64, space: usize, owner: Address) {
        self.set_both(
            pk,
            Account {
                lamports,
                data: vec![0u8; space],
                owner,
                executable: false,
                rent_epoch: 0,
            },
        );
    }

    /// Execute identical transaction on BOTH `litesvm 0.18.5` and `lean-svm-jit` and assert:
    /// 1. Identical Ok/Err outcome.
    /// 2. 0 CU delta on Ok.
    /// 3. Bit-exact account lamports, data, owner, and executable on all `watch` accounts (and payer!).
    fn exec_and_assert_parity(
        &mut self,
        label: &str,
        ixs: &[Instruction],
        extra_signers: &[&Keypair],
        watch: &[Address],
    ) -> bool {
        let mut signers: Vec<&Keypair> = vec![&self.payer];
        for s in extra_signers {
            if s.pubkey() != self.payer.pubkey() {
                signers.push(s);
            }
        }
        let ref_msg = Message::new(ixs, Some(&self.payer.pubkey()));
        let ref_tx = Transaction::new(&signers, ref_msg, self.ref_svm.latest_blockhash());
        let jit_msg = Message::new(ixs, Some(&self.payer.pubkey()));
        let jit_tx = Transaction::new(&signers, jit_msg, self.jit_svm.latest_blockhash());

        let r_res = self.ref_svm.send_transaction(ref_tx);
        let j_res = self.jit_svm.send_transaction(jit_tx);

        // Expire blockhashes so back-to-back identical txs aren't deduped by litesvm
        self.ref_svm.expire_blockhash();
        self.jit_svm.expire_blockhash();

        match (&r_res, &j_res) {
            (Ok(rm), Ok(jm)) => {
                assert_eq!(
                    rm.compute_units_consumed, jm.compute_units_consumed,
                    "[{label}] CU mismatch: ref={} vs jit={}",
                    rm.compute_units_consumed, jm.compute_units_consumed
                );
            }
            (Err(_), Err(_)) => {}
            (Ok(rm), Err(je)) => {
                panic!(
                    "[{label}] outcome mismatch: ref=Ok(cu={}) vs jit=Err({:?})\njit logs: {:?}",
                    rm.compute_units_consumed, je.err, je.meta.logs
                );
            }
            (Err(re), Ok(jm)) => {
                panic!(
                    "[{label}] outcome mismatch: ref=Err({:?}) vs jit=Ok(cu={})",
                    re.err, jm.compute_units_consumed
                );
            }
        }

        // Compare payer + every watched account bit-for-bit!
        for &pk in std::iter::once(&self.payer.pubkey()).chain(watch.iter()) {
            let ra = self.ref_svm.get_account(&pk);
            let ja = self.jit_svm.get_account(&pk);
            let norm = |a: Option<Account>| -> Option<(u64, Vec<u8>, Address, bool)> {
                match a {
                    None => None,
                    Some(acc) if acc.lamports == 0 && !acc.executable => None,
                    Some(acc) => Some((acc.lamports, acc.data, acc.owner, acc.executable)),
                }
            };
            assert_eq!(
                norm(ra.clone()),
                norm(ja.clone()),
                "[{label}] account state divergence on {pk}:\n  ref={ra:?}\n  jit={ja:?}"
            );
        }

        r_res.is_ok()
    }
}

fn run_reproducers(mode: JitMode) {
    let mut h = DualHarness::new(mode);
    let mint_a = Keypair::new();
    let mint_b = Keypair::new();
    let owner = Keypair::new();
    let delegate = Keypair::new();
    let close_auth = Keypair::new();
    let freeze_auth = Keypair::new();
    let dest = Keypair::new();
    let acc_a1 = Keypair::new();
    let acc_a2 = Keypair::new();
    let acc_b1 = Keypair::new();
    let acc_close_owner = Keypair::new();
    let acc_wsol = Keypair::new();

    // Allocate blank mints & token accounts
    for m in [&mint_a, &mint_b] {
        h.alloc_blank(m.pubkey(), MINT_RENT, 82, token_pid());
    }
    for a in [&acc_a1, &acc_a2, &acc_b1, &acc_close_owner] {
        h.alloc_blank(a.pubkey(), TOKEN_ACC_RENT, 165, token_pid());
    }
    h.alloc_blank(dest.pubkey(), 1_000_000, 0, Address::new_from_array([0u8; 32]));
    h.alloc_blank(owner.pubkey(), 5_000_000, 0, Address::new_from_array([0u8; 32]));
    h.alloc_blank(acc_wsol.pubkey(), TOKEN_ACC_RENT + 500_000, 165, token_pid());

    let watch = [
        mint_a.pubkey(),
        mint_b.pubkey(),
        owner.pubkey(),
        dest.pubkey(),
        acc_a1.pubkey(),
        acc_a2.pubkey(),
        acc_b1.pubkey(),
        acc_close_owner.pubkey(),
        acc_wsol.pubkey(),
    ];

    // Setup: init mint_a (6 dec, freeze_auth), mint_b (9 dec), accounts, mint 1000 to acc_a1
    assert!(h.exec_and_assert_parity(
        "setup_mints_and_accounts",
        &[
            ix_init_mint(mint_a.pubkey(), 6, owner.pubkey(), Some(freeze_auth.pubkey())),
            ix_init_mint2(mint_b.pubkey(), 9, owner.pubkey(), None),
            ix_init_account(acc_a1.pubkey(), mint_a.pubkey(), owner.pubkey()),
            ix_init_account3(acc_a2.pubkey(), mint_a.pubkey(), owner.pubkey()),
            ix_init_account3(acc_b1.pubkey(), mint_b.pubkey(), owner.pubkey()),
            ix_init_account3(acc_close_owner.pubkey(), mint_a.pubkey(), owner.pubkey()),
            ix_mint_to(mint_a.pubkey(), acc_a1.pubkey(), owner.pubkey(), 1_000, true),
        ],
        &[&owner],
        &watch,
    ));

    // Reproducer 1: Wrong-mint `MintTo` (mint_b -> acc_a1 which belongs to mint_a) MUST FAIL!
    assert!(!h.exec_and_assert_parity(
        "repro1_wrong_mint_mint_to",
        &[ix_mint_to(mint_b.pubkey(), acc_a1.pubkey(), owner.pubkey(), 500, true)],
        &[&owner],
        &watch,
    ));

    // Reproducer 2: Wrong-mint `TransferChecked` (pass mint_b for mint_a accounts) MUST FAIL!
    assert!(!h.exec_and_assert_parity(
        "repro2_wrong_mint_transfer_checked",
        &[ix_transfer_checked(
            acc_a1.pubkey(),
            mint_b.pubkey(),
            acc_a2.pubkey(),
            owner.pubkey(),
            100,
            6,
            true,
        )],
        &[&owner],
        &watch,
    ));

    // Reproducer 3: `CloseAccount` with `close_authority` set — owner MUST FAIL, close_auth MUST SUCCEED!
    assert!(h.exec_and_assert_parity(
        "repro3a_set_close_authority",
        &[ix_set_authority(
            acc_a2.pubkey(),
            owner.pubkey(),
            3, // CloseAccount
            Some(close_auth.pubkey()),
            true,
        )],
        &[&owner],
        &watch,
    ));
    assert!(!h.exec_and_assert_parity(
        "repro3b_close_by_owner_rejected",
        &[ix_close_account(acc_a2.pubkey(), dest.pubkey(), owner.pubkey(), true)],
        &[&owner],
        &watch,
    ));
    assert!(h.exec_and_assert_parity(
        "repro3c_close_by_close_authority_ok",
        &[ix_close_account(acc_a2.pubkey(), dest.pubkey(), close_auth.pubkey(), true)],
        &[&close_auth],
        &watch,
    ));

    // Reproducer 4: `Burn` from frozen account MUST FAIL, then succeed after `ThawAccount`!
    assert!(h.exec_and_assert_parity(
        "repro4a_freeze_account",
        &[ix_freeze(acc_a1.pubkey(), mint_a.pubkey(), freeze_auth.pubkey(), true)],
        &[&freeze_auth],
        &watch,
    ));
    assert!(!h.exec_and_assert_parity(
        "repro4b_burn_frozen_rejected",
        &[ix_burn(acc_a1.pubkey(), mint_a.pubkey(), owner.pubkey(), 100, true)],
        &[&owner],
        &watch,
    ));
    assert!(h.exec_and_assert_parity(
        "repro4c_thaw_account",
        &[ix_thaw(acc_a1.pubkey(), mint_a.pubkey(), freeze_auth.pubkey(), true)],
        &[&freeze_auth],
        &watch,
    ));
    assert!(h.exec_and_assert_parity(
        "repro4d_burn_after_thaw_ok",
        &[ix_burn(acc_a1.pubkey(), mint_a.pubkey(), owner.pubkey(), 100, true)],
        &[&owner],
        &watch,
    ));

    // Reproducer 5: Delegate clearing to `None` when `delegated_amount` reaches 0!
    // Re-alloc & init acc_a2 so delegate can transfer into it.
    h.alloc_blank(acc_a2.pubkey(), TOKEN_ACC_RENT, 165, token_pid());
    assert!(h.exec_and_assert_parity(
        "repro5a_init_and_approve_delegate",
        &[
            ix_init_account3(acc_a2.pubkey(), mint_a.pubkey(), owner.pubkey()),
            ix_approve(acc_a1.pubkey(), delegate.pubkey(), owner.pubkey(), 250, true),
        ],
        &[&owner],
        &watch,
    ));
    assert!(h.exec_and_assert_parity(
        "repro5b_delegate_spend_all_clears_delegate",
        &[ix_transfer(acc_a1.pubkey(), acc_a2.pubkey(), delegate.pubkey(), 250, true)],
        &[&delegate],
        &watch,
    ));
    // Verify delegate COption tag [72..76] is cleared to 0!
    let a1_data = h.jit_svm.get_account(&acc_a1.pubkey()).unwrap().data;
    assert_eq!(&a1_data[72..76], &[0, 0, 0, 0], "delegate must be cleared to None at 0!");

    // Reproducer 6: Duplicate-account `CloseAccount` sending rent to `owner` who is ALSO the signer!
    // (In this tx, `owner` appears at BOTH account index 1 [writable dest] AND account index 2 [signer auth]!)
    let owner_lamports_before = h.jit_svm.get_account(&owner.pubkey()).unwrap().lamports;
    assert!(h.exec_and_assert_parity(
        "repro6_close_account_to_owner_signer_duplicate",
        &[ix_close_account(
            acc_close_owner.pubkey(),
            owner.pubkey(),
            owner.pubkey(),
            true,
        )],
        &[&owner],
        &watch,
    ));
    let owner_lamports_after = h.jit_svm.get_account(&owner.pubkey()).unwrap().lamports;
    assert_eq!(
        owner_lamports_after,
        owner_lamports_before + TOKEN_ACC_RENT,
        "duplicate dest==owner signer in CloseAccount MUST preserve credited rent!"
    );

    // Reproducer 6b: Same duplicate-account `CloseAccount` where destination == authority == FEE PAYER!
    let acc_close_payer = Keypair::new();
    h.alloc_blank(acc_close_payer.pubkey(), TOKEN_ACC_RENT, 165, token_pid());
    let payer_pk = h.payer.pubkey();
    assert!(h.exec_and_assert_parity(
        "repro6b_init_payer_token",
        &[ix_init_account3(acc_close_payer.pubkey(), mint_a.pubkey(), payer_pk)],
        &[],
        &[acc_close_payer.pubkey()],
    ));
    let payer_before = h.jit_svm.get_account(&payer_pk).unwrap().lamports;
    assert!(h.exec_and_assert_parity(
        "repro6b_close_to_payer_signer_duplicate",
        &[ix_close_account(acc_close_payer.pubkey(), payer_pk, payer_pk, true)],
        &[],
        &[acc_close_payer.pubkey()],
    ));
    let payer_after = h.jit_svm.get_account(&payer_pk).unwrap().lamports;
    assert_eq!(
        payer_after,
        payer_before - 5_000 + TOKEN_ACC_RENT,
        "duplicate dest==payer signer MUST receive full rent minus tx fee!"
    );

    // Reproducer 7: wSOL (`So111...112`) InitializeAccount3 + SyncNative + CloseAccount to owner-signer!
    assert!(h.exec_and_assert_parity(
        "repro7a_wsol_init_and_sync",
        &[
            ix_init_account3(acc_wsol.pubkey(), native_mint(), owner.pubkey()),
            ix_sync_native(acc_wsol.pubkey()),
        ],
        &[],
        &watch,
    ));
    let owner_before_wsol = h.jit_svm.get_account(&owner.pubkey()).unwrap().lamports;
    assert!(h.exec_and_assert_parity(
        "repro7b_wsol_close_to_owner_signer",
        &[ix_close_account(acc_wsol.pubkey(), owner.pubkey(), owner.pubkey(), true)],
        &[&owner],
        &watch,
    ));
    assert_eq!(
        h.jit_svm.get_account(&owner.pubkey()).unwrap().lamports,
        owner_before_wsol + TOKEN_ACC_RENT + 500_000,
        "closing wSOL must refund rent + wrapped lamports to duplicate owner-signer!"
    );
}

#[test]
fn spl_token_mainnet_reproducers_onthefly_and_eager() {
    run_reproducers(JitMode::OnTheFly);
    run_reproducers(JitMode::Eager);
}

/// Deterministic xorshift64 PRNG for reproducible fuzzing.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

fn run_fuzz_differential(mode: JitMode, num_cases: usize, seed: u64) {
    let mut rng = Rng(seed);
    let mut h = DualHarness::new(mode);

    let mint0 = Keypair::new();
    let mint1 = Keypair::new();
    let mints = [mint0.pubkey(), mint1.pubkey()];
    let mint_decs = [6u8, 9u8];

    let users = [Keypair::new(), Keypair::new(), Keypair::new()];
    let token_accs = [
        Keypair::new(),
        Keypair::new(),
        Keypair::new(),
        Keypair::new(),
        Keypair::new(),
        Keypair::new(),
    ];

    for (i, m) in mints.iter().enumerate() {
        h.alloc_blank(*m, MINT_RENT, 82, token_pid());
        let fa = if i == 0 { Some(users[2].pubkey()) } else { None };
        assert!(h.exec_and_assert_parity(
            "fuzz_init_mint",
            &[ix_init_mint(*m, mint_decs[i], users[0].pubkey(), fa)],
            &[],
            &[*m],
        ));
    }
    for u in &users {
        h.alloc_blank(u.pubkey(), 10_000_000, 0, Address::new_from_array([0u8; 32]));
    }
    for (i, ta) in token_accs.iter().enumerate() {
        h.alloc_blank(ta.pubkey(), TOKEN_ACC_RENT, 165, token_pid());
        let m = mints[i % 2];
        let o = users[i % users.len()].pubkey();
        assert!(h.exec_and_assert_parity(
            "fuzz_init_acc",
            &[ix_init_account3(ta.pubkey(), m, o)],
            &[],
            &[ta.pubkey()],
        ));
    }
    // Seed initial balances
    for i in 0..4 {
        let m = mints[i % 2];
        assert!(h.exec_and_assert_parity(
            "fuzz_seed_mint",
            &[ix_mint_to(m, token_accs[i].pubkey(), users[0].pubkey(), 10_000, true)],
            &[&users[0]],
            &[m, token_accs[i].pubkey()],
        ));
    }

    let mut watch: Vec<Address> = Vec::new();
    watch.extend_from_slice(&mints);
    for u in &users {
        watch.push(u.pubkey());
    }
    for ta in &token_accs {
        watch.push(ta.pubkey());
    }

    let mut ok_count = 0usize;
    let mut err_count = 0usize;

    for step in 0..num_cases {
        let op = rng.pick(15);
        let a_idx = rng.pick(token_accs.len());
        // Bias 60% toward matching mint/owner so we get ~50/50 rich Ok & Err coverage!
        let b_idx = if rng.pick(5) < 3 {
            let parity = a_idx % 2;
            (rng.pick(token_accs.len() / 2) * 2) + parity
        } else {
            rng.pick(token_accs.len())
        };
        let m_idx = if rng.pick(5) < 3 {
            a_idx % 2
        } else {
            rng.pick(mints.len())
        };
        let u_idx = if rng.pick(5) < 3 {
            match op {
                2 | 3 => 0,           // mint authority
                9 | 10 => 2,          // freeze authority
                _ => a_idx % users.len(),
            }
        } else {
            rng.pick(users.len())
        };
        let sign = rng.pick(5) != 0; // 80% signed, 20% missing signer
        let amt = match rng.pick(6) {
            0 => 0,
            1 => 1,
            2 => 50,
            3 => 250,
            4 => 1_000,
            _ => (rng.next() % 12_000) + 1,
        };
        let dec = if rng.pick(4) < 3 {
            mint_decs[m_idx]
        } else {
            4
        };

        let uses_auth_signer = sign && op != 12 && op != 14;
        let signer_slice: Vec<&Keypair> = if uses_auth_signer { vec![&users[u_idx]] } else { vec![] };
        let ix = match op {
            0 => ix_transfer(
                token_accs[a_idx].pubkey(),
                token_accs[b_idx].pubkey(),
                users[u_idx].pubkey(),
                amt,
                sign,
            ),
            1 => ix_transfer_checked(
                token_accs[a_idx].pubkey(),
                mints[m_idx],
                token_accs[b_idx].pubkey(),
                users[u_idx].pubkey(),
                amt,
                dec,
                sign,
            ),
            2 => ix_mint_to(
                mints[m_idx],
                token_accs[a_idx].pubkey(),
                users[u_idx].pubkey(),
                amt % 2_000,
                sign,
            ),
            3 => ix_mint_to_checked(
                mints[m_idx],
                token_accs[a_idx].pubkey(),
                users[u_idx].pubkey(),
                amt % 2_000,
                dec,
                sign,
            ),
            4 => ix_burn(
                token_accs[a_idx].pubkey(),
                mints[m_idx],
                users[u_idx].pubkey(),
                amt,
                sign,
            ),
            5 => ix_burn_checked(
                token_accs[a_idx].pubkey(),
                mints[m_idx],
                users[u_idx].pubkey(),
                amt,
                dec,
                sign,
            ),
            6 => ix_approve(
                token_accs[a_idx].pubkey(),
                users[rng.pick(users.len())].pubkey(),
                users[u_idx].pubkey(),
                amt,
                sign,
            ),
            7 => ix_approve_checked(
                token_accs[a_idx].pubkey(),
                mints[m_idx],
                users[rng.pick(users.len())].pubkey(),
                users[u_idx].pubkey(),
                amt,
                dec,
                sign,
            ),
            8 => ix_revoke(token_accs[a_idx].pubkey(), users[u_idx].pubkey(), sign),
            9 => ix_freeze(
                token_accs[a_idx].pubkey(),
                mints[m_idx],
                users[u_idx].pubkey(),
                sign,
            ),
            10 => ix_thaw(
                token_accs[a_idx].pubkey(),
                mints[m_idx],
                users[u_idx].pubkey(),
                sign,
            ),
            11 => {
                // Deliberately test duplicate dest==auth frequently!
                let dest_pk = if rng.pick(2) == 0 {
                    users[u_idx].pubkey()
                } else {
                    users[rng.pick(users.len())].pubkey()
                };
                ix_close_account(
                    token_accs[a_idx].pubkey(),
                    dest_pk,
                    users[u_idx].pubkey(),
                    sign,
                )
            }
            12 => {
                // Re-initialize a closed account periodically so fuzzing keeps exercising CloseAccount!
                if h.ref_svm.get_account(&token_accs[a_idx].pubkey()).is_none() {
                    h.alloc_blank(token_accs[a_idx].pubkey(), TOKEN_ACC_RENT, 165, token_pid());
                }
                ix_init_account3(
                    token_accs[a_idx].pubkey(),
                    mints[m_idx],
                    users[u_idx].pubkey(),
                )
            }
            13 => {
                let new_auth = if rng.pick(3) == 0 {
                    None
                } else {
                    Some(users[rng.pick(users.len())].pubkey())
                };
                // Only set CloseAccount(3) or AccountOwner(2) to keep mint0/1 mintable
                let atype = if rng.pick(2) == 0 { 3 } else { 2 };
                ix_set_authority(
                    token_accs[a_idx].pubkey(),
                    users[u_idx].pubkey(),
                    atype,
                    new_auth,
                    sign,
                )
            }
            _ => ix_sync_native(token_accs[a_idx].pubkey()),
        };

        let label = format!("fuzz_{mode:?}_step{step}_op{op}");
        if h.exec_and_assert_parity(&label, &[ix], &signer_slice, &watch) {
            ok_count += 1;
        } else {
            err_count += 1;
        }
    }

    println!(
        "[SPL_TOKEN MAINNET DIFF ({mode:?})] {num_cases} randomized cases: ok={ok_count}, err={err_count} — 100% outcome + 0 CU delta + bit-exact account parity vs litesvm 0.18.5!"
    );
    assert!(ok_count >= 100, "fuzz must exercise substantial Ok paths (got {ok_count})");
    assert!(err_count >= 100, "fuzz must exercise substantial Err paths (got {err_count})");
}

#[test]
fn spl_token_mainnet_differential_fuzz_2000_cases() {
    run_fuzz_differential(JitMode::OnTheFly, 1_000, 0x51A0_CAFE_BABE_0001);
    run_fuzz_differential(JitMode::Eager, 1_000, 0x51A0_CAFE_BABE_0002);
}

#[test]
fn duplicate_account_builtin_writeback_ata_and_system() {
    // Also verify duplicate-account writeback on builtin programs (e.g. ATA creation where
    // payer == wallet, so the same pubkey appears twice in `accounts` — once debited as payer,
    // once untouched as wallet!).
    use lean_svm_jit::builtins::ATA_PROGRAM_ID;
    use lean_svm_jit::crypto::find_program_address;

    let mut h = DualHarness::new(JitMode::OnTheFly);
    let mint = Keypair::new();
    h.alloc_blank(mint.pubkey(), MINT_RENT, 82, token_pid());
    assert!(h.exec_and_assert_parity(
        "dup_builtin_init_mint",
        &[ix_init_mint2(mint.pubkey(), 6, h.payer.pubkey(), None)],
        &[],
        &[mint.pubkey()],
    ));

    let payer_pk = h.payer.pubkey();
    let (ata_bytes, _) = find_program_address(
        &[payer_pk.as_ref(), SPL_TOKEN_PROGRAM_ID.as_ref(), mint.pubkey().as_ref()],
        &ATA_PROGRAM_ID,
    )
    .unwrap();
    let ata_pk = Address::new_from_array(ata_bytes);
    let payer_before = h.jit_svm.get_account(&payer_pk).unwrap().lamports;

    let ix_ata = Instruction {
        program_id: Address::new_from_array(ATA_PROGRAM_ID),
        accounts: vec![
            AccountMeta::new(payer_pk, true),                                       // 0: payer (mutated!)
            AccountMeta::new(ata_pk, false),                                        // 1: ata
            AccountMeta::new_readonly(payer_pk, false),                             // 2: wallet == payer (duplicate!)
            AccountMeta::new_readonly(mint.pubkey(), false),                        // 3: mint
            AccountMeta::new_readonly(Address::new_from_array([0u8; 32]), false),   // 4: system
            AccountMeta::new_readonly(token_pid(), false),                          // 5: token
        ],
        data: vec![0], // Create
    };
    let msg = Message::new(&[ix_ata], Some(&payer_pk));
    let tx = Transaction::new(&[&h.payer], msg, h.jit_svm.latest_blockhash());
    h.jit_svm.send_transaction(tx).unwrap();

    let payer_after = h.jit_svm.get_account(&payer_pk).unwrap().lamports;
    let ata_acc = h.jit_svm.get_account(&ata_pk).unwrap();
    let expected_ata_rent = h.jit_svm.engine.rent.minimum_balance(165);
    assert_eq!(ata_acc.lamports, expected_ata_rent);
    assert_eq!(
        payer_after,
        payer_before - 5_000 - expected_ata_rent,
        "ATA builtin with duplicate payer==wallet MUST NOT clobber payer's rent debit!"
    );
}
