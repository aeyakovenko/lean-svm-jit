//! System program and Associated Token Account conformance against litesvm (Agave 4.3), in both
//! JIT modes: outcome, error, every touched account, program logs and compute units.
//!
//! Before this change the System builtin rejected every WithSeed instruction, reported Agave's
//! account rules and SystemErrors with its own codes, and charged no compute units on failure; the
//! hand-written ATA builtin charged the pre-SIMD-0194 rent (2,039,280 lamports) for every account.
//! The randomized version of these checks is Lean Lab Watchtower (github.com/Akixama/lean-lab).

use lean_svm_jit::builtins::{ATA_PROGRAM_ID, SPL_TOKEN_PROGRAM_ID};
use lean_svm_jit::crypto::{find_program_address, Sha256};
use lean_svm_jit::{JitMode, LiteSVM as JitLiteSVM};
use litesvm::LiteSVM as RefLiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{account_meta::AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

type Outcome = (String, u64, Vec<String>, Vec<Option<(u64, usize, Address)>>);

fn normalize(e: String) -> String {
    let e = e.strip_prefix("InstructionError(0, ").and_then(|x| x.strip_suffix(')')).map(str::to_string).unwrap_or(e);
    let e = e.strip_prefix("Builtin(").and_then(|x| x.strip_suffix(')')).map(str::to_string).unwrap_or(e);
    e.strip_prefix("RuntimeViolation(\"").and_then(|x| x.strip_suffix("\")")).map(str::to_string).unwrap_or(e)
}

macro_rules! run_case {
    ($svm:expr, $accounts:expr, $ix:expr, $signers:expr) => {{
        let svm = &mut $svm;
        let payer = Keypair::new_from_array([9; 32]);
        svm.airdrop(&payer.pubkey(), 100_000_000_000).unwrap();
        for (k, a) in $accounts { svm.set_account(*k, a.clone()).unwrap(); }
        let msg = Message::new_with_blockhash(&[$ix.clone()], Some(&payer.pubkey()), &svm.latest_blockhash());
        let mut signers: Vec<&Keypair> = vec![&payer];
        signers.extend($signers.iter());
        let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &signers).unwrap();
        let (outcome, cu, logs) = match svm.send_transaction(tx) {
            Ok(m) => ("ok".to_string(), m.compute_units_consumed, m.logs),
            Err(f) => (normalize(format!("{:?}", f.err)), f.meta.compute_units_consumed, f.meta.logs),
        };
        let logs = logs.into_iter().filter(|l| l.starts_with("Program log:") || l.starts_with("Program return:")).collect();
        // Program accounts (System, SPL Token) are runtime records, not transaction state.
        let programs = [Address::default(), Address::new_from_array(SPL_TOKEN_PROGRAM_ID)];
        let state = $ix.accounts.iter().filter(|m| !programs.contains(&m.pubkey))
            .map(|m| svm.get_account(&m.pubkey).filter(|a| a.lamports > 0).map(|a| (a.lamports, a.data.len(), a.owner))).collect();
        (outcome, cu, logs, state) as Outcome
    }};
}

fn check(label: &str, accounts: &[(Address, Account)], ix: Instruction, signers: &[Keypair], expect: &str) {
    let reference = run_case!(RefLiteSVM::new(), accounts, ix, signers);
    assert_eq!(reference.0, expect, "[{label}] litesvm did not behave as the test expects: {reference:?}");
    for mode in [JitMode::Eager, JitMode::OnTheFly] {
        let jit = run_case!(JitLiteSVM::new().with_jit_mode(mode), accounts, ix, signers);
        assert_eq!(jit, reference, "[{label} / {mode:?}] (outcome, compute units, logs, accounts)");
    }
}

fn system(lamports: u64, space: usize, owner: Address) -> Account {
    Account { lamports, data: vec![0; space], owner, executable: false, rent_epoch: 0 }
}

fn with_seed(base: &Address, seed: &str, owner: &Address) -> Address {
    Address::new_from_array(Sha256::hash_slices(&[base.as_ref(), seed.as_bytes(), owner.as_ref()]))
}

fn seed_bytes(seed: &str) -> Vec<u8> {
    let mut v = (seed.len() as u64).to_le_bytes().to_vec();
    v.extend_from_slice(seed.as_bytes());
    v
}

fn ix(tag: u32, fields: &[&[u8]], metas: Vec<AccountMeta>) -> Instruction {
    let mut data = tag.to_le_bytes().to_vec();
    for f in fields { data.extend_from_slice(f); }
    Instruction { program_id: Address::default(), accounts: metas, data }
}

#[test]
fn system_program_matches_agave() {
    let sys = Address::default();
    let program = Address::new_from_array([0x9c; 32]);
    let base = Keypair::new_from_array([1; 32]);
    let funder = Keypair::new_from_array([2; 32]);
    let other = Keypair::new_from_array([3; 32]);
    let b = base.pubkey();
    let seeded = with_seed(&b, "vault", &sys);
    let seeded_prog = with_seed(&b, "vault", &program);
    let lam = |v: u64| v.to_le_bytes();

    // TransferWithSeed: [from (seed address), base (signer), to]
    check("TransferWithSeed", &[(seeded, system(5_000_000, 0, sys)), (b, system(1_000_000, 0, sys)), (other.pubkey(), system(1_000_000, 0, sys))],
        ix(11, &[&lam(1_000_000), &seed_bytes("vault"), sys.as_ref()], vec![AccountMeta::new(seeded, false), AccountMeta::new_readonly(b, true), AccountMeta::new(other.pubkey(), false)]),
        std::slice::from_ref(&base), "ok");
    check("TransferWithSeed wrong seed", &[(seeded, system(5_000_000, 0, sys)), (b, system(1_000_000, 0, sys)), (other.pubkey(), system(1_000_000, 0, sys))],
        ix(11, &[&lam(1_000_000), &seed_bytes("other"), sys.as_ref()], vec![AccountMeta::new(seeded, false), AccountMeta::new_readonly(b, true), AccountMeta::new(other.pubkey(), false)]),
        std::slice::from_ref(&base), "Custom(5)");

    // CreateAccountWithSeed: [from (signer), to (seed address), base (signer)]
    check("CreateAccountWithSeed", &[(funder.pubkey(), system(10_000_000, 0, sys)), (b, system(1_000_000, 0, sys))],
        ix(3, &[b.as_ref(), &seed_bytes("vault"), &lam(2_000_000), &lam(64), program.as_ref()],
            vec![AccountMeta::new(funder.pubkey(), true), AccountMeta::new(seeded_prog, false), AccountMeta::new_readonly(b, true)]),
        &[Keypair::new_from_array([2; 32]), Keypair::new_from_array([1; 32])], "ok");
    check("CreateAccountWithSeed seed too long", &[(funder.pubkey(), system(10_000_000, 0, sys)), (b, system(1_000_000, 0, sys))],
        ix(3, &[b.as_ref(), &seed_bytes("0123456789abcdef0123456789abcdef!"), &lam(2_000_000), &lam(64), program.as_ref()],
            vec![AccountMeta::new(funder.pubkey(), true), AccountMeta::new(seeded_prog, false), AccountMeta::new_readonly(b, true)]),
        &[Keypair::new_from_array([2; 32]), Keypair::new_from_array([1; 32])], "Custom(0)");

    // AllocateWithSeed / AssignWithSeed: [account (seed address), base (signer)]
    check("AllocateWithSeed", &[(seeded_prog, system(5_000_000, 0, sys)), (b, system(1_000_000, 0, sys))],
        ix(9, &[b.as_ref(), &seed_bytes("vault"), &lam(32), program.as_ref()], vec![AccountMeta::new(seeded_prog, false), AccountMeta::new_readonly(b, true)]),
        std::slice::from_ref(&base), "ok");
    check("AssignWithSeed", &[(seeded_prog, system(5_000_000, 0, sys)), (b, system(1_000_000, 0, sys))],
        ix(10, &[b.as_ref(), &seed_bytes("vault"), program.as_ref()], vec![AccountMeta::new(seeded_prog, false), AccountMeta::new_readonly(b, true)]),
        std::slice::from_ref(&base), "ok");

    // Agave errors and compute units on failure
    check("Transfer from an account with data", &[(funder.pubkey(), system(10_000_000, 8, sys)), (other.pubkey(), system(1_000_000, 0, sys))],
        ix(2, &[&lam(1)], vec![AccountMeta::new(funder.pubkey(), true), AccountMeta::new(other.pubkey(), false)]),
        &[Keypair::new_from_array([2; 32])], "InvalidArgument");
    check("Transfer more than the balance", &[(funder.pubkey(), system(10_000_000, 0, sys)), (other.pubkey(), system(1_000_000, 0, sys))],
        ix(2, &[&lam(20_000_000)], vec![AccountMeta::new(funder.pubkey(), true), AccountMeta::new(other.pubkey(), false)]),
        &[Keypair::new_from_array([2; 32])], "Custom(1)");
    check("Transfer to a read-only account", &[(funder.pubkey(), system(10_000_000, 0, sys)), (other.pubkey(), system(1_000_000, 0, sys))],
        ix(2, &[&lam(1_000_000)], vec![AccountMeta::new(funder.pubkey(), true), AccountMeta::new_readonly(other.pubkey(), false)]),
        &[Keypair::new_from_array([2; 32])], "ReadonlyLamportChange");
    check("Allocate past 10 MiB", &[(other.pubkey(), system(1_000_000, 0, sys))],
        ix(8, &[&lam(10 * 1024 * 1024 + 1)], vec![AccountMeta::new(other.pubkey(), true)]),
        std::slice::from_ref(&other), "Custom(3)");
    check("Assign without signature", &[(other.pubkey(), system(1_000_000, 0, sys))],
        ix(1, &[program.as_ref()], vec![AccountMeta::new(other.pubkey(), false)]), &[], "MissingRequiredSignature");
}

#[test]
fn associated_token_account_matches_agave() {
    let tok = Address::new_from_array(SPL_TOKEN_PROGRAM_ID);
    let funder = Keypair::new_from_array([4; 32]);
    let wallet = Keypair::new_from_array([5; 32]).pubkey();
    let mint = Address::new_from_array([6; 32]);
    let mut mint_data = vec![0u8; 82];
    mint_data[0..4].copy_from_slice(&1u32.to_le_bytes());
    mint_data[44] = 6;
    mint_data[45] = 1;
    let ata = Address::new_from_array(find_program_address(&[wallet.as_ref(), tok.as_ref(), mint.as_ref()], &ATA_PROGRAM_ID).unwrap().0);
    let metas = |signer: bool| vec![
        AccountMeta::new(funder.pubkey(), signer), AccountMeta::new(ata, false), AccountMeta::new_readonly(wallet, false),
        AccountMeta::new_readonly(mint, false), AccountMeta::new_readonly(Address::default(), false), AccountMeta::new_readonly(tok, false),
    ];
    let accounts = |funds: u64| vec![
        (funder.pubkey(), system(funds, 0, Address::default())),
        (mint, Account { lamports: 1_461_600, data: mint_data.clone(), owner: tok, executable: false, rent_epoch: 0 }),
    ];
    let create = |data: Vec<u8>, signer: bool| Instruction { program_id: Address::new_from_array(ATA_PROGRAM_ID), accounts: metas(signer), data };
    let signer = [Keypair::new_from_array([4; 32])];

    // Funded with the current rent-exempt minimum for 165 bytes (1,488,440), not 2,039,280.
    check("Create", &accounts(10_000_000_000), create(vec![], true), &signer, "ok");
    check("CreateIdempotent", &accounts(10_000_000_000), create(vec![1], true), &signer, "ok");
    check("Create with exactly the current minimum", &accounts(1_488_440), create(vec![], true), &signer, "ok");
    check("Create leaving the funder below the minimum", &accounts(2_039_280), create(vec![], true), &signer, "InsufficientFundsForRent { account_index: 1 }");
    // An unsigned funder: the System CreateAccount CPI escalates the signer privilege.
    check("Create without the funder's signature", &accounts(10_000_000_000), create(vec![], false), &[], "PrivilegeEscalation");
}
