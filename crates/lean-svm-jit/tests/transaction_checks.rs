//! Transaction-level checks, the account pointer array and `sol_get_epoch_stake`, each run on
//! both real `litesvm` and this engine.

use agave_feature_set::{direct_account_pointers_in_program_input, FeatureSet};
use ed25519_dalek::hazmat::{raw_sign, ExpandedSecretKey};
use ed25519_dalek::{Sha512, SigningKey};
use lean_svm_jit::crypto::murmur3_32;
use lean_svm_jit::{JitMode, LiteSVM as Jit};
use litesvm::LiteSVM as Agave;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{account_meta::AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Hash, Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

#[derive(Default)]
struct Asm(Vec<u8>);

impl Asm {
    fn op(&mut self, opc: u8, dst: u8, src: u8, off: i16, imm: i32) {
        self.0.extend([opc, dst | (src << 4)]);
        self.0.extend(off.to_le_bytes());
        self.0.extend(imm.to_le_bytes());
    }
    fn syscall(&mut self, name: &str) {
        self.op(0x85, 0, 0, 0, murmur3_32(name.as_bytes()) as i32);
    }
    /// Return `r0` and wrap the text in a minimal ELF.
    fn finish(mut self) -> Vec<u8> {
        self.op(0x95, 0, 0, 0, 0);
        let text = self.0;
        let mut elf = vec![0u8; 120];
        elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        let mut put = |at: usize, v: u64, n: usize| elf[at..at + n].copy_from_slice(&v.to_le_bytes()[..n]);
        put(16, 3, 2); // ET_DYN
        put(18, 247, 2); // EM_BPF
        put(20, 1, 4);
        put(24, 0x1_0000_0000, 8); // entry
        put(32, 64, 8); // program header offset
        put(48, 3, 4); // sBPF v3
        put(52, 64, 2);
        put(54, 56, 2);
        put(56, 1, 2);
        put(64, 1, 4); // PT_LOAD
        put(68, 1, 4); // execute
        put(72, 120, 8);
        put(80, 0x1_0000_0000, 8);
        put(88, 0x1_0000_0000, 8);
        put(96, text.len() as u64, 8);
        put(104, text.len() as u64, 8);
        put(112, 8, 8);
        elf.extend(text);
        elf
    }
}

const SYSTEM: Address = Address::from_str_const("11111111111111111111111111111111");
const BUDGET: Address = Address::from_str_const("ComputeBudget111111111111111111111111111111");
const PROGRAM: Address = Address::new_from_array([7; 32]);
const FUNDS: u64 = 1_000_000_000;

/// A program that returns 0.
fn succeed() -> Vec<u8> {
    let mut asm = Asm::default();
    asm.op(0xb7, 0, 0, 0, 0);
    asm.finish()
}

fn payer() -> Keypair {
    Keypair::new_from_array([3; 32])
}

/// Mainnet's features. `litesvm`'s own list predates the SIMD-0449 activation (slot 476064000).
fn features() -> FeatureSet {
    let mut features = Agave::mainnet_feature_set();
    features.activate(&direct_account_pointers_in_program_input::ID, 0);
    features
}

struct Pair {
    agave: Agave,
    jit: Jit,
}

impl Pair {
    fn new(elf: &[u8], mode: JitMode) -> Self {
        let mut pair = Pair {
            agave: Agave::new().with_feature_set(features()),
            jit: Jit::new().with_jit_mode(mode),
        };
        pair.agave.add_program(PROGRAM, elf).unwrap();
        pair.jit.add_program(PROGRAM, elf).unwrap();
        pair.set(payer().pubkey(), SYSTEM, Vec::new(), FUNDS);
        pair
    }

    fn set(&mut self, key: Address, owner: Address, data: Vec<u8>, lamports: u64) {
        let account = Account {
            lamports,
            data,
            owner,
            executable: false,
            rent_epoch: u64::MAX,
        };
        self.agave.set_account(key, account.clone()).unwrap();
        self.jit.set_account(key, account).unwrap();
    }

    /// Sends the same instructions to both engines, each with the blockhash `blockhash` picks
    /// from that engine's latest one. Returns `(agave, jit)` outcomes and requires equal payer
    /// balances afterwards.
    fn send_with(
        &mut self,
        instructions: &[Instruction],
        blockhash: impl Fn(Hash) -> Hash,
        tamper: bool,
    ) -> (String, String) {
        let sign = |hash: Hash| {
            let message = Message::new_with_blockhash(instructions, Some(&payer().pubkey()), &hash);
            let mut tx = VersionedTransaction::try_new(VersionedMessage::Legacy(message), &[&payer()])
                .unwrap();
            if tamper {
                let mut bytes = <[u8; 64]>::from(tx.signatures[0]);
                bytes[0] ^= 1;
                tx.signatures[0] = bytes.into();
            }
            tx
        };
        let agave = self
            .agave
            .send_transaction(sign(blockhash(self.agave.latest_blockhash())));
        let jit = self
            .jit
            .send_transaction(sign(blockhash(self.jit.latest_blockhash())));
        let balance = |a: Option<Account>| a.map(|a| a.lamports);
        assert_eq!(
            balance(self.agave.get_account(&payer().pubkey())),
            balance(self.jit.get_account(&payer().pubkey())),
            "payer balance: agave {agave:?} jit {jit:?}"
        );
        (
            agave.map_or_else(|e| format!("{:?}", e.err), |_| "Ok".into()),
            jit.map_or_else(|e| format!("{:?}", e.err), |_| "Ok".into()),
        )
    }

    fn send(&mut self, instructions: &[Instruction]) -> (String, String) {
        self.send_with(instructions, |latest| latest, false)
    }
}

fn call(data: &[u8]) -> Instruction {
    Instruction::new_with_bytes(PROGRAM, data, vec![])
}

fn budget(data: &[u8]) -> Instruction {
    Instruction::new_with_bytes(BUDGET, data, vec![])
}

fn budget_u32(tag: u8, value: u32) -> Instruction {
    budget(&[&[tag][..], &value.to_le_bytes()].concat())
}

fn both(name: &str) -> (String, String) {
    (name.into(), name.into())
}

#[test]
fn signature_blockhash_and_replay_are_checked() {
    let mut pair = Pair::new(&succeed(), JitMode::OnTheFly);
    let ix = [call(&[])];
    assert_eq!(pair.send_with(&ix, |h| h, true), both("SignatureFailure"));
    assert_eq!(
        pair.send_with(&ix, |_| Hash::new_from_array([9; 32]), false),
        both("BlockhashNotFound")
    );
    assert_eq!(pair.send(&ix), both("Ok"));
    assert_eq!(pair.send(&ix), both("AlreadyProcessed"));
    pair.agave.expire_blockhash();
    pair.jit.expire_blockhash();
    assert_eq!(pair.send(&ix), both("Ok"));
}

/// Agave's bank remembers messages, not signatures. `litesvm` remembers signatures and would run
/// the second transaction, so this test has only this engine.
#[test]
fn a_second_signature_for_the_same_message_is_a_replay() {
    let mut jit = Jit::new();
    let to = Address::new_from_array([12; 32]);
    let wallet = Account { lamports: 10 * FUNDS, rent_epoch: u64::MAX, ..Default::default() };
    jit.set_account(payer().pubkey(), wallet).unwrap();

    // System program: transfer.
    let transfer = Instruction::new_with_bytes(
        SYSTEM,
        &[&2u32.to_le_bytes()[..], &FUNDS.to_le_bytes()].concat(),
        vec![AccountMeta::new(payer().pubkey(), true), AccountMeta::new(to, false)],
    );
    let message = Message::new_with_blockhash(
        &[transfer],
        Some(&payer().pubkey()),
        &jit.latest_blockhash(),
    );
    let first =
        VersionedTransaction::try_new(VersionedMessage::Legacy(message), &[&payer()]).unwrap();

    // The same key signs again, with another nonce.
    let seed = [3; 32]; // of `payer()`
    let mut key = ExpandedSecretKey::from(&seed);
    key.hash_prefix[0] ^= 1;
    let public = SigningKey::from_bytes(&seed).verifying_key();
    let mut second = first.clone();
    second.signatures[0] =
        raw_sign::<Sha512>(&key, &first.message.serialize(), &public).to_bytes().into();
    assert_ne!(first.signatures, second.signatures);

    // On its own the second signature is good.
    assert!(jit.simulate_transaction(second.clone()).is_ok());
    assert!(jit.send_transaction(first).is_ok());
    let err = jit.send_transaction(second).unwrap_err().err;
    assert_eq!(format!("{err:?}"), "AlreadyProcessed");
    assert_eq!(jit.get_account(&to).unwrap().lamports, FUNDS);
}

#[test]
fn a_durable_nonce_stands_in_for_the_blockhash() {
    let mut pair = Pair::new(&succeed(), JitMode::OnTheFly);
    let nonce_key = Address::new_from_array([11; 32]);
    let stored = [13u8; 32];
    let data = [
        &1u32.to_le_bytes()[..], // current version
        &1u32.to_le_bytes(),     // initialized
        &payer().pubkey().to_bytes(),
        &stored,
        &5_000u64.to_le_bytes(),
    ]
    .concat();
    pair.set(nonce_key, SYSTEM, data, FUNDS);
    #[allow(deprecated)]
    let recent_blockhashes =
        Address::from_str_const("SysvarRecentB1ockHashes11111111111111111111");
    let advance = Instruction::new_with_bytes(
        SYSTEM,
        &4u32.to_le_bytes(),
        vec![
            AccountMeta::new(nonce_key, false),
            AccountMeta::new_readonly(recent_blockhashes, false),
            AccountMeta::new_readonly(payer().pubkey(), true),
        ],
    );
    let nonce = |_| Hash::new_from_array(stored);
    assert_eq!(
        pair.send_with(&[call(&[])], nonce, false),
        both("BlockhashNotFound")
    );
    assert_eq!(pair.send_with(&[advance, call(&[])], nonce, false), both("Ok"));
}

#[test]
fn compute_budget_instructions_are_validated() {
    let mut pair = Pair::new(&succeed(), JitMode::OnTheFly);
    let limit = budget_u32(2, 50_000);
    assert_eq!(
        pair.send(&[limit.clone(), limit.clone(), call(&[])]),
        both("DuplicateInstruction(1)")
    );
    for bad in [budget(&[9, 9, 9]), budget(&[]), budget(&[0]), budget(&[2, 1]), budget_u32(1, 40_000)] {
        let (agave, jit) = pair.send(&[bad, call(&[])]);
        assert_eq!(agave, "InstructionError(0, InvalidInstructionData)");
        assert_eq!(jit, "Builtin(InvalidInstructionData)");
    }
    assert_eq!(
        pair.send(&[budget_u32(4, 0), call(&[])]),
        both("InvalidLoadedAccountsDataSizeLimit")
    );
    // Trailing bytes after a value are accepted.
    assert_eq!(pair.send(&[budget(&[2, 80, 195, 0, 0, 1]), call(&[])]), both("Ok"));
}

#[test]
fn priority_fees_are_charged_and_a_missing_program_costs_the_fee() {
    let price = |p: u64| budget(&[&[3u8][..], &p.to_le_bytes()].concat());
    for instructions in [
        vec![price(1_000_000), call(&[])],
        vec![price(1), call(&[])],
        vec![price(1_000_000), budget_u32(2, 30_000), call(&[])],
        vec![price(7), call(&[1]), call(&[2])],
    ] {
        let mut pair = Pair::new(&succeed(), JitMode::OnTheFly);
        assert_eq!(pair.send(&instructions), both("Ok"));
    }
    // No account at all, and an account that is not a program.
    let data = Address::new_from_array([43; 32]);
    for (program, error) in [
        (Address::new_from_array([42; 32]), "ProgramAccountNotFound"),
        (data, "InvalidProgramForExecution"),
    ] {
        let mut pair = Pair::new(&succeed(), JitMode::OnTheFly);
        pair.set(data, SYSTEM, vec![0; 8], FUNDS);
        let bad = Instruction::new_with_bytes(program, &[], vec![]);
        let instructions = [call(&[]), bad];
        // `litesvm` 0.18.2 takes no fee here, so only this engine runs it.
        let message = Message::new_with_blockhash(
            &instructions,
            Some(&payer().pubkey()),
            &pair.jit.latest_blockhash(),
        );
        let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(message), &[&payer()]).unwrap();
        let send = |jit: &mut Jit| format!("{:?}", jit.send_transaction(tx.clone()).unwrap_err().err);
        assert_eq!(send(&mut pair.jit), error);
        assert!(pair.jit.get_account(&payer().pubkey()).unwrap().lamports < FUNDS);
        // The fee was paid, so the same message cannot be sent again.
        assert_eq!(send(&mut pair.jit), "AlreadyProcessed");
    }
}

#[test]
fn account_pointers_follow_the_program_id() {
    // One account record of 10,336 bytes, then its duplicate, then the instruction data.
    const RECORD_END: usize = 8 + 10_336 + 8;
    for mode in [JitMode::OnTheFly, JitMode::Eager] {
        for data_len in [0usize, 3, 8] {
            let array = (RECORD_END + 8 + data_len + 32).next_multiple_of(8) as i16;
            let mut asm = Asm::default();
            asm.op(0xbf, 3, 1, 0, 0); // r3 = address of the first record
            asm.op(0x07, 3, 0, 0, 8);
            asm.op(0x79, 0, 1, array, 0); // r0 = pointers[0] ^ r3
            asm.op(0xaf, 0, 3, 0, 0);
            asm.op(0x79, 2, 1, array + 8, 0); // r0 |= pointers[1] ^ r3
            asm.op(0xaf, 2, 3, 0, 0);
            asm.op(0x4f, 0, 2, 0, 0);
            let mut pair = Pair::new(&asm.finish(), mode);
            let key = Address::new_from_array([5; 32]);
            pair.set(key, SYSTEM, Vec::new(), FUNDS);
            let ix = Instruction::new_with_bytes(
                PROGRAM,
                &vec![1; data_len],
                vec![AccountMeta::new_readonly(key, false), AccountMeta::new_readonly(key, false)],
            );
            assert_eq!(pair.send(&[ix]), both("Ok"), "{mode:?} data_len={data_len}");
        }
    }
}

#[test]
fn epoch_stake_is_zero_without_stake() {
    for mode in [JitMode::OnTheFly, JitMode::Eager] {
        for vote_address in [false, true] {
            let mut asm = Asm::default();
            if vote_address {
                asm.op(0xbf, 1, 10, 0, 0);
                asm.op(0x07, 1, 0, 0, -32);
            } else {
                asm.op(0xb7, 1, 0, 0, 0);
            }
            asm.syscall("sol_get_epoch_stake");
            let mut pair = Pair::new(&asm.finish(), mode);
            assert_eq!(pair.send(&[call(&[])]), both("Ok"), "{mode:?} {vote_address}");
        }
    }
}

/// Their features are not active on mainnet, so there these syscalls do not exist (#39).
#[test]
fn syscalls_that_mainnet_lacks_are_refused() {
    let run = |name: &str, mode| {
        let mut asm = Asm::default();
        asm.syscall(name);
        asm.op(0xb7, 0, 0, 0, 0);
        Pair::new(&asm.finish(), mode).send(&[call(&[])])
    };
    for mode in [JitMode::OnTheFly, JitMode::Eager] {
        assert_eq!(run("sol_get_stack_height", mode), both("Ok"));
        for name in ["sol_blake3", "sol_big_mod_exp", "sol_remaining_compute_units", "sol_no_such_syscall"] {
            let (agave, jit) = run(name, mode);
            assert_eq!(agave, "InstructionError(0, ProgramFailedToComplete)", "{name}");
            assert_eq!(jit, "SyscallAbort", "{name}"); // this engine's name for it
        }
    }
}
