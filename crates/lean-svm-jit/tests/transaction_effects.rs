//! What a transaction leaves behind besides its accounts: the code of a program it changed, the durable nonce it
//! used up, and who may pay for it. Compared with `litesvm` where that does what Agave does.

use lean_svm_jit::builtins::BPF_LOADER_UPGRADEABLE_ID;
use lean_svm_jit::crypto::find_program_address;
use lean_svm_jit::{JitMode, LiteSVM as Jit};
use litesvm::LiteSVM as Agave;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Hash, Message};
use solana_signer::Signer;
use solana_transaction::Transaction;

const LOADER: Address = Address::new_from_array(BPF_LOADER_UPGRADEABLE_ID);
const SYSTEM: Address = Address::from_str_const("11111111111111111111111111111111");
const RENT: Address = Address::from_str_const("SysvarRent111111111111111111111111111111111");
const CLOCK: Address = Address::from_str_const("SysvarC1ock11111111111111111111111111111111");
const RECENT: Address = Address::from_str_const("SysvarRecentB1ockHashes11111111111111111111");
const SOL: u64 = 1_000_000_000;
const MODES: [JitMode; 2] = [JitMode::OnTheFly, JitMode::Eager];

fn signer(n: u8) -> Keypair {
    Keypair::new_from_array([n; 32])
}
fn wallet(lamports: u64) -> Account {
    account(lamports, vec![], SYSTEM)
}
fn account(lamports: u64, data: Vec<u8>, owner: Address) -> Account {
    Account { lamports, data, owner, executable: false, rent_epoch: u64::MAX }
}
fn engine(mode: JitMode) -> Jit {
    let mut jit = Jit::new().with_jit_mode(mode);
    jit.engine.set_rent(lean_svm_jit::syscalls::RentData {
        lamports_per_byte_year: litesvm::LiteSVM::new().minimum_balance_for_rent_exemption(0) / 128, // litesvm's
        ..Default::default()
    });
    jit
}

/// A program that returns `code`, as an sBPF v3 file.
fn elf(code: u8) -> Vec<u8> {
    let text = [[0xb7u8, 0, 0, 0, code, 0, 0, 0], [0x95, 0, 0, 0, 0, 0, 0, 0]].concat();
    let mut elf = vec![0u8; 120];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    let mut put = |at: usize, v: u64, n: usize| elf[at..at + n].copy_from_slice(&v.to_le_bytes()[..n]);
    for (at, v, n) in [(16, 3, 2), (18, 247, 2), (20, 1, 4), (24, 1 << 32, 8), (32, 64, 8), (48, 3, 4), (52, 64, 2),
        (54, 56, 2), (56, 1, 2), (64, 1, 4), (68, 1, 4), (72, 120, 8), (80, 1 << 32, 8), (88, 1 << 32, 8),
        (96, text.len() as u64, 8), (104, text.len() as u64, 8), (112, 8, 8)] {
        put(at, v, n);
    }
    [elf, text].concat()
}

/// Both engines, given the same accounts and transactions.
struct Both {
    agave: Agave,
    jit: Jit,
    slot: u64,
}

impl Both {
    fn new(mode: JitMode) -> Self {
        let mut both = Both { agave: Agave::new(), jit: engine(mode), slot: 1_000 };
        both.next_slot();
        both
    }
    fn next_slot(&mut self) {
        self.slot += 1;
        self.agave.warp_to_slot(self.slot);
        self.jit.warp_to_slot(self.slot);
        self.agave.expire_blockhash();
        self.jit.expire_blockhash();
    }
    fn set(&mut self, key: Address, account: Account) {
        self.agave.set_account(key, account.clone()).unwrap();
        self.jit.set_account(key, account).unwrap();
    }
    /// The results of Agave and of this engine.
    fn send(&mut self, ixs: &[Instruction], signers: &[&Keypair]) -> (String, String) {
        let message = Message::new(ixs, Some(&signers[0].pubkey()));
        let a = self.agave.send_transaction(Transaction::new(signers, message.clone(), self.agave.latest_blockhash()));
        let j = self.jit.send_transaction(Transaction::new(signers, message, self.jit.latest_blockhash()));
        (
            plain(a.map_or_else(|e| format!("{:?}", e.err), |_| "Ok".into())),
            plain(j.map_or_else(|e| format!("{:?}", e.err), |_| "Ok".into())),
        )
    }
    fn same(&mut self, what: &str, ixs: &[Instruction], signers: &[&Keypair]) -> String {
        let (agave, jit) = self.send(ixs, signers);
        assert_eq!(agave, jit, "{what}");
        agave
    }
}

/// An error without the instruction it is from, which this engine does not say.
fn plain(error: String) -> String {
    match error.strip_prefix("InstructionError(").and_then(|e| e.strip_suffix(')')) {
        Some(e) => e.split_once(", ").unwrap().1.to_string(),
        None => error,
    }
}

struct Program {
    id: Address,
    data: Address,
    owner: Keypair,
}

impl Program {
    fn new() -> Self {
        let id = signer(21).pubkey();
        let data = find_program_address(&[&id.to_bytes()], &BPF_LOADER_UPGRADEABLE_ID).unwrap().0;
        Program { id, data: Address::new_from_array(data), owner: signer(2) }
    }
    /// Puts code in a buffer and returns the buffer's address.
    fn buffer(&self, both: &mut Both, n: u8, code: &[u8]) -> Address {
        let key = Address::new_from_array([n; 32]);
        let data = [&1u32.to_le_bytes()[..], &[1], self.owner.pubkey().as_ref(), code].concat();
        both.set(key, account(SOL, data, LOADER));
        key
    }
    fn deploy(&self, payer: Address, buffer: Address) -> Instruction {
        let accounts = vec![
            AccountMeta::new(payer, true),
            AccountMeta::new(self.data, false),
            AccountMeta::new(self.id, false),
            AccountMeta::new(buffer, false),
            AccountMeta::new_readonly(RENT, false),
            AccountMeta::new_readonly(CLOCK, false),
            AccountMeta::new_readonly(SYSTEM, false),
            AccountMeta::new_readonly(self.owner.pubkey(), true),
        ];
        let data = [&2u32.to_le_bytes()[..], &500u64.to_le_bytes()].concat();
        Instruction { program_id: LOADER, accounts, data }
    }
    fn upgrade(&self, buffer: Address) -> Instruction {
        let accounts = vec![
            AccountMeta::new(self.data, false),
            AccountMeta::new(self.id, false),
            AccountMeta::new(buffer, false),
            AccountMeta::new(self.owner.pubkey(), false),
            AccountMeta::new_readonly(RENT, false),
            AccountMeta::new_readonly(CLOCK, false),
            AccountMeta::new_readonly(self.owner.pubkey(), true),
        ];
        Instruction { program_id: LOADER, accounts, data: 3u32.to_le_bytes().to_vec() }
    }
    fn close(&self) -> Instruction {
        let accounts = vec![
            AccountMeta::new(self.data, false),
            AccountMeta::new(self.owner.pubkey(), false),
            AccountMeta::new_readonly(self.owner.pubkey(), true),
            AccountMeta::new(self.id, false),
        ];
        Instruction { program_id: LOADER, accounts, data: 5u32.to_le_bytes().to_vec() }
    }
    fn call(&self) -> Instruction {
        Instruction { program_id: self.id, accounts: vec![], data: vec![] }
    }
}

#[test]
fn a_call_runs_the_code_that_is_deployed() {
    for mode in MODES {
        let mut both = Both::new(mode);
        let (p, payer) = (Program::new(), signer(1));
        let by_owner = [&payer, &p.owner];
        both.set(payer.pubkey(), wallet(10 * SOL));
        both.set(p.owner.pubkey(), wallet(10 * SOL));
        both.set(p.id, account(SOL, vec![0; 36], LOADER));

        let first = p.buffer(&mut both, 31, &elf(0));
        let deploy = p.deploy(payer.pubkey(), first);
        assert_eq!(both.same("deploy", &[deploy], &by_owner), "Ok");
        both.next_slot();
        assert_eq!(both.same("first code", &[p.call()], &[&payer]), "Ok");

        // Neither a failed nor a simulated upgrade changes what runs.
        let second = p.buffer(&mut both, 32, &elf(2));
        both.next_slot();
        let too_much = transfer(p.owner.pubkey(), payer.pubkey(), 1_000 * SOL);
        both.same("failed upgrade", &[p.upgrade(second), too_much], &by_owner);
        let message = Message::new(&[p.upgrade(second)], Some(&payer.pubkey()));
        let hash = both.jit.latest_blockhash();
        both.jit.simulate_transaction(Transaction::new(&by_owner, message, hash)).unwrap();
        both.next_slot();
        assert_eq!(both.same("still the first code", &[p.call()], &[&payer]), "Ok");

        // In the transaction of the upgrade the program cannot be called.
        let both_in_one = [p.upgrade(second), p.call()];
        assert_eq!(both.same("upgrade and call", &both_in_one, &by_owner), "UnsupportedProgramId");
        both.next_slot();
        assert_eq!(both.same("upgrade", &[p.upgrade(second)], &by_owner), "Ok");
        both.next_slot();
        assert_eq!(both.same("second code", &[p.call()], &[&payer]), "Custom(2)");

        // `litesvm` goes on running a closed program; Agave has `new_closed_tombstone` for it.
        assert_eq!(both.same("close", &[p.close()], &by_owner), "Ok");
        both.next_slot();
        assert_eq!(both.send(&[p.call()], &[&payer]).1, "UnsupportedProgramId");
    }
}

fn transfer(from: Address, to: Address, lamports: u64) -> Instruction {
    let accounts = vec![AccountMeta::new(from, true), AccountMeta::new(to, false)];
    let data = [&2u32.to_le_bytes()[..], &lamports.to_le_bytes()].concat();
    Instruction { program_id: SYSTEM, accounts, data }
}

fn nonce_data(authority: Address, nonce: Hash) -> Vec<u8> {
    [&1u32.to_le_bytes()[..], &1u32.to_le_bytes(), authority.as_ref(), nonce.as_ref(), &5_000u64.to_le_bytes()].concat()
}

/// Agave: `RollbackAccounts` keeps the advanced nonce of a failed transaction. `litesvm` does not.
#[test]
fn a_failed_transaction_uses_up_its_nonce() {
    for mode in MODES {
        let mut jit = engine(mode);
        let (alice, bob) = (signer(1), signer(2).pubkey());
        let (key, nonce) = (signer(3).pubkey(), Hash::new_from_array([7; 32]));
        jit.set_account(alice.pubkey(), wallet(SOL / 2)).unwrap();
        jit.set_account(key, account(SOL, nonce_data(alice.pubkey(), nonce), SYSTEM)).unwrap();
        let advance = Instruction {
            program_id: SYSTEM,
            accounts: vec![
                AccountMeta::new(key, false),
                AccountMeta::new_readonly(RECENT, false),
                AccountMeta::new_readonly(alice.pubkey(), true),
            ],
            data: 4u32.to_le_bytes().to_vec(),
        };
        let pay = [advance, transfer(alice.pubkey(), bob, SOL)];
        let message = Message::new(&pay, Some(&alice.pubkey()));
        let payment = Transaction::new(&[&alice], message, nonce);

        // Simulated, it uses up nothing; sent, it does.
        jit.simulate_transaction(payment.clone()).unwrap_err();
        assert_eq!(jit.get_account(&key).unwrap().data, nonce_data(alice.pubkey(), nonce));
        jit.send_transaction(payment.clone()).unwrap_err();
        assert_eq!(jit.get_account(&alice.pubkey()).unwrap().lamports, SOL / 2 - 5_000);
        let left = jit.get_account(&key).unwrap();
        assert_ne!(left.data[40..72], nonce.to_bytes());
        assert_eq!((left.lamports, &left.data[..40]), (SOL, &nonce_data(alice.pubkey(), nonce)[..40]));

        // More transactions than the replay check remembers, and then the payment could be made.
        jit.set_account(alice.pubkey(), wallet(5 * SOL)).unwrap();
        let other = signer(4);
        jit.set_account(other.pubkey(), wallet(SOL)).unwrap();
        for n in 0..40 {
            jit.expire_blockhash();
            let message = Message::new(&[transfer(other.pubkey(), other.pubkey(), n)], Some(&other.pubkey()));
            let hash = jit.latest_blockhash();
            jit.send_transaction(Transaction::new(&[&other], message, hash)).unwrap();
        }
        let again = jit.send_transaction(payment).unwrap_err();
        assert_eq!(format!("{:?}", again.err), "BlockhashNotFound");
        assert_eq!(jit.get_account(&alice.pubkey()).unwrap().lamports, 5 * SOL);
    }
}

#[test]
fn only_wallets_and_nonce_accounts_pay_fees() {
    let payer = signer(1);
    let program = Address::new_from_array([9; 32]);
    let nonce = nonce_data(payer.pubkey(), Hash::new_from_array([7; 32]));
    let rent = Agave::new().minimum_balance_for_rent_exemption(80);
    let with = |at: usize, byte: u8| {
        let mut data = nonce.clone();
        data[at] = byte;
        data
    };
    // Two signatures: a fee of 10,000 lamports.
    let kinds = [
        ("wallet", wallet(SOL), "Ok"),
        ("nothing", wallet(0), "AccountNotFound"),
        ("poor wallet", wallet(9_999), "InsufficientFundsForFee"),
        ("program's account", account(SOL, vec![1; 8], program), "InvalidAccountForFee"),
        ("program's empty account", account(SOL, vec![], program), "InvalidAccountForFee"),
        ("system account with data", account(SOL, vec![1; 8], SYSTEM), "InvalidAccountForFee"),
        ("system account of a nonce's size", account(SOL, vec![9; 80], SYSTEM), "InvalidAccountForFee"),
        ("nonce", account(SOL, nonce.clone(), SYSTEM), "Ok"),
        ("nonce of the old version", account(SOL, with(0, 0), SYSTEM), "Ok"),
        ("nonce without state", account(SOL, with(4, 0), SYSTEM), "InvalidAccountForFee"),
        ("longer nonce", account(SOL, [&nonce[..], &[0]].concat(), SYSTEM), "InvalidAccountForFee"),
        ("nonce with its rent and the fee", account(rent + 10_000, nonce.clone(), SYSTEM), "Ok"),
        ("nonce with a lamport less", account(rent + 9_999, nonce.clone(), SYSTEM), "InsufficientFundsForFee"),
    ];
    for mode in MODES {
        for (what, account, expected) in &kinds {
            let mut both = Both::new(mode);
            both.set(payer.pubkey(), account.clone());
            both.set(signer(2).pubkey(), wallet(SOL));
            let nothing = transfer(signer(2).pubkey(), signer(2).pubkey(), 0);
            assert_eq!(both.same(what, &[nothing], &[&payer, &signer(2)]), *expected, "{what}");
            let left = |a: Option<Account>| a.map_or(0, |a| a.lamports);
            assert_eq!(left(both.agave.get_account(&payer.pubkey())), left(both.jit.get_account(&payer.pubkey())), "{what}");
        }
    }
}
