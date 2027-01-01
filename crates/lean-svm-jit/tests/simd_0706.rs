//! SIMD-0706 on whole transactions, in both JIT modes, next to real `litesvm`, which does not have it.
//!
//! Without the field the engine has to do what `litesvm` does. With it, two other runs of `litesvm` say what is right:
//! - A program that must not be deployed any more has to end like one of the same length that Agave refuses today.
//! - A call of `sol_alloc_free_` has to cost what `sol_log_64_` costs, which is Agave's `syscall_base_cost`.

use agave_feature_set::{enable_sha512_syscall, loader_v3_minimum_extend_program_size, FeatureSet};
use lean_svm_jit::builtins::{ADDRESS_LOOKUP_TABLE_PROGRAM_ID, BPF_LOADER_UPGRADEABLE_ID};
use lean_svm_jit::crypto::{find_program_address, murmur3_32};
use lean_svm_jit::jit::{JitContext, JitRegion};
use lean_svm_jit::memory::{serialize_parameters, InvokeAccount};
use lean_svm_jit::sbpf::{parse_elf, verify_loaded_elf, Version};
use lean_svm_jit::syscalls::{syscall_trampoline, syscall_trampoline_simd_0706, ClockData, RentData, SyscallState};
use lean_svm_jit::{ExitCode, JitMode, JitProgram, LiteSVM as Jit, SvmEngine};
use litesvm::LiteSVM as Agave;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Hash, Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

const SLOT: u64 = 1_000;
const MODES: [JitMode; 2] = [JitMode::OnTheFly, JitMode::Eager];
const LOADER: Address = Address::new_from_array(BPF_LOADER_UPGRADEABLE_ID);
const SYSTEM: Address = Address::from_str_const("11111111111111111111111111111111");
const RENT: Address = Address::from_str_const("SysvarRent111111111111111111111111111111111");
const CLOCK: Address = Address::from_str_const("SysvarC1ock11111111111111111111111111111111");
const BUDGET: Address = Address::from_str_const("ComputeBudget111111111111111111111111111111");
const MEMO: Address = Address::from_str_const("Memo1UhkJRfHyvLMcVucJwxXeuD728EqVDDwQDxFMNo");
const FORWARDER: Address = Address::new_from_array([40; 32]);
const PROGRAM: Address = Address::new_from_array([41; 32]);
const BUFFER: Address = Address::new_from_array([42; 32]);
const SPILL: Address = Address::new_from_array([43; 32]);
const PLENTY: u64 = 1_000_000_000;
const BROKEN: Op = (0xff, 0, 0, 0);
const EXIT: Op = (0x95, 0, 0, 0);

/// Code, registers (source above destination), offset, number.
type Op = (u8, u8, i16, i32);

fn call(syscall: &str) -> Op {
    (0x85, 0, 0, murmur3_32(syscall.as_bytes()) as i32)
}
fn set(register: u8, number: i32) -> Op {
    (0xb7, register, 0, number)
}
fn alloc() -> Op {
    call("sol_alloc_free_")
}

fn code(ops: &[Op]) -> Vec<u8> {
    ops.iter().flat_map(|(code, regs, off, imm)| [&[*code, *regs][..], &off.to_le_bytes(), &imm.to_le_bytes()].concat()).collect()
}

/// An sBPF v3 file.
fn elf(ops: &[Op]) -> Vec<u8> {
    let text = code(ops);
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

/// Calls the program in its last account with all its accounts and its data.
fn forwarder() -> Vec<u8> {
    let copy = |from_off: i16, dst: u8, to_off: i16| [(0x71, 0x60, from_off, 0), (0x73, dst, to_off, 0)];
    let mut ops: Vec<Op> = vec![
        (0xbf, 0x29, 0, 0),                    // r9 = the data
        (0x79, 0x18, 0, 0),                    // r8 = the number of accounts
        (0xbf, 0x16, 0, 0), (0x07, 6, 0, 8),   // r6 = the next account
        (0x18, 7, 0, 0), (0, 0, 0, 3),         // r7 = its meta on the heap
        (0x18, 5, 0, 1024), (0, 0, 0, 3),      // r5 = its info
        (0xbf, 0x84, 0, 0),                    // r4 = how many are left
    ];
    let start = ops.len();
    ops.extend([(0xbf, 0x63, 0, 0), (0x07, 3, 0, 8), (0x7b, 0x37, 0, 0), (0x7b, 0x35, 0, 0)]); // the key
    ops.extend(copy(1, 7, 9).into_iter().chain(copy(1, 5, 48))); // signs
    ops.extend(copy(2, 7, 8).into_iter().chain(copy(2, 5, 49))); // is writable
    ops.extend(copy(3, 5, 50)); // is executable
    ops.extend([
        (0x07, 3, 0, 32), (0x7b, 0x35, 32, 0), // the owner
        (0x07, 3, 0, 32), (0x7b, 0x35, 8, 0),  // the lamports
        (0x79, 0x60, 80, 0), (0x7b, 0x05, 16, 0),
        (0x07, 3, 0, 16), (0x7b, 0x35, 24, 0), // the data, after its length
        (0x0f, 0x03, 0, 0), (0x07, 3, 0, 10_240 + 7), (0x57, 3, 0, -8), (0x07, 3, 0, 8), (0xbf, 0x36, 0, 0),
        (0x07, 7, 0, 16), (0x07, 5, 0, 56), (0x07, 4, 0, -1),
    ]);
    ops.push((0x55, 4, start as i16 - ops.len() as i16 - 1, 0));
    ops.extend([
        (0x18, 1, 0, 0x7f00), (0, 0, 0, 3), // the instruction, at the end of the heap
        (0x79, 0x50, -56, 0), (0x7b, 0x01, 0, 0),
        (0x18, 2, 0, 0), (0, 0, 0, 3), (0x7b, 0x21, 8, 0), (0x7b, 0x81, 16, 0), (0x7b, 0x91, 24, 0),
        (0x79, 0x90, -8, 0), (0x7b, 0x01, 32, 0),
        (0x18, 2, 0, 1024), (0, 0, 0, 3), (0xbf, 0x83, 0, 0), set(4, 0), set(5, 0),
        call("sol_invoke_signed_c"),
        EXIT,
    ]);
    elf(&ops)
}

fn signer(n: u8) -> Keypair {
    Keypair::new_from_array([n; 32])
}
fn account(owner: Address, lamports: u64, data: Vec<u8>) -> Account {
    Account { lamports, data, owner, executable: false, rent_epoch: u64::MAX }
}
fn programdata_of(program: Address) -> Address {
    Address::new_from_array(find_program_address(&[&program.to_bytes()], &BPF_LOADER_UPGRADEABLE_ID).unwrap().0)
}
fn buffer(code: &[u8]) -> Account {
    account(LOADER, PLENTY, [&1u32.to_le_bytes()[..], &[1], signer(2).pubkey().as_ref(), code].concat())
}

/// Mainnet's features, and those that are active there by now and here in the engine.
fn features() -> FeatureSet {
    let mut features = Agave::mainnet_feature_set();
    features.activate(&loader_v3_minimum_extend_program_size::ID, 0);
    features.activate(&enable_sha512_syscall::ID, 0);
    features
}

/// What the two virtual machines have in common.
trait Svm {
    fn put(&mut self, key: Address, account: Account);
    fn load(&mut self, id: Address, elf: &[u8]);
    fn slot(&mut self, slot: u64);
    fn hash(&mut self) -> Hash;
    fn run(&mut self, tx: VersionedTransaction) -> Seen;
    fn read(&self, key: Address) -> Option<Account>;

    /// One transaction of these instructions, and all accounts that it names.
    fn send(&mut self, ixs: &[Instruction]) -> (Seen, Vec<Option<Account>>) {
        let payer = signer(1);
        let message = Message::new_with_blockhash(ixs, Some(&payer.pubkey()), &self.hash());
        let keys = [signer(1), signer(2), signer(3), signer(4)];
        let signs = |k: &&Keypair| message.account_keys[..message.header.num_required_signatures as usize].contains(&k.pubkey());
        let signers: Vec<&Keypair> = keys.iter().filter(signs).collect();
        let accounts = message.account_keys.clone();
        let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(message), &signers).unwrap();
        let seen = self.run(tx);
        let programs = [SYSTEM, RENT, CLOCK, LOADER, BUDGET, FORWARDER, MEMO];
        let kept = |k: &Address| self.read(*k).filter(|a| a.lamports > 0).map(|a| Account { rent_epoch: 0, ..a });
        (seen, accounts.iter().filter(|k| !programs.contains(k)).map(kept).collect())
    }
}

/// The result of a transaction with Agave's name of the error, its compute units and its return data.
#[derive(Debug, Clone, PartialEq)]
struct Seen {
    result: String,
    units: u64,
    returned: Vec<u8>,
}

fn name(error: String) -> String {
    let inner = error.strip_prefix("InstructionError(").and_then(|e| e.split_once(", ")).map(|(_, e)| e[..e.len() - 1].to_string());
    let error = inner.unwrap_or(error);
    let error = error.strip_prefix("Builtin(").and_then(|e| e.strip_suffix(')')).unwrap_or(&error);
    match error {
        "OutOfCompute" => "ComputationalBudgetExceeded",
        "SyscallAbort" => "ProgramFailedToComplete",
        other => other,
    }
    .to_string()
}

macro_rules! svm {
    ($svm:ty, $name:expr) => {
        impl Svm for $svm {
            fn put(&mut self, key: Address, account: Account) {
                self.set_account(key, account).unwrap();
            }
            fn load(&mut self, id: Address, elf: &[u8]) {
                self.add_program(id, elf).unwrap();
            }
            fn slot(&mut self, slot: u64) {
                self.warp_to_slot(slot);
            }
            fn hash(&mut self) -> Hash {
                self.expire_blockhash();
                self.latest_blockhash()
            }
            fn run(&mut self, tx: VersionedTransaction) -> Seen {
                let (result, meta) = match self.send_transaction(tx) {
                    Ok(meta) => ("Ok".into(), meta),
                    Err(failed) => ($name(format!("{:?}", failed.err), &failed.meta.logs), failed.meta),
                };
                Seen { result, units: meta.compute_units_consumed, returned: meta.return_data.data }
            }
            fn read(&self, key: Address) -> Option<Account> {
                self.get_account(&key)
            }
        }
    };
}
// Agave has two errors for a program without compute units, one at an instruction and one at a syscall. The engine has
// one for both.
svm!(Agave, |error, logs: &[String]| match logs.iter().any(|l| l.ends_with("exceeded CUs meter at BPF instruction")) {
    true => "ComputationalBudgetExceeded".to_string(),
    false => name(error),
});
svm!(Jit, |error, _: &[String]| name(error));

/// Both start with the wallets 1 to 3 and the program that forwards.
fn prepare(svm: &mut impl Svm) {
    svm.slot(SLOT);
    for n in 1..4 {
        svm.put(signer(n).pubkey(), account(SYSTEM, PLENTY, vec![]));
    }
    svm.load(FORWARDER, &forwarder());
}
fn agave() -> Agave {
    let mut svm = Agave::new().with_feature_set(features()).with_builtins();
    prepare(&mut svm);
    svm
}
fn jit(mode: JitMode, simd_0706: bool) -> Jit {
    let mut svm = Jit::new().with_jit_mode(mode);
    assert!(!svm.engine.simd_0706, "off by default");
    svm.engine.simd_0706 = simd_0706;
    svm.engine.set_rent(RentData { lamports_per_byte_year: 5080, ..Default::default() }); // litesvm's default
    prepare(&mut svm);
    svm
}

fn meta(pubkey: Address, is_signer: bool, is_writable: bool) -> AccountMeta {
    AccountMeta { pubkey, is_signer, is_writable }
}
fn loader_ix(tag: u32, rest: &[u8], accounts: Vec<AccountMeta>) -> Instruction {
    Instruction { program_id: LOADER, accounts, data: [&tag.to_le_bytes()[..], rest].concat() }
}
fn deploy() -> Instruction {
    let accounts = vec![meta(signer(3).pubkey(), true, true), meta(programdata_of(PROGRAM), false, true), meta(PROGRAM, false, true),
        meta(BUFFER, false, true), meta(RENT, false, false), meta(CLOCK, false, false), meta(SYSTEM, false, false),
        meta(signer(2).pubkey(), true, false)];
    loader_ix(2, &900u64.to_le_bytes(), accounts)
}
fn upgrade() -> Instruction {
    let accounts = vec![meta(programdata_of(PROGRAM), false, true), meta(PROGRAM, false, true), meta(BUFFER, false, true),
        meta(SPILL, false, true), meta(RENT, false, false), meta(CLOCK, false, false), meta(signer(2).pubkey(), true, false)];
    loader_ix(3, &[], accounts)
}
fn extend() -> Instruction {
    let accounts = vec![meta(programdata_of(PROGRAM), false, true), meta(PROGRAM, false, true), meta(SYSTEM, false, false),
        meta(signer(3).pubkey(), true, true)];
    loader_ix(6, &10_240u32.to_le_bytes(), accounts)
}
/// The same, called by a program.
fn forwarded(ix: Instruction) -> Instruction {
    let mut accounts = ix.accounts;
    accounts.push(meta(ix.program_id, false, false));
    Instruction { program_id: FORWARDER, accounts, data: ix.data }
}
fn invoke(program_id: Address) -> Instruction {
    Instruction { program_id, accounts: vec![], data: vec![] }
}
fn limit(units: u32) -> Instruction {
    Instruction { program_id: BUDGET, accounts: vec![], data: [&[2][..], &units.to_le_bytes()].concat() }
}

/// The accounts of a program that was deployed before, with this code.
fn put_live(svm: &mut impl Svm, code: &[u8], lamports: u64) {
    let programdata = |code: &[u8]| {
        account(LOADER, lamports, [&3u32.to_le_bytes()[..], &5u64.to_le_bytes(), &[1], signer(2).pubkey().as_ref(), code, &[0; 500]].concat())
    };
    // `litesvm` loads the code when it gets the program, and takes no broken one there.
    svm.put(programdata_of(PROGRAM), programdata(&elf(&[set(0, 0), EXIT])));
    let id = [&2u32.to_le_bytes()[..], programdata_of(PROGRAM).as_ref()].concat();
    svm.put(PROGRAM, Account { executable: true, ..account(LOADER, PLENTY, id) });
    svm.put(programdata_of(PROGRAM), programdata(code));
}

/// A way to bring code into a program, with what the accounts are before.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Way {
    Deploy,
    DeployAfterBudget(u32),
    Upgrade,
    UpgradeByAProgram,
    ExtendAndPay,
    Extend,
}
const WAYS: [Way; 5] = [Way::Deploy, Way::Upgrade, Way::UpgradeByAProgram, Way::ExtendAndPay, Way::Extend];
/// The ones that SIMD-0706 is about: an extension brings no new code in.
const CHECKED: [Way; 3] = [Way::Deploy, Way::Upgrade, Way::UpgradeByAProgram];

/// Brings `code` in, and runs the program in the next slot if that has worked.
fn bring(svm: &mut impl Svm, way: Way, code: &[u8]) -> Vec<(Seen, Vec<Option<Account>>)> {
    let clean = elf(&[set(0, 0), EXIT]);
    svm.put(BUFFER, buffer(code));
    let ixs = match way {
        Way::Deploy | Way::DeployAfterBudget(_) => {
            svm.put(PROGRAM, account(LOADER, PLENTY, vec![0; 36]));
            match way {
                Way::DeployAfterBudget(units) => vec![limit(units), deploy()],
                _ => vec![deploy()],
            }
        }
        Way::Upgrade | Way::UpgradeByAProgram => {
            put_live(svm, &clean, PLENTY);
            vec![if way == Way::Upgrade { upgrade() } else { forwarded(upgrade()) }]
        }
        Way::Extend | Way::ExtendAndPay => {
            put_live(svm, code, if way == Way::Extend { PLENTY } else { 10_000_000 });
            vec![extend()]
        }
    };
    let mut all = vec![svm.send(&ixs)];
    if all[0].0.result == "Ok" {
        svm.slot(SLOT + 1);
        all.push(svm.send(&[invoke(PROGRAM)]));
    }
    all
}

/// Programs that have to stay deployable.
fn deployable() -> Vec<(&'static str, Vec<Op>)> {
    let hash = alloc().3;
    vec![
        ("no call", vec![set(0, 0), EXIT]),
        ("known syscalls", vec![call("sol_log_64_"), call("sol_log_compute_units_"), EXIT]),
        ("a call of its own function", vec![(0x85, 0x10, 0, 1), EXIT, set(0, 0), EXIT]),
        ("the hash as a number", vec![set(0, hash), set(0, 0), EXIT]),
        ("the hash in both halves of a wide number", vec![(0x18, 1, 0, hash), (0, 0, 0, hash), set(0, 0), EXIT]),
        ("a syscall that Agave has and this engine not, not reached",
            vec![set(0, 0), EXIT, call("sol_curve_decompress"), call("sol_curve_pairing_map"), EXIT]),
    ]
}

/// Programs that must not be deployed with SIMD-0706, and where the call is.
fn refused() -> Vec<(&'static str, Vec<Op>, usize)> {
    vec![
        ("sol_alloc_free_", vec![set(1, 16), set(2, 0), alloc(), set(0, 0), EXIT], 2),
        ("sol_alloc_free_ that is not reached", vec![set(0, 0), EXIT, alloc(), EXIT], 2),
        ("sol_alloc_free_ as the last instruction", vec![set(0, 0), EXIT, alloc()], 2),
        ("sol_alloc_free_ after a wide number", vec![(0x18, 1, 0, 7), (0, 0, 0, 0), set(2, 0), alloc(), set(0, 0), EXIT], 3),
        ("an unknown syscall", vec![call("sol_no_such_syscall"), EXIT], 0),
        ("an unknown syscall that is not reached", vec![set(0, 0), EXIT, call("sol_no_such_syscall"), EXIT], 2),
        ("a syscall whose feature is not active", vec![set(0, 0), EXIT, call("sol_blake3"), EXIT], 2),
        ("a syscall that was removed", vec![set(0, 0), EXIT, call("sol_get_fees_sysvar"), EXIT], 2),
        ("the number 0", vec![set(0, 0), EXIT, (0x85, 0, 0, 0), EXIT], 2),
    ]
}

#[test]
fn without_the_field_every_program_is_deployed_as_on_agave() {
    let refused = refused().into_iter().map(|(what, ops, _)| (what, ops));
    for (what, ops) in deployable().into_iter().chain(refused) {
        for way in WAYS {
            let expected = bring(&mut agave(), way, &elf(&ops));
            assert_eq!(expected[0].0.result, "Ok", "{what}, {way:?}");
            for mode in MODES {
                assert_eq!(bring(&mut jit(mode, false), way, &elf(&ops)), expected, "{what}, {way:?}, {mode:?}");
            }
        }
    }
}

#[test]
fn with_the_field_other_programs_are_deployed_as_before() {
    for (what, ops) in deployable() {
        for way in WAYS {
            let expected = bring(&mut agave(), way, &elf(&ops));
            for mode in MODES {
                assert_eq!(bring(&mut jit(mode, true), way, &elf(&ops)), expected, "{what}, {way:?}, {mode:?}");
            }
        }
    }
}

#[test]
fn with_the_field_the_calls_are_refused_like_any_invalid_program() {
    // 2370 for the loader and 150 for its call of the System Program, and what the budget instruction costs.
    let budgets = [2_669, 2_670, 2_671].map(Way::DeployAfterBudget);
    for (what, ops, at) in refused() {
        for way in CHECKED.into_iter().chain(budgets) {
            let mut broken = ops.clone();
            broken[at] = BROKEN;
            // What the failed transaction leaves: the code is another one, so only the payer is compared with Agave.
            let mut reference = agave();
            let expected = bring(&mut reference, way, &elf(&broken));
            let out = way == budgets[0];
            assert_eq!(expected.len(), 1);
            assert_eq!(expected[0].0.result, if out { "ComputationalBudgetExceeded" } else { "InvalidAccountData" }, "{what}, {way:?}");
            for mode in MODES {
                let mut svm = jit(mode, true);
                let seen = bring(&mut svm, way, &elf(&ops));
                assert_eq!(seen[0].0, expected[0].0, "{what}, {way:?}, {mode:?}");
                assert_eq!(svm.read(signer(1).pubkey()).unwrap().lamports, reference.read(signer(1).pubkey()).unwrap().lamports);
                assert_eq!(svm.read(signer(3).pubkey()).unwrap().lamports, PLENTY);
                assert_eq!(svm.read(BUFFER), Some(buffer(&elf(&ops))));
                assert_eq!(svm.read(programdata_of(PROGRAM)).is_some(), !matches!(way, Way::Deploy | Way::DeployAfterBudget(_)));
                // An invalid program costs the same with the field.
                let seen = bring(&mut jit(mode, true), way, &elf(&broken));
                assert_eq!(seen, expected, "broken, {way:?}, {mode:?}");
            }
        }
    }
}

/// A program that was there before can still be extended, with the same result as without the field.
#[test]
fn with_the_field_a_program_is_extended_as_before() {
    for (what, ops, _) in refused() {
        for way in [Way::ExtendAndPay, Way::Extend] {
            let expected = bring(&mut agave(), way, &elf(&ops));
            assert_eq!(expected[0].0.result, "Ok", "{what}, {way:?}");
            for mode in MODES {
                let seen = bring(&mut jit(mode, true), way, &elf(&ops));
                assert_eq!(seen[0], expected[0], "{what}, {way:?}, {mode:?}");
                // Afterwards it runs as before too, only that its calls of `sol_alloc_free_` cost more.
                assert_eq!(seen[1].0.result, expected[1].0.result, "{what}, {way:?}, {mode:?}");
            }
        }
    }
}

/// Every name that Agave 4.3.2 has for a syscall, active or not, and some that nobody has.
const NAMES: [&str; 48] = ["abort", "sol_panic_", "sol_log_", "sol_log_64_", "sol_log_pubkey", "sol_log_compute_units_",
    "sol_create_program_address", "sol_try_find_program_address", "sol_sha256", "sol_keccak256", "sol_secp256k1_recover",
    "sol_blake3", "sol_sha512", "sol_curve_validate_point", "sol_curve_group_op", "sol_curve_multiscalar_mul",
    "sol_curve_decompress", "sol_curve_pairing_map", "sol_get_clock_sysvar", "sol_get_epoch_schedule_sysvar",
    "sol_get_fees_sysvar", "sol_get_rent_sysvar", "sol_get_last_restart_slot", "sol_get_epoch_rewards_sysvar", "sol_memcpy_",
    "sol_memmove_", "sol_memset_", "sol_memcmp_", "sol_get_processed_sibling_instruction", "sol_get_stack_height",
    "sol_set_return_data", "sol_get_return_data", "sol_invoke_signed_c", "sol_invoke_signed_rust", "sol_alloc_free_",
    "sol_alt_bn128_group_op", "sol_big_mod_exp", "sol_poseidon", "sol_remaining_compute_units", "sol_alt_bn128_compression",
    "sol_get_sysvar", "sol_get_epoch_stake", "sol_log_data", "", "sol_log", "sol_alloc_free", "entrypoint", "sol_no_such_syscall"];

#[test]
fn known_is_what_agave_knows() {
    let mut known = 0;
    for name in NAMES {
        let program = elf(&[call(name), EXIT]);
        let mut reference = agave();
        reference.load(PROGRAM, &program);
        let message = Message::new_with_blockhash(&[invoke(PROGRAM)], Some(&signer(1).pubkey()), &reference.hash());
        let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(message), &[&signer(1)]).unwrap();
        let logs = reference.send_transaction(tx).map_or_else(|e| e.meta.logs, |m| m.logs).join("\n");
        let agave_knows = !logs.contains("unsupported BPF instruction");
        known += agave_knows as usize;
        let expected = if agave_knows && name != "sol_alloc_free_" { "Ok" } else { "InvalidAccountData" };
        let seen = bring(&mut jit(JitMode::OnTheFly, true), Way::Deploy, &program);
        assert_eq!(seen[0].0.result, expected, "{name:?}, {logs}");
    }
    assert_eq!(known, 39);
}

/// Calls the syscall with each of the sizes and addresses, and returns the results.
fn calls(syscall: Op, arguments: &[(i32, i32)]) -> Vec<Op> {
    let mut ops = vec![];
    for (i, (size, address)) in arguments.iter().enumerate() {
        ops.extend([set(1, *size), set(2, *address), syscall, (0x7b, 0x0a, -8 * (i as i16 + 1), 0)]);
    }
    let len = 8 * arguments.len() as i32;
    ops.extend([(0xbf, 0xa1, 0, 0), (0x07, 1, 0, -len), set(2, len), call("sol_set_return_data"), set(0, 0), EXIT]);
    ops
}

/// Allocations, one that does not fit, a negative size, and calls that free.
const ARGUMENTS: [(i32, i32); 8] = [(16, 0), (3, 0), (8, 0), (100_000, 0), (-1, 0), (0, 0), (16, 8), (0, 1)];

#[test]
fn a_program_that_was_there_pays_for_each_call() {
    let runs = [vec![invoke(PROGRAM)], vec![invoke(PROGRAM), invoke(PROGRAM)], vec![forwarded(invoke(PROGRAM))],
        vec![limit(50_000), forwarded(invoke(PROGRAM)), invoke(PROGRAM)]];
    for n in 0..=ARGUMENTS.len() {
        let program = elf(&calls(alloc(), &ARGUMENTS[..n]));
        let paying = elf(&calls(call("sol_log_64_"), &ARGUMENTS[..n]));
        for ixs in &runs {
            let (mut free, mut logged) = (agave(), agave());
            free.load(PROGRAM, &program);
            logged.load(PROGRAM, &paying);
            let (free, logged) = (free.send(ixs).0, logged.send(ixs).0);
            assert_eq!(free.result, "Ok");
            let programs = ixs.iter().filter(|ix| ix.program_id != BUDGET).count() as u64;
            assert_eq!(logged.units, free.units + 100 * n as u64 * programs);
            for mode in MODES {
                for (simd_0706, units) in [(false, free.units), (true, logged.units)] {
                    let mut svm = jit(mode, simd_0706);
                    svm.load(PROGRAM, &program);
                    let seen = svm.send(ixs).0;
                    assert_eq!(seen, Seen { units, ..free.clone() }, "{n} calls, {mode:?}, {simd_0706}");
                }
            }
        }
    }
}

#[test]
fn a_call_that_the_budget_does_not_cover_ends_the_transaction() {
    let ops = |syscall| elf(&[set(1, 16), set(2, 0), syscall, set(1, 16), set(2, 0), syscall, set(0, 0), EXIT]);
    let mut results = std::collections::BTreeMap::new();
    // The program costs 208, called by another one more, and the budget instruction 150.
    let budgets = [150, 152, 153, 252, 253, 254, 255, 256, 257, 355, 356, 357, 358, 1_500, 1_650, 1_700, 1_750, 1_800, 1_850, 1_900];
    for units in budgets {
        for ix in [invoke(PROGRAM), forwarded(invoke(PROGRAM))] {
            let ixs = [limit(units), ix];
            let mut reference = agave();
            reference.load(PROGRAM, &ops(call("sol_log_64_")));
            let expected = reference.send(&ixs);
            *results.entry(expected.0.result.clone()).or_insert(0) += 1;
            for mode in MODES {
                let mut svm = jit(mode, true);
                svm.load(PROGRAM, &ops(alloc()));
                let seen = svm.send(&ixs);
                assert_eq!(seen.0, expected.0, "{units}, {mode:?}");
            }
        }
    }
    assert!(results["Ok"] > 3 && results["ComputationalBudgetExceeded"] > 10, "{results:?}");
}

/// The example of the proposal: `Memo1Uhk...` calls `sol_alloc_free_` 4n + 2 times for n accounts, and not at all
/// for none. It belongs to the oldest loader, whose input the engine does not write, so with accounts it runs here
/// without the engine: the same machine code and the same syscalls, on an input that the test writes.
#[test]
fn the_memo_program_costs_what_the_proposal_says() {
    let mut reference = agave();
    let memo = reference.get_account(&MEMO).unwrap().data;
    for n in 0..4u8 {
        let signers: Vec<Address> = (1..=n).map(|n| signer(n).pubkey()).collect();
        let accounts = signers.iter().map(|key| meta(*key, true, false)).collect();
        let ix = Instruction { program_id: MEMO, accounts, data: b"a memo".to_vec() };
        let expected = reference.send(&[ix.clone()]).0;
        assert_eq!(expected.result, "Ok");
        let more = if n == 0 { 0 } else { 100 * (4 * n as u64 + 2) };
        for mode in MODES {
            assert_eq!(run_alone(&memo, mode, &signers, &ix.data, syscall_trampoline), expected.units, "{n}, {mode:?}");
            let with = run_alone(&memo, mode, &signers, &ix.data, syscall_trampoline_simd_0706);
            assert_eq!(with, expected.units + more, "{n}, {mode:?}");
            for (simd_0706, more) in [(false, 0), (true, more)].into_iter().filter(|_| n == 0) {
                let mut svm = jit(mode, simd_0706);
                svm.load(MEMO, &memo);
                assert_eq!(svm.send(&[ix.clone()]).0, Seen { units: expected.units + more, ..expected.clone() });
            }
        }
    }
}

/// Runs a program of the oldest loader with these signers, and returns its compute units.
fn run_alone(elf: &[u8], mode: JitMode, signers: &[Address], data: &[u8], trampoline: unsafe extern "C" fn(u64) -> u32) -> u64 {
    let mut input = (signers.len() as u64).to_le_bytes().to_vec();
    for key in signers {
        let pays = *key == signer(1).pubkey(); // and is writable
        input.extend([255, 1, pays as u8]);
        input.extend(key.as_ref());
        input.extend([PLENTY.to_le_bytes(), [0; 8]].concat());
        input.extend([0; 32]);
        input.push(0);
        input.extend(u64::MAX.to_le_bytes());
    }
    input.extend((data.len() as u64).to_le_bytes());
    input.extend(data);
    input.extend(MEMO.as_ref());

    let loaded = parse_elf(elf).unwrap();
    let program = JitProgram::new(verify_loaded_elf(&loaded).unwrap(), loaded.rodata.clone(), loaded.rodata_vaddr, mode).unwrap();
    let (mut stack, mut heap) = (vec![0u8; 64 * 4096 * 2], vec![0u8; 32 * 1024]);
    let region = |vaddr, bytes: &mut [u8], writable| JitRegion {
        vaddr,
        len: bytes.len() as u64,
        host_ptr: bytes.as_mut_ptr() as u64,
        writable,
    };
    let mut rodata = program.rodata.clone();
    let mut ctx = JitContext::default();
    ctx.cu_remaining = 200_000;
    ctx.regs[1] = 4 << 32;
    ctx.regs[10] = (2 << 32) + 4096;
    ctx.regions = [region(2 << 32, &mut stack, 1), region(4 << 32, &mut input, 1), region(3 << 32, &mut heap, 1),
        region(program.rodata_vaddr, &mut rodata, 0)];
    ctx.stack_bias = ctx.regions[0].host_ptr.wrapping_sub(ctx.regions[0].vaddr);
    let (mut logs, mut returned) = (vec![], ([0; 32], vec![]));
    let mut accounts: Vec<InvokeAccount> = vec![];
    let mut written = serialize_parameters(&MEMO.to_bytes(), &accounts, data);
    let mut state = SyscallState {
        program_id: MEMO.to_bytes(),
        stack_height: 1,
        clock: ClockData::default(),
        rent: RentData::default(),
        slot_hashes: None,
        logs: &mut logs,
        return_data: &mut returned,
        caller_accounts: &mut accounts,
        ser_input: &mut written,
        cpi_cb: &mut |_, _, _, _, _, _, _, _, _| Err(1),
        custom_error: None,
        heap_pos: 0,
    };
    ctx.user_data = &mut state as *mut SyscallState<'_> as *mut std::ffi::c_void;
    let exit = unsafe { program.run(&mut ctx, trampoline) }.unwrap();
    assert_eq!((exit, ctx.regs[0]), (ExitCode::Ok, 0));
    200_000 - ctx.cu_remaining as u64
}

#[test]
fn every_version_of_sbpf_pays() {
    for version in [Version::V0, Version::V1, Version::V2, Version::V3] {
        for mode in MODES {
            let units = |simd_0706| {
                let mut engine = SvmEngine::new().with_jit_mode(mode);
                engine.simd_0706 = simd_0706;
                let ops = [set(1, 16), set(2, 0), alloc(), set(2, 1), alloc(), set(0, 0), EXIT];
                engine.add_raw_program(PROGRAM.to_bytes(), version, &code(&ops), vec![]).unwrap();
                let mut left = 1_000i64;
                let mut returned = ([0; 32], vec![]);
                engine
                    .invoke_instruction(&PROGRAM.to_bytes(), &[], &mut [], &mut left, &mut vec![], &mut returned, 1)
                    .unwrap();
                1_000 - left
            };
            assert_eq!((units(false), units(true)), (7, 207), "{version:?}, {mode:?}");
        }
    }
}

/// The proposal refuses new deployments only: a program that is there with an unknown syscall runs until it calls it.
#[test]
fn a_program_that_was_there_with_an_unknown_syscall_still_runs() {
    // With data it calls the syscall.
    let program = elf(&[(0x79, 0x23, -8, 0), (0x15, 3, 1, 0), call("sol_no_such_syscall"), set(0, 0), EXIT]);
    let mut reference = agave();
    reference.load(PROGRAM, &program);
    for (data, units) in [(vec![], 4), (vec![1], 200_000)] {
        let ix = Instruction { data, ..invoke(PROGRAM) };
        let expected = reference.send(&[ix.clone()]).0;
        assert_eq!(expected.units, units);
        for mode in MODES {
            for simd_0706 in [false, true] {
                let mut svm = jit(mode, simd_0706);
                svm.load(PROGRAM, &program);
                assert_eq!(svm.send(&[ix.clone()]).0, expected, "{mode:?}, {simd_0706}");
            }
        }
    }
}

/// A program from before the upgrade, over the activation.
#[test]
fn a_deployed_program_over_the_activation() {
    let clean = elf(&[set(0, 0), EXIT]);
    let allocates = elf(&[set(1, 16), set(2, 0), alloc(), set(0, 0), EXIT]);
    for mode in MODES {
        let mut svm = jit(mode, false);
        let mut slot = SLOT;
        let mut step = |svm: &mut Jit, ix: Instruction, result: &str, units: u64| {
            slot += 1;
            svm.slot(slot);
            let seen = svm.send(&[ix]).0;
            assert_eq!((seen.result.as_str(), seen.units), (result, units), "slot {slot}, {mode:?}");
        };
        svm.put(PROGRAM, account(LOADER, PLENTY, vec![0; 36]));
        svm.put(BUFFER, buffer(&allocates));
        step(&mut svm, deploy(), "Ok", 2_520);
        step(&mut svm, invoke(PROGRAM), "Ok", 5);
        svm.engine.simd_0706 = true;
        step(&mut svm, invoke(PROGRAM), "Ok", 105);
        step(&mut svm, extend(), "Ok", 2_520);
        step(&mut svm, invoke(PROGRAM), "Ok", 105);
        svm.put(BUFFER, buffer(&allocates));
        step(&mut svm, upgrade(), "InvalidAccountData", 2_370);
        step(&mut svm, invoke(PROGRAM), "Ok", 105); // it is still there
        svm.put(BUFFER, buffer(&clean));
        step(&mut svm, upgrade(), "Ok", 2_370);
        step(&mut svm, invoke(PROGRAM), "Ok", 2);
        step(&mut svm, extend(), "Ok", 2_520);
    }
}

/// Without the field a program that the loader refuses costs what it did, and other builtins do not change with it.
#[test]
fn other_costs_do_not_change() {
    let broken = elf(&[BROKEN, EXIT]);
    let table = Address::new_from_array(ADDRESS_LOOKUP_TABLE_PROGRAM_ID);
    for mode in MODES {
        for (way, units) in [(Way::Deploy, 2_370), (Way::Upgrade, 2_370), (Way::ExtendAndPay, 2_370), (Way::Extend, 2_370)] {
            let seen = bring(&mut jit(mode, false), way, &broken);
            assert_eq!((seen[0].0.result.as_str(), seen[0].0.units), ("InvalidAccountData", units), "{way:?}");
        }
        for ix in [invoke(table), invoke(LOADER), limit(1_000), invoke(SYSTEM)] {
            let [before, after] = [false, true].map(|simd_0706| jit(mode, simd_0706).send(&[ix.clone()]));
            assert_eq!(before, after);
        }
    }
}
