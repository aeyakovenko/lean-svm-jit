//! The data of each account is a region of its own (SIMD-0460): what loads, stores, merged accesses, syscalls and
//! calls may touch, compared with real `litesvm` in both JIT modes. So are the stack frames, which have no gap between
//! them with it.

use agave_feature_set::{account_data_direct_mapping, syscall_parameter_address_restrictions, FeatureSet};
use agave_feature_set::virtual_address_space_adjustments;
use lean_svm_jit::crypto::murmur3_32;
use lean_svm_jit::{JitMode, LiteSVM as Jit};
use litesvm::LiteSVM as Agave;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Hash, Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

const INPUT: u64 = 4 << 32;
const HEAP: u64 = 3 << 32;
const ROOM: u64 = 10 * 1024;
const FUNDS: u64 = 1_000_000_000;
const MINE: Address = Address::new_from_array([7; 32]);
const OTHERS: Address = Address::new_from_array([8; 32]);
/// Data length, whether it is writable, and the owner of each account.
const ACCOUNTS: [(u64, bool, Address); 6] =
    [(16, true, MINE), (24, false, MINE), (13, true, OTHERS), (16, false, OTHERS), (0, true, MINE), (32, true, MINE)];

type Op = (u8, u8, i16, i32);
const EXIT: [Op; 2] = [(0xb7, 0, 0, 0), (0x95, 0, 0, 0)];

fn elf(ops: &[Op]) -> Vec<u8> {
    let text: Vec<u8> = ops
        .iter()
        .flat_map(|(code, regs, off, imm)| [&[*code, *regs][..], &off.to_le_bytes(), &imm.to_le_bytes()].concat())
        .collect();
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

/// The same for sBPF v0, which needs a section for the code.
fn elf_v0(ops: &[Op]) -> Vec<u8> {
    let text = elf(ops).split_off(120);
    let names = b"\0.text\0.shstrtab\0";
    let (size, names_at) = (text.len() as u64, 120 + text.len() as u64);
    let sections_at = (names_at + names.len() as u64).next_multiple_of(8);
    let mut elf = vec![0u8; 120];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    elf.extend([&text[..], names].concat());
    elf.resize(sections_at as usize + 3 * 64, 0);
    let mut put = |at: u64, v: u64, n: usize| elf[at as usize..][..n].copy_from_slice(&v.to_le_bytes()[..n]);
    for (at, v, n) in [(16, 3, 2), (18, 247, 2), (20, 1, 4), (24, 120, 8), (32, 64, 8), (40, sections_at, 8), (52, 64, 2),
        (54, 56, 2), (56, 1, 2), (58, 64, 2), (60, 3, 2), (62, 2, 2), (64, 1, 4), (68, 5, 4), (72, 120, 8), (80, 120, 8),
        (88, 120, 8), (96, size, 8), (104, size, 8), (112, 8, 8)] {
        put(at, v, n);
    }
    for (section, values) in [(1, [1 | 1 << 32, 6, 120, 120, size]), (2, [7 | 3 << 32, 0, 0, names_at, names.len() as u64])] {
        for (i, v) in values.into_iter().enumerate() {
            put(sections_at + section * 64 + 8 * i as u64, v, 8);
        }
    }
    elf
}

fn lddw(reg: u8, v: u64) -> [Op; 2] {
    [(0x18, reg, 0, v as i32), (0, 0, 0, (v >> 32) as i32)]
}

fn syscall(name: &[u8]) -> Op {
    (0x85, 0, 0, murmur3_32(name) as i32)
}

/// Address of the data of account `n`, given the data lengths of the accounts.
fn data_at(lens: &[u64], n: usize) -> u64 {
    INPUT + 8 + 88 + lens[..n].iter().map(|len| 88 + (len + ROOM).next_multiple_of(8) + 8).sum::<u64>()
}

fn features() -> FeatureSet {
    let mut features = Agave::mainnet_feature_set();
    for id in [virtual_address_space_adjustments::ID, syscall_parameter_address_restrictions::ID] {
        features.activate(&id, 0);
    }
    features.deactivate(&account_data_direct_mapping::ID);
    features
}

/// `litesvm` with those features, which have to be there before its builtins.
fn agave() -> Agave {
    Agave::default()
        .with_feature_set(features())
        .with_builtins()
        .with_lamports(1_000_000 * FUNDS)
        .with_sysvars()
        .with_feature_accounts()
        .with_default_programs()
        .with_sigverify(true)
        .with_blockhash_check(true)
}

/// The name of an instruction's error, which the engines wrap differently.
fn name_of(err: String) -> String {
    let mut name = err.as_str();
    for wrapper in ["InstructionError(0, ", "Builtin(", "RuntimeViolation(\""] {
        name = name.strip_prefix(wrapper).unwrap_or(name);
    }
    let end = name.find(|c: char| !c.is_alphanumeric()).unwrap_or(name.len());
    match &name[..end] {
        "AccessViolation" | "CallDepthExceeded" | "OutOfCompute" => "ProgramFailedToComplete".to_string(),
        other => other.to_string(),
    }
}

fn key(n: usize) -> Address {
    Address::new_from_array([100 + n as u8; 32])
}

/// Runs `$ix` on fresh accounts: the result, the compute units and the accounts.
macro_rules! send {
    ($svm:expr, $program:expr, $signers:expr, $metas:expr, $data:expr) => {{
        let signers: Vec<&Keypair> = $signers;
        let ix = Instruction { program_id: $program, accounts: $metas, data: $data };
        let hash: Hash = $svm.latest_blockhash();
        let message = Message::new_with_blockhash(&[ix], Some(&signers[0].pubkey()), &hash);
        let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(message), &signers).unwrap();
        match $svm.send_transaction(tx) {
            Ok(meta) => ("ok".to_string(), meta.compute_units_consumed),
            Err(failed) => (name_of(format!("{:?}", failed.err)), failed.meta.compute_units_consumed),
        }
    }};
}

/// Runs every program on the same accounts, the way `with` gives its instruction data.
macro_rules! run_all {
    ($svm:expr, $programs:expr, $elf:expr) => {{
        let mut svm = $svm;
        let payer = Keypair::new_from_array([3; 32]);
        svm.airdrop(&payer.pubkey(), FUNDS).unwrap();
        let metas: Vec<AccountMeta> = ACCOUNTS
            .iter()
            .enumerate()
            .map(|(n, &(_, writable, _))| AccountMeta { pubkey: key(n), is_signer: false, is_writable: writable })
            .collect();
        let mut seen = Vec::new();
        for ops in $programs {
            for (n, &(len, _, owner)) in ACCOUNTS.iter().enumerate() {
                let account = Account { lamports: FUNDS, data: vec![n as u8 + 1; len as usize], owner, ..Default::default() };
                svm.set_account(key(n), account).unwrap();
            }
            svm.add_program(MINE, &$elf(ops)).unwrap();
            svm.expire_blockhash();
            let result = send!(svm, MINE, vec![&payer], metas.clone(), vec![]);
            let data: Vec<Vec<u8>> = (0..ACCOUNTS.len()).map(|n| svm.get_account(&key(n)).unwrap().data).collect();
            seen.push((result, data));
        }
        seen
    }};
}

/// Compares every program on both engines; returns how often each result was seen.
fn compare(programs: &[Vec<Op>]) -> std::collections::BTreeMap<String, usize> {
    compare_as(elf, programs)
}

fn compare_as(elf: fn(&[Op]) -> Vec<u8>, programs: &[Vec<Op>]) -> std::collections::BTreeMap<String, usize> {
    let expected = run_all!(agave(), programs, elf);
    for mode in [JitMode::OnTheFly, JitMode::Eager] {
        let seen = run_all!(Jit::new().with_jit_mode(mode), programs, elf);
        let cases = programs.iter().zip(&seen).zip(&expected);
        let wrong: Vec<_> = cases.filter(|((_, seen), expected)| seen != expected).collect();
        for ((ops, seen), expected) in wrong.iter().take(9) {
            println!("{mode:?}: {:?}, on Agave {:?}: {ops:x?}", seen.0, expected.0);
        }
        assert!(wrong.is_empty(), "{mode:?}: {} of {} differ", wrong.len(), programs.len());
    }
    let mut counts = std::collections::BTreeMap::new();
    for ((result, _), _) in expected {
        *counts.entry(result).or_default() += 1;
    }
    println!("{counts:#?}");
    counts
}

fn assert_every_result(counts: &std::collections::BTreeMap<String, usize>) {
    for result in ["ok", "InvalidRealloc", "AccountDataTooSmall", "ReadonlyDataModified", "ExternalAccountDataModified",
        "ProgramFailedToComplete"] {
        assert!(counts.keys().any(|k| k.contains(result)), "no case ended with {result}");
    }
}

/// Offsets from the data of an account around each border of its region.
fn borders(len: u64) -> Vec<i64> {
    let (len, end) = (len as i64, (len + ROOM) as i64);
    let near = |x: i64| [x - 9, x - 8, x - 7, x - 4, x - 1, x, x + 1, x + 8];
    let mut all: Vec<i64> = [near(0), near(len), near(end)].concat();
    all.sort();
    all.dedup();
    all
}

#[test]
fn single_accesses_and_syscalls() {
    let lens = ACCOUNTS.map(|a| a.0);
    let mut programs = Vec::new();
    for n in 0..ACCOUNTS.len() {
        for off in borders(lens[n]) {
            let at = lddw(3, data_at(&lens, n).wrapping_add_signed(off));
            for body in [
                vec![(0x71, 0x34, 0, 0)],
                vec![(0x79, 0x34, 0, 0)],
                vec![(0x73, 0x13, 0, 0)],
                vec![(0x7a, 0x03, 0, 9)],
                // A longer account can be read, too.
                vec![(0x7a, 0x03, 0, 9), (0x79, 0x34, 8, 0)],
                // memset(at, 5, 8)
                vec![(0xbf, 0x31, 0, 0), (0xb7, 2, 0, 5), (0xb7, 3, 0, 8), syscall(b"sol_memset_")],
                // memcpy(heap, at, 8)
                [&lddw(1, HEAP)[..], &[(0xbf, 0x32, 0, 0), (0xb7, 3, 0, 8), syscall(b"sol_memcpy_")]].concat(),
                // The same after a store that makes the account longer.
                [&[(0x7a, 0x03, 0, 9)], &lddw(1, HEAP)[..], &[(0xbf, 0x32, 0, 0), (0xb7, 3, 0, 16), syscall(b"sol_memcpy_")]].concat(),
            ] {
                programs.push([&at[..], &body, &EXIT].concat());
            }
        }
    }
    assert_every_result(&compare(&programs));
}

#[test]
fn accesses_that_are_checked_together() {
    let lens = ACCOUNTS.map(|a| a.0);
    let mut state = 31u64;
    let mut random = |below: usize| {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        (state >> 33) as usize % below
    };
    let mut programs = Vec::new();
    for _ in 0..600 {
        let n = random(ACCOUNTS.len());
        let around = borders(lens[n]);
        let store = random(2) == 1;
        // Mostly the header and the data, where programs read across the border.
        let few = [around.len(), 12][random(2)];
        let mut ops = lddw(3, data_at(&lens, n)).to_vec();
        for _ in 0..2 + random(4) {
            let (off, size) = (around[random(few)] as i16, [0x71, 0x69, 0x61, 0x79][random(4)]);
            ops.push(match (store, random(2)) {
                (false, _) => (size, 0x35, off, 0),
                (true, 0) => (size + 2, 0x13, off, 0),
                (true, _) => (size + 1, 0x03, off, -3),
            });
        }
        programs.push([&ops[..], &EXIT].concat());
    }
    let counts = compare(&programs);
    assert_every_result(&counts);
    assert!(counts["ok"] > 50);
}

#[test]
fn an_account_keeps_the_length_the_program_gives_it() {
    let lens = ACCOUNTS.map(|a| a.0);
    let mut programs = Vec::new();
    for n in 0..ACCOUNTS.len() {
        for new_len in [0, 1, lens[n], lens[n] + 1, lens[n] + 100, lens[n] + ROOM, lens[n] + ROOM + 1] {
            for touch in [None, Some(0), Some(lens[n]), Some(lens[n] + 96)] {
                let mut ops = lddw(3, data_at(&lens, n)).to_vec();
                ops.push((0x7a, 0x03, -8, new_len as i32));
                ops.extend(touch.map(|off| (0x72, 0x03, off as i16, 77)));
                programs.push([&ops[..], &EXIT].concat());
            }
        }
    }
    assert!(compare(&programs)["ok"] > 20);
}

/// Calls the system program to create account 1 (paid for by account 0) with 16 bytes for `owner`, then runs `then`
/// with the address of its data in `r3`.
fn create_then(owner: Address, then: &[Op]) -> Vec<Op> {
    let lens = [0, 0, 14];
    let mut words = Vec::new();
    let mut put = |at: u64, values: &[u64]| {
        let at = HEAP + at;
        words.extend(values.iter().enumerate().map(|(i, &v)| (at + 8 * i as u64, v)));
        at
    };
    let key = |n: usize| data_at(&lens, n) - 80;
    let flags = 0x0101;
    let infos: Vec<u64> = (0..2)
        .flat_map(|n| [key(n), key(n) + 64, 0, data_at(&lens, n), key(n) + 32, u64::MAX, flags])
        .collect();
    let infos = put(0, &infos);
    let metas = put(200, &[key(0), flags, key(1), flags]);
    let owner: Vec<u64> = owner.as_ref().chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    // The instruction's number has 4 bytes, so the data starts in the middle of a word.
    put(296, &[0, FUNDS, 16]);
    put(320, &owner);
    let ix = put(400, &[key(2), metas, 2, HEAP + 300, 52]);
    let mut ops = Vec::new();
    for (at, v) in words {
        ops.extend([&lddw(3, at)[..], &lddw(4, v), &[(0x7b, 0x43, 0, 0)]].concat());
    }
    ops.extend([&lddw(1, ix)[..], &lddw(2, infos), &[(0xb7, 3, 0, 2), (0xb7, 4, 0, 0), (0xb7, 5, 0, 0)]].concat());
    ops.push(syscall(b"sol_invoke_signed_c"));
    [&ops[..], &lddw(3, data_at(&lens, 1)), then, &EXIT].concat()
}

#[test]
fn a_call_changes_what_the_caller_may_touch() {
    let (payer, new) = (Keypair::new_from_array([3; 32]), Keypair::new_from_array([4; 32]));
    let metas = vec![
        AccountMeta::new(payer.pubkey(), true),
        AccountMeta::new(new.pubkey(), true),
        AccountMeta::new_readonly(Address::default(), false),
    ];
    macro_rules! run {
        ($svm:expr, $ops:expr) => {{
            let mut svm = $svm;
            svm.airdrop(&payer.pubkey(), 10 * FUNDS).unwrap();
            svm.add_program(MINE, &elf($ops)).unwrap();
            let result = send!(svm, MINE, vec![&payer, &new], metas.clone(), vec![]);
            (result, svm.get_account(&new.pubkey()).map(|a| (a.data, a.owner)))
        }};
    }
    let mut results = Vec::new();
    for owner in [MINE, OTHERS] {
        for then in [
            vec![],
            vec![(0x79, 0x34, 8, 0)],
            vec![(0x79, 0x34, 9, 0)],
            vec![(0x7a, 0x03, 0, 5)],
            vec![(0x7a, 0x03, 8, 5), (0x7a, 0x03, 0, 5)],
            // Longer than the callee made it, and then reported as such.
            vec![(0x7a, 0x03, 9, 5), (0x7a, 0x03, -8, 17)],
            vec![(0x72, 0x03, ROOM as i16 - 1, 5)],
            vec![(0x72, 0x03, ROOM as i16, 5)],
        ] {
            let ops = create_then(owner, &then);
            let expected = run!(agave(), &ops);
            for mode in [JitMode::OnTheFly, JitMode::Eager] {
                assert_eq!(run!(Jit::new().with_jit_mode(mode), &ops), expected, "{mode:?}: {then:x?}");
            }
            println!("{then:x?}: {:?}", expected.0);
            results.push(expected.0 .0);
        }
    }
    assert!(results[..6].iter().filter(|r| *r == "ok").count() == 5, "{results:?}");
    assert!(results[11].contains("ExternalAccountDataModified"), "{results:?}");
}

/// Each call gets the next 4096 bytes of the stack, 64 in all, in sBPF v0 as in v3.
#[test]
fn stack_frames_follow_each_other() {
    const FRAME: i32 = 4096;
    let account = lddw(3, data_at(&ACCOUNTS.map(|a| a.0), 0));
    // Stores two words of the first frame in the account, where the test sees them.
    let show = [(0x79, 0xa4, -8, 0), (0x7b, 0x43, 0, 0), (0x79, 0xa4, -4096, 0), (0x7b, 0x43, 8, 0)];
    let at = |from_r10: i32| [(0xbf, 0xa2, 0, 0), (0x07, 2, 0, from_r10)];
    let mut programs = Vec::new();
    for frames in [-2, -1, 0, 1, 2, 62, 63, 64, 126, 127] {
        for near in [-9, -8, -4, 0, 8] {
            let target = at(frames * FRAME + near);
            // The first frame writes there, and a called one does.
            programs.push([&account[..], &target, &[(0x7a, 2, 0, 9)], &show, &EXIT].concat());
            let call = [(0x7a, 10, -8, 7), (0x7a, 10, -4096, 8), (0x85, 0x10, 0, show.len() as i32 + 2)];
            programs.push([&account[..], &call, &show, &EXIT, &target, &[(0x7a, 2, 0, 9)], &EXIT].concat());
        }
    }
    for calls in [1, 2, 62, 63, 64, 65] {
        // Every frame keeps how many calls are left, and adds it up on the way back.
        programs.push(
            [
                &account[..],
                &[(0xb7, 2, 0, calls), (0xb7, 5, 0, 0), (0x85, 0x10, 0, 3), (0x7b, 0x53, 0, 0)],
                &EXIT,
                &[(0x7b, 0x2a, -8, 0), (0x07, 2, 0, -1), (0x15, 2, 1, 0), (0x85, 0x10, 0, -4)],
                &[(0x79, 0xa4, -8, 0), (0x0f, 0x45, 0, 0), (0x95, 0, 0, 0)],
            ]
            .concat(),
        );
    }
    for elf in [elf, elf_v0] {
        let counts = compare_as(elf, &programs);
        assert!(counts["ok"] > 40 && counts.len() > 1);
    }
}

/// Whatever a program did with its stack, the next one finds zeros, also where it has no frame yet.
#[test]
fn the_next_program_finds_an_empty_stack() {
    const STACK: u64 = 2 << 32;
    const SIZE: u64 = 256 * 1024;
    // Reads all of it, and fails if a word is not 0.
    let read_all = [
        &lddw(1, STACK)[..],
        &lddw(2, STACK + SIZE),
        &[(0xb7, 0, 0, 0), (0x79, 0x13, 0, 0), (0x4f, 0x30, 0, 0), (0x07, 1, 0, 8), (0x5d, 0x21, -4, 0), (0x95, 0, 0, 0)],
    ]
    .concat();
    let fail = [(0xb7, 0, 0, 1), (0x95, 0, 0, 0)];
    let fault = [&lddw(1, 0)[..], &[(0x7a, 1, 0, 1)], &EXIT].concat();
    let for_ever = [(0x05, 0, -1, 0)];
    let ends = [&EXIT[..], &fail, &fault, &for_ever];
    let mut writers = Vec::new();
    for at in (0..=SIZE).step_by(16 * 1024).flat_map(|edge| [edge.wrapping_sub(8), edge, edge + 4088]) {
        for end in ends {
            writers.push([&lddw(1, STACK.wrapping_add(at))[..], &[(0x7a, 1, 0, -1)], end].concat());
        }
    }
    for (from, len) in [(0, 1), (0, SIZE), (16_383, 2), (40_000, 30_000), (SIZE - 1, 1), (SIZE - 1, 2), (SIZE, 1), (9, SIZE)] {
        let memset = [&lddw(1, STACK + from)[..], &[(0xb7, 2, 0, 255)], &lddw(3, len), &[syscall(b"sol_memset_")]].concat();
        writers.push([&memset[..], &EXIT].concat());
        writers.push([&memset[..], &fail].concat());
    }
    for calls in [0, 1, 2, 3, 4, 5, 15, 16, 62, 63, 64] {
        for end in ends {
            // Each frame is written at both ends, by accesses at a fixed place. The deepest one ends the program.
            let frame = [(0x7a, 10, -8, -1), (0x72, 10, -4096, -1), (0x15, 1, 3, 0), (0x07, 1, 0, -1)];
            let direct = [(0x85, 0x10, 0, -5), (0x95, 0, 0, 0)];
            writers.push([&[(0xb7, 1, 0, calls)], &frame[..], &direct, &[(0x05, 0, 0, 0)], end].concat());
        }
    }
    let programs: Vec<Vec<Op>> = writers.into_iter().flat_map(|w| [w, read_all.clone()]).collect();
    for elf in [elf, elf_v0] {
        let programs: Vec<_> = if elf(&EXIT) == elf_v0(&EXIT) {
            // v0 names its syscalls in a table that these files do not have
            programs.chunks(2).filter(|c| !c[0].iter().any(|op| op.0 == 0x85 && op.1 == 0)).flatten().cloned().collect()
        } else {
            programs.clone()
        };
        let expected = run_all!(agave(), &programs, elf);
        assert!(expected.iter().skip(1).step_by(2).all(|((result, _), _)| result == "ok"));
        compare_as(elf, &programs);
    }
}

/// Long rows of accesses that go back and forth between accounts, and make some of them longer.
#[test]
fn accesses_change_between_accounts() {
    let lens = ACCOUNTS.map(|a| a.0);
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = |n: u64| {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (x >> 33) % n
    };
    let mut programs = Vec::new();
    for _ in 0..600 {
        let few = [random(6) as usize, random(6) as usize, random(6) as usize];
        let mut ops = Vec::new();
        for _ in 0..12 {
            let n = few[random(3) as usize];
            let (len, writable, owner) = ACCOUNTS[n];
            let store = writable && owner == MINE && random(2) == 0 || random(60) == 0;
            // Mostly inside; a store also behind the end, and sometimes where nothing is
            let off = match random(40) {
                0 => borders(len)[random(borders(len).len() as u64) as usize],
                1..=8 if store => random(ROOM - 8) as i64,
                _ if len >= 8 => random(len - 7) as i64,
                _ => -8,
            };
            ops.extend(lddw(1, data_at(&lens, n).wrapping_add(off as u64)));
            ops.push(if store { (0x7a, 1, 0, random(1000) as i32) } else { (0x79, 0x12, 0, 0) });
            if !store {
                ops.extend([(0x0f, 0x26, 0, 0)]);
            }
        }
        // What was read is shown in the last account.
        ops.extend(lddw(1, data_at(&lens, 5)));
        programs.push([&[(0xb7, 6, 0, 0)], &ops[..], &[(0x7b, 0x61, 0, 0)], &EXIT].concat());
    }
    let counts = compare(&programs);
    assert!(counts["ok"] > 100 && counts.len() > 2, "{counts:?}");
}

/// A region known from before a call is as long after it as the called program left it.
#[test]
fn a_call_makes_an_account_shorter() {
    let (payer, callee, short, other) = (Keypair::new_from_array([3; 32]), OTHERS, key(0), key(1));
    let lens = [32, 32, 14];
    let account = |owner| Account { lamports: FUNDS, data: vec![5; 32], owner, ..Default::default() };
    // Sets the length of its first account to 16.
    let shrink = [&lddw(1, INPUT + 8 + 80)[..], &[(0x7a, 1, 0, 16)], &EXIT].concat();
    let metas = vec![AccountMeta::new(short, false), AccountMeta::new(other, false), AccountMeta::new_readonly(callee, false)];
    macro_rules! run {
        ($svm:expr, $ops:expr) => {{
            let mut svm = $svm;
            svm.airdrop(&payer.pubkey(), 10 * FUNDS).unwrap();
            svm.set_account(short, account(OTHERS)).unwrap();
            svm.set_account(other, account(MINE)).unwrap();
            svm.add_program(MINE, &elf($ops)).unwrap();
            svm.add_program(OTHERS, &elf(&shrink)).unwrap();
            send!(svm, MINE, vec![&payer], metas.clone(), vec![])
        }};
    }
    let info = |n: usize| {
        let at = data_at(&lens, n);
        [at - 80, at - 16, 32, at, at - 48, u64::MAX, 0x0100]
    };
    let read = |n: usize, off: u64| [&lddw(1, data_at(&lens, n) + off)[..], &[(0x79, 0x12, 0, 0)]].concat();
    let mut results = Vec::new();
    for before in [vec![], vec![0], vec![0, 1], vec![0, 1, 0], vec![1, 0], vec![1, 0, 1]] {
        for after in [vec![(0, 8)], vec![(0, 9)], vec![(0, 24)], vec![(1, 24), (0, 24)], vec![(1, 24), (0, 8), (1, 0)]] {
            let mut ops: Vec<Op> = before.iter().flat_map(|&n| read(n, 24)).collect();
            let words = [(0, info(0).to_vec()), (56, info(1).to_vec()), (200, vec![data_at(&lens, 0) - 80, 1]),
                (400, vec![data_at(&lens, 2) - 80, HEAP + 200, 1, HEAP + 300, 0])];
            for (at, values) in words {
                for (i, v) in values.into_iter().enumerate() {
                    ops.extend([&lddw(3, HEAP + at + 8 * i as u64)[..], &lddw(4, v), &[(0x7b, 0x43, 0, 0)]].concat());
                }
            }
            ops.extend([&lddw(1, HEAP + 400)[..], &lddw(2, HEAP), &[(0xb7, 3, 0, 2), (0xb7, 4, 0, 0), (0xb7, 5, 0, 0)]].concat());
            ops.push(syscall(b"sol_invoke_signed_c"));
            ops.extend(after.iter().flat_map(|&(n, off)| read(n, off)));
            ops.extend(EXIT);
            let expected = run!(agave(), &ops);
            for mode in [JitMode::OnTheFly, JitMode::Eager] {
                assert_eq!(run!(Jit::new().with_jit_mode(mode), &ops), expected, "{mode:?}: {before:?}, {after:?}");
            }
            results.push(expected.0);
        }
    }
    println!("{results:?}");
    let count = |name: &str| results.iter().filter(|r| r.contains(name)).count();
    assert_eq!((count("ok"), count("AccountDataTooSmall")), (12, 18), "{results:?}");
}

/// An account that is cut, passed to a call and made longer again has zeros where it was cut, and its old bytes if it
/// was not passed.
#[test]
fn a_call_clears_what_was_cut_off() {
    let (payer, cut, other) = (Keypair::new_from_array([3; 32]), key(0), key(1));
    let lens = [32, 32, 14];
    let account = || Account { lamports: FUNDS, data: (1..=32).collect(), owner: MINE, ..Default::default() };
    let metas = vec![AccountMeta::new(cut, false), AccountMeta::new(other, false), AccountMeta::new_readonly(OTHERS, false)];
    let mut programs = Vec::new();
    for passed in [0, 1] {
        for write in [None, Some(24), Some(40), Some(ROOM + 24)] {
            for len in [0u64, 1, 8, 13, 31, 32, 48] {
                for told in [len, 32, 20] {
                    for then in [0u64, 12, 32, 48, ROOM + 32] {
                        let (data, set_len) = (data_at(&lens, 0), |len: u64| (0x7a, 0x03, -8, len as i32));
                        let info = |n: usize, len: u64| {
                            let at = data_at(&lens, n);
                            [at - 80, at - 16, len, at, at - 48, u64::MAX, 0x0100]
                        };
                        let mut ops: Vec<Op> = lddw(3, data).to_vec();
                        ops.extend(write.map(|off| (0x7a, 0x03, off as i16, 7)));
                        ops.push(set_len(len));
                        let words = [(0, info(0, told).to_vec()), (56, info(1, 32).to_vec()), (200, vec![data_at(&lens, passed) - 80, 1]),
                            (400, vec![data_at(&lens, 2) - 80, HEAP + 200, 1, HEAP + 300, 0])];
                        for (at, values) in words {
                            for (i, v) in values.into_iter().enumerate() {
                                ops.extend([&lddw(3, HEAP + at + 8 * i as u64)[..], &lddw(4, v), &[(0x7b, 0x43, 0, 0)]].concat());
                            }
                        }
                        ops.extend([&lddw(1, HEAP + 400)[..], &lddw(2, HEAP), &[(0xb7, 3, 0, 2), (0xb7, 4, 0, 0), (0xb7, 5, 0, 0)]].concat());
                        ops.push(syscall(b"sol_invoke_signed_c"));
                        ops.extend([&lddw(3, data)[..], &[set_len(then)], &EXIT].concat());
                        programs.push(((passed, write, len, told, then), ops));
                    }
                }
            }
        }
    }
    macro_rules! run {
        ($svm:expr) => {{
            let mut svm = $svm;
            svm.airdrop(&payer.pubkey(), 10 * FUNDS).unwrap();
            svm.add_program(OTHERS, &elf(&EXIT)).unwrap();
            let mut seen = Vec::new();
            for (_, ops) in &programs {
                svm.set_account(cut, account()).unwrap();
                svm.set_account(other, account()).unwrap();
                svm.add_program(MINE, &elf(ops)).unwrap();
                svm.expire_blockhash();
                let result = send!(svm, MINE, vec![&payer], metas.clone(), vec![]);
                seen.push((result, svm.get_account(&cut).unwrap().data));
            }
            seen
        }};
    }
    let expected = run!(agave());
    for mode in [JitMode::OnTheFly, JitMode::Eager] {
        let seen = run!(Jit::new().with_jit_mode(mode));
        let wrong: Vec<_> = programs.iter().zip(&seen).zip(&expected).filter(|((_, a), b)| a != b).collect();
        for (((case, _), seen), expected) in wrong.iter().take(9) {
            println!("{case:?}: {:?} {:?}, on Agave {:?} {:?}", seen.0, &seen.1[..seen.1.len().min(48)], expected.0, &expected.1[..expected.1.len().min(48)]);
        }
        assert!(wrong.is_empty(), "{mode:?}: {} of {} differ", wrong.len(), programs.len());
    }
    // Both kinds have to be among them: old bytes that are gone, and that are still there.
    let back = |p: usize, last: u8| programs.iter().zip(&expected).any(|((c, _), (r, data))| {
        (c.0, c.1, c.2, c.4) == (p, None, 0, 32) && r.0 == "ok" && data[31] == last
    });
    assert!(back(0, 0) && back(1, 32));
}
