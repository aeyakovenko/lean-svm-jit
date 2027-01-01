//! What a program finds in its stack, and in the accounts it goes back and forth between, next to litesvm: the engine
//! clears only the part of the stack that was used, and finds the input region used before by itself.
#![cfg(feature = "litesvm-compat")]

use agave_feature_set::{account_data_direct_mapping, syscall_parameter_address_restrictions, FeatureSet};
use agave_feature_set::virtual_address_space_adjustments;
use lean_svm_jit::crypto::murmur3_32;
use lean_svm_jit::{JitMode, LiteSVM};
use litesvm::LiteSVM as Reference;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::Message;
use solana_signer::Signer;
use solana_transaction::Transaction;

const STACK: u64 = 0x2_0000_0000;
const STACK_LEN: u64 = 64 * 4096;
const FIRST: u64 = 0x4_0000_0008;
/// From one account with 64 bytes of data to the next one.
const STRIDE: u64 = 88 + 64 + 10 * 1024 + 8;

/// A program written by hand, sBPF v3, or v0 if `.1` says so.
#[derive(Default)]
struct Asm(Vec<u8>, bool);

impl Asm {
    fn op(&mut self, opcode: u8, dst: u8, src: u8, off: i16, imm: i32) {
        self.0.extend([opcode, dst | src << 4]);
        self.0.extend(off.to_le_bytes());
        self.0.extend(imm.to_le_bytes());
    }
    fn set(&mut self, dst: u8, value: u64) {
        self.op(0x18, dst, 0, 0, value as i32);
        self.op(0, 0, 0, 0, (value >> 32) as i32);
    }
    fn syscall(&mut self, name: &str) {
        self.op(0x85, 0, 0, 0, murmur3_32(name.as_bytes()) as i32);
    }
    fn ret(&mut self, value: i32) {
        self.op(0xb7, 0, 0, 0, value);
        self.op(0x95, 0, 0, 0, 0);
    }
    /// Stores eight bytes at an address; changes r8.
    fn store(&mut self, addr: u64, value: i32) {
        self.set(8, addr);
        self.op(0x7a, 8, 0, 0, value);
    }
    /// Calls `program` with the first `accounts` accounts, all writable, and one byte of data. Uses the frame from
    /// r10 - 512 on.
    fn invoke(&mut self, program: Address, accounts: u64, data: i32) {
        let word = |p: &mut Asm, at: i16, value: u64| {
            p.set(1, value);
            p.op(0x7b, 10, 1, at, 0);
        };
        let pointer = |p: &mut Asm, at: i16, to: i32| {
            p.op(0xbf, 1, 10, 0, 0);
            p.op(0x07, 1, 0, 0, to);
            p.op(0x7b, 10, 1, at, 0);
        };
        for (i, part) in program.as_array().chunks(8).enumerate() {
            word(self, -32 + 8 * i as i16, u64::from_le_bytes(part.try_into().unwrap()));
        }
        self.op(0x72, 10, 0, -40, data);
        for i in 0..accounts {
            let (meta, info) = (-160 + 16 * i as i16, -512 + 56 * i as i16);
            let account = FIRST + STRIDE * i;
            word(self, meta, account + 8);
            word(self, meta + 8, 1); // writable
            for (at, value) in
                [(0, account + 8), (8, account + 72), (16, 64), (24, account + 88), (32, account + 40), (40, 0)]
            {
                word(self, info + at, value);
            }
            word(self, info + 48, 1 << 8); // writable
        }
        pointer(self, -80, -32);
        pointer(self, -72, -160);
        word(self, -64, accounts);
        pointer(self, -56, -40);
        word(self, -48, 1);
        self.op(0xbf, 1, 10, 0, 0);
        self.op(0x07, 1, 0, 0, -80);
        self.op(0xbf, 2, 10, 0, 0);
        self.op(0x07, 2, 0, 0, -512);
        self.set(3, accounts);
        self.set(4, 0);
        self.set(5, 0);
        self.syscall("sol_invoke_signed_c");
    }
    /// Calls the function at instruction `at` through r8.
    fn call_r8(&mut self, at: u64) {
        if self.1 {
            self.set(8, 0x1_0000_0000 + 120 + 8 * at);
            self.op(0x8d, 0, 0, 0, 8);
        } else {
            self.set(8, 0x1_0000_0000 + 8 * at);
            self.op(0x8d, 8, 0, 0, 0);
        }
    }
    fn elf(self) -> Vec<u8> {
        let text = self.0;
        if self.1 {
            return elf_v0(&text);
        }
        let mut elf = vec![0u8; 120];
        elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        let start = 0x1_0000_0000;
        let size = text.len() as u64;
        for (at, v, n) in [
            (16, 3, 2), (18, 247, 2), (20, 1, 4), (24, start, 8), (32, 64, 8), (48, 3, 4), (52, 64, 2), (54, 56, 2),
            (56, 1, 2), (64, 1, 4), (68, 1, 4), (72, 120, 8), (80, start, 8), (88, start, 8), (96, size, 8),
            (104, size, 8), (112, 8, 8),
        ] {
            elf[at..at + n].copy_from_slice(&u64::to_le_bytes(v)[..n]);
        }
        elf.extend(text);
        elf
    }
}

/// sBPF v0 needs a section for the code.
fn elf_v0(text: &[u8]) -> Vec<u8> {
    let names = b"\0.text\0.shstrtab\0";
    let (size, names_at) = (text.len() as u64, 120 + text.len() as u64);
    let sections_at = (names_at + names.len() as u64).next_multiple_of(8);
    let mut elf = vec![0u8; 120];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    elf.extend([text, names].concat());
    elf.resize(sections_at as usize + 3 * 64, 0);
    let mut put = |at: u64, v: u64, n: usize| elf[at as usize..][..n].copy_from_slice(&v.to_le_bytes()[..n]);
    for (at, v, n) in [
        (16, 3, 2), (18, 247, 2), (20, 1, 4), (24, 120, 8), (32, 64, 8), (40, sections_at, 8), (52, 64, 2), (54, 56, 2),
        (56, 1, 2), (58, 64, 2), (60, 3, 2), (62, 2, 2), (64, 1, 4), (68, 5, 4), (72, 120, 8), (80, 120, 8),
        (88, 120, 8), (96, size, 8), (104, size, 8), (112, 8, 8),
    ] {
        put(at, v, n);
    }
    for (section, values) in [(1, [1 | 1 << 32, 6, 120, 120, size]), (2, [7 | 3 << 32, 0, 0, names_at, names.len() as u64])] {
        for (i, v) in values.into_iter().enumerate() {
            put(sections_at + section * 64 + 8 * i as u64, v, 8);
        }
    }
    elf
}

fn program_as(v0: bool, build: impl Fn(&mut Asm)) -> Vec<u8> {
    let mut p = Asm(vec![], v0);
    build(&mut p);
    p.elf()
}

fn program(build: impl Fn(&mut Asm)) -> Vec<u8> {
    program_as(false, build)
}

/// `litesvm` with every account in a memory region of its own, as on mainnet (see `memory_regions.rs`).
fn reference() -> Reference {
    let mut features: FeatureSet = Reference::mainnet_feature_set();
    for id in [virtual_address_space_adjustments::ID, syscall_parameter_address_restrictions::ID] {
        features.activate(&id, 0);
    }
    features.deactivate(&account_data_direct_mapping::ID);
    Reference::default()
        .with_feature_set(features)
        .with_builtins()
        .with_lamports(1_000_000_000_000)
        .with_sysvars()
        .with_feature_accounts()
        .with_default_programs()
        .with_sigverify(true)
        .with_blockhash_check(true)
}

/// litesvm and both modes of this engine, with the same programs and accounts.
struct Three {
    reference: Reference,
    engines: [LiteSVM; 2],
    payer: Keypair,
    sent: u32,
}

impl Three {
    fn new(programs: &[(Address, Vec<u8>)]) -> Self {
        let mut three = Self {
            reference: reference(),
            engines: [JitMode::Eager, JitMode::OnTheFly].map(|mode| LiteSVM::new().with_jit_mode(mode)),
            payer: Keypair::new(),
            sent: 0,
        };
        for (id, elf) in programs {
            three.reference.add_program(*id, elf).unwrap();
            three.engines.iter_mut().for_each(|e| e.add_program(*id, elf).unwrap());
        }
        three.set(three.payer.pubkey(), Account { lamports: 1_000_000_000, ..Account::default() });
        three
    }

    fn set(&mut self, key: Address, account: Account) {
        self.reference.set_account(key, account.clone()).unwrap();
        self.engines.iter_mut().for_each(|e| e.set_account(key, account.clone()).unwrap());
    }

    /// Whether the program succeeds, on which all three agree, as on the units and the accounts.
    fn run(&mut self, name: &str, program_id: Address, accounts: Vec<AccountMeta>) -> bool {
        self.sent += 1;
        let keys: Vec<Address> = accounts.iter().map(|a| a.pubkey).collect();
        let limit = Instruction {
            program_id: Address::from_str_const("ComputeBudget111111111111111111111111111111"),
            accounts: vec![],
            data: [vec![2], (1_000_000 + self.sent).to_le_bytes().to_vec()].concat(),
        };
        let message = Message::new(
            &[limit, Instruction { program_id, accounts, data: vec![0] }],
            Some(&self.payer.pubkey()),
        );
        let tx = Transaction::new(&[&self.payer], message.clone(), self.reference.latest_blockhash());
        let expected = match self.reference.send_transaction(tx) {
            Ok(meta) => (true, meta.compute_units_consumed),
            Err(e) => (false, e.meta.compute_units_consumed),
        };
        for (engine, mode) in self.engines.iter_mut().zip(["eager", "on the fly"]) {
            let tx = Transaction::new(&[&self.payer], message.clone(), engine.latest_blockhash());
            let now = match engine.send_transaction(tx) {
                Ok(meta) => (true, meta.compute_units_consumed),
                Err(e) => (false, e.meta.compute_units_consumed),
            };
            assert_eq!(now, expected, "{name}, {mode}");
            for key in &keys {
                let data = |a: Option<Account>| a.filter(|a| !a.executable).map(|a| (a.data, a.owner, a.lamports));
                assert_eq!(data(engine.get_account(key)), data(self.reference.get_account(key)), "{name}, {mode}");
            }
        }
        expected.0
    }
}

fn id(n: u8) -> Address {
    Address::new_from_array([n; 32])
}

/// Succeeds if its whole stack is zero.
fn reads_all(v0: bool) -> Vec<u8> {
    program_as(v0, |p| {
        p.op(0xb7, 0, 0, 0, 0);
        p.set(1, STACK);
        p.set(2, STACK + STACK_LEN);
        p.op(0x79, 3, 1, 0, 0);
        p.op(0x4f, 0, 3, 0, 0);
        p.op(0x07, 1, 0, 0, 8);
        p.op(0x5d, 1, 2, -4, 0);
        p.op(0x15, 0, 0, 1, 0);
        p.op(0xb7, 0, 0, 0, 1);
        p.op(0x95, 0, 0, 0, 0);
    })
}

#[test]
fn every_program_starts_with_a_clear_stack() {
    for v0 in [false, true] {
        clear_stack(v0);
    }
}

/// The programs that write the stack are sBPF v0 or v3, those that call them are v3. A v0 program would need relocations
/// to use a syscall.
fn clear_stack(v0: bool) {
    let reader = id(0xF0);
    let mut writers: Vec<(String, bool, Vec<u8>)> = vec![];
    for calls in [0, 1, 3, 4, 31, 62, 63, 64] {
        // both ends of the frame of every function
        let elf = program_as(v0, |p| {
            p.op(0xb7, 1, 0, 0, calls);
            p.op(0x7a, 10, 0, -8, -1);
            p.op(0x7a, 10, 0, -4096, -1);
            p.op(0x15, 1, 0, 2, 0);
            p.op(0x07, 1, 0, 0, -1);
            p.op(0x85, 0, 1, 0, -5);
            p.ret(0);
        });
        writers.push((format!("{calls} calls"), calls < 64, elf));
        // the same with a call through a register, which counts as a frame too
        let elf = program_as(v0, |p| {
            p.op(0xb7, 1, 0, 0, calls);
            p.op(0x05, 0, 0, 0, 0);
            p.op(0x7a, 10, 0, -8, -1);
            p.op(0x7a, 10, 0, -4096, -1);
            p.op(0x15, 1, 0, 4, 0);
            p.op(0x07, 1, 0, 0, -1);
            p.call_r8(2);
            p.ret(0);
        });
        writers.push((format!("{calls} calls through a register"), calls < 64, elf));
    }
    let k16 = 16 * 1024;
    for off in [0, 4088, 4096, k16 - 8, k16 - 4, k16, 2 * k16 - 1, 100_000, STACK_LEN - 8, STACK_LEN - 7, STACK_LEN] {
        let fits = off + 8 <= STACK_LEN;
        let elf = program_as(v0, |p| {
            p.store(STACK + off, -1);
            p.ret(0);
        });
        writers.push((format!("one store at {off}"), fits, elf));
        let elf = program_as(v0, |p| {
            p.store(STACK + off, -1);
            if v0 {
                p.store(0, 0);
            } else {
                p.syscall("abort");
            }
        });
        writers.push((format!("a store at {off}, then an error"), false, elf));
        let elf = program_as(v0, |p| {
            p.set(1, STACK + off);
            for at in [0, 8, 16] {
                p.op(0x7a, 1, 0, at, -1);
            }
            p.ret(0);
        });
        writers.push((format!("three stores from {off} on"), off + 24 <= STACK_LEN, elf));
    }
    let by_syscall = [(0, STACK_LEN), (0, STACK_LEN + 1), (k16 - 1, 2), (k16, 1), (200_000, 3), (STACK_LEN - 1, 1)];
    for (off, len) in by_syscall.into_iter().filter(|_| !v0) {
        let elf = program_as(v0, |p| {
            p.set(1, STACK + off);
            p.op(0xb7, 2, 0, 0, 0xFF);
            p.set(3, len);
            p.syscall("sol_memset_");
            p.ret(0);
        });
        writers.push((format!("a syscall writes {len} bytes at {off}"), off + len <= STACK_LEN, elf));
    }
    let all: Vec<(Address, Vec<u8>)> = writers.iter().enumerate().map(|(i, w)| (id(i as u8 + 1), w.2.clone())).collect();
    let callers: Vec<(Address, Vec<u8>)> = all
        .iter()
        .map(|(writer, _)| {
            // has used its own stack, calls the writer and the reader, and finds its stack as it was
            let elf = program_as(false, |p| {
                p.store(STACK + 150_000, 77);
                p.invoke(*writer, 0, 0);
                p.invoke(reader, 0, 0);
                p.set(8, STACK + 150_000);
                p.op(0x79, 0, 8, 0, 0);
                p.op(0x07, 0, 0, 0, -77);
                p.op(0x95, 0, 0, 0, 0);
            });
            (id(writer.as_array()[0] + 0x70), elf)
        })
        .collect();
    let mut three = Three::new(&[&all[..], &callers, &[(reader, reads_all(v0))]].concat());
    assert!(three.run("first", reader, vec![]));
    for (((name, succeeds, _), (writer, _)), (caller, _)) in writers.iter().zip(&all).zip(&callers) {
        assert_eq!(three.run(name, *writer, vec![]), *succeeds, "{name}, v0: {v0}");
        assert!(three.run(&format!("after {name}, v0: {v0}"), reader, vec![]));
        let called = [*writer, reader].map(|key| AccountMeta::new_readonly(key, false)).to_vec();
        assert_eq!(three.run(&format!("called: {name}, v0: {v0}"), *caller, called), *succeeds, "{name}, v0: {v0}");
        assert!(three.run(&format!("after a call: {name}, v0: {v0}"), reader, vec![]));
    }
}

/// What the program does to its first account when it calls itself.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Called {
    Not,
    Nothing,
    Changes,
    Shrinks,
    Grows,
    GivesAway,
}

#[test]
fn accounts_used_in_turn_keep_their_rules() {
    use Called::*;
    let data = |account: u64| FIRST + STRIDE * account + 88;
    let mut programs = vec![];
    // the accounts of the program are 0 and 1; 2 is read-only, 3 belongs to somebody else
    for called in [Not, Nothing, Changes, Shrinks, Grows, GivesAway] {
        for before in [vec![0, 1], vec![1, 0], vec![0, 2, 0], vec![1, 0, 1, 0, 2], vec![2, 0], vec![3, 0], vec![0]] {
            // address, whether it is a store
            for last in [
                (data(0), true), (data(0), false), (data(0) + 56, false), (data(0) + 56, true), (data(0) + 64, false),
                (data(0) + 64, true), (data(0) + 60, false), (data(1), true), (data(1) - 4, false), (data(1) + 64, true),
                (data(2), false), (data(2), true), (data(3), false), (data(3), true), (data(1) + 64 + 10 * 1024, true),
                (data(0) - 8, false),
            ] {
                programs.push((called, before.clone(), last));
            }
        }
    }
    let ids: Vec<Address> = (0..programs.len()).map(|_| Address::new_unique()).collect();
    let elves = programs.iter().zip(&ids).map(|((called, before, (addr, store)), id)| {
        let elf = program(|p| {
            let mut inner = Asm::default();
            match called {
                Changes => inner.store(data(0), 5),
                Shrinks => inner.store(data(0) - 8, 8),
                Grows => inner.store(data(0) - 8, 5000),
                GivesAway => {
                    for at in 0..8 {
                        inner.store(data(0) + 8 * at, 0);
                    }
                    inner.store(data(0) - 48, 1);
                }
                Not | Nothing => {}
            }
            inner.ret(0);
            // its data is one byte, 1 if the program has called itself
            p.op(0x71, 7, 2, 0, 0);
            p.op(0x15, 7, 0, (inner.0.len() / 8) as i16, 0);
            p.0.extend(inner.0);
            let touch = |p: &mut Asm| {
                for (i, account) in before.iter().enumerate() {
                    p.set(8, data(*account));
                    p.op(0x79, 6, 8, 0, 0);
                    if *account < 2 {
                        p.op(0x7a, 8, 0, 8, i as i32 + 1);
                    }
                }
            };
            touch(p);
            if *called != Not {
                p.invoke(*id, 1, 1);
            }
            p.set(8, *addr);
            if *store {
                p.op(0x7a, 8, 0, 0, 9);
            } else {
                p.op(0x79, 6, 8, 0, 0);
            }
            if *called == Not {
                touch(p);
            }
            p.ret(0);
        });
        (*id, elf)
    });
    let mut three = Three::new(&elves.collect::<Vec<_>>());
    let mut succeeded = 0;
    for (id, what) in ids.iter().zip(&programs) {
        let keys: Vec<Address> = (0..4).map(|_| Address::new_unique()).collect();
        for (i, key) in keys.iter().enumerate() {
            let owner = if i == 3 { Address::new_from_array([0xEE; 32]) } else { *id };
            let account = Account { lamports: 100_000_000, data: vec![i as u8 + 1; 64], owner, ..Account::default() };
            three.set(*key, account);
        }
        let mut metas: Vec<AccountMeta> =
            keys.iter().enumerate().map(|(i, key)| AccountMeta { pubkey: *key, is_signer: false, is_writable: i != 2 }).collect();
        metas.push(AccountMeta::new_readonly(*id, false));
        succeeded += three.run(&format!("{what:?}"), *id, metas) as usize;
    }
    println!("{succeeded} of {} succeed", programs.len());
    assert!(succeeded > programs.len() / 4 && succeeded < programs.len() * 3 / 4);
}
