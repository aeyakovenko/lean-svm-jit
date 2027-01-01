//! Runtime-layer parity with Agave (real `litesvm`): account removal at commit, which accounts a
//! CPI needs and syncs, and syscall argument checks. Every case runs on both and must agree.

use lean_svm_jit::sbpf::{verify_program, VerifyError, Version};
use lean_svm_jit::crypto::murmur3_32;
use lean_svm_jit::{JitMode, LiteSVM as Jit};
use litesvm::LiteSVM as Agave;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{account_meta::AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

// ---------------------------------------------------------------------------------------------
// A tiny sBPF v3 assembler
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct Asm(Vec<u8>);

impl Asm {
    fn op(&mut self, opc: u8, dst: u8, src: u8, off: i16, imm: i32) {
        self.0.extend([opc, dst | (src << 4)]);
        self.0.extend(off.to_le_bytes());
        self.0.extend(imm.to_le_bytes());
    }
    /// `dst = src + imm`
    fn addr(&mut self, dst: u8, src: u8, imm: i32) {
        self.op(0xbf, dst, src, 0, 0);
        self.op(0x07, dst, 0, 0, imm);
    }
    fn imm64(&mut self, dst: u8, v: u64) {
        self.op(0x18, dst, 0, 0, v as u32 as i32);
        self.op(0, 0, 0, 0, (v >> 32) as u32 as i32);
    }
    /// Store `base + imm` into the stack slot at `fp + slot`.
    fn store_addr(&mut self, slot: i16, base: u8, imm: i32) {
        self.addr(8, base, imm);
        self.op(0x7b, 10, 8, slot, 0);
    }
    fn store_imm(&mut self, slot: i16, v: i32) {
        self.op(0x7a, 10, 0, slot, v);
    }
    fn syscall(&mut self, name: &str) {
        self.op(0x85, 0, 0, 0, murmur3_32(name.as_bytes()) as i32);
    }
    /// Return success and wrap the text in a minimal ELF.
    fn finish(mut self) -> Vec<u8> {
        self.op(0xb7, 0, 0, 0, 0);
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

// ---------------------------------------------------------------------------------------------
// The fixed transaction: `A` (64 bytes, owned by the caller), `B` (empty, System), the callee
// ---------------------------------------------------------------------------------------------

/// Offsets of the account records in the caller's input buffer.
const A: i32 = 8;
const B: i32 = 10408;
const CALLEE: i32 = 20744;
/// Offsets inside a record.
const KEY: i32 = 8;
const OWNER: i32 = 40;
const LAMPORTS: i32 = 72;
const DATA_LEN: i32 = 80;
const DATA: i32 = 88;

const CALLER_ID: [u8; 32] = [0xAA; 32];
const CALLEE_ID: [u8; 32] = [0xCC; 32];
const A_ID: [u8; 32] = [0xB0; 32];
const B_ID: [u8; 32] = [0xB1; 32];
const FUNDS: u64 = 10_000_000;

#[derive(Debug, PartialEq)]
struct Outcome {
    result: &'static str,
    units: u64,
    a: Option<(u64, usize, Address)>,
    b: Option<(u64, usize, Address)>,
}

/// The two libraries spell errors differently; the named account errors must still match.
fn error_kind(error: &str) -> &'static str {
    ["MissingAccount", "UnbalancedInstruction", "PrivilegeEscalation"]
        .into_iter()
        .find(|k| error.contains(k))
        .unwrap_or("Err")
}

macro_rules! run_on {
    ($svm:expr, $caller:expr, $list_callee:expr) => {{
        let mut svm = $svm;
        let payer = Keypair::new();
        let addr = Address::new_from_array;
        svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        svm.add_program(addr(CALLER_ID), $caller).unwrap();
        svm.add_program(addr(CALLEE_ID), &Asm::default().finish()).unwrap();
        for (key, len, owner) in [(A_ID, 64, CALLER_ID), (B_ID, 0, [0; 32])] {
            let account = Account {
                lamports: FUNDS,
                data: vec![0; len],
                owner: addr(owner),
                executable: false,
                rent_epoch: 0,
            };
            svm.set_account(addr(key), account).unwrap();
        }
        let mut accounts = vec![AccountMeta::new(addr(A_ID), false), AccountMeta::new(addr(B_ID), false)];
        if $list_callee {
            accounts.push(AccountMeta::new_readonly(addr(CALLEE_ID), false));
        }
        let ix = Instruction { program_id: addr(CALLER_ID), accounts, data: vec![] };
        let msg = Message::new_with_blockhash(&[ix], Some(&payer.pubkey()), &svm.latest_blockhash());
        let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &[&payer]).unwrap();
        let (result, units) = match svm.send_transaction(tx) {
            Ok(meta) => ("Ok", meta.compute_units_consumed),
            Err(e) => (error_kind(&format!("{:?}", e.err)), e.meta.compute_units_consumed),
        };
        let view = |a: Option<Account>| a.map(|a| (a.lamports, a.data.len(), a.owner));
        Outcome { result, units, a: view(svm.get_account(&addr(A_ID))), b: view(svm.get_account(&addr(B_ID))) }
    }};
}

/// Run on Agave and on both JIT modes; return Agave's outcome.
fn agree(case: &str, caller: &[u8], list_callee: bool) -> Outcome {
    let agave = run_on!(Agave::new(), caller, list_callee);
    for mode in [JitMode::Eager, JitMode::OnTheFly] {
        let jit = run_on!(Jit::new().with_jit_mode(mode), caller, list_callee);
        assert_eq!(jit, agave, "{case} ({mode:?})");
    }
    agave
}

fn add_lamports(p: &mut Asm, account: i32, delta: i32) {
    p.addr(8, 6, account + LAMPORTS);
    p.op(0x79, 2, 8, 0, 0);
    p.op(0x07, 2, 0, 0, delta);
    p.op(0x7b, 8, 2, 0, 0);
}

/// At `fp - 64`, an instruction to the callee with `metas`: an account and its flags, 1 for writable and 0x100 for signer.
fn store_instruction(p: &mut Asm, metas: &[(i32, i32)]) {
    p.store_addr(-64, 6, CALLEE + KEY); // program id
    p.store_addr(-56, 10, -128); // metas
    p.store_imm(-48, metas.len() as i32);
    p.store_addr(-40, 10, -16); // no data
    p.store_imm(-32, 0);
    for (i, &(account, flags)) in metas.iter().enumerate() {
        let at = -128 + 16 * i as i16;
        p.store_addr(at, 6, account + KEY);
        p.store_imm(at + 8, flags);
    }
}

/// `sol_invoke_signed_c` to the callee, naming `metas` as writable and passing `infos`.
fn invoke(p: &mut Asm, metas: &[i32], infos: &[i32]) {
    let writable: Vec<(i32, i32)> = metas.iter().map(|&account| (account, 1)).collect();
    store_instruction(p, &writable);
    for (i, &account) in infos.iter().enumerate() {
        let at = -320 + 56 * i as i16;
        p.store_addr(at, 6, account + KEY);
        p.store_addr(at + 8, 6, account + LAMPORTS);
        p.addr(8, 6, account + DATA_LEN);
        p.op(0x79, 9, 8, 0, 0);
        p.op(0x7b, 10, 9, at + 16, 0);
        p.store_addr(at + 24, 6, account + DATA);
        p.store_addr(at + 32, 6, account + OWNER);
        p.store_imm(at + 40, 0); // rent epoch
        p.store_imm(at + 48, 0x0100); // writable
    }
    p.addr(1, 10, -64);
    p.addr(2, 10, -320);
    p.op(0xb7, 3, 0, 0, infos.len() as i32);
    p.addr(4, 10, -16);
    p.op(0xb7, 5, 0, 0, 0);
    p.syscall("sol_invoke_signed_c");
}

fn caller(build: impl FnOnce(&mut Asm)) -> Vec<u8> {
    let mut p = Asm::default();
    p.op(0xbf, 6, 1, 0, 0); // r6 = input
    build(&mut p);
    p.finish()
}

// ---------------------------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------------------------

#[test]
fn an_account_left_with_zero_lamports_is_removed() {
    let drain = caller(|p| {
        add_lamports(p, A, -(FUNDS as i32));
        add_lamports(p, B, FUNDS as i32);
    });
    let out = agree("drain", &drain, false);
    assert_eq!((out.result, out.a), ("Ok", None));
}

#[test]
fn setting_an_account_with_zero_lamports_removes_it() {
    let key = Address::new_from_array(A_ID);
    let account = Account {
        lamports: 0,
        data: vec![1; 8],
        owner: Address::new_from_array(CALLER_ID),
        executable: false,
        rent_epoch: 0,
    };
    let (mut agave, mut jit) = (Agave::new(), Jit::new());
    agave.set_account(key, account.clone()).unwrap();
    jit.set_account(key, account).unwrap();
    assert_eq!(jit.get_account(&key).is_none(), agave.get_account(&key).is_none());
}

const SUBSETS: [&[i32]; 4] = [&[], &[A], &[B], &[A, B]];

/// A change made before a CPI, kept or undone after it, for every subset the CPI passes.
#[test]
fn only_the_passed_accounts_are_synced_around_a_cpi() {
    let system_owner = |p: &mut Asm, value: i32| {
        for word in 0..4 {
            p.addr(8, 6, A + OWNER + 8 * word);
            p.imm64(2, if value == 0 { 0 } else { u64::from_le_bytes([0xAA; 8]) });
            p.op(0x7b, 8, 2, 0, 0);
        }
    };
    let mut unbalanced = 0;
    for passed in SUBSETS {
        for undo in [false, true] {
            let lamports = caller(|p| {
                add_lamports(p, A, -1000);
                add_lamports(p, B, 1000);
                invoke(p, passed, passed);
                if undo {
                    add_lamports(p, B, -1000);
                    add_lamports(p, A, 1000);
                }
            });
            let out = agree(&format!("lamports, passed {passed:?}, undo {undo}"), &lamports, true);
            unbalanced += out.result.contains("UnbalancedInstruction") as usize;

            let owner = caller(|p| {
                system_owner(p, 0);
                invoke(p, passed, passed);
                if undo {
                    system_owner(p, 1);
                }
            });
            agree(&format!("owner, passed {passed:?}, undo {undo}"), &owner, true);
        }
    }
    assert_eq!(unbalanced, 4, "one side of the move passed, with and without undo");
}

#[test]
fn a_cpi_needs_its_program_and_every_instruction_account() {
    let missing = |case: &str, metas: &[i32], infos: &[i32], list_callee: bool| {
        let code = caller(|p| invoke(p, metas, infos));
        let out = agree(case, &code, list_callee);
        assert!(out.result.contains("MissingAccount"), "{case}: {}", out.result);
    };
    missing("meta without info", &[A], &[], true);
    missing("info of another account", &[A], &[B], true);
    missing("one info short", &[A, B], &[A], true);
    // without the callee account in the instruction there is no key to read at CALLEE
    let unlisted = caller(|p| {
        for word in 0..4 {
            p.imm64(2, u64::from_le_bytes([0xCC; 8]));
            p.op(0x7b, 10, 2, -400 + 8 * word, 0);
        }
        invoke_at_stack_program_id(p);
    });
    let out = agree("program account not passed", &unlisted, false);
    assert!(out.result.contains("MissingAccount"), "{}", out.result);
}

/// A CPI with no accounts to the program id stored at `fp - 400`.
fn invoke_at_stack_program_id(p: &mut Asm) {
    p.store_addr(-64, 10, -400);
    p.store_addr(-56, 10, -128);
    p.store_imm(-48, 0);
    p.store_addr(-40, 10, -16);
    p.store_imm(-32, 0);
    p.addr(1, 10, -64);
    p.addr(2, 10, -320);
    p.op(0xb7, 3, 0, 0, 0);
    p.addr(4, 10, -16);
    p.op(0xb7, 5, 0, 0, 0);
    p.syscall("sol_invoke_signed_c");
}

/// Agave checks the accounts of a called instruction, then whether the infos can be read, and only then charges for the
/// infos. So neither a refused call nor one with unreadable infos pays for them.
#[test]
fn a_call_pays_for_its_infos_after_its_accounts_are_checked() {
    const WRITABLE: i32 = 1;
    const SIGNER: i32 = 0x100;
    // Keys that are no account of the caller: one that the transaction has, and one that it does not have.
    let caller_program = A + OWNER - KEY;
    let unknown = A + DATA - KEY;
    let cases: [(&str, &[(i32, i32)], &str); 10] = [
        ("allowed", &[(A, WRITABLE), (B, 0)], ""),
        ("no accounts", &[], ""),
        ("writable", &[(CALLEE, WRITABLE)], "PrivilegeEscalation"),
        ("signer", &[(A, SIGNER)], "PrivilegeEscalation"),
        ("second account", &[(A, WRITABLE), (B, SIGNER)], "PrivilegeEscalation"),
        ("not passed to the caller", &[(caller_program, 0)], "MissingAccount"),
        ("unknown", &[(unknown, 0)], "MissingAccount"),
        ("not passed, then signer", &[(caller_program, 0), (A, SIGNER)], "MissingAccount"),
        ("signer, then not passed", &[(A, SIGNER), (caller_program, 0)], "PrivilegeEscalation"),
        // The privileges of a repeated account are asked for together, where it stands first.
        ("repeated", &[(A, 0), (caller_program, 0), (A, SIGNER)], "PrivilegeEscalation"),
    ];
    for (case, metas, refused) in cases {
        for infos in [0, 3, 4, 64, 255, 256] {
            for unreadable in [0, 0x2_0000_0000 - 8] {
                let code = caller(|p| {
                    store_instruction(p, metas);
                    p.addr(1, 10, -64);
                    p.imm64(2, unreadable);
                    p.op(0xb7, 3, 0, 0, infos);
                    p.op(0xb7, 4, 0, 0, 0);
                    p.op(0xb7, 5, 0, 0, 0);
                    p.syscall("sol_invoke_signed_c");
                });
                let out = agree(&format!("{case}, {infos} infos at {unreadable:#x}"), &code, true);
                if !refused.is_empty() {
                    assert_eq!(out.result, refused, "{case}");
                }
            }
        }
    }
}

#[test]
fn syscall_argument_checks_match() {
    const HEAP: u64 = 0x3_0000_0000;
    const INPUT: u64 = 0x4_0000_0000;
    // 32 bytes of 0xB0: not UTF-8
    let not_text = INPUT + (A + KEY) as u64;
    let data = INPUT + (A + DATA) as u64;
    let id = INPUT + (A + KEY) as u64;
    let check = |name: &str, args: [u64; 5]| {
        let code = caller(|p| {
            // one zero-length seed slice at HEAP + 1024, repeated 17 times
            for i in 0..17u64 {
                p.imm64(2, HEAP + 1024 + 16 * i);
                p.imm64(3, data);
                p.op(0x7b, 2, 3, 0, 0);
            }
            for (i, a) in args.iter().enumerate() {
                p.imm64(1 + i as u8, *a);
            }
            p.syscall(name);
        });
        agree(&format!("{name} {args:x?}"), &code, false).result == "Ok"
    };
    let (mut ok, mut failed) = (0, 0);
    let mut both = |name: &str, args: [u64; 5]| {
        if check(name, args) {
            ok += 1
        } else {
            failed += 1
        }
    };
    for off in [0, 1, 4, 8] {
        both("sol_memcmp_", [data, data + 8, 8, HEAP + 64 + off, 0]);
        both("sol_get_clock_sysvar", [HEAP + 64 + off, 0, 0, 0, 0]);
        both("sol_get_rent_sysvar", [HEAP + 64 + off, 0, 0, 0, 0]);
        both("sol_get_epoch_schedule_sysvar", [HEAP + 64 + off, 0, 0, 0, 0]);
        both("sol_get_last_restart_slot", [HEAP + 64 + off, 0, 0, 0, 0]);
        both("sol_get_epoch_rewards_sysvar", [HEAP + 64 + off, 0, 0, 0, 0]);
        both("sol_log_data", [HEAP + 1024 + off, 1, 0, 0, 0]);
        both("sol_sha256", [HEAP + 1024 + off, 1, HEAP + 64, 0, 0]);
        both("sol_create_program_address", [HEAP + 1024 + off, 1, id, HEAP + 320, 0]);
    }
    both("sol_log_", [data, 8, 0, 0, 0]);
    both("sol_log_", [not_text, 32, 0, 0, 0]);
    for seeds in [0, 1, 15, 16, 17] {
        both("sol_create_program_address", [HEAP + 1024, seeds, id, HEAP + 320, 0]);
        both("sol_try_find_program_address", [HEAP + 1024, seeds, id, HEAP + 320, HEAP + 360]);
    }
    for bump in [319, 320, 324, 351, 352] {
        both("sol_try_find_program_address", [HEAP + 1024, 0, id, HEAP + 320, HEAP + bump]);
    }
    assert!(ok > 10 && failed > 10, "the cases must cover both sides: {ok} ok, {failed} failed");
}

#[test]
fn only_the_opcode_and_immediate_of_a_wide_loads_second_slot_count() {
    let value = 0x7654_3210_1234_5678u64;
    let rest = [(0u8, 0u8, 0i16), (1, 0, 0), (0, 1, 0), (0, 0, 1), (10, 10, -1), (15, 15, i16::MIN), (6, 7, 0x0595)];
    for (dst, src, off) in rest {
        for d in 0..10u8 {
            let (same, count) = ((d + 1) % 10, (d + 2) % 10);
            // Five times: load it, put it together in another register, and fail if they differ
            let program = |value: u64, second: u8| {
                let mut p = Asm::default();
                p.op(0xb7, count, 0, 0, 5);
                p.op(0x18, d, 0, 0, value as u32 as i32);
                p.op(second, dst, src, off, (value >> 32) as i32);
                p.op(0xb7, same, 0, 0, 0x7654_3210);
                p.op(0x67, same, 0, 0, 32);
                p.op(0x47, same, 0, 0, 0x1234_5678);
                p.op(0x1d, d, same, 2, 0);
                p.op(0xb7, 0, 0, 0, 1);
                p.op(0x95, 0, 0, 0, 0);
                p.op(0x07, count, 0, 0, -1);
                p.op(0x55, count, 0, -10, 0);
                p
            };
            let case = format!("r{d}, second slot {dst} {src} {off}");
            assert_eq!(agree(&case, &program(value, 0).finish(), false).result, "Ok", "{case}");
            assert_eq!(agree(&case, &program(value ^ (1 << 40), 0).finish(), false).result, "Err", "{case}");
            for version in [Version::V0, Version::V1, Version::V3] {
                let verdict = |second: u8| {
                    let mut p = program(value, second);
                    p.op(0xb7, 0, 0, 0, 0);
                    p.op(0x95, 0, 0, 0, 0);
                    verify_program(version, &p.0, 0)
                };
                assert!(verdict(0).is_ok(), "{case} {version:?}");
                assert!(matches!(verdict(0xb7), Err(VerifyError::InvalidLddwSecondSlot(1))), "{case} {version:?}");
            }
        }
    }
}
