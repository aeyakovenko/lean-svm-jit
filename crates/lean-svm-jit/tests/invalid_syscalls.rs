//! SIMD-0706 (`SvmEngine::reject_invalid_syscalls`): which programs are deployed, and what `sol_alloc_free_`
//! costs. With the field off this engine does as Agave 4.3.2, which has no such rule.

use lean_svm_jit::builtins::{BPF_LOADER_UPGRADEABLE_ID, COMPUTE_BUDGET_PROGRAM_ID, SPL_ATA_PROGRAM_ELF};
use lean_svm_jit::crypto::{find_program_address, murmur3_32};
use lean_svm_jit::sbpf::{parse_elf, verify_loaded_elf, Insn, Version};
use lean_svm_jit::LiteSVM as Jit;
use litesvm::LiteSVM as Agave;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::Message;
use solana_signer::Signer;
use solana_transaction::Transaction;

const LOADER: Address = Address::new_from_array(BPF_LOADER_UPGRADEABLE_ID);
const SYSTEM: Address = Address::from_str_const("11111111111111111111111111111111");
const RENT: Address = Address::from_str_const("SysvarRent111111111111111111111111111111111");
const CLOCK: Address = Address::from_str_const("SysvarC1ock11111111111111111111111111111111");
const COMPUTE_BUDGET: Address = Address::new_from_array(COMPUTE_BUDGET_PROGRAM_ID);
const ID: Address = Address::new_from_array([21; 32]);
const BUFFER: Address = Address::new_from_array([22; 32]);
const ALLOC_FREE: &str = "sol_alloc_free_";
const PLENTY: u64 = 1_000_000_000;

type Op = [u8; 8];
fn op(code: u8, regs: u8, imm: u32) -> Op {
    let i = imm.to_le_bytes();
    [code, regs, 0, 0, i[0], i[1], i[2], i[3]]
}
fn call(name: &str) -> Op {
    op(0x85, 0, murmur3_32(name.as_bytes()))
}
const RETURN_0: [Op; 2] = [[0xb7, 0, 0, 0, 0, 0, 0, 0], [0x95, 0, 0, 0, 0, 0, 0, 0]];

/// An sBPF v3 file with this code.
fn v3(code: &[Op]) -> Vec<u8> {
    let text = code.concat();
    let mut elf = vec![0u8; 120];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    let (len, start) = (text.len() as u64, 1u64 << 32);
    for (at, v, n) in [(16, 3, 2), (18, 247, 2), (20, 1, 4), (24, start, 8), (32, 64, 8), (48, 3, 4), (52, 64, 2), (54, 56, 2),
        (56, 1, 2), (64, 1, 4), (68, 1, 4), (72, 120, 8), (80, start, 8), (88, start, 8), (96, len, 8), (104, len, 8), (112, 8, 8)] {
        elf[at..at + n].copy_from_slice(&v.to_le_bytes()[..n]);
    }
    [elf, text].concat()
}
/// A v3 program that returns 0 without reaching the call.
fn v3_with(call: Op) -> Vec<u8> {
    v3(&[&RETURN_0[..], &[call], &RETURN_0[..]].concat())
}

fn payer() -> Keypair {
    Keypair::new_from_array([1; 32])
}
fn programdata_key() -> Address {
    let (key, _) = find_program_address(&[ID.as_ref()], &BPF_LOADER_UPGRADEABLE_ID).unwrap();
    Address::new_from_array(key)
}
fn owned(data: Vec<u8>) -> Account {
    Account { lamports: 20 * PLENTY, data, owner: LOADER, executable: false, rent_epoch: u64::MAX }
}
fn meta(key: Address, is_signer: bool, is_writable: bool) -> AccountMeta {
    AccountMeta { pubkey: key, is_signer, is_writable }
}
fn jit(reject: bool) -> Jit {
    let mut jit = Jit::new();
    jit.engine.reject_invalid_syscalls = reject;
    jit
}

/// The accounts and the instruction that deploy `new`, or put it in place of the program `old`, or extend `old`.
fn setup(old: Option<&[u8]>, new: Option<&[u8]>) -> (Vec<(Address, Account)>, Instruction) {
    let me = payer().pubkey();
    let authority = [&[1u8][..], me.as_ref()].concat();
    let pd = programdata_key();
    let mut accounts = vec![(me, Account { lamports: 50 * PLENTY, owner: SYSTEM, rent_epoch: u64::MAX, ..Default::default() })];
    accounts.extend(new.map(|code| (BUFFER, owned([&1u32.to_le_bytes()[..], &authority, code].concat()))));
    let sysvars = [meta(RENT, false, false), meta(CLOCK, false, false)];
    let (metas, data) = if let Some(old) = old {
        let room = vec![0; new.map_or(0, <[u8]>::len)];
        accounts.push((ID, Account { executable: true, ..owned([&2u32.to_le_bytes()[..], pd.as_ref()].concat()) }));
        accounts.push((pd, owned([&3u32.to_le_bytes()[..], &5u64.to_le_bytes(), &authority, old, &room].concat())));
        let both = [meta(pd, false, true), meta(ID, false, true)];
        if new.is_some() {
            let rest = [meta(BUFFER, false, true), meta(me, true, true)];
            ([&both[..], &rest, &sysvars, &[meta(me, true, true)]].concat(), 3u32.to_le_bytes().to_vec())
        } else {
            (both.to_vec(), [6u32.to_le_bytes(), 10_240u32.to_le_bytes()].concat())
        }
    } else {
        accounts.push((ID, owned(vec![0; 36])));
        let first = [meta(me, true, true), meta(pd, false, true), meta(ID, false, true), meta(BUFFER, false, true)];
        let rest = [meta(SYSTEM, false, false), meta(me, true, true)];
        let room = new.unwrap().len() as u64;
        ([&first[..], &sysvars, &rest].concat(), [&2u32.to_le_bytes()[..], &room.to_le_bytes()].concat())
    };
    (accounts, Instruction { program_id: LOADER, accounts: metas, data })
}

/// Sends it to this engine; a refused program has to leave everything but the fee as it was.
fn sent(reject: bool, old: Option<&[u8]>, new: Option<&[u8]>) -> Result<(), String> {
    let (accounts, ix) = setup(old, new);
    let mut jit = jit(reject);
    jit.warp_to_slot(1_000);
    for (key, account) in &accounts {
        jit.set_account(*key, account.clone()).unwrap();
    }
    let message = Message::new(&[ix], Some(&payer().pubkey()));
    let result = jit.send_transaction(Transaction::new(&[&payer()], message, jit.latest_blockhash()));
    if result.is_err() {
        for (key, account) in accounts.iter().filter(|(key, _)| *key != payer().pubkey()) {
            assert_eq!(jit.get_account(key).unwrap().data, account.data);
        }
    }
    result.map(|_| ()).map_err(|e| format!("{:?}", e.err))
}
fn deploy(reject: bool, code: &[u8]) -> Result<(), String> {
    sent(reject, None, Some(code))
}
fn refused(result: Result<(), String>) {
    let error = result.unwrap_err();
    assert!(error.contains("InvalidAccountData"), "{error}");
}

#[test]
fn a_new_v3_program_may_not_contain_an_invalid_call() {
    for bad in [call(ALLOC_FREE), call("sol_no_such_call"), op(0x85, 0, 0)] {
        let code = v3_with(bad);
        deploy(false, &code).unwrap();
        refused(deploy(true, &code));
        let good = v3(&RETURN_0);
        sent(false, Some(&good), Some(&code)).unwrap();
        refused(sent(true, Some(&good), Some(&code)));
        // The way out for a program that has one already
        sent(true, Some(&code), Some(&good)).unwrap();
    }
    assert_eq!(murmur3_32(ALLOC_FREE.as_bytes()), 0x83F0_0E8F); // the number in the proposal
}

#[test]
fn agave_has_no_such_rule_yet() {
    for bad in [call(ALLOC_FREE), call("sol_no_such_call")] {
        let (accounts, ix) = setup(None, Some(&v3_with(bad)));
        let mut agave = Agave::new().with_mainnet_features();
        agave.warp_to_slot(1_000);
        for (key, account) in accounts {
            agave.set_account(key, account).unwrap();
        }
        let message = Message::new(&[ix], Some(&payer().pubkey()));
        agave.send_transaction(Transaction::new(&[&payer()], message, agave.latest_blockhash())).unwrap();
    }
}

#[test]
fn every_other_call_of_mainnet_is_still_deployed() {
    for name in ["abort", "sol_panic_", "sol_log_", "sol_log_64_", "sol_log_compute_units_", "sol_log_pubkey", "sol_log_data",
        "sol_memcpy_", "sol_memmove_", "sol_memset_", "sol_memcmp_", "sol_sha256", "sol_keccak256", "sol_sha512",
        "sol_secp256k1_recover", "sol_curve_validate_point", "sol_curve_group_op", "sol_curve_multiscalar_mul",
        "sol_curve_decompress", "sol_curve_pairing_map", "sol_poseidon", "sol_alt_bn128_group_op", "sol_alt_bn128_compression",
        "sol_get_clock_sysvar", "sol_get_rent_sysvar", "sol_get_epoch_schedule_sysvar", "sol_get_epoch_rewards_sysvar",
        "sol_get_last_restart_slot", "sol_get_sysvar", "sol_get_processed_sibling_instruction", "sol_create_program_address",
        "sol_try_find_program_address", "sol_set_return_data", "sol_get_return_data", "sol_get_stack_height",
        "sol_get_epoch_stake", "sol_invoke_signed_c", "sol_invoke_signed_rust"] {
        deploy(true, &v3_with(call(name))).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

#[test]
fn older_programs_and_extensions_are_left_alone() {
    // An sBPF v0 program, whose calls are names in a table, with another name for one of them
    let mut old = SPL_ATA_PROGRAM_ELF.to_vec();
    let (name, other) = (b"\0sol_invoke_signed_rust\0", b"\0sol_alloc_free_\0");
    let at = old.windows(name.len()).position(|w| w == name).unwrap();
    old[at..at + other.len()].copy_from_slice(other);
    let program = verify_loaded_elf(&parse_elf(&old).unwrap()).unwrap();
    assert_eq!(program.version, Version::V0);
    let hash = murmur3_32(ALLOC_FREE.as_bytes());
    assert!(program.insns.iter().flatten().any(|i| matches!(i, Insn::CallSyscall { hash: h } if *h == hash)));
    deploy(true, &old).unwrap();

    sent(true, Some(&v3_with(call(ALLOC_FREE))), None).unwrap();
}

#[test]
fn each_alloc_free_costs_100_more() {
    // Asks for 8 bytes, and then gives them back
    let code = [op(0xb7, 1, 8), op(0xb7, 2, 0), call(ALLOC_FREE), op(0xb7, 2, 1), call(ALLOC_FREE), RETURN_0[0], RETURN_0[1]];
    for version in [Version::V0, Version::V3] {
        let run = |reject: bool, limit: u32| {
            let mut jit = jit(reject);
            jit.engine.add_raw_program(ID.to_bytes(), version, &code.concat(), vec![]).unwrap();
            jit.airdrop(&payer().pubkey(), PLENTY).unwrap();
            let set_limit = [&[2u8][..], &limit.to_le_bytes()].concat();
            let ixs = [(COMPUTE_BUDGET, set_limit), (ID, vec![])].map(|(program_id, data)| Instruction { program_id, accounts: vec![], data });
            let message = Message::new(&ixs, Some(&payer().pubkey()));
            let result = jit.send_transaction(Transaction::new(&[&payer()], message, jit.latest_blockhash()));
            result.map(|m| m.compute_units_consumed).map_err(|e| e.meta.compute_units_consumed)
        };
        let before = run(false, 200_000).unwrap();
        assert_eq!(before, 150 + code.len() as u64);
        let least = before as u32 + 200;
        assert_eq!(run(true, 200_000), Ok(before + 200));
        assert_eq!(run(true, least), Ok(before + 200));
        assert_eq!(run(true, least - 1), Err(before + 199));
    }
}
