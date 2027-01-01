//! The upgradeable loader's own instructions on real `litesvm` and on this engine. Each starts from accounts with
//! which it works; then one or two things about them are changed at a time. Result and accounts have to be the same.

use agave_feature_set::{loader_v3_minimum_extend_program_size, FeatureSet};
use lean_svm_jit::builtins::BPF_LOADER_UPGRADEABLE_ID;
use lean_svm_jit::crypto::find_program_address;
use lean_svm_jit::LiteSVM as Jit;
use litesvm::LiteSVM as Agave;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::Message;
use solana_signer::Signer;
use solana_transaction::Transaction;

const SLOT: u64 = 1_000;
const LOADER: Address = Address::new_from_array(BPF_LOADER_UPGRADEABLE_ID);
const SYSTEM: Address = Address::from_str_const("11111111111111111111111111111111");
const RENT: Address = Address::from_str_const("SysvarRent111111111111111111111111111111111");
const CLOCK: Address = Address::from_str_const("SysvarC1ock11111111111111111111111111111111");
const OTHER: Address = Address::new_from_array([9; 32]);

fn signer(n: u8) -> Keypair {
    Keypair::new_from_array([n; 32])
}

/// A program that returns 0, as an sBPF v3 file.
fn elf() -> Vec<u8> {
    let text = [[0xb7u8, 0, 0, 0, 0, 0, 0, 0], [0x95, 0, 0, 0, 0, 0, 0, 0]].concat();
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

fn option(key: Option<Address>) -> Vec<u8> {
    key.map_or(vec![0; 33], |k| [&[1u8][..], k.as_ref()].concat())
}
fn buffer(authority: Option<Address>, code: &[u8]) -> Vec<u8> {
    [&1u32.to_le_bytes()[..], &option(authority), code].concat()
}
fn program(programdata: Address) -> Vec<u8> {
    [&2u32.to_le_bytes()[..], programdata.as_ref()].concat()
}
fn programdata(slot: u64, authority: Option<Address>, room: usize) -> Vec<u8> {
    [&3u32.to_le_bytes()[..], &slot.to_le_bytes(), &option(authority), &elf(), &vec![0; room]].concat()
}

/// An account of the instruction: `None` for one that does not exist or that both engines have already.
#[derive(Clone)]
struct Given {
    key: Address,
    account: Option<Account>,
    signs: bool,
    writable: bool,
}

fn given(key: Address, owner: Address, lamports: u64, data: Vec<u8>) -> Given {
    let account = Some(Account { lamports, data, owner, executable: false, rent_epoch: u64::MAX });
    Given { key, account, signs: false, writable: true }
}
fn wallet(n: u8) -> Given {
    Given { signs: true, ..given(signer(n).pubkey(), SYSTEM, 5_000_000_000, vec![]) }
}
fn absent(key: Address) -> Given {
    Given { key, account: None, signs: false, writable: true }
}
fn read_only(key: Address) -> Given {
    Given { writable: false, ..absent(key) }
}

fn features() -> FeatureSet {
    let mut features = Agave::mainnet_feature_set();
    features.activate(&loader_v3_minimum_extend_program_size::ID, 0); // active on mainnet, read on 2026-12-27
    features
}

/// Runs it on both, and returns Agave's result if this engine did the same.
fn same(what: &str, accounts: &[Given], data: &[u8]) -> Result<String, String> {
    let payer = signer(1);
    let mut agave = Agave::new().with_feature_set(features());
    let mut jit = Jit::new();
    agave.warp_to_slot(SLOT);
    jit.warp_to_slot(SLOT);
    jit.engine.set_rent(lean_svm_jit::syscalls::RentData {
        lamports_per_byte_year: agave.minimum_balance_for_rent_exemption(0) / 128, // litesvm's
        ..Default::default()
    });
    let fees = Account { lamports: 1_000_000_000, data: vec![], owner: SYSTEM, executable: false, rent_epoch: u64::MAX };
    let mut keys = vec![payer.pubkey()];
    for (key, account) in std::iter::once((payer.pubkey(), Some(&fees))).chain(accounts.iter().map(|g| (g.key, g.account.as_ref()))) {
        if let Some(a) = account {
            agave.set_account(key, a.clone()).unwrap();
            jit.set_account(key, a.clone()).unwrap();
        }
        keys.push(key);
    }
    let metas = accounts.iter().map(|g| AccountMeta { pubkey: g.key, is_signer: g.signs, is_writable: g.writable });
    let ix = Instruction { program_id: LOADER, accounts: metas.collect(), data: data.to_vec() };
    let message = Message::new(&[ix], Some(&payer.pubkey()));
    let all: Vec<Keypair> = (1..8).map(signer).collect();
    let signers: Vec<&Keypair> = all
        .iter()
        .filter(|k| k.pubkey() == payer.pubkey() || accounts.iter().any(|g| g.signs && g.key == k.pubkey()))
        .collect();
    let a = agave.send_transaction(Transaction::new(&signers, message.clone(), agave.latest_blockhash()));
    let j = jit.send_transaction(Transaction::new(&signers, message, jit.latest_blockhash()));
    let name = |s: String| {
        let s = s.strip_prefix("InstructionError(0, ").and_then(|s| s.strip_suffix(')')).unwrap_or(&s).to_string();
        s.strip_prefix("Builtin(").and_then(|s| s.strip_suffix(')')).unwrap_or(&s).to_string()
    };
    let agave_says = name(a.map_or_else(|e| format!("{:?}", e.err), |m| format!("Ok, {} CU", m.compute_units_consumed)));
    let jit_says = name(j.map_or_else(|e| format!("{:?}", e.err), |m| format!("Ok, {} CU", m.compute_units_consumed)));
    let renamed = match agave_says.as_str() {
        "ExecutableAccountNotRentExempt" => "AccountNotRentExempt", // this engine has one name for both
        other => other,
    };
    if renamed != jit_says {
        return Err(format!("{what}: agave {agave_says}, here {jit_says}"));
    }
    let shown = |x: Option<Account>| {
        x.filter(|x| x.lamports > 0)
            .map(|x| (x.lamports, x.owner, x.executable, x.data.len(), x.data))
    };
    for key in keys.into_iter().filter(|k| ![RENT, CLOCK, SYSTEM].contains(k)) {
        let (a, j) = (shown(agave.get_account(&key)), shown(jit.get_account(&key)));
        if a != j {
            return Err(format!("{what} ({agave_says}): {key} differs"));
        }
    }
    Ok(agave_says)
}

type Change = (String, Box<dyn Fn(&mut Vec<Given>)>);

/// What can be changed about each account of `base`.
fn changes(base: &[Given]) -> Vec<Change> {
    let auth = signer(2).pubkey();
    let key = base[0].key;
    let mut all: Vec<Change> = (0..base.len())
        .map(|n| (format!("only {n} accounts"), Box::new(move |v: &mut Vec<Given>| v.truncate(n)) as Box<dyn Fn(&mut Vec<Given>)>))
        .collect();
    for i in 0..base.len() {
        let mut add = |name: &str, f: Box<dyn Fn(&mut Given)>| {
            all.push((format!("{i} {name}"), Box::new(move |v| if let Some(g) = v.get_mut(i) { f(g) })));
        };
        add("read-only", Box::new(|g| g.writable = false));
        if base[i].signs {
            add("does not sign", Box::new(|g| g.signs = false));
            add("is another signer", Box::new(|g| g.key = signer(7).pubkey()));
        }
        let Some(account) = &base[i].account else { continue };
        for (name, owner) in [("owned by another program", OTHER), ("owned by the System Program", SYSTEM)] {
            if account.owner != owner {
                add(name, Box::new(move |g| g.account.as_mut().unwrap().owner = owner));
            }
        }
        if account.data.is_empty() {
            continue;
        }
        let states = [("empty", vec![]), ("3 zeros", vec![0; 3]), ("4 zeros", vec![0; 4]), ("165 zeros", vec![0; 165]),
            ("unknown state", vec![7; 165]), ("buffer", buffer(Some(auth), &elf())),
            ("buffer with a broken program", buffer(Some(auth), &elf()[..100])),
            ("buffer without code", buffer(Some(auth), &[])), ("buffer without authority", buffer(None, &elf())),
            ("cut buffer", buffer(Some(auth), &[])[..20].to_vec()),
            ("program", program(key)), ("program of another", program(OTHER)), ("programdata", programdata(5, Some(auth), 64)),
            ("programdata of this slot", programdata(SLOT, Some(auth), 64)),
            ("programdata without authority", programdata(5, None, 64)),
            ("programdata without room", programdata(5, Some(auth), 0)[..60].to_vec())];
        for (name, data) in states {
            add(name, Box::new(move |g| g.account.as_mut().unwrap().data = data.clone()));
        }
        for lamports in [1, 1_000_000] {
            add(&format!("with {lamports} lamports"), Box::new(move |g| g.account.as_mut().unwrap().lamports = lamports));
        }
    }
    all
}

/// The unchanged accounts have to work. Then every change alone, and every two together.
fn check(name: &str, base: Vec<Given>, data: &[u8]) {
    let works = same(name, &base, data).unwrap();
    assert!(works.starts_with("Ok"), "{name}: {works}");
    let changes = changes(&base);
    let mut cases = vec![];
    for (i, (first, f)) in changes.iter().enumerate() {
        for (second, g) in std::iter::once(&("alone".to_string(), Box::new(|_: &mut Vec<Given>| {}) as Box<dyn Fn(&mut Vec<Given>)>))
            .chain(&changes[i + 1..])
        {
            let mut accounts = base.clone();
            f(&mut accounts);
            g(&mut accounts);
            cases.push((format!("{name}: {first}, {second}"), accounts));
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let wrong = std::sync::Mutex::new(vec![]);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| while let Some((what, accounts)) = cases.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                if let Err(e) = same(what, accounts, data) {
                    wrong.lock().unwrap().push(e);
                }
            });
        }
    });
    let wrong = wrong.into_inner().unwrap();
    assert!(wrong.is_empty(), "{} of {} differ:\n{}", wrong.len(), cases.len(), wrong[..wrong.len().min(25)].join("\n"));
}

fn ix(tag: u32, rest: &[&[u8]]) -> Vec<u8> {
    [&tag.to_le_bytes()[..], &rest.concat()].concat()
}
fn key(n: u8) -> Address {
    Address::new_from_array([n; 32])
}
fn programdata_of(program: Address) -> Address {
    Address::new_from_array(find_program_address(&[&program.to_bytes()], &BPF_LOADER_UPGRADEABLE_ID).unwrap().0)
}
fn authority() -> Given {
    Given { writable: false, ..wallet(2) }
}
const PLENTY: u64 = 1_000_000_000;

#[test]
fn buffers_are_opened_and_written() {
    let zeros = given(key(20), LOADER, PLENTY, vec![0; 200]);
    check("initialize", vec![zeros, Given { signs: false, ..authority() }], &ix(0, &[]));
    let held = given(key(20), LOADER, PLENTY, buffer(Some(signer(2).pubkey()), &elf()));
    for (offset, len) in [(0u32, 8usize), (130, 8), (136, 1), (u32::MAX, 1), (0, 0)] {
        let data = ix(1, &[&offset.to_le_bytes(), &(len as u64).to_le_bytes(), &vec![5; len]]);
        if offset as usize + len <= elf().len() {
            check("write", vec![held.clone(), authority()], &data);
        } else {
            same("write past the end", &[held.clone(), authority()], &data).unwrap();
        }
    }
    same("cut write", &[held, authority()], &ix(1, &[&0u32.to_le_bytes(), &9u64.to_le_bytes(), &[1]])).unwrap();
}

#[test]
fn authorities_change_only_with_the_old_one() {
    for (tag, new) in [(4, Given { signs: false, ..wallet(3) }), (7, wallet(3))] {
        let auth = Some(signer(2).pubkey());
        for state in [buffer(auth, &elf()), programdata(5, auth, 64)] {
            check("set authority", vec![given(key(20), LOADER, PLENTY, state), authority(), new.clone()], &ix(tag, &[]));
        }
    }
}

#[test]
fn only_the_loaders_accounts_are_closed() {
    let auth = Some(signer(2).pubkey());
    let to = given(key(30), SYSTEM, PLENTY, vec![]);
    let account = |state| given(key(20), LOADER, PLENTY, state);
    check("close nothing", vec![account(vec![0; 165]), to.clone()], &ix(5, &[]));
    check("close a buffer", vec![account(buffer(auth, &elf())), to.clone(), authority()], &ix(5, &[]));
    let program = given(key(21), LOADER, PLENTY, program(key(20)));
    check("close a program", vec![account(programdata(5, auth, 64)), to, authority(), program], &ix(5, &[]));
}

#[test]
fn programs_are_deployed_upgraded_and_extended() {
    let auth = Some(signer(2).pubkey());
    let (id, pd) = (key(21), programdata_of(key(21)));
    let code = given(key(22), LOADER, PLENTY, buffer(auth, &elf()));
    let new = given(id, LOADER, PLENTY, vec![0; 36]);
    check("deploy", vec![wallet(3), absent(pd), new, code.clone(), read_only(RENT), read_only(CLOCK), read_only(SYSTEM), authority()],
        &ix(2, &[&500u64.to_le_bytes()]));
    let live = given(id, LOADER, PLENTY, program(pd));
    let held = given(pd, LOADER, PLENTY, programdata(5, auth, 64));
    check("upgrade", vec![held.clone(), live.clone(), code, given(key(30), SYSTEM, PLENTY, vec![]), read_only(RENT), read_only(CLOCK), authority()],
        &ix(3, &[]));
    let poor = Given { account: held.account.map(|a| Account { lamports: 2_000_000, ..a }), ..held };
    let accounts = vec![poor, live, read_only(SYSTEM), wallet(3)];
    check("extend", accounts.clone(), &ix(6, &[&10_240u32.to_le_bytes()]));
    for more in [0u32, 1, 10_239, 11 << 20] {
        same("extend by another size", &accounts, &ix(6, &[&more.to_le_bytes()])).unwrap();
    }
}
