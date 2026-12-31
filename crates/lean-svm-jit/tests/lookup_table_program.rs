//! The Address Lookup Table program on real `litesvm` and on this engine: results, compute units and all accounts.
//! This engine runs mainnet's own program; what it has to get right is the `SlotHashes` sysvar and the calls.

use lean_svm_jit::builtins::{ADDRESS_LOOKUP_TABLE_PROGRAM_ID, SYSVAR_SLOT_HASHES_ID};
use lean_svm_jit::crypto::find_program_address;
use lean_svm_jit::syscalls::RentData;
use lean_svm_jit::LiteSVM as Jit;
use litesvm::LiteSVM as Agave;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::compiled_instruction::CompiledInstruction;
use solana_message::v0::{Message as V0, MessageAddressTableLookup};
use solana_message::{Hash, Message, MessageHeader, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

const SLOT: u64 = 3_000;
/// The oldest of 512 entries when every second slot was skipped.
const OLDEST: u64 = 1_976;
const FUNDS: u64 = 1_000_000_000;
const TABLES: Address = Address::new_from_array(ADDRESS_LOOKUP_TABLE_PROGRAM_ID);
const SYSTEM: Address = Address::from_str_const("11111111111111111111111111111111");

const fn key(n: u8) -> Address {
    Address::new_from_array([n; 32])
}
fn payer() -> Keypair {
    Keypair::new_from_array([3; 32])
}
fn authority() -> Keypair {
    Keypair::new_from_array([4; 32])
}

/// `SlotHashes` as the sysvar account holds it, `slots` from the newest to the oldest.
fn slot_hashes(slots: impl Iterator<Item = u64>) -> Vec<u8> {
    let mut data = vec![0u8; 8];
    for slot in slots {
        data.extend(slot.to_le_bytes());
        data.extend([1; 32]);
    }
    let count = (data.len() as u64 - 8) / 40;
    data[..8].copy_from_slice(&count.to_le_bytes());
    data.resize(data.len().max(8 + 512 * 40), 0);
    data
}

/// 2998, 2996, ... 1976: 512 entries, every second slot skipped.
fn skipping() -> Vec<u8> {
    slot_hashes((0..512).map(|i| SLOT - 2 - 2 * i))
}

struct Pair(Agave, Jit, Units);

#[derive(Clone, Copy, PartialEq)]
enum Units {
    Same,
    /// A store into a read-only account: mainnet, as `litesvm` 0.18.5 does, stops there and takes all units, and so
    /// does this engine. 0.18.2 finds it only at the end of the instruction.
    Differ,
}

impl Pair {
    fn new() -> Self {
        let mut pair = Pair(Agave::new().with_feature_set(Agave::mainnet_feature_set()), Jit::new(), Units::Same);
        let rent = RentData { lamports_per_byte_year: 5080, ..Default::default() }; // litesvm's default
        pair.1.engine.set_rent(rent);
        pair.0.warp_to_slot(SLOT);
        pair.1.warp_to_slot(SLOT);
        pair.slot_hashes(skipping());
        pair.set(payer().pubkey(), SYSTEM, vec![], FUNDS);
        pair.set(authority().pubkey(), SYSTEM, vec![], FUNDS);
        pair
    }

    fn set(&mut self, key: Address, owner: Address, data: Vec<u8>, lamports: u64) {
        let account = Account { lamports, data, owner, executable: false, rent_epoch: u64::MAX };
        self.0.set_account(key, account.clone()).unwrap();
        self.1.set_account(key, account).unwrap();
    }

    fn slot_hashes(&mut self, data: Vec<u8>) {
        let sysvar = Address::from_str_const("Sysvar1111111111111111111111111111111111111");
        self.set(Address::new_from_array(SYSVAR_SLOT_HASHES_ID), sysvar, data, FUNDS);
    }

    /// Sends the same message to both. Result, compute units and the accounts in `keys` have to agree.
    fn compare(&mut self, what: &str, message: VersionedMessage, signers: &[&Keypair], keys: &[Address]) -> (String, u64) {
        // The same instruction may come twice.
        self.0.expire_blockhash();
        self.1.expire_blockhash();
        let sign = |hash: Hash| {
            let mut message = message.clone();
            message.set_recent_blockhash(hash);
            VersionedTransaction::try_new(message, signers).unwrap()
        };
        let shown = |r: Result<u64, (String, u64)>| {
            let (result, units) = match r {
                Ok(units) => ("Ok".to_string(), units),
                Err((e, units)) => (e.replace("InstructionError(0, ", "").replace("Builtin(", "").replace(')', ""), units),
            };
            (result, units)
        };
        let agave = self.0.send_transaction(sign(self.0.latest_blockhash()));
        let jit = self.1.send_transaction(sign(self.1.latest_blockhash()));
        let agave = shown(agave.map(|m| m.compute_units_consumed).map_err(|e| (format!("{:?}", e.err), e.meta.compute_units_consumed)));
        let jit = shown(jit.map(|m| m.compute_units_consumed).map_err(|e| (format!("{:?}", e.err), e.meta.compute_units_consumed)));
        assert_eq!(agave.0, jit.0, "{what}");
        if self.2 == Units::Same {
            assert_eq!(agave.1, jit.1, "{what}: compute units");
        }
        for k in keys.iter().chain([&payer().pubkey(), &authority().pubkey()]) {
            let seen = |a: Option<Account>| a.map(|a| (a.lamports, a.owner, a.data));
            assert_eq!(seen(self.0.get_account(k)), seen(self.1.get_account(k)), "{what}: {k}");
        }
        agave
    }

    fn send(&mut self, what: &str, ix: Instruction, keys: &[Address]) -> (String, u64) {
        let signs = |k: Keypair| ix.accounts.iter().any(|a| a.is_signer && a.pubkey == k.pubkey());
        let (payer, authority, with_authority) = (payer(), authority(), signs(authority()));
        let signers: &[&Keypair] = if with_authority { &[&payer, &authority] } else { &[&payer] };
        let message = Message::new(&[ix], Some(&payer.pubkey()));
        self.compare(what, VersionedMessage::Legacy(message), signers, keys)
    }
}

fn address(recent_slot: u64) -> (Address, u8) {
    let seeds: [&[u8]; 2] = [&authority().pubkey().to_bytes(), &recent_slot.to_le_bytes()];
    let (address, bump) = find_program_address(&seeds, &ADDRESS_LOOKUP_TABLE_PROGRAM_ID).unwrap();
    (Address::new_from_array(address), bump)
}

fn instruction(tag: u32, rest: &[u8], accounts: Vec<AccountMeta>) -> Instruction {
    Instruction { program_id: TABLES, accounts, data: [&tag.to_le_bytes()[..], rest].concat() }
}

fn create(recent_slot: u64, bump: u8, table: Address) -> Instruction {
    let accounts = vec![
        AccountMeta::new(table, false),
        AccountMeta::new_readonly(authority().pubkey(), false),
        AccountMeta::new(payer().pubkey(), true),
        AccountMeta::new_readonly(SYSTEM, false),
    ];
    instruction(0, &[&recent_slot.to_le_bytes()[..], &[bump]].concat(), accounts)
}

/// The table and its authority, which signs.
fn by_authority(table: Address) -> Vec<AccountMeta> {
    vec![AccountMeta::new(table, false), AccountMeta::new_readonly(authority().pubkey(), true)]
}

fn extend(table: Address, addresses: &[Address], with_payer: bool) -> Instruction {
    let mut data = (addresses.len() as u64).to_le_bytes().to_vec();
    addresses.iter().for_each(|a| data.extend(a.to_bytes()));
    let mut accounts = by_authority(table);
    if with_payer {
        accounts.push(AccountMeta::new(payer().pubkey(), true));
        accounts.push(AccountMeta::new_readonly(SYSTEM, false));
    }
    instruction(2, &data, accounts)
}

fn close(table: Address, to: Address) -> Instruction {
    let mut accounts = by_authority(table);
    accounts.push(AccountMeta::new(to, false));
    instruction(4, &[], accounts)
}

/// The data of a table of `authority`.
fn held(deactivated: u64, extended: u64, addresses: &[Address]) -> Vec<u8> {
    let mut data = 1u32.to_le_bytes().to_vec();
    data.extend(deactivated.to_le_bytes());
    data.extend(extended.to_le_bytes());
    data.extend([0, 1]);
    data.extend(authority().pubkey().to_bytes());
    data.resize(56, 0);
    addresses.iter().for_each(|a| data.extend(a.to_bytes()));
    data
}

#[test]
fn a_table_is_created_only_for_a_slot_in_slot_hashes() {
    // (recent_slot, accepted): in the list, skipped, the current one, not yet there, the oldest, the one before it.
    let cases = [
        (SLOT - 2, true),
        (SLOT - 3, false),
        (SLOT, false),
        (9_999, false),
        (OLDEST, true),
        (OLDEST - 2, false),
    ];
    for (recent_slot, accepted) in cases {
        let mut pair = Pair::new();
        let (table, bump) = address(recent_slot);
        let (result, units) = pair.send("create", create(recent_slot, bump, table), &[table]);
        assert_eq!(result == "Ok", accepted, "{recent_slot}: {result}");
        assert_eq!(pair.1.get_account(&table).is_some(), accepted, "{recent_slot}");
        assert!(units > 750, "{recent_slot}: {units}");
    }
    let mut pair = Pair::new();
    let (table, bump) = address(SLOT - 2);
    pair.send("wrong address", create(SLOT - 2, bump, key(9)), &[key(9)]);
    pair.send("create", create(SLOT - 2, bump, table), &[table]);
    assert_eq!(pair.send("create again", create(SLOT - 2, bump, table), &[table]).0, "Ok");
}

#[test]
fn a_table_is_extended_and_frozen() {
    let mut pair = Pair::new();
    let (table, bump) = address(SLOT - 2);
    let many: Vec<Address> = (0..=255).map(key).collect();
    pair.send("create", create(SLOT - 2, bump, table), &[table]);
    assert_ne!(pair.send("freeze empty", instruction(1, &[], by_authority(table)), &[table]).0, "Ok");
    assert_eq!(pair.send("extend by 1", extend(table, &many[..1], true), &[table]).0, "Ok");
    assert_eq!(pair.send("extend by 30", extend(table, &many[1..31], true), &[table]).0, "Ok");
    assert_ne!(pair.send("extend by none", extend(table, &[], true), &[table]).0, "Ok");
    assert_ne!(pair.send("no one to top up", extend(table, &many[31..32], false), &[table]).0, "Ok");
    assert_eq!(pair.send("freeze", instruction(1, &[], by_authority(table)), &[table]).0, "Ok");
    for (what, ix) in [
        ("freeze again", instruction(1, &[], by_authority(table))),
        ("extend frozen", extend(table, &many[31..32], true)),
        ("deactivate frozen", instruction(3, &[], by_authority(table))),
        ("close frozen", close(table, payer().pubkey())),
    ] {
        assert_ne!(pair.send(what, ix, &[table]).0, "Ok", "{what}");
    }
    let mut pair = Pair::new();
    pair.set(table, TABLES, held(u64::MAX, 5, &many[..250]), FUNDS);
    assert_ne!(pair.send("over 256", extend(table, &many[..7], true), &[table]).0, "Ok");
    assert_eq!(pair.send("to 256", extend(table, &many[..6], true), &[table]).0, "Ok");
    let mut other = extend(table, &many[..1], true);
    other.accounts[1] = AccountMeta::new_readonly(payer().pubkey(), true);
    pair.send("another authority", other, &[table]);
    let mut read_only = extend(table, &many[..1], true);
    read_only.accounts[0] = AccountMeta::new_readonly(table, false);
    pair.send("read-only table", read_only, &[table]);
}

#[test]
fn a_table_closes_when_its_slot_has_left_slot_hashes() {
    let table = key(50);
    let cases = [
        (1_000, true),
        (OLDEST - 2, true),
        (OLDEST, false),
        (OLDEST + 1, true), // skipped, so not in the list
        (2_400, false),
        (SLOT - 2, false),
        (SLOT, false),
        (u64::MAX, false),
    ];
    for (deactivated, accepted) in cases {
        let mut pair = Pair::new();
        pair.set(table, TABLES, held(deactivated, 5, &[key(60)]), 3_000_000);
        let (result, _) = pair.send("close", close(table, key(51)), &[table, key(51)]);
        assert_eq!(result == "Ok", accepted, "{deactivated}: {result}");
    }
}

#[test]
fn deactivate_then_close_in_time() {
    let mut pair = Pair::new();
    let (table, bump) = address(SLOT - 2);
    pair.send("create", create(SLOT - 2, bump, table), &[table]);
    assert_eq!(pair.send("deactivate", instruction(3, &[], by_authority(table)), &[table]).0, "Ok");
    assert_ne!(pair.send("deactivate again", instruction(3, &[], by_authority(table)), &[table]).0, "Ok");
    assert_ne!(pair.send("close at once", close(table, key(51)), &[table, key(51)]).0, "Ok");
    // 512 slots later the slot of the deactivation is still the oldest entry, one slot after that it is gone.
    for (last, accepted) in [(SLOT + 511, false), (SLOT + 512, true)] {
        pair.0.warp_to_slot(last + 1);
        pair.1.warp_to_slot(last + 1);
        pair.slot_hashes(slot_hashes((last - 511..=last).rev()));
        let (result, _) = pair.send("close later", close(table, key(51)), &[table, key(51)]);
        assert_eq!(result == "Ok", accepted, "newest entry {last}: {result}");
    }
}

#[test]
fn a_v0_transaction_uses_a_table_made_by_the_program() {
    let mut pair = Pair::new();
    let (table, bump) = address(SLOT - 2);
    let to = key(70);
    pair.set(to, SYSTEM, vec![], FUNDS);
    pair.send("create", create(SLOT - 2, bump, table), &[table]);
    pair.send("extend", extend(table, &[to], true), &[table]);
    let transfer = V0 {
        header: MessageHeader { num_required_signatures: 1, num_readonly_signed_accounts: 0, num_readonly_unsigned_accounts: 1 },
        account_keys: vec![payer().pubkey(), SYSTEM],
        recent_blockhash: Hash::default(),
        instructions: vec![CompiledInstruction {
            program_id_index: 1,
            accounts: vec![0, 2],
            data: [&2u32.to_le_bytes()[..], &1_000_000u64.to_le_bytes()].concat(),
        }],
        address_table_lookups: vec![MessageAddressTableLookup { account_key: table, writable_indexes: vec![0], readonly_indexes: vec![] }],
    };
    let signer = payer();
    let (early, _) = pair.compare("in the slot of the extend", VersionedMessage::V0(transfer.clone()), &[&signer], &[to]);
    assert_ne!(early, "Ok");
    pair.0.warp_to_slot(SLOT + 1);
    pair.1.warp_to_slot(SLOT + 1);
    let (later, _) = pair.compare("a slot later", VersionedMessage::V0(transfer), &[&signer], &[to]);
    assert_eq!(later, "Ok");
    assert_eq!(pair.1.get_account(&to).unwrap().lamports, FUNDS + 1_000_000);
}

/// A transfer of 1,000,000 from the payer to the first address of `table`.
fn through(table: Address) -> VersionedMessage {
    VersionedMessage::V0(V0 {
        header: MessageHeader { num_required_signatures: 1, num_readonly_signed_accounts: 0, num_readonly_unsigned_accounts: 1 },
        account_keys: vec![payer().pubkey(), SYSTEM],
        recent_blockhash: Hash::default(),
        instructions: vec![CompiledInstruction {
            program_id_index: 1,
            accounts: vec![0, 2],
            data: [&2u32.to_le_bytes()[..], &1_000_000u64.to_le_bytes()].concat(),
        }],
        address_table_lookups: vec![MessageAddressTableLookup { account_key: table, writable_indexes: vec![0], readonly_indexes: vec![] }],
    })
}

#[test]
fn a_v0_transaction_loads_from_a_deactivated_table_while_its_slot_is_in_slot_hashes() {
    let (table, to) = (key(50), key(70));
    let cases = [
        (SLOT, true),           // this slot
        (SLOT - 2, true),       // listed
        (SLOT - 3, false),      // skipped, though less than 512 slots ago
        (OLDEST, true),         // the last entry, though more than 512 slots ago
        (OLDEST - 2, false),    // has just left
        (SLOT + 1, false),
    ];
    for (deactivated, loads) in cases {
        let mut pair = Pair::new();
        pair.set(to, SYSTEM, vec![], FUNDS);
        pair.set(table, TABLES, held(deactivated, 5, &[to]), FUNDS);
        let (result, _) = pair.compare("v0", through(table), &[&payer()], &[to]);
        assert_eq!(result, if loads { "Ok" } else { "AddressLookupTableNotFound" }, "{deactivated}");
    }
}

#[test]
fn a_table_instruction_that_fails_says_why() {
    let table = key(50);
    let new = [key(60)];
    let live = held(u64::MAX, 5, &new);
    let mut frozen = live.clone();
    frozen[21] = 0;
    let mut others = live.clone();
    others[22] ^= 1;
    let freeze = instruction(1, &[], by_authority(table));
    let mut read_only = freeze.clone();
    read_only.accounts[0] = AccountMeta::new_readonly(table, false);
    let cases = [
        ("another authority", others.clone(), extend(table, &new, true), "IncorrectAuthority"),
        ("another authority closes", others, close(table, key(51)), "IncorrectAuthority"),
        ("frozen", frozen, freeze.clone(), "Immutable"),
        ("read-only", live.clone(), read_only, "ReadonlyDataModified"),
        ("all zero", vec![0; 88], freeze, "UninitializedAccount"),
        ("no one to top up", live, extend(table, &new, false), "NotEnoughAccountKeys"),
    ];
    for (what, data, ix, error) in cases {
        let mut pair = Pair::new();
        let minimum = 5080 * (128 + data.len() as u64);
        pair.set(table, TABLES, data, minimum);
        if what == "read-only" {
            pair.2 = Units::Differ;
        }
        assert_eq!(pair.send(what, ix, &[table]).0, error, "{what}");
    }
}

#[test]
fn a_warp_keeps_the_last_512_slots() {
    let mut svm = Jit::new();
    let read = |svm: &Jit| {
        let data = svm.get_account(&Address::new_from_array(SYSVAR_SLOT_HASHES_ID)).unwrap().data;
        assert_eq!(data.len(), 8 + 512 * 40);
        let count = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        data[8..].chunks(40).take(count).map(|e| u64::from_le_bytes(e[..8].try_into().unwrap())).collect::<Vec<_>>()
    };
    assert_eq!(read(&svm), [0]);
    for (slot, oldest) in [(1, 0), (100, 0), (600, 88), (10_000, 9_488)] {
        svm.warp_to_slot(slot);
        assert_eq!(read(&svm), (oldest..slot).rev().collect::<Vec<_>>(), "at {slot}");
    }
}
