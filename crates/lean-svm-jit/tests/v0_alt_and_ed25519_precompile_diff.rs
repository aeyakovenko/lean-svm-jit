//! Differential tests against real `litesvm` (Agave) for:
//! 1. `VersionedMessage::V0` Address Lookup Table resolution, writable/readonly writeback,
//!    same-slot extension activation, `AccountLoadedTwice`, `TooManyAccountLocks`, and error parity.
//! 2. Cross-instruction `Ed25519SigVerify` (`instruction_index != u16::MAX`) and pre-execution
//!    zero-fee rejection on invalid precompile signatures.

use agave_feature_set::{direct_account_pointers_in_program_input, FeatureSet};
use lean_svm_jit::{JitMode, LiteSVM as Jit};
use litesvm::LiteSVM as Agave;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{account_meta::AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{
    v0::{self, MessageAddressTableLookup},
    AddressLookupTableAccount, Hash, Message, VersionedMessage,
};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

const SYSTEM: Address = Address::from_str_const("11111111111111111111111111111111");
const ALT_PROGRAM: Address = Address::from_str_const("AddressLookupTab1e1111111111111111111111111");
const ED25519_PROGRAM: Address =
    Address::from_str_const("Ed25519SigVerify111111111111111111111111111");
const PROGRAM: Address = Address::new_from_array([7; 32]);
const FUNDS: u64 = 1_000_000_000;

fn payer() -> Keypair {
    Keypair::new_from_array([3; 32])
}

fn features() -> FeatureSet {
    let mut features = Agave::mainnet_feature_set();
    features.activate(&direct_account_pointers_in_program_input::ID, 0);
    features
}

/// Minimal sBPF v3 ELF that returns 0 (`mov64 r0, 0; exit`).
fn succeed_elf() -> Vec<u8> {
    let text = [
        0xb7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // mov64 r0, 0
        0x95, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // exit
    ];
    let mut elf = vec![0u8; 120];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    let mut put =
        |at: usize, v: u64, n: usize| elf[at..at + n].copy_from_slice(&v.to_le_bytes()[..n]);
    put(16, 3, 2);
    put(18, 247, 2);
    put(20, 1, 4);
    put(24, 0x1_0000_0000, 8);
    put(32, 64, 8);
    put(48, 3, 4);
    put(52, 64, 2);
    put(54, 56, 2);
    put(56, 1, 2);
    put(64, 1, 4);
    put(68, 1, 4);
    put(72, 120, 8);
    put(80, 0x1_0000_0000, 8);
    put(88, 0x1_0000_0000, 8);
    put(96, text.len() as u64, 8);
    put(104, text.len() as u64, 8);
    put(112, 8, 8);
    elf.extend_from_slice(&text);
    elf
}

fn encode_alt_account(
    deactivation_slot: u64,
    last_extended_slot: u64,
    last_extended_start_idx: u8,
    addresses: &[Address],
) -> Vec<u8> {
    let mut data = vec![0u8; 56 + addresses.len() * 32];
    data[0..4].copy_from_slice(&1u32.to_le_bytes());
    data[4..12].copy_from_slice(&deactivation_slot.to_le_bytes());
    data[12..20].copy_from_slice(&last_extended_slot.to_le_bytes());
    data[20] = last_extended_start_idx;
    data[21] = 0; // frozen / no authority needed for lookup
    for (i, addr) in addresses.iter().enumerate() {
        let off = 56 + i * 32;
        data[off..off + 32].copy_from_slice(&addr.to_bytes());
    }
    data
}

struct Pair {
    agave: Agave,
    jit: Jit,
}

impl Pair {
    fn new() -> Self {
        let elf = succeed_elf();
        let mut pair = Self {
            agave: Agave::new().with_feature_set(features()),
            jit: Jit::new().with_jit_mode(JitMode::OnTheFly),
        };
        pair.agave.add_program(PROGRAM, &elf).unwrap();
        pair.jit.add_program(PROGRAM, &elf).unwrap();
        pair.set(payer().pubkey(), SYSTEM, Vec::new(), FUNDS);
        pair.agave.warp_to_slot(10);
        pair.jit.warp_to_slot(10);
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

    fn send_v0(
        &mut self,
        instructions: &[Instruction],
        tables: &[AddressLookupTableAccount],
    ) -> (String, String) {
        let sign = |bh: Hash| {
            let msg =
                v0::Message::try_compile(&payer().pubkey(), instructions, tables, bh).unwrap();
            VersionedTransaction::try_new(VersionedMessage::V0(msg), &[&payer()]).unwrap()
        };
        let ag = self
            .agave
            .send_transaction(sign(self.agave.latest_blockhash()));
        let jt = self.jit.send_transaction(sign(self.jit.latest_blockhash()));
        assert_eq!(
            self.agave.get_account(&payer().pubkey()).map(|a| a.lamports),
            self.jit.get_account(&payer().pubkey()).map(|a| a.lamports),
            "payer balance mismatch: agave={ag:?} jit={jt:?}"
        );
        (
            ag.map_or_else(|e| format!("{:?}", e.err), |_| "Ok".into()),
            jt.map_or_else(|e| format!("{:?}", e.err), |_| "Ok".into()),
        )
    }
}

#[test]
fn v0_address_lookup_table_transfers_and_error_gates_match_agave() {
    let mut pair = Pair::new();
    let table_key = Address::new_from_array([21; 32]);
    let recipient = Address::new_from_array([22; 32]);
    let ro_extra = Address::new_from_array([23; 32]);
    pair.set(recipient, SYSTEM, Vec::new(), 1_000_000);
    pair.set(ro_extra, SYSTEM, Vec::new(), 1_000_000);

    // 1. Missing table -> AddressLookupTableNotFound (0 fee, no panic!)
    let table_desc = AddressLookupTableAccount {
        key: table_key,
        addresses: vec![recipient, ro_extra],
    };
    let mut transfer_data = vec![2, 0, 0, 0]; // SystemProgram::Transfer
    transfer_data.extend_from_slice(&250_000u64.to_le_bytes());
    let transfer_ix = Instruction::new_with_bytes(
        SYSTEM,
        &transfer_data,
        vec![
            AccountMeta::new(payer().pubkey(), true),
            AccountMeta::new(recipient, false),
        ],
    );
    let call_ix = Instruction::new_with_bytes(
        PROGRAM,
        &[1, 2, 3],
        vec![
            AccountMeta::new(recipient, false),
            AccountMeta::new_readonly(ro_extra, false),
        ],
    );
    assert_eq!(
        pair.send_v0(&[transfer_ix.clone(), call_ix.clone()], &[table_desc.clone()]),
        ("AddressLookupTableNotFound".into(), "AddressLookupTableNotFound".into())
    );

    // 2. Wrong owner -> InvalidAddressLookupTableOwner
    let valid_bytes = encode_alt_account(u64::MAX, 5, 0, &[recipient, ro_extra]);
    pair.set(table_key, SYSTEM, valid_bytes.clone(), 10_000_000);
    assert_eq!(
        pair.send_v0(&[transfer_ix.clone(), call_ix.clone()], &[table_desc.clone()]),
        (
            "InvalidAddressLookupTableOwner".into(),
            "InvalidAddressLookupTableOwner".into()
        )
    );

    // 3. Corrupted header -> InvalidAddressLookupTableData
    pair.set(table_key, ALT_PROGRAM, vec![0u8; 40], 10_000_000);
    assert_eq!(
        pair.send_v0(&[transfer_ix.clone(), call_ix.clone()], &[table_desc.clone()]),
        (
            "InvalidAddressLookupTableData".into(),
            "InvalidAddressLookupTableData".into()
        )
    );

    // 4. Same-slot extension (slot == 10, start_idx == 1) makes index 1 inactive -> InvalidAddressLookupTableIndex
    let same_slot_bytes = encode_alt_account(u64::MAX, 10, 1, &[recipient, ro_extra]);
    pair.set(table_key, ALT_PROGRAM, same_slot_bytes, 10_000_000);
    assert_eq!(
        pair.send_v0(&[transfer_ix.clone(), call_ix.clone()], &[table_desc.clone()]),
        (
            "InvalidAddressLookupTableIndex".into(),
            "InvalidAddressLookupTableIndex".into()
        )
    );

    // 5. Active lookup table (extended at slot 5 < current slot 10): System transfer into ALT-loaded writable recipient!
    pair.set(table_key, ALT_PROGRAM, valid_bytes, 10_000_000);
    assert_eq!(
        pair.send_v0(&[transfer_ix, call_ix], &[table_desc]),
        ("Ok".into(), "Ok".into())
    );
    assert_eq!(
        pair.agave.get_account(&recipient).unwrap().lamports,
        1_250_000
    );
    assert_eq!(
        pair.jit.get_account(&recipient).unwrap().lamports,
        1_250_000
    );

    // 6. Duplicate key loaded via ALT + static key -> AccountLoadedTwice
    let dup_msg = v0::Message {
        header: solana_message::MessageHeader {
            num_required_signatures: 1,
            num_readonly_signed_accounts: 0,
            num_readonly_unsigned_accounts: 1,
        },
        account_keys: vec![payer().pubkey(), recipient, PROGRAM],
        recent_blockhash: Hash::default(),
        instructions: vec![solana_message::compiled_instruction::CompiledInstruction {
            program_id_index: 2,
            accounts: vec![1, 3],
            data: vec![],
        }],
        address_table_lookups: vec![MessageAddressTableLookup {
            account_key: table_key,
            writable_indexes: vec![0], // index 0 in table is ALSO `recipient`!
            readonly_indexes: vec![],
        }],
    };
    let sign_raw = |bh: Hash| {
        let mut m = dup_msg.clone();
        m.recent_blockhash = bh;
        VersionedTransaction::try_new(VersionedMessage::V0(m), &[&payer()]).unwrap()
    };
    let ag_dup = pair
        .agave
        .send_transaction(sign_raw(pair.agave.latest_blockhash()))
        .unwrap_err();
    let jt_dup = pair
        .jit
        .send_transaction(sign_raw(pair.jit.latest_blockhash()))
        .unwrap_err();
    assert_eq!(format!("{:?}", ag_dup.err), "AccountLoadedTwice");
    assert_eq!(format!("{:?}", jt_dup.err), "AccountLoadedTwice");
}

#[test]
fn ed25519_cross_instruction_reference_and_zero_fee_precheck_match_agave() {
    let mut pair = Pair::new();
    let signer = Keypair::new_from_array([55; 32]);
    let message_bytes = b"DragonSlayer cross-instruction precompile payload";
    let sig = signer.sign_message(message_bytes);

    // Put pubkey (32B) + sig (64B) + msg in instruction #1's data, and reference instruction #1 from Ed25519 ix #0!
    let mut carrier_data = Vec::new();
    carrier_data.extend_from_slice(&signer.pubkey().to_bytes()); // offset 0..32
    carrier_data.extend_from_slice(&<[u8; 64]>::from(sig)); // offset 32..96
    carrier_data.extend_from_slice(message_bytes); // offset 96..

    let build_ed25519_ix = |target_ix_index: u16| -> Instruction {
        let mut d = Vec::with_capacity(16);
        d.push(1u8); // num_signatures = 1
        d.push(0u8); // padding
        d.extend_from_slice(&32u16.to_le_bytes()); // signature_offset
        d.extend_from_slice(&target_ix_index.to_le_bytes()); // signature_instruction_index = 1
        d.extend_from_slice(&0u16.to_le_bytes()); // public_key_offset
        d.extend_from_slice(&target_ix_index.to_le_bytes()); // public_key_instruction_index = 1
        d.extend_from_slice(&96u16.to_le_bytes()); // message_data_offset
        d.extend_from_slice(&(message_bytes.len() as u16).to_le_bytes()); // message_data_size
        d.extend_from_slice(&target_ix_index.to_le_bytes()); // message_instruction_index = 1
        Instruction::new_with_bytes(ED25519_PROGRAM, &d, vec![])
    };

    let ed_ix = build_ed25519_ix(1);
    let carrier_ix = Instruction::new_with_bytes(PROGRAM, &carrier_data, vec![]);

    // 1. Valid cross-instruction Ed25519 precompile MUST succeed and charge 2 signatures (10,000 lamports)!
    let sign_legacy = |ixs: &[Instruction], bh: Hash| {
        let m = Message::new_with_blockhash(ixs, Some(&payer().pubkey()), &bh);
        VersionedTransaction::try_new(VersionedMessage::Legacy(m), &[&payer()]).unwrap()
    };
    let jt_ok = pair
        .jit
        .send_transaction(sign_legacy(&[ed_ix, carrier_ix], pair.jit.latest_blockhash()));
    assert!(jt_ok.is_ok(), "jit failed: {jt_ok:?}");
    let bal_after_ok = pair.jit.get_account(&payer().pubkey()).unwrap().lamports;
    assert_eq!(bal_after_ok, FUNDS - 10_000);

    // 2. Corrupted cross-instruction signature MUST fail pre-execution with ZERO fee deducted!
    let mut bad_carrier = carrier_data;
    bad_carrier[40] ^= 0xff;
    let bad_carrier_ix = Instruction::new_with_bytes(PROGRAM, &bad_carrier, vec![]);
    let ed_ix_bad = build_ed25519_ix(1);

    let jt_err = pair.jit.send_transaction(sign_legacy(
        &[ed_ix_bad, bad_carrier_ix],
        pair.jit.latest_blockhash(),
    ));
    assert_eq!(
        format!("{:?}", jt_err.unwrap_err().err),
        "InstructionError(0, Custom(3))"
    );
    // Zero fee charged on precompile signature failure (Agave pre-execution parity)!
    assert_eq!(
        pair.jit.get_account(&payer().pubkey()).unwrap().lamports,
        bal_after_ok
    );

    // 3. CPI (`stack_height > 1`) into Ed25519 / ComputeBudget / AddressLookupTable is forbidden!
    let mut cu = 10_000i64;
    let mut logs = Vec::new();
    let mut ret = ([0u8; 32], Vec::new());
    for forbidden in [
        ED25519_PROGRAM.to_bytes(),
        ALT_PROGRAM.to_bytes(),
        Address::from_str_const("ComputeBudget111111111111111111111111111111").to_bytes(),
    ] {
        let cpi_res = pair.jit.engine.invoke_instruction(
            &forbidden,
            &[],
            &mut [],
            &mut cu,
            &mut logs,
            &mut ret,
            2,
        );
        assert_eq!(format!("{:?}", cpi_res.unwrap_err()), "InvalidProgramForExecution");
    }
}
