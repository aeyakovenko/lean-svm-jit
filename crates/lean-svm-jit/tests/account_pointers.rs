//! SIMD-0449 (`direct_account_pointers_in_program_input`, active on mainnet): after the program id, padded to
//! 8 bytes, the input holds one u64 per account, the address of its record. A duplicate has the address of the
//! first copy. Every case runs on real `litesvm` and on lean-svm-jit, and the list must be the same.

use agave_feature_set::direct_account_pointers_in_program_input;
use lean_svm_jit::crypto::murmur3_32;
use lean_svm_jit::memory::{serialize_parameters, serialize_parameters_zeroed_buf, InvokeAccount, RuntimeAccount};
use lean_svm_jit::{JitMode, LiteSVM as Jit};
use litesvm::LiteSVM as Agave;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{account_meta::AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

const PROGRAM: [u8; 32] = [0xAA; 32];

fn op(text: &mut Vec<u8>, opc: u8, dst: u8, src: u8, off: i16, imm: i32) {
    text.extend([opc, dst | (src << 4)]);
    text.extend(off.to_le_bytes());
    text.extend(imm.to_le_bytes());
}

/// An sBPF v3 program that returns its input from the instruction data to the end of the list.
fn program() -> Vec<u8> {
    let mut t = vec![];
    op(&mut t, 0xbf, 6, 2, 0, 0); // r6 = the instruction data's address (SIMD-0321)
    op(&mut t, 0x79, 3, 6, -8, 0); // r3 = its length, which is just before it
    op(&mut t, 0x0f, 3, 6, 0, 0);
    op(&mut t, 0x07, 3, 0, 0, 32 + 7); // skip the program id, then round up to 8
    op(&mut t, 0x57, 3, 0, 0, -8);
    op(&mut t, 0x79, 2, 1, 0, 0); // r2 = number of accounts
    op(&mut t, 0x67, 2, 0, 0, 3); // 8 bytes each
    op(&mut t, 0x0f, 2, 3, 0, 0); // the end of the list
    op(&mut t, 0xbf, 1, 6, 0, 0);
    op(&mut t, 0x1f, 2, 1, 0, 0);
    op(&mut t, 0x85, 0, 0, 0, murmur3_32(b"sol_set_return_data") as i32);
    op(&mut t, 0xb7, 0, 0, 0, 0);
    op(&mut t, 0x95, 0, 0, 0, 0);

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
    put(96, t.len() as u64, 8);
    put(104, t.len() as u64, 8);
    put(112, 8, 8);
    elf.extend(t);
    elf
}

macro_rules! pointers {
    ($svm:expr, $lens:expr, $order:expr, $data:expr) => {{
        let mut svm = $svm;
        let payer = Keypair::new();
        svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        svm.add_program(Address::new_from_array(PROGRAM), &program()).unwrap();
        let key = |i: usize| Address::new_from_array([0xB0 + i as u8; 32]);
        for (i, len) in $lens.iter().enumerate() {
            let account = Account {
                lamports: 1_000_000_000,
                data: vec![7; *len],
                owner: Address::new_from_array(PROGRAM),
                executable: false,
                rent_epoch: 0,
            };
            svm.set_account(key(i), account).unwrap();
        }
        let ix = Instruction {
            program_id: Address::new_from_array(PROGRAM),
            accounts: $order.iter().map(|i| AccountMeta::new(key(*i), false)).collect(),
            data: vec![9; $data],
        };
        let msg = Message::new_with_blockhash(&[ix], Some(&payer.pubkey()), &svm.latest_blockhash());
        let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &[&payer]).unwrap();
        match svm.send_transaction(tx) {
            Ok(m) => Ok(m.return_data.data),
            Err(e) => Err(format!("{:?}", e.err)),
        }
    }};
}

/// Checks that every byte after the instruction data is the same, and returns the list.
fn agree(lens: &[usize], order: &[usize], data: usize) -> Vec<u64> {
    let mut features = Agave::mainnet_feature_set();
    // Active on mainnet since slot 476064000, which litesvm 0.18.2 does not know yet.
    features.activate(&direct_account_pointers_in_program_input::ID, 0);
    let agave = pointers!(Agave::new().with_feature_set(features), lens, order, data).expect("litesvm runs it");
    for mode in [JitMode::Eager, JitMode::OnTheFly] {
        let jit = pointers!(Jit::new().with_jit_mode(mode), lens, order, data);
        assert_eq!(jit.as_ref(), Ok(&agave), "data lengths {lens:?}, order {order:?}, {data} data bytes, {mode:?}");
    }
    let list = &agave[(data + 32).next_multiple_of(8)..];
    list.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn one_account() {
    assert_eq!(agree(&[0], &[0], 0), [0x4_0000_0008]);
}

#[test]
fn the_list_is_aligned_after_any_instruction_data() {
    for data in 0..=16 {
        assert_eq!(agree(&[24, 0, 165], &[0, 1, 2], data).len(), 3);
    }
}

#[test]
fn a_duplicate_has_the_address_of_its_first_copy() {
    let list = agree(&[1, 82], &[0, 1, 0, 1], 5);
    assert_eq!((list[2], list[3]), (list[0], list[1]));
}

#[test]
fn both_serializers_write_the_same_input() {
    let account = |key: u8, len: usize| InvokeAccount {
        key: [key; 32],
        account: RuntimeAccount {
            lamports: 5,
            data: vec![key; len],
            owner: PROGRAM,
            executable: false,
            rent_epoch: u64::MAX,
        },
        is_signer: false,
        is_writable: true,
    };
    let accounts = [account(1, 3), account(2, 0), account(1, 3), account(3, 165)];
    for n in 0..=accounts.len() {
        for data in 0..=16 {
            let data = vec![9; data];
            let a = serialize_parameters(&PROGRAM, &accounts[..n], &data);
            let b = serialize_parameters_zeroed_buf(vec![0; 100_000], &PROGRAM, &accounts[..n], &data);
            assert_eq!(a.buffer[..a.used_len], b.buffer[..b.used_len], "{n} accounts, {} data bytes", data.len());
        }
    }
}
