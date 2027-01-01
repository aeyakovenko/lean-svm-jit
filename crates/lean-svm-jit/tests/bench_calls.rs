//! How long many short program runs take: eight instructions in a transaction, each of which goes back and forth
//! between two accounts.

use lean_svm_jit::{JitMode, LiteSVM as Jit};
use litesvm::LiteSVM as Agave;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::Message;
use solana_signer::Signer;
use solana_transaction::Transaction;
use std::time::{Duration, Instant};

const PROGRAM: Address = Address::new_from_array([7; 32]);

fn program() -> Vec<u8> {
    let second = 88 + 64 + 10 * 1024 + 8; // from the data of the first account to the data of the second
    let ops: [(u8, u8, i16, i32); 10] = [
        (0x07, 1, 0, 8 + 88),     // r1 = data of the first account
        (0xbf, 0x12, 0, 0),       // r2 = r1
        (0x07, 2, 0, second),     // r2 = data of the second account
        (0xb7, 3, 0, 50),         // 50 times:
        (0x79, 0x14, 0, 0),       // r4 = [r1]
        (0x7b, 0x42, 8, 0),       // [r2 + 8] = r4
        (0x07, 3, 0, -1),
        (0x55, 3, -4, 0),
        (0xb7, 0, 0, 0),
        (0x95, 0, 0, 0),
    ];
    let text: Vec<u8> =
        ops.iter().flat_map(|(code, regs, off, imm)| [&[*code, *regs][..], &off.to_le_bytes(), &imm.to_le_bytes()].concat()).collect();
    let mut elf = vec![0u8; 120];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    let (len, start) = (text.len() as u64, 1u64 << 32);
    for (at, v, n) in [(16, 3, 2), (18, 247, 2), (20, 1, 4), (24, start, 8), (32, 64, 8), (48, 3, 4), (52, 64, 2), (54, 56, 2),
        (56, 1, 2), (64, 1, 4), (68, 1, 4), (72, 120, 8), (80, start, 8), (88, start, 8), (96, len, 8), (104, len, 8), (112, 8, 8)] {
        elf[at..at + n].copy_from_slice(&v.to_le_bytes()[..n]);
    }
    [elf, text].concat()
}

/// The middle time of a transaction.
macro_rules! time {
    ($svm:expr) => {{
        let mut svm = $svm;
        let payer = Keypair::new_from_array([3; 32]);
        svm.airdrop(&payer.pubkey(), 1_000_000_000_000).unwrap();
        svm.add_program(PROGRAM, &program()).unwrap();
        let keys = [Address::new_from_array([100; 32]), Address::new_from_array([101; 32])];
        for (n, key) in keys.iter().enumerate() {
            let account = Account { lamports: 1_000_000_000, data: vec![n as u8 + 1; 64], owner: PROGRAM, ..Default::default() };
            svm.set_account(*key, account).unwrap();
        }
        let metas: Vec<_> = keys.iter().map(|key| AccountMeta::new(*key, false)).collect();
        let mut times: Vec<Duration> = (0..1000)
            .map(|_| {
                svm.expire_blockhash();
                let ixs = vec![Instruction { program_id: PROGRAM, accounts: metas.clone(), data: vec![] }; 8];
                let message = Message::new(&ixs, Some(&payer.pubkey()));
                let tx = Transaction::new(&[&payer], message, svm.latest_blockhash());
                let start = Instant::now();
                let result = svm.send_transaction(tx);
                let time = start.elapsed();
                result.unwrap();
                time
            })
            .collect();
        assert_eq!(svm.get_account(&keys[1]).unwrap().data[8..16], [1; 8]);
        times.sort();
        times[times.len() / 2]
    }};
}

#[test]
fn bench_many_short_runs() {
    let agave = time!(Agave::new().with_sigverify(false));
    let [eager, lazy] = [JitMode::Eager, JitMode::OnTheFly].map(|mode| time!(Jit::new().with_sigverify(false).with_jit_mode(mode)));
    println!("[bench_calls] litesvm {agave:?}, Eager {eager:?}, OnTheFly {lazy:?}");
}
