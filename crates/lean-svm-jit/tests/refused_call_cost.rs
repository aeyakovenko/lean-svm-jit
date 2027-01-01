//! A refused call costs what it costs in Agave. `cpi_common` checks the accounts of the instruction
//! (`prepare_next_cpi_instruction`) before it reads the account infos or charges for them, so a
//! call without enough privilege, or for an account that the caller does not hold, pays nothing for
//! its infos, whatever their number and address. Compared with `litesvm 0.18.2`.

use lean_svm_jit::crypto::murmur3_32;
use lean_svm_jit::{JitMode, LiteSVM as JitLiteSVM};
use litesvm::LiteSVM as RefLiteSVM;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::Message;
use solana_signer::Signer;
use solana_transaction::Transaction;

#[inline]
fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn build_sbpf_v3_elf(text: &[u8]) -> Vec<u8> {
    assert_eq!(text.len() % 8, 0);
    let ehdr_size = 64usize;
    let phdr_size = 56usize;
    let text_off = ehdr_size + phdr_size;
    let mut elf = vec![0u8; text_off + text.len()];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&3u16.to_le_bytes());
    elf[18..20].copy_from_slice(&247u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
    elf[32..40].copy_from_slice(&(ehdr_size as u64).to_le_bytes());
    elf[48..52].copy_from_slice(&3u32.to_le_bytes()); // sBPF v3
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());

    let p = ehdr_size;
    elf[p..p + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[p + 4..p + 8].copy_from_slice(&1u32.to_le_bytes()); // PF_X
    elf[p + 8..p + 16].copy_from_slice(&(text_off as u64).to_le_bytes());
    elf[p + 16..p + 24].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
    elf[p + 24..p + 32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
    elf[p + 32..p + 40].copy_from_slice(&(text.len() as u64).to_le_bytes());
    elf[p + 40..p + 48].copy_from_slice(&(text.len() as u64).to_le_bytes());
    elf[p + 48..p + 56].copy_from_slice(&8u64.to_le_bytes());

    elf[text_off..text_off + text.len()].copy_from_slice(text);
    elf
}

/// Calls its first account with one account meta: the key at `key_off` of the input, writable or
/// signer as asked, and `infos` account infos at address 0.
fn caller_elf(key_off: i32, writable: bool, signer: bool, infos: i32) -> Vec<u8> {
    let store = |src: u8, off: i16| insn(0x7b, 10, src, off, 0);
    let text = [
        insn(0xbf, 6, 1, 0, 0), // r6 = the input
        // SolAccountMeta at r10 - 16
        insn(0xbf, 8, 6, 0, 0),
        insn(0x07, 8, 0, 0, key_off),
        store(8, -16),
        insn(0xb7, 8, 0, 0, i32::from(writable) | (i32::from(signer) << 8)),
        store(8, -8),
        // SolInstruction at r10 - 64: the program is the first account, no data
        insn(0xbf, 8, 6, 0, 0),
        insn(0x07, 8, 0, 0, 16),
        store(8, -64),
        insn(0xbf, 8, 10, 0, 0),
        insn(0x07, 8, 0, 0, -16),
        store(8, -56),
        insn(0xb7, 8, 0, 0, 1),
        store(8, -48),
        insn(0xbf, 8, 10, 0, 0),
        store(8, -40),
        insn(0xb7, 8, 0, 0, 0),
        store(8, -32),
        insn(0xbf, 1, 10, 0, 0),
        insn(0x07, 1, 0, 0, -64),
        insn(0xb7, 2, 0, 0, 0),
        insn(0xb7, 3, 0, 0, infos),
        insn(0xb7, 4, 0, 0, 0),
        insn(0xb7, 5, 0, 0, 0),
        insn(0x85, 0, 0, 0, murmur3_32(b"sol_invoke_signed_c") as i32),
        insn(0x95, 0, 0, 0, 0),
    ]
    .concat();
    build_sbpf_v3_elf(&text)
}

fn refused_calls(mode: JitMode) {
    let payer = Keypair::new();
    let callee = Address::new_unique();
    let callee_elf = build_sbpf_v3_elf(&[insn(0xb7, 0, 0, 0, 0), insn(0x95, 0, 0, 0, 0)].concat());
    let mut ref_svm = RefLiteSVM::new();
    let mut jit_svm = JitLiteSVM::new().with_jit_mode(mode);
    ref_svm.airdrop(&payer.pubkey(), 100_000_000_000).unwrap();
    jit_svm.airdrop(&payer.pubkey(), 100_000_000_000).unwrap();
    ref_svm.add_program(callee, &callee_elf).unwrap();
    jit_svm.add_program(callee, &callee_elf).unwrap();

    // The key of the first account is at 16 of the input. Its owner, at 48, is no account of the call.
    let cases = [
        ("signer", 16, false, true, "PrivilegeEscalation"),
        ("writable", 16, true, false, "PrivilegeEscalation"),
        ("unknown account", 48, false, false, "MissingAccount"),
    ];
    for (name, key_off, writable, signer, err) in cases {
        for infos in [0, 3, 4, 64, 255, 256] {
            let caller = Address::new_unique();
            let elf = caller_elf(key_off, writable, signer, infos);
            ref_svm.add_program(caller, &elf).unwrap();
            jit_svm.add_program(caller, &elf).unwrap();
            let ix = Instruction {
                program_id: caller,
                accounts: vec![AccountMeta::new_readonly(callee, false)],
                data: vec![],
            };
            let msg = Message::new(&[ix], Some(&payer.pubkey()));
            let r = ref_svm
                .send_transaction(Transaction::new(&[&payer], msg.clone(), ref_svm.latest_blockhash()))
                .expect_err("litesvm refuses the call");
            let j = jit_svm
                .send_transaction(Transaction::new(&[&payer], msg, jit_svm.latest_blockhash()))
                .expect_err("the jit refuses the call");
            let label = format!("{mode:?}, {name}, {infos} infos");
            assert!(format!("{:?}", r.err).contains(err), "[{label}] litesvm: {:?}", r.err);
            assert!(format!("{:?}", j.err).contains(err), "[{label}] jit: {:?}", j.err);
            assert_eq!(j.meta.compute_units_consumed, r.meta.compute_units_consumed, "[{label}] compute units");
        }
    }
}

#[test]
fn a_refused_call_pays_nothing_for_its_account_infos() {
    refused_calls(JitMode::Eager);
    refused_calls(JitMode::OnTheFly);
}
