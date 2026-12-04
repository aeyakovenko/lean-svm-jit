//! Differential tests against real `litesvm 0.18.2` (Agave), in both `JitMode::Eager` and
//! `JitMode::OnTheFly`, for three syscall/CPI behaviors found by Lean Lab's Watchtower on mainnet
//! instructions:
//!
//! 1. `sol_log_data` logs `Program data: <base64> ...` (Anchor's `emit!` events; indexers read these).
//!    Before: the CU was charged but no log line was written, so every Anchor event disappeared.
//! 2. `sol_log_data` translates every field: a field pointer the program cannot read is an access
//!    violation, as in Agave. Before: field pointers were never checked.
//! 3. `sol_log_pubkey` logs the key in base58 (`Pubkey::to_string`), as Agave does. Before: hex.
//! 4. A CPI that asks for a signer or writable privilege the caller lacks fails with
//!    `PrivilegeEscalation`. Before: `Custom(8)` / `Custom(5)`.

use lean_svm_jit::crypto::murmur3_32;
use lean_svm_jit::{ExecError, JitMode, LiteSVM as JitLiteSVM};
use litesvm::LiteSVM as RefLiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::Message;
use solana_signer::Signer;
use solana_transaction::Transaction;

fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn sbpf_v3_elf(code: &[[u8; 8]]) -> Vec<u8> {
    let text: Vec<u8> = code.iter().flatten().copied().collect();
    let (ehdr, phdr) = (64usize, 56usize);
    let text_off = ehdr + phdr;
    let mut elf = vec![0u8; text_off + text.len()];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&3u16.to_le_bytes());
    elf[18..20].copy_from_slice(&247u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
    elf[32..40].copy_from_slice(&(ehdr as u64).to_le_bytes());
    elf[48..52].copy_from_slice(&3u32.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    let p = ehdr;
    elf[p..p + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[p + 4..p + 8].copy_from_slice(&1u32.to_le_bytes());
    elf[p + 8..p + 16].copy_from_slice(&(text_off as u64).to_le_bytes());
    elf[p + 16..p + 24].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
    elf[p + 24..p + 32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
    elf[p + 32..p + 40].copy_from_slice(&(text.len() as u64).to_le_bytes());
    elf[p + 40..p + 48].copy_from_slice(&(text.len() as u64).to_le_bytes());
    elf[p + 48..p + 56].copy_from_slice(&8u64.to_le_bytes());
    elf[text_off..].copy_from_slice(&text);
    elf
}

/// No accounts, 8 bytes of instruction data at `r1 + 16`, the program id at `r1 + 24`.
/// Logs the data as two fields (`ix[0..5]`, `ix[5..8]`) with `sol_log_data`, then the program id
/// with `sol_log_pubkey`. With `bad_pointer` the second field points at address 8 instead.
fn log_program(bad_pointer: bool) -> Vec<u8> {
    let mut c = vec![
        insn(0xbf, 6, 1, 0, 0), // mov r6, r1
        // field 0: (r6 + 16, 5) at [r10 - 32]
        insn(0xbf, 2, 6, 0, 0),
        insn(0x07, 2, 0, 0, 16),
        insn(0x7b, 10, 2, -32, 0),
        insn(0xb7, 2, 0, 0, 5),
        insn(0x7b, 10, 2, -24, 0),
    ];
    // field 1: (r6 + 21, 3) at [r10 - 16], or (8, 3) — an address no program can read
    if bad_pointer {
        c.push(insn(0xb7, 2, 0, 0, 8));
    } else {
        c.push(insn(0xbf, 2, 6, 0, 0));
        c.push(insn(0x07, 2, 0, 0, 21));
    }
    c.extend([
        insn(0x7b, 10, 2, -16, 0),
        insn(0xb7, 2, 0, 0, 3),
        insn(0x7b, 10, 2, -8, 0),
        // sol_log_data(r10 - 32, 2)
        insn(0xbf, 1, 10, 0, 0),
        insn(0x07, 1, 0, 0, -32),
        insn(0xb7, 2, 0, 0, 2),
        insn(0x85, 0, 0, 0, murmur3_32(b"sol_log_data") as i32),
        // sol_log_pubkey(r6 + 24)
        insn(0xbf, 1, 6, 0, 0),
        insn(0x07, 1, 0, 0, 24),
        insn(0x85, 0, 0, 0, murmur3_32(b"sol_log_pubkey") as i32),
        insn(0xb7, 0, 0, 0, 0),
        insn(0x95, 0, 0, 0, 0),
    ]);
    sbpf_v3_elf(&c)
}

/// Lines the program itself produced (Agave's framework lines are left out).
fn program_lines(logs: &[String]) -> Vec<String> {
    logs.iter().filter(|l| l.starts_with("Program log:") || l.starts_with("Program data:")).cloned().collect()
}

#[test]
fn log_data_and_log_pubkey_match_agave() {
    let elf = log_program(false);
    let program = Address::new_unique();
    for mode in [JitMode::Eager, JitMode::OnTheFly] {
        let payer = Keypair::new();
        let mut reference = RefLiteSVM::new();
        let mut jit = JitLiteSVM::new().with_jit_mode(mode);
        reference.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        jit.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        reference.add_program(program, &elf).unwrap();
        jit.add_program(program, &elf).unwrap();
        let ix = Instruction { program_id: program, accounts: vec![], data: b"helloabc".to_vec() };
        let msg = Message::new(&[ix], Some(&payer.pubkey()));
        let r = reference.send_transaction(Transaction::new(&[&payer], msg.clone(), reference.latest_blockhash())).expect("reference");
        let j = jit.send_transaction(Transaction::new(&[&payer], msg, jit.latest_blockhash())).expect("jit");
        let expected = vec!["Program data: aGVsbG8= YWJj".to_string(), format!("Program log: {program}")];
        assert_eq!(program_lines(&r.logs), expected, "the reference logs this");
        assert_eq!(program_lines(&j.logs), expected, "[{mode:?}] Program data / Program log lines");
        assert_eq!(j.compute_units_consumed, r.compute_units_consumed, "[{mode:?}] compute units");
    }
}

#[test]
fn log_data_field_that_cannot_be_read_is_an_access_violation() {
    let elf = log_program(true);
    let program = Address::new_unique();
    for mode in [JitMode::Eager, JitMode::OnTheFly] {
        let payer = Keypair::new();
        let mut reference = RefLiteSVM::new();
        let mut jit = JitLiteSVM::new().with_jit_mode(mode);
        reference.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        jit.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        reference.add_program(program, &elf).unwrap();
        jit.add_program(program, &elf).unwrap();
        let ix = Instruction { program_id: program, accounts: vec![], data: b"helloabc".to_vec() };
        let msg = Message::new(&[ix], Some(&payer.pubkey()));
        let r = reference.send_transaction(Transaction::new(&[&payer], msg.clone(), reference.latest_blockhash())).expect_err("reference");
        let j = jit.send_transaction(Transaction::new(&[&payer], msg, jit.latest_blockhash())).expect_err("jit");
        assert_eq!(format!("{:?}", r.err), "InstructionError(0, ProgramFailedToComplete)");
        assert!(matches!(j.err, ExecError::AccessViolation), "[{mode:?}] got {:?}", j.err);
        assert!(!j.meta.logs.iter().any(|l| l.starts_with("Program data:")), "[{mode:?}] nothing is logged");
    }
}

/// Caller with accounts [from, to, system program] (no data): CPI SystemProgram::Transfer(100) from
/// `from` to `to`, asking for `from` as signer and writable.
fn cpi_transfer_program() -> Vec<u8> {
    // account keys in the input: from at r1 + 16, to at r1 + 10352, system program at r1 + 20688
    let (from_key, to_key, system_key) = (16, 10352, 20688);
    let c = vec![
        // ix data at [r10 - 16]: 2u32 (Transfer), 100u64
        insn(0xb7, 2, 0, 0, 2),
        insn(0x63, 10, 2, -16, 0),
        insn(0xb7, 2, 0, 0, 100),
        insn(0x7b, 10, 2, -12, 0),
        // metas at [r10 - 64]: from (writable, signer), to (writable)
        insn(0xbf, 2, 1, 0, 0),
        insn(0x07, 2, 0, 0, from_key),
        insn(0x7b, 10, 2, -64, 0),
        insn(0xb7, 2, 0, 0, 1 | (1 << 8)),
        insn(0x7b, 10, 2, -56, 0),
        insn(0xbf, 2, 1, 0, 0),
        insn(0x07, 2, 0, 0, to_key),
        insn(0x7b, 10, 2, -48, 0),
        insn(0xb7, 2, 0, 0, 1),
        insn(0x7b, 10, 2, -40, 0),
        // SolInstruction at [r10 - 112]
        insn(0xbf, 2, 1, 0, 0),
        insn(0x07, 2, 0, 0, system_key),
        insn(0x7b, 10, 2, -112, 0),
        insn(0xbf, 2, 10, 0, 0),
        insn(0x07, 2, 0, 0, -64),
        insn(0x7b, 10, 2, -104, 0),
        insn(0xb7, 2, 0, 0, 2),
        insn(0x7b, 10, 2, -96, 0),
        insn(0xbf, 2, 10, 0, 0),
        insn(0x07, 2, 0, 0, -16),
        insn(0x7b, 10, 2, -88, 0),
        insn(0xb7, 2, 0, 0, 12),
        insn(0x7b, 10, 2, -80, 0),
        // sol_invoke_signed_c(r10 - 112, 0, 0, 0, 0)
        insn(0xbf, 1, 10, 0, 0),
        insn(0x07, 1, 0, 0, -112),
        insn(0xb7, 2, 0, 0, 0),
        insn(0xb7, 3, 0, 0, 0),
        insn(0xb7, 4, 0, 0, 0),
        insn(0xb7, 5, 0, 0, 0),
        insn(0x85, 0, 0, 0, murmur3_32(b"sol_invoke_signed_c") as i32),
        insn(0x95, 0, 0, 0, 0),
    ];
    sbpf_v3_elf(&c)
}

#[test]
fn cpi_privilege_escalation_is_privilege_escalation() {
    let elf = cpi_transfer_program();
    let program = Address::new_unique();
    let system = Address::default();
    // (from signs the transaction, from is writable in it): each lacks one privilege the CPI asks for
    for (from_signs, from_writable, label) in [(false, true, "signer"), (true, false, "writable")] {
        for mode in [JitMode::Eager, JitMode::OnTheFly] {
            let payer = Keypair::new();
            let from = Keypair::new();
            let to = Address::new_unique();
            let mut reference = RefLiteSVM::new();
            let mut jit = JitLiteSVM::new().with_jit_mode(mode);
            for k in [payer.pubkey(), from.pubkey(), to] {
                reference.set_account(k, Account { lamports: 10_000_000_000, data: vec![], owner: system, executable: false, rent_epoch: 0 }).unwrap();
                jit.set_account(k, Account { lamports: 10_000_000_000, data: vec![], owner: system, executable: false, rent_epoch: 0 }).unwrap();
            }
            reference.add_program(program, &elf).unwrap();
            jit.add_program(program, &elf).unwrap();
            let from_meta = if from_writable { AccountMeta::new(from.pubkey(), from_signs) } else { AccountMeta::new_readonly(from.pubkey(), from_signs) };
            let ix = Instruction { program_id: program, accounts: vec![from_meta, AccountMeta::new(to, false), AccountMeta::new_readonly(system, false)], data: vec![] };
            let msg = Message::new(&[ix], Some(&payer.pubkey()));
            let signers: Vec<&Keypair> = if from_signs { vec![&payer, &from] } else { vec![&payer] };
            let r = reference.send_transaction(Transaction::new(&signers, msg.clone(), reference.latest_blockhash())).expect_err("reference");
            let j = jit.send_transaction(Transaction::new(&signers, msg, jit.latest_blockhash())).expect_err("jit");
            assert_eq!(format!("{:?}", r.err), "InstructionError(0, PrivilegeEscalation)", "{label}");
            assert!(matches!(j.err, ExecError::RuntimeViolation("PrivilegeEscalation")), "[{mode:?}/{label}] got {:?}", j.err);
        }
    }
}
