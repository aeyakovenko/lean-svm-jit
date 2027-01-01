//! Clean-room differential test suite for PR #3: Agave `r0` builtin `ProgramError` decoding.
//!
//! Deploys a minimal sBPF v3 program that reads a little-endian `u64` from `ix_data[0..8]` and
//! returns it in `r0` (both directly AND via CPI `sol_invoke_signed_c`), verifying exact 1:1
//! error parity against real `litesvm 0.18.5` across BOTH `JitMode::OnTheFly` and `JitMode::Eager`:
//! - `r0 == 0` (Ok)
//! - Custom error codes (`1, 2, 42, 0xdead_beef, u32::MAX`)
//! - `CUSTOM_ZERO` (`1 << 32`) -> `Custom(0)`
//! - All 25 Agave builtin `ProgramError` codes (`2 << 32` ..= `26 << 32`)
//! - `CUSTOM_ZERO` and builtin codes with stray low bits -> `InvalidError`
//! - Unknown high codes (`27 << 32`, `28 << 32`, `0x100 << 32`, `u64::MAX`) -> `InvalidError`

use lean_svm_jit::crypto::murmur3_32;
use lean_svm_jit::{BuiltinError, ExecError, JitMode, LiteSVM as JitLiteSVM};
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

/// 2-instruction sBPF v3 program: reads `u64` from `ix_data[0..8]` (0 accounts -> `[r1 + 16]`)
/// and returns it in `r0`.
fn return_r0_elf() -> Vec<u8> {
    let mut text = Vec::new();
    text.extend_from_slice(&insn(0x79, 0, 1, 16, 0)); // ldxdw r0, [r1 + 16]
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0)); // exit
    build_sbpf_v3_elf(&text)
}

/// Caller sBPF v3 program: invokes callee (`ix_data[0..32]` = callee pubkey, `ix_data[32..40]` =
/// 8-byte payload forwarded to callee) via `sol_invoke_signed_c`, then returns 0 if CPI succeeded.
/// Requires 1 read-only account (the callee executable account) passed in `accounts[0]`,
/// so serialized input buffer layout is:
/// - `[0..8]`: num_accounts = 1
/// - `[8..16]`: dup(0xFF), signer, writable, exec, pad(4)
/// - `[16..48]`: acc0 pubkey (32B) — this IS the callee program_id!
/// - `[48..80]`: acc0 owner (32B)
/// - `[80..88]`: acc0 lamports (8B)
/// - `[88..96]`: acc0 data_len (8B) = 36 (BPFLoaderUpgradeable program account)
/// Wait: we pass `callee_pid` in `ix_data[0..32]` and `payload` in `ix_data[32..40]` and locate
/// `ix_data` dynamically by skipping `acc0`! Even simpler: pass 0 accounts in `ix`? No, Agave
/// requires the callee program account to be in the transaction's account list (it's in `tx`,
/// doesn't have to be in caller's `accounts` unless `litesvm` requires it — let's put callee in
/// caller's `accounts[0]` and read `acc0_data_len` dynamically, or just read `acc0_pubkey` at `[r1 + 16]`
/// and put `payload` by computing `ix_data_ptr = r1 + 16 + 32 + 32 + 8 + 8 + ((data_len + 7) & !7) + 10240 + 8 + 8`!).
/// Actually even cleaner: pass `payload` in `acc0`? No, callee is executable. Let's compute `ix_data_ptr`
/// cleanly in ~10 sBPF insns!
fn cpi_caller_elf() -> Vec<u8> {
    // Accounts: [0] = callee program account (readonly, non-signer).
    // ix_data (8 bytes): the `r0` value to forward to callee!
    // Layout of serialized input for 1 account:
    //   r1 + 0:  num_accounts (8)
    //   r1 + 8:  flags (8)
    //   r1 + 16: acc0.key (32)  <-- callee program_id_addr!
    //   r1 + 48: acc0.owner (32)
    //   r1 + 80: acc0.lamports (8)
    //   r1 + 88: acc0.data_len (8)
    //   r1 + 96: acc0.data (data_len) + 10240 realloc pad + align8 + rent_epoch(8)
    //   then: ix_data_len (8), ix_data (8 bytes!)
    let mut text = Vec::new();
    // r6 = r1 (input base)
    text.extend_from_slice(&insn(0xbf, 6, 1, 0, 0));
    // r7 = acc0.data_len = [r6 + 88]
    text.extend_from_slice(&insn(0x79, 7, 6, 88, 0));
    // r7 = (r7 + 10240 + 7) & !7
    text.extend_from_slice(&insn(0x07, 7, 0, 0, 10247));
    text.extend_from_slice(&insn(0x57, 7, 0, 0, -8));
    // r7 = r6 + 96 + r7 + 8 (rent_epoch) + 8 (ix_data_len) = ix_data_addr!
    text.extend_from_slice(&insn(0x07, 7, 0, 0, 112));
    text.extend_from_slice(&insn(0x0f, 7, 6, 0, 0));

    // Build SolInstruction (40 bytes) on stack at [r10 - 64]:
    //   +0: program_id_addr = r6 + 16
    //   +8: accounts_addr   = r10 - 16 (empty slice)
    //  +16: accounts_len    = 0
    //  +24: data_addr       = r7
    //  +32: data_len        = 8
    text.extend_from_slice(&insn(0xbf, 8, 6, 0, 0));
    text.extend_from_slice(&insn(0x07, 8, 0, 0, 16));
    text.extend_from_slice(&insn(0x7b, 10, 8, -64, 0)); // program_id_addr
    text.extend_from_slice(&insn(0xbf, 8, 10, 0, 0));
    text.extend_from_slice(&insn(0x07, 8, 0, 0, -16));
    text.extend_from_slice(&insn(0x7b, 10, 8, -56, 0)); // accounts_addr
    text.extend_from_slice(&insn(0xb7, 8, 0, 0, 0));
    text.extend_from_slice(&insn(0x7b, 10, 8, -48, 0)); // accounts_len = 0
    text.extend_from_slice(&insn(0x7b, 10, 7, -40, 0)); // data_addr = r7
    text.extend_from_slice(&insn(0xb7, 8, 0, 0, 8));
    text.extend_from_slice(&insn(0x7b, 10, 8, -32, 0)); // data_len = 8

    // sol_invoke_signed_c(r1 = &ix, r2 = &account_infos, r3 = 0, r4 = &seeds, r5 = 0)
    text.extend_from_slice(&insn(0xbf, 1, 10, 0, 0));
    text.extend_from_slice(&insn(0x07, 1, 0, 0, -64));
    text.extend_from_slice(&insn(0xbf, 2, 10, 0, 0));
    text.extend_from_slice(&insn(0x07, 2, 0, 0, -16));
    text.extend_from_slice(&insn(0xb7, 3, 0, 0, 0));
    text.extend_from_slice(&insn(0xbf, 4, 10, 0, 0));
    text.extend_from_slice(&insn(0x07, 4, 0, 0, -16));
    text.extend_from_slice(&insn(0xb7, 5, 0, 0, 0));
    text.extend_from_slice(&insn(0x85, 0, 0, 0, murmur3_32(b"sol_invoke_signed_c") as i32));
    text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
    build_sbpf_v3_elf(&text)
}

/// Canonical string form of `ExecError` matching `solana_instruction_error::InstructionError` Debug format.
fn expected_ref_err_substring(err: &ExecError) -> String {
    match err {
        ExecError::Custom(c) => format!("InstructionError(0, Custom({c}))"),
        ExecError::InvalidError => "InstructionError(0, InvalidError)".to_string(),
        ExecError::Builtin(b) => {
            let name = match b {
                BuiltinError::InvalidArgument => "InvalidArgument",
                BuiltinError::InvalidInstructionData => "InvalidInstructionData",
                BuiltinError::InvalidAccountData => "InvalidAccountData",
                BuiltinError::AccountDataTooSmall => "AccountDataTooSmall",
                BuiltinError::InsufficientFunds => "InsufficientFunds",
                BuiltinError::IncorrectProgramId => "IncorrectProgramId",
                BuiltinError::MissingRequiredSignature => "MissingRequiredSignature",
                BuiltinError::AccountAlreadyInitialized => "AccountAlreadyInitialized",
                BuiltinError::UninitializedAccount => "UninitializedAccount",
                BuiltinError::NotEnoughAccountKeys => "NotEnoughAccountKeys",
                BuiltinError::AccountBorrowFailed => "AccountBorrowFailed",
                BuiltinError::MaxSeedLengthExceeded => "MaxSeedLengthExceeded",
                BuiltinError::InvalidSeeds => "InvalidSeeds",
                BuiltinError::BorshIoError => "BorshIoError",
                BuiltinError::AccountNotRentExempt => "AccountNotRentExempt",
                BuiltinError::UnsupportedSysvar => "UnsupportedSysvar",
                BuiltinError::IllegalOwner => "IllegalOwner",
                BuiltinError::MaxAccountsDataAllocationsExceeded => {
                    "MaxAccountsDataAllocationsExceeded"
                }
                BuiltinError::InvalidRealloc => "InvalidRealloc",
                BuiltinError::MaxInstructionTraceLengthExceeded => {
                    "MaxInstructionTraceLengthExceeded"
                }
                BuiltinError::BuiltinProgramsMustConsumeComputeUnits => {
                    "BuiltinProgramsMustConsumeComputeUnits"
                }
                BuiltinError::InvalidAccountOwner => "InvalidAccountOwner",
                BuiltinError::ArithmeticOverflow => "ArithmeticOverflow",
                BuiltinError::Immutable => "Immutable",
                BuiltinError::IncorrectAuthority => "IncorrectAuthority",
            };
            format!("InstructionError(0, {name})")
        }
        other => panic!("unexpected ExecError variant in program_error_diff: {other:?}"),
    }
}

fn test_codes() -> Vec<u64> {
    let mut codes = vec![
        0u64,
        1,
        2,
        42,
        0xdead_beef,
        u32::MAX as u64,
        // CUSTOM_ZERO with stray low bits
        (1u64 << 32) | 1,
        (1u64 << 32) | 0xdead_beef,
        // Builtin codes with stray low bits
        (2u64 << 32) | 1,
        (6u64 << 32) | 7,
        (16u64 << 32) | 0xffff,
        (26u64 << 32) | 1,
        // Unknown high codes
        0x100u64 << 32,
        0xffff_ffffu64 << 32,
        u64::MAX,
    ];
    // ALL high codes 1..=28 (CUSTOM_ZERO, all 25 builtins 2..=26, plus unknown 27 and 28)
    for hi in 1u64..=28 {
        codes.push(hi << 32);
    }
    codes
}

fn run_direct_and_cpi_matrix(mode: JitMode) {
    let payer = Keypair::new();
    let callee_pid = Address::new_unique();
    let caller_pid = Address::new_unique();
    let callee_elf = return_r0_elf();
    let caller_elf = cpi_caller_elf();

    let mut ref_svm = RefLiteSVM::new();
    ref_svm.airdrop(&payer.pubkey(), 100_000_000_000).unwrap();
    ref_svm.add_program(callee_pid, &callee_elf).unwrap();
    ref_svm.add_program(caller_pid, &caller_elf).unwrap();

    let mut jit_svm = JitLiteSVM::new().with_jit_mode(mode);
    jit_svm.airdrop(&payer.pubkey(), 100_000_000_000).unwrap();
    jit_svm.add_program(callee_pid, &callee_elf).unwrap();
    jit_svm.add_program(caller_pid, &caller_elf).unwrap();

    let codes = test_codes();
    for (via_cpi, label_prefix) in [(false, "direct"), (true, "cpi")] {
        for &r0 in &codes {
            ref_svm.expire_blockhash();
            jit_svm.expire_blockhash();
            let ix = if via_cpi {
                Instruction {
                    program_id: caller_pid,
                    accounts: vec![AccountMeta::new_readonly(callee_pid, false)],
                    data: r0.to_le_bytes().to_vec(),
                }
            } else {
                Instruction {
                    program_id: callee_pid,
                    accounts: vec![],
                    data: r0.to_le_bytes().to_vec(),
                }
            };
            let msg = Message::new(&[ix], Some(&payer.pubkey()));
            let ref_tx = Transaction::new(&[&payer], msg.clone(), ref_svm.latest_blockhash());
            let jit_tx = Transaction::new(&[&payer], msg, jit_svm.latest_blockhash());

            let ref_res = ref_svm.send_transaction(ref_tx);
            let jit_res = jit_svm.send_transaction(jit_tx);

            if r0 == 0 {
                let rm = ref_res.unwrap_or_else(|e| {
                    panic!("[{mode:?}/{label_prefix} r0=0] ref failed: {:?}", e.err)
                });
                let jm = jit_res.unwrap_or_else(|e| {
                    panic!("[{mode:?}/{label_prefix} r0=0] jit failed: {:?}", e.err)
                });
                assert_eq!(
                    jm.compute_units_consumed, rm.compute_units_consumed,
                    "[{mode:?}/{label_prefix} r0=0] CU delta"
                );
            } else {
                let re = ref_res.expect_err("litesvm must fail for non-zero r0");
                let je = jit_res.expect_err("jit must fail for non-zero r0");
                let ref_str = format!("{:?}", re.err);
                let expected = expected_ref_err_substring(&je.err);
                assert_eq!(
                    ref_str, expected,
                    "[{mode:?}/{label_prefix} r0={r0:#018x}] error mismatch: jit={:?} ref={ref_str}",
                    je.err
                );
            }
        }
    }

    println!(
        "[PROGRAM ERROR DIFF ({mode:?})] {} direct + {} CPI return codes (builtin 1..=28, custom, stray-low-bit, unknown-high) 100% EXACT MATCH vs litesvm 0.18.5!",
        codes.len(),
        codes.len()
    );
}

#[test]
fn program_error_r0_decoding_parity_eager_and_onthefly() {
    run_direct_and_cpi_matrix(JitMode::OnTheFly);
    run_direct_and_cpi_matrix(JitMode::Eager);
}
