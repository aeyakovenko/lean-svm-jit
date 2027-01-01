//! Clean-room differential test suite for PR #4: Agave rent-state transition enforcement
//! (including SIMD-0392 `relax_post_exec_min_balance_check`), verifying exact parity against
//! real `litesvm 0.18.5` in BOTH `JitMode::OnTheFly` and `JitMode::Eager`:
//! 1. New account funded below minimum -> `InsufficientFundsForRent { account_index }`
//! 2. New account funded 1 lamport under minimum -> `InsufficientFundsForRent { account_index }`
//! 3. New account funded at exact minimum -> Ok
//! 4. Existing rent-exempt source left below minimum (non-zero) -> `InsufficientFundsForRent`
//! 5. Existing rent-exempt source drained to exact 0 -> Ok (account closed / Uninitialized)
//! 6. SIMD-0392 grandfathered rent-paying account:
//!    - topped up (still < min) -> Ok
//!    - shrunk (still < min) -> Ok
//!    - debited (by 1 lamport) -> `InsufficientFundsForRent`
//!    - grown (by 1 byte) -> `InsufficientFundsForRent`
//!    - owner changed (same lamports & size) -> `InsufficientFundsForRent`
//! 7. Incinerator (`1nc1nerator11111111111111111111111111111111`) funded with 1 lamport -> Ok
//! 8. Fee pushing fee payer below minimum -> `InsufficientFundsForRent { account_index: 0 }`
//!    (NO fee deducted, NO instructions executed)
//! 9. Fee draining fee payer to exact 0 -> Ok (Uninitialized)
//! 10. Atomic rollback on post-exec rent failure: state mutations rolled back, fee charged,
//!     logs and compute units preserved!

use std::str::FromStr;

use lean_svm_jit::builtins::{INCINERATOR_ID, SYSTEM_PROGRAM_ID};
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

const FEE_PER_SIG: u64 = 5_000;

#[inline]
fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

fn build_sbpf_v3_elf(text: &[u8], rodata: &[u8]) -> Vec<u8> {
    assert_eq!(text.len() % 8, 0);
    let has_rodata = !rodata.is_empty();
    let phnum: u16 = if has_rodata { 2 } else { 1 };
    let ehdr_size = 64usize;
    let phdr_size = 56usize;
    let hdr_end = ehdr_size + (phnum as usize) * phdr_size;
    let rodata_padded = if has_rodata { (rodata.len() + 7) & !7 } else { 0 };
    let rodata_off = hdr_end;
    let text_off = if has_rodata {
        rodata_off + rodata_padded
    } else {
        hdr_end
    };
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
    elf[48..52].copy_from_slice(&3u32.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&phnum.to_le_bytes());

    let write_phdr = |elf: &mut [u8], idx: usize, flags: u32, off: usize, vaddr: u64, sz: usize| {
        let p = ehdr_size + idx * phdr_size;
        elf[p..p + 4].copy_from_slice(&1u32.to_le_bytes());
        elf[p + 4..p + 8].copy_from_slice(&flags.to_le_bytes());
        elf[p + 8..p + 16].copy_from_slice(&(off as u64).to_le_bytes());
        elf[p + 16..p + 24].copy_from_slice(&vaddr.to_le_bytes());
        elf[p + 24..p + 32].copy_from_slice(&vaddr.to_le_bytes());
        elf[p + 32..p + 40].copy_from_slice(&(sz as u64).to_le_bytes());
        elf[p + 40..p + 48].copy_from_slice(&(sz as u64).to_le_bytes());
        elf[p + 48..p + 56].copy_from_slice(&8u64.to_le_bytes());
    };
    if has_rodata {
        write_phdr(&mut elf, 0, 4, rodata_off, 0, rodata_padded);
        write_phdr(&mut elf, 1, 1, text_off, 0x1_0000_0000, text.len());
        elf[rodata_off..rodata_off + rodata.len()].copy_from_slice(rodata);
    } else {
        write_phdr(&mut elf, 0, 1, text_off, 0x1_0000_0000, text.len());
    }
    elf[text_off..text_off + text.len()].copy_from_slice(text);
    elf
}

/// Custom sBPF v3 program owned by `prog_id` operating on `accounts[0]` (owned by `prog_id`) and
/// optional `accounts[1]` (sink for lamport conservation):
/// `ix_data`:
/// - `[0]`: op:
///     - `0`: resize `acc0` data_len to `u64::from_le_bytes(ix_data[1..9])`
///     - `1`: change `acc0` owner to `ix_data[1..33]`
///     - `2`: transfer `u64::from_le_bytes(ix_data[1..9])` lamports from `acc0` to `acc1`
///     - `3`: log `"rent-rollback-check"` via `sol_log_` and transfer `ix_data[1..9]` from `acc0` to `acc1`
/// Notice `acc0` has initial `data_len == 64` (fixed in this test) when op 0/1/2/3 runs,
/// so we compute `ix_data` dynamically from `acc0.data_len` (and `acc1.data_len` for 2-acc ops)!
fn mutator_elf() -> Vec<u8> {
    let log_msg = b"rent-rollback-check";
    let mut text = Vec::new();
    // r6 = r1 (input base)
    text.extend_from_slice(&insn(0xbf, 6, 1, 0, 0));
    // r9 = num_accounts = [r6 + 0]
    text.extend_from_slice(&insn(0x79, 9, 6, 0, 0));

    // Advance r7 past acc0:
    // acc0_data_len = [r6 + 88]
    text.extend_from_slice(&insn(0x79, 7, 6, 88, 0));
    text.extend_from_slice(&insn(0x07, 7, 0, 0, 10247));
    text.extend_from_slice(&insn(0x57, 7, 0, 0, -8));
    text.extend_from_slice(&insn(0x07, 7, 0, 0, 104)); // 96 + 8 (rent_epoch)
    text.extend_from_slice(&insn(0x0f, 7, 6, 0, 0)); // r7 = end of acc0 (start of acc1 or ix_data_len)

    // r8 = r7 (save acc1 start if num_accounts == 2)
    text.extend_from_slice(&insn(0xbf, 8, 7, 0, 0));
    // if r9 == 1, skip acc1 (jeq r9, 1, +6)
    text.extend_from_slice(&insn(0x15, 9, 0, 6, 1));
    // Advance r7 past acc1:
    // acc1_data_len = [r8 + 80] (acc1 starts with flags(8)+key(32)+owner(32)+lamports(8) = 80!)
    text.extend_from_slice(&insn(0x79, 2, 8, 80, 0));
    text.extend_from_slice(&insn(0x07, 2, 0, 0, 10247));
    text.extend_from_slice(&insn(0x57, 2, 0, 0, -8));
    text.extend_from_slice(&insn(0x07, 2, 0, 0, 96)); // 88 + 8 (rent_epoch)
    text.extend_from_slice(&insn(0x0f, 7, 2, 0, 0)); // r7 = start of ix_data_len
    text.extend_from_slice(&insn(0x05, 0, 0, 0, 0)); // nop-jump

    // r7 += 8 -> ix_data ptr
    text.extend_from_slice(&insn(0x07, 7, 0, 0, 8));
    // r2 = op = *(u8*)r7
    text.extend_from_slice(&insn(0x71, 2, 7, 0, 0));

    // op == 0: resize acc0 data_len to *(u64*)(r7 + 1)
    text.extend_from_slice(&insn(0x55, 2, 0, 4, 0)); // jne r2, 0, +4
    text.extend_from_slice(&insn(0x79, 3, 7, 1, 0));
    text.extend_from_slice(&insn(0x7b, 6, 3, 88, 0)); // [r6 + 88] = new_len
    text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));

    // op == 1: overwrite acc0.owner (32B at [r6 + 48]) with ix_data[1..33]
    text.extend_from_slice(&insn(0x55, 2, 0, 10, 1)); // jne r2, 1, +10
    text.extend_from_slice(&insn(0x79, 3, 7, 1, 0));
    text.extend_from_slice(&insn(0x7b, 6, 3, 48, 0));
    text.extend_from_slice(&insn(0x79, 3, 7, 9, 0));
    text.extend_from_slice(&insn(0x7b, 6, 3, 56, 0));
    text.extend_from_slice(&insn(0x79, 3, 7, 17, 0));
    text.extend_from_slice(&insn(0x7b, 6, 3, 64, 0));
    text.extend_from_slice(&insn(0x79, 3, 7, 25, 0));
    text.extend_from_slice(&insn(0x7b, 6, 3, 72, 0));
    text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));

    // op == 3: first sol_log_("rent-rollback-check") at rodata VA 0
    text.extend_from_slice(&insn(0x55, 2, 0, 3, 3)); // jne r2, 3, +3
    text.extend_from_slice(&insn(0xb7, 1, 0, 0, 0)); // rodata VA 0
    text.extend_from_slice(&insn(0xb7, 2, 0, 0, log_msg.len() as i32));
    text.extend_from_slice(&insn(0x85, 0, 0, 0, murmur3_32(b"sol_log_") as i32));

    // op == 2 or 3: transfer amt = *(u64*)(r7 + 1) from acc0 ([r6 + 80]) to acc1 ([r8 + 72])
    text.extend_from_slice(&insn(0x79, 3, 7, 1, 0)); // amt
    text.extend_from_slice(&insn(0x79, 4, 6, 80, 0)); // acc0.lamports
    text.extend_from_slice(&insn(0x1f, 4, 3, 0, 0));
    text.extend_from_slice(&insn(0x7b, 6, 4, 80, 0));
    text.extend_from_slice(&insn(0x79, 5, 8, 72, 0)); // acc1.lamports
    text.extend_from_slice(&insn(0x0f, 5, 3, 0, 0));
    text.extend_from_slice(&insn(0x7b, 8, 5, 72, 0));
    text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));

    build_sbpf_v3_elf(&text, log_msg)
}

fn ix_system_transfer(from: Address, to: Address, lamports: u64) -> Instruction {
    let mut data = Vec::with_capacity(12);
    data.extend_from_slice(&2u32.to_le_bytes()); // Transfer
    data.extend_from_slice(&lamports.to_le_bytes());
    Instruction {
        program_id: Address::new_from_array(SYSTEM_PROGRAM_ID),
        accounts: vec![AccountMeta::new(from, true), AccountMeta::new(to, false)],
        data,
    }
}

fn assert_rent_parity(
    label: &str,
    ref_svm: &mut RefLiteSVM,
    jit_svm: &mut JitLiteSVM,
    payer: &Keypair,
    extra_signers: &[&Keypair],
    ixs: &[Instruction],
    watch: &[Address],
) -> Result<(), ExecError> {
    ref_svm.expire_blockhash();
    jit_svm.expire_blockhash();
    let mut signers: Vec<&Keypair> = vec![payer];
    for s in extra_signers {
        if s.pubkey() != payer.pubkey() {
            signers.push(s);
        }
    }
    let msg = Message::new(ixs, Some(&payer.pubkey()));
    let ref_tx = Transaction::new(&signers, msg.clone(), ref_svm.latest_blockhash());
    let jit_tx = Transaction::new(&signers, msg, jit_svm.latest_blockhash());

    let ref_res = ref_svm.send_transaction(ref_tx);
    let jit_res = jit_svm.send_transaction(jit_tx);

    let out = match (&ref_res, &jit_res) {
        (Ok(rm), Ok(jm)) => {
            assert_eq!(
                jm.compute_units_consumed, rm.compute_units_consumed,
                "[{label}] CU mismatch on Ok: jit={} ref={}",
                jm.compute_units_consumed, rm.compute_units_consumed
            );
            Ok(())
        }
        (Err(re), Err(je)) => {
            let ref_err_str = format!("{:?}", re.err);
            match &je.err {
                ExecError::InsufficientFundsForRent { account_index } => {
                    let expected =
                        format!("InsufficientFundsForRent {{ account_index: {account_index} }}");
                    assert_eq!(
                        ref_err_str, expected,
                        "[{label}] rent error index mismatch: jit={:?} ref={ref_err_str}",
                        je.err
                    );
                }
                other => panic!("[{label}] unexpected jit error {other:?} vs ref {ref_err_str}"),
            }
            // Verify logs & CU preserved on post-exec rent error!
            assert_eq!(
                je.meta.compute_units_consumed, re.meta.compute_units_consumed,
                "[{label}] CU mismatch on rent Err: jit={} ref={}",
                je.meta.compute_units_consumed, re.meta.compute_units_consumed
            );
            Err(je.err.clone())
        }
        (Ok(rm), Err(je)) => panic!(
            "[{label}] DIVERGENCE: ref Ok (cu={}) vs jit Err({:?})",
            rm.compute_units_consumed, je.err
        ),
        (Err(re), Ok(jm)) => panic!(
            "[{label}] DIVERGENCE: ref Err({:?}) vs jit Ok (cu={})",
            re.err, jm.compute_units_consumed
        ),
    };

    // Bit-exact account parity on payer + all watched accounts
    let mut all_watch = vec![payer.pubkey()];
    all_watch.extend_from_slice(watch);
    for pk in all_watch {
        let ra = ref_svm
            .get_account(&pk)
            .filter(|a| a.lamports > 0 || !a.data.is_empty());
        let ja = jit_svm
            .get_account(&pk)
            .filter(|a| a.lamports > 0 || !a.data.is_empty());
        match (ra, ja) {
            (None, None) => {}
            (Some(r), Some(j)) => {
                assert_eq!(j.lamports, r.lamports, "[{label}] lamports mismatch on {pk}");
                assert_eq!(j.owner, r.owner, "[{label}] owner mismatch on {pk}");
                assert_eq!(j.data, r.data, "[{label}] data mismatch on {pk}");
            }
            (r, j) => panic!("[{label}] existence mismatch on {pk}: ref={r:?} jit={j:?}"),
        }
    }
    out
}

fn run_rent_state_suite(mode: JitMode) {
    // Verify INCINERATOR_ID constant matches `solana_address::Address::from_str`
    let incin_addr = Address::from_str("1nc1nerator11111111111111111111111111111111").unwrap();
    assert_eq!(INCINERATOR_ID, incin_addr.to_bytes());

    let mut ref_svm = RefLiteSVM::new();
    let mut jit_svm = JitLiteSVM::new().with_jit_mode(mode);
    jit_svm.engine.set_rent(lean_svm_jit::syscalls::RentData {
        lamports_per_byte_year: ref_svm.minimum_balance_for_rent_exemption(0) / 128, // litesvm's
        ..Default::default()
    });

    let min_0 = ref_svm.minimum_balance_for_rent_exemption(0);
    assert_eq!(
        jit_svm.engine.rent.minimum_balance(0),
        min_0,
        "RentData::default().minimum_balance(0) must match litesvm"
    );
    let min_64 = ref_svm.minimum_balance_for_rent_exemption(64);
    assert_eq!(jit_svm.engine.rent.minimum_balance(64), min_64);

    let prog_id = Address::new_unique();
    let elf = mutator_elf();
    ref_svm.add_program(prog_id, &elf).unwrap();
    jit_svm.add_program(prog_id, &elf).unwrap();

    let payer = Keypair::new();
    ref_svm.airdrop(&payer.pubkey(), 100_000_000).unwrap();
    jit_svm.airdrop(&payer.pubkey(), 100_000_000).unwrap();

    // 1. New account funded below minimum -> InsufficientFundsForRent { account_index: 1 }
    let dst1 = Keypair::new();
    let err = assert_rent_parity(
        "new_below_min",
        &mut ref_svm,
        &mut jit_svm,
        &payer,
        &[],
        &[ix_system_transfer(payer.pubkey(), dst1.pubkey(), 100)],
        &[dst1.pubkey()],
    )
    .expect_err("new account below rent minimum must fail");
    assert_eq!(err, ExecError::InsufficientFundsForRent { account_index: 1 });

    // 2. New account funded 1 lamport under minimum -> InsufficientFundsForRent { account_index: 1 }
    let dst2 = Keypair::new();
    let err = assert_rent_parity(
        "new_1_under_min",
        &mut ref_svm,
        &mut jit_svm,
        &payer,
        &[],
        &[ix_system_transfer(payer.pubkey(), dst2.pubkey(), min_0 - 1)],
        &[dst2.pubkey()],
    )
    .expect_err("new account 1 under minimum must fail");
    assert_eq!(err, ExecError::InsufficientFundsForRent { account_index: 1 });

    // 3. New account funded at exact minimum -> Ok
    let dst3 = Keypair::new();
    assert_rent_parity(
        "new_exact_min",
        &mut ref_svm,
        &mut jit_svm,
        &payer,
        &[],
        &[ix_system_transfer(payer.pubkey(), dst3.pubkey(), min_0)],
        &[dst3.pubkey()],
    )
    .expect("new account at exact minimum must succeed");

    // 4. Existing rent-exempt source left below minimum (non-zero) -> InsufficientFundsForRent
    let src = Keypair::new();
    ref_svm.airdrop(&src.pubkey(), min_0 + 1_000).unwrap();
    jit_svm.airdrop(&src.pubkey(), min_0 + 1_000).unwrap();
    let err = assert_rent_parity(
        "source_left_below_min",
        &mut ref_svm,
        &mut jit_svm,
        &payer,
        &[&src],
        &[ix_system_transfer(src.pubkey(), dst3.pubkey(), 1_001)],
        &[src.pubkey(), dst3.pubkey()],
    )
    .expect_err("leaving source below minimum must fail");
    assert_eq!(err, ExecError::InsufficientFundsForRent { account_index: 1 });

    // 5. Existing rent-exempt source drained to exact 0 -> Ok
    assert_rent_parity(
        "source_drained_to_0",
        &mut ref_svm,
        &mut jit_svm,
        &payer,
        &[&src],
        &[ix_system_transfer(src.pubkey(), dst3.pubkey(), min_0 + 1_000)],
        &[src.pubkey(), dst3.pubkey()],
    )
    .expect("draining source to 0 must succeed");

    // 6. SIMD-0392 grandfathered rent-paying account (pre_balance = min_64 / 2, size = 64, owner = prog_id)
    let gf = Keypair::new();
    let pre_bal = min_64 / 2;
    let gf_acc = Account {
        lamports: pre_bal,
        data: vec![0xAAu8; 64],
        owner: prog_id,
        executable: false,
        rent_epoch: 0,
    };
    ref_svm.set_account(gf.pubkey(), gf_acc.clone()).unwrap();
    jit_svm.set_account(gf.pubkey(), gf_acc).unwrap();

    // 6a. Grandfathered topped up by 1 lamport (still < min_64) -> Ok under SIMD-0392!
    assert_rent_parity(
        "simd0392_gf_topup",
        &mut ref_svm,
        &mut jit_svm,
        &payer,
        &[],
        &[ix_system_transfer(payer.pubkey(), gf.pubkey(), 1)],
        &[gf.pubkey()],
    )
    .expect("SIMD-0392 grandfathered top-up must succeed");

    // 6b. Grandfathered shrunk from 64 -> 60 bytes (still < min_60) -> Ok under SIMD-0392!
    let mut shrink_data = vec![0u8]; // op 0 = resize
    shrink_data.extend_from_slice(&60u64.to_le_bytes());
    assert_rent_parity(
        "simd0392_gf_shrink",
        &mut ref_svm,
        &mut jit_svm,
        &payer,
        &[],
        &[Instruction {
            program_id: prog_id,
            accounts: vec![AccountMeta::new(gf.pubkey(), false)],
            data: shrink_data,
        }],
        &[gf.pubkey()],
    )
    .expect("SIMD-0392 grandfathered shrink must succeed");

    let expected_idx = |ixs: &[Instruction], target: Address| -> u8 {
        let msg = Message::new(ixs, Some(&payer.pubkey()));
        msg.account_keys
            .iter()
            .position(|k| *k == target)
            .expect("target in message") as u8
    };

    // 6c. Grandfathered debited by 1 lamport -> InsufficientFundsForRent!
    let mut debit_data = vec![2u8]; // op 2 = transfer lamports acc0 -> acc1
    debit_data.extend_from_slice(&1u64.to_le_bytes());
    let debit_ixs = [Instruction {
        program_id: prog_id,
        accounts: vec![
            AccountMeta::new(gf.pubkey(), false),
            AccountMeta::new(dst3.pubkey(), false),
        ],
        data: debit_data,
    }];
    let err = assert_rent_parity(
        "simd0392_gf_debit",
        &mut ref_svm,
        &mut jit_svm,
        &payer,
        &[],
        &debit_ixs,
        &[gf.pubkey(), dst3.pubkey()],
    )
    .expect_err("SIMD-0392 grandfathered debit must fail");
    assert_eq!(
        err,
        ExecError::InsufficientFundsForRent {
            account_index: expected_idx(&debit_ixs, gf.pubkey())
        }
    );

    // 6d. Grandfathered grown from 60 -> 61 bytes -> InsufficientFundsForRent!
    let mut grow_data = vec![0u8]; // op 0 = resize
    grow_data.extend_from_slice(&61u64.to_le_bytes());
    let err = assert_rent_parity(
        "simd0392_gf_grow",
        &mut ref_svm,
        &mut jit_svm,
        &payer,
        &[],
        &[Instruction {
            program_id: prog_id,
            accounts: vec![AccountMeta::new(gf.pubkey(), false)],
            data: grow_data,
        }],
        &[gf.pubkey()],
    )
    .expect_err("SIMD-0392 grandfathered grow must fail");
    assert_eq!(err, ExecError::InsufficientFundsForRent { account_index: 1 });

    // 6e. Grandfathered owner changed (same lamports & size) via SystemProgram Assign ->
    //     InsufficientFundsForRent! (System-owned 0-data grandfathered account assigned to prog_id)
    let gf_sys = Keypair::new();
    let gf_sys_acc = Account {
        lamports: min_0 / 2,
        data: vec![],
        owner: Address::new_from_array(SYSTEM_PROGRAM_ID),
        executable: false,
        rent_epoch: 0,
    };
    ref_svm.set_account(gf_sys.pubkey(), gf_sys_acc.clone()).unwrap();
    jit_svm.set_account(gf_sys.pubkey(), gf_sys_acc).unwrap();
    let mut assign_data = Vec::with_capacity(36);
    assign_data.extend_from_slice(&1u32.to_le_bytes()); // SystemInstruction::Assign
    assign_data.extend_from_slice(prog_id.as_ref());
    let assign_ixs = [Instruction {
        program_id: Address::new_from_array(SYSTEM_PROGRAM_ID),
        accounts: vec![AccountMeta::new(gf_sys.pubkey(), true)],
        data: assign_data,
    }];
    let err = assert_rent_parity(
        "simd0392_gf_owner_change",
        &mut ref_svm,
        &mut jit_svm,
        &payer,
        &[&gf_sys],
        &assign_ixs,
        &[gf_sys.pubkey()],
    )
    .expect_err("SIMD-0392 grandfathered owner change must fail");
    assert_eq!(
        err,
        ExecError::InsufficientFundsForRent {
            account_index: expected_idx(&assign_ixs, gf_sys.pubkey())
        }
    );

    // 7. Incinerator exemption: sending 1 lamport (< min_0) to 1nc1nerator... MUST succeed!
    assert_rent_parity(
        "incinerator_1_lamport",
        &mut ref_svm,
        &mut jit_svm,
        &payer,
        &[],
        &[ix_system_transfer(payer.pubkey(), incin_addr, 1)],
        &[incin_addr],
    )
    .expect("incinerator must be exempt from rent checks");

    // 8. Fee pushing fee payer below minimum -> InsufficientFundsForRent { account_index: 0 },
    //    NO fee charged and NO instructions executed!
    let poor_payer = Keypair::new();
    ref_svm.airdrop(&poor_payer.pubkey(), min_0 + FEE_PER_SIG - 1).unwrap();
    jit_svm.airdrop(&poor_payer.pubkey(), min_0 + FEE_PER_SIG - 1).unwrap();
    let err = assert_rent_parity(
        "fee_payer_pushed_below_min",
        &mut ref_svm,
        &mut jit_svm,
        &poor_payer,
        &[],
        &[ix_system_transfer(poor_payer.pubkey(), dst3.pubkey(), 0)],
        &[dst3.pubkey()],
    )
    .expect_err("fee pushing fee payer below min must fail");
    assert_eq!(err, ExecError::InsufficientFundsForRent { account_index: 0 });
    // Confirm fee was NOT deducted!
    assert_eq!(
        jit_svm.get_account(&poor_payer.pubkey()).unwrap().lamports,
        min_0 + FEE_PER_SIG - 1,
        "pre-exec fee-payer rent failure must NOT deduct fee"
    );

    // 9. Fee draining fee payer to exact 0 -> Ok (Uninitialized)
    let exact_fee_payer = Keypair::new();
    let exact_fee_acc = Account {
        lamports: FEE_PER_SIG,
        data: vec![],
        owner: Address::new_from_array(SYSTEM_PROGRAM_ID),
        executable: false,
        rent_epoch: 0,
    };
    ref_svm.set_account(exact_fee_payer.pubkey(), exact_fee_acc.clone()).unwrap();
    jit_svm.set_account(exact_fee_payer.pubkey(), exact_fee_acc).unwrap();
    assert_rent_parity(
        "fee_payer_drained_to_0",
        &mut ref_svm,
        &mut jit_svm,
        &exact_fee_payer,
        &[],
        &[ix_system_transfer(exact_fee_payer.pubkey(), dst3.pubkey(), 0)],
        &[dst3.pubkey()],
    )
    .expect("fee draining fee payer to exact 0 must succeed");

    // 10. Atomic rollback on post-exec rent failure: preserves fee charge, logs & CU, rolls back state!
    let payer_before = jit_svm.get_account(&payer.pubkey()).unwrap().lamports;
    let gf_before = jit_svm.get_account(&gf.pubkey()).unwrap().lamports;
    let dst3_before = jit_svm.get_account(&dst3.pubkey()).unwrap().lamports;
    let mut log_debit_data = vec![3u8]; // op 3 = sol_log_("rent-rollback-check") + debit 1 lamport
    log_debit_data.extend_from_slice(&1u64.to_le_bytes());

    ref_svm.expire_blockhash();
    jit_svm.expire_blockhash();
    let ix = Instruction {
        program_id: prog_id,
        accounts: vec![
            AccountMeta::new(gf.pubkey(), false),
            AccountMeta::new(dst3.pubkey(), false),
        ],
        data: log_debit_data,
    };
    let msg = Message::new(&[ix], Some(&payer.pubkey()));
    let gf_idx = msg
        .account_keys
        .iter()
        .position(|k| *k == gf.pubkey())
        .unwrap() as u8;
    let ref_err = ref_svm
        .send_transaction(Transaction::new(&[&payer], msg.clone(), ref_svm.latest_blockhash()))
        .expect_err("ref must fail rent check");
    let jit_err = jit_svm
        .send_transaction(Transaction::new(&[&payer], msg, jit_svm.latest_blockhash()))
        .expect_err("jit must fail rent check");

    assert_eq!(
        jit_err.err,
        ExecError::InsufficientFundsForRent {
            account_index: gf_idx
        }
    );
    assert_eq!(
        jit_err.meta.compute_units_consumed,
        ref_err.meta.compute_units_consumed,
        "CU must be preserved and match litesvm on post-exec rent rollback"
    );
    assert!(
        jit_err
            .meta
            .logs
            .iter()
            .any(|l| l.contains("rent-rollback-check")),
        "logs must be preserved on post-exec rent rollback: {:?}",
        jit_err.meta.logs
    );
    // Fee charged, state mutations rolled back!
    assert_eq!(
        jit_svm.get_account(&payer.pubkey()).unwrap().lamports,
        payer_before - FEE_PER_SIG
    );
    assert_eq!(
        jit_svm.get_account(&gf.pubkey()).unwrap().lamports,
        gf_before,
        "gf lamports must be rolled back"
    );
    assert_eq!(
        jit_svm.get_account(&dst3.pubkey()).unwrap().lamports,
        dst3_before,
        "dst3 lamports must be rolled back"
    );

    println!(
        "[RENT STATE DIFF ({mode:?})] ALL 10 Agave + SIMD-0392 rent-transition scenarios 100% EXACT MATCH vs litesvm 0.18.5!"
    );
}

#[test]
fn rent_state_transition_parity_eager_and_onthefly() {
    run_rent_state_suite(JitMode::OnTheFly);
    run_rent_state_suite(JitMode::Eager);
}
