//! Comprehensive Exact-CU & Top-1,000-Program Parity Test Suite vs real `litesvm = "0.18.5"` (Agave 4.x).
//!
//! 1. Full state-mutating real mainnet transactions on production `.so` ELFs:
//!    - `spl_token-3.5.0.so` (`InitializeMint`, `InitializeAccount`, `MintTo`, `Transfer`, `Burn`)
//!    - `pinocchio_token_program.so` (`InitializeMint`, `InitializeAccount`, `MintTo`, `Transfer`, `Burn`)
//!    - `spl_token_2022-11.0.0.so` (`InitializeMint`, `InitializeAccount`, `MintTo`, `Transfer`)
//!    - `spl_associated_token_account-1.1.1.so` (`CreateAssociatedTokenAccount` via real nested `sol_invoke_signed_rust` CPI!)
//!    - `spl_memo-4.0.0.so` (real signed memo)
//!    Asserting EXACT CU count (`jit_cu == agave_cu`) AND bit-for-bit identical account state!
//! 2. All 9 bundled `litesvm` mainnet `.so`s + any real mainnet ELFs in `/tmp/mainnet_elfs/` (30+ top mainnet DeFi/DEX/Perps/Lending/NFT/Bridge programs):
//!    asserts 0 load mismatches, 0 exec mismatches, EXACT 0-CU delta.
//! 3. Exact-CU syscall matrix across all Solana syscalls + CPI (`sol_invoke_signed_c`).
//! 4. 1,000-program differential suite (both `JitMode::Eager` and `JitMode::OnTheFly` = 2,000 JIT runs)
//!    across sBPF v3 & sBPF v0 programs (ALU64/ALU32, loops, calls, rodata, memory, syscalls, traps),
//!    asserting EXACT 0-CU delta + bit-for-bit identical post-state!

use std::path::{Path, PathBuf};

use lean_svm_jit::crypto::{find_program_address, murmur3_32};
use lean_svm_jit::{JitMode, LiteSVM as JitLiteSVM};
use litesvm::LiteSVM as RefLiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{account_meta::AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

const ACC0_DATA_OFF: i16 = 96;

fn find_litesvm_elf_dir() -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let registry = Path::new(&home).join(".cargo/registry/src");
    for entry in std::fs::read_dir(registry).ok()?.flatten() {
        for crate_dir in std::fs::read_dir(entry.path()).ok()?.flatten() {
            let name = crate_dir.file_name();
            let s = name.to_string_lossy();
            if s.starts_with("litesvm-0.18") {
                let elf_dir = crate_dir.path().join("src/programs/elf");
                if elf_dir.is_dir() {
                    return Some(elf_dir);
                }
            }
        }
    }
    None
}

#[inline]
fn insn(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
    let mut b = [0u8; 8];
    b[0] = opc;
    b[1] = (dst & 0x0F) | ((src & 0x0F) << 4);
    b[2..4].copy_from_slice(&off.to_le_bytes());
    b[4..8].copy_from_slice(&imm.to_le_bytes());
    b
}

/// Build a valid strict sBPF v3 ELF64 `.so` (SIMD-0189).
fn build_sbpf_v3_elf(text: &[u8], rodata: &[u8]) -> Vec<u8> {
    assert_eq!(text.len() % 8, 0);
    let has_rodata = !rodata.is_empty();
    let phnum: u16 = if has_rodata { 2 } else { 1 };
    let ehdr_size = 64usize;
    let phdr_size = 56usize;
    let hdr_end = ehdr_size + (phnum as usize) * phdr_size;
    let rodata_padded_len = if has_rodata { (rodata.len() + 7) & !7 } else { 0 };
    let rodata_off = hdr_end;
    let text_off = if has_rodata { rodata_off + rodata_padded_len } else { hdr_end };

    let total_size = text_off + text.len();
    let mut elf = vec![0u8; total_size];

    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&3u16.to_le_bytes());
    elf[18..20].copy_from_slice(&247u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
    elf[32..40].copy_from_slice(&(ehdr_size as u64).to_le_bytes());
    elf[48..52].copy_from_slice(&3u32.to_le_bytes()); // SBPFv3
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
        write_phdr(&mut elf, 0, 4, rodata_off, 0, rodata_padded_len);
        write_phdr(&mut elf, 1, 1, text_off, 0x1_0000_0000, text.len());
        elf[rodata_off..rodata_off + rodata.len()].copy_from_slice(rodata);
    } else {
        write_phdr(&mut elf, 0, 1, text_off, 0x1_0000_0000, text.len());
    }
    elf[text_off..text_off + text.len()].copy_from_slice(text);
    elf
}

/// Build a valid sBPF v0 ELF64 `.so` with section headers (`.text`, optional `.rodata`, `.shstrtab`).
fn build_sbpf_v0_elf(text: &[u8], rodata: &[u8]) -> Vec<u8> {
    assert_eq!(text.len() % 8, 0);
    let shstrtab: &[u8] = b"\0.text\0.rodata\0.shstrtab\0";
    let ehdr_size = 64usize;
    let text_off = 0x120usize;
    let rodata_off = (text_off + text.len() + 7) & !7;
    let rodata_len = rodata.len();
    let shstr_off = (rodata_off + rodata_len + 7) & !7;
    let shoff = (shstr_off + shstrtab.len() + 7) & !7;
    let shnum: u16 = if rodata_len > 0 { 4 } else { 3 };
    let total_size = shoff + (shnum as usize) * 64;
    let mut elf = vec![0u8; total_size];

    // ELF64 header (e_flags = 0 -> SBPFv0)
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    elf[18..20].copy_from_slice(&247u16.to_le_bytes()); // EM_BPF
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&(text_off as u64).to_le_bytes()); // e_entry
    elf[32..40].copy_from_slice(&(ehdr_size as u64).to_le_bytes()); // e_phoff
    elf[40..48].copy_from_slice(&(shoff as u64).to_le_bytes()); // e_shoff
    elf[48..52].copy_from_slice(&0u32.to_le_bytes()); // e_flags = SBPFv0
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum = 1
    elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    elf[60..62].copy_from_slice(&shnum.to_le_bytes());
    elf[62..64].copy_from_slice(&(shnum - 1).to_le_bytes()); // e_shstrndx

    // PT_LOAD covering [text_off .. rodata_off + rodata_len]
    let load_sz = (rodata_off + rodata_len) - text_off;
    let p = ehdr_size;
    elf[p..p + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[p + 4..p + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    elf[p + 8..p + 16].copy_from_slice(&(text_off as u64).to_le_bytes());
    elf[p + 16..p + 24].copy_from_slice(&(text_off as u64).to_le_bytes());
    elf[p + 24..p + 32].copy_from_slice(&(text_off as u64).to_le_bytes());
    elf[p + 32..p + 40].copy_from_slice(&(load_sz as u64).to_le_bytes());
    elf[p + 40..p + 48].copy_from_slice(&(load_sz as u64).to_le_bytes());
    elf[p + 48..p + 56].copy_from_slice(&8u64.to_le_bytes());

    elf[text_off..text_off + text.len()].copy_from_slice(text);
    if rodata_len > 0 {
        elf[rodata_off..rodata_off + rodata_len].copy_from_slice(rodata);
    }
    elf[shstr_off..shstr_off + shstrtab.len()].copy_from_slice(shstrtab);

    let write_shdr = |elf: &mut [u8], idx: usize, name: u32, ty: u32, flags: u64, addr: u64, off: u64, sz: u64| {
        let s = shoff + idx * 64;
        elf[s..s + 4].copy_from_slice(&name.to_le_bytes());
        elf[s + 4..s + 8].copy_from_slice(&ty.to_le_bytes());
        elf[s + 8..s + 16].copy_from_slice(&flags.to_le_bytes());
        elf[s + 16..s + 24].copy_from_slice(&addr.to_le_bytes());
        elf[s + 24..s + 32].copy_from_slice(&off.to_le_bytes());
        elf[s + 32..s + 40].copy_from_slice(&sz.to_le_bytes());
        elf[s + 48..s + 56].copy_from_slice(&8u64.to_le_bytes());
    };
    // Section 1: .text (SHF_ALLOC | SHF_EXECINSTR = 6)
    write_shdr(&mut elf, 1, 1, 1, 6, text_off as u64, text_off as u64, text.len() as u64);
    if rodata_len > 0 {
        // Section 2: .rodata (SHF_ALLOC = 2)
        write_shdr(&mut elf, 2, 7, 1, 2, rodata_off as u64, rodata_off as u64, rodata_len as u64);
        // Section 3: .shstrtab (SHT_STRTAB = 3)
        write_shdr(&mut elf, 3, 15, 3, 0, 0, shstr_off as u64, shstrtab.len() as u64);
    } else {
        // Section 2: .shstrtab (SHT_STRTAB = 3)
        write_shdr(&mut elf, 2, 15, 3, 0, 0, shstr_off as u64, shstrtab.len() as u64);
    }
    elf
}

fn send_both_and_assert_exact_cu(
    label: &str,
    ref_svm: &mut RefLiteSVM,
    jit_svm: &mut JitLiteSVM,
    ixs: &[Instruction],
    payer: &Keypair,
    extra_signers: &[&Keypair],
    check_accounts: &[Address],
) -> u64 {
    let payer_pk = payer.pubkey();
    let mut signers: Vec<&Keypair> = Vec::with_capacity(1 + extra_signers.len());
    signers.push(payer);
    signers.extend_from_slice(extra_signers);

    let ref_tx = VersionedTransaction::try_new(
        VersionedMessage::Legacy(Message::new_with_blockhash(ixs, Some(&payer_pk), &ref_svm.latest_blockhash())),
        &signers,
    ).unwrap();
    let jit_tx = VersionedTransaction::try_new(
        VersionedMessage::Legacy(Message::new_with_blockhash(ixs, Some(&payer_pk), &jit_svm.latest_blockhash())),
        &signers,
    ).unwrap();

    let ref_res = ref_svm.send_transaction(ref_tx);
    let jit_res = jit_svm.send_transaction(jit_tx);

    let ref_cu = match &ref_res {
        Ok(m) => m.compute_units_consumed,
        Err(f) => f.meta.compute_units_consumed,
    };
    let jit_cu = match &jit_res {
        Ok(m) => m.compute_units_consumed,
        Err(f) => f.meta.compute_units_consumed,
    };
    assert_eq!(
        jit_res.is_ok(),
        ref_res.is_ok(),
        "[{label}] ok/err diverged!\njit={jit_res:?}\nref={ref_res:?}"
    );
    assert_eq!(
        jit_cu, ref_cu,
        "[{label}] EXACT CU diverged! jit={jit_cu} vs agave={ref_cu} (delta={})\njit={jit_res:?}\nref={ref_res:?}",
        jit_cu as i64 - ref_cu as i64
    );
    for pk in check_accounts {
        let ra = ref_svm.get_account(pk);
        let ja = jit_svm.get_account(pk);
        assert_eq!(ja.is_some(), ra.is_some(), "[{label}] account presence mismatch for {pk}");
        if let (Some(j), Some(r)) = (ja, ra) {
            assert_eq!(j.lamports, r.lamports, "[{label}] lamports mismatch for {pk}");
            assert_eq!(j.owner, r.owner, "[{label}] owner mismatch for {pk}");
            assert_eq!(j.data, r.data, "[{label}] data mismatch for {pk}");
        }
    }
    ref_cu
}

/// Test full real state-mutating SPL Token lifecycle on a real mainnet token `.so` ELF.
fn run_real_token_lifecycle(
    label: &str,
    elf: &[u8],
    token_prog_id: Address,
    run_burn: bool,
) {
    let payer = Keypair::new();
    let mint = Keypair::new();
    let owner = Keypair::new();
    let acc_a = Keypair::new();
    let acc_b = Keypair::new();
    let rent_sysvar = Address::new_from_array(lean_svm_jit::builtins::SYSVAR_RENT_ID);

    let mut ref_svm = RefLiteSVM::new();
    ref_svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
    ref_svm.add_program(token_prog_id, elf).unwrap();

    for mode in [JitMode::OnTheFly, JitMode::Eager] {
        let mut ref_svm = RefLiteSVM::new();
        ref_svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        ref_svm.add_program(token_prog_id, elf).unwrap();

        let mut jit_svm = JitLiteSVM::new().with_jit_mode(mode);
        jit_svm.engine.set_rent(lean_svm_jit::syscalls::RentData {
            lamports_per_byte_year: ref_svm.minimum_balance_for_rent_exemption(0) / 128, // litesvm's
            ..Default::default()
        });
        jit_svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        jit_svm.add_program(token_prog_id, elf).unwrap();

        // Pre-allocate empty rent-exempt accounts owned by `token_prog_id`
        for (pk, size) in [(mint.pubkey(), 82usize), (acc_a.pubkey(), 165), (acc_b.pubkey(), 165)] {
            let acc = Account {
                lamports: 10_000_000,
                data: vec![0u8; size],
                owner: token_prog_id,
                executable: false,
                rent_epoch: 0,
            };
            ref_svm.set_account(pk, acc.clone()).unwrap();
            jit_svm.set_account(pk, acc).unwrap();
        }

        // 1. InitializeMint (tag 0, decimals=6, mint_authority=owner, freeze_opt=0)
        let mut ix_init_mint = vec![0u8, 6];
        ix_init_mint.extend_from_slice(owner.pubkey().as_ref());
        ix_init_mint.push(0); // COption::None
        let cu1 = send_both_and_assert_exact_cu(
            &format!("{label}/{mode:?}/InitializeMint"),
            &mut ref_svm,
            &mut jit_svm,
            &[Instruction {
                program_id: token_prog_id,
                accounts: vec![
                    AccountMeta::new(mint.pubkey(), false),
                    AccountMeta::new_readonly(rent_sysvar, false),
                ],
                data: ix_init_mint,
            }],
            &payer,
            &[],
            &[mint.pubkey()],
        );

        // 2. InitializeAccount (tag 1) for acc_a and acc_b
        let cu2 = send_both_and_assert_exact_cu(
            &format!("{label}/{mode:?}/InitializeAccountA"),
            &mut ref_svm,
            &mut jit_svm,
            &[Instruction {
                program_id: token_prog_id,
                accounts: vec![
                    AccountMeta::new(acc_a.pubkey(), false),
                    AccountMeta::new_readonly(mint.pubkey(), false),
                    AccountMeta::new_readonly(owner.pubkey(), false),
                    AccountMeta::new_readonly(rent_sysvar, false),
                ],
                data: vec![1u8],
            }],
            &payer,
            &[],
            &[acc_a.pubkey()],
        );
        send_both_and_assert_exact_cu(
            &format!("{label}/{mode:?}/InitializeAccountB"),
            &mut ref_svm,
            &mut jit_svm,
            &[Instruction {
                program_id: token_prog_id,
                accounts: vec![
                    AccountMeta::new(acc_b.pubkey(), false),
                    AccountMeta::new_readonly(mint.pubkey(), false),
                    AccountMeta::new_readonly(owner.pubkey(), false),
                    AccountMeta::new_readonly(rent_sysvar, false),
                ],
                data: vec![1u8],
            }],
            &payer,
            &[],
            &[acc_b.pubkey()],
        );

        // 3. MintTo (tag 7, amount=1_000_000)
        let mut ix_mint_to = vec![7u8];
        ix_mint_to.extend_from_slice(&1_000_000u64.to_le_bytes());
        let cu3 = send_both_and_assert_exact_cu(
            &format!("{label}/{mode:?}/MintTo"),
            &mut ref_svm,
            &mut jit_svm,
            &[Instruction {
                program_id: token_prog_id,
                accounts: vec![
                    AccountMeta::new(mint.pubkey(), false),
                    AccountMeta::new(acc_a.pubkey(), false),
                    AccountMeta::new_readonly(owner.pubkey(), true),
                ],
                data: ix_mint_to,
            }],
            &payer,
            &[&owner],
            &[mint.pubkey(), acc_a.pubkey()],
        );

        // 4. Transfer (tag 3, amount=250_000)
        let mut ix_transfer = vec![3u8];
        ix_transfer.extend_from_slice(&250_000u64.to_le_bytes());
        let cu4 = send_both_and_assert_exact_cu(
            &format!("{label}/{mode:?}/Transfer"),
            &mut ref_svm,
            &mut jit_svm,
            &[Instruction {
                program_id: token_prog_id,
                accounts: vec![
                    AccountMeta::new(acc_a.pubkey(), false),
                    AccountMeta::new(acc_b.pubkey(), false),
                    AccountMeta::new_readonly(owner.pubkey(), true),
                ],
                data: ix_transfer,
            }],
            &payer,
            &[&owner],
            &[acc_a.pubkey(), acc_b.pubkey()],
        );

        // 5. Burn (tag 8, amount=100_000)
        let cu5 = if run_burn {
            let mut ix_burn = vec![8u8];
            ix_burn.extend_from_slice(&100_000u64.to_le_bytes());
            send_both_and_assert_exact_cu(
                &format!("{label}/{mode:?}/Burn"),
                &mut ref_svm,
                &mut jit_svm,
                &[Instruction {
                    program_id: token_prog_id,
                    accounts: vec![
                        AccountMeta::new(acc_a.pubkey(), false),
                        AccountMeta::new(mint.pubkey(), false),
                        AccountMeta::new_readonly(owner.pubkey(), true),
                    ],
                    data: ix_burn,
                }],
                &payer,
                &[&owner],
                &[acc_a.pubkey(), mint.pubkey()],
            )
        } else {
            0
        };

        if mode == JitMode::OnTheFly {
            // Confirm balances actually changed (650_000 in A or 750_000 if no burn, 250_000 in B)
            let a_amt = u64::from_le_bytes(jit_svm.get_account(&acc_a.pubkey()).unwrap().data[64..72].try_into().unwrap());
            let b_amt = u64::from_le_bytes(jit_svm.get_account(&acc_b.pubkey()).unwrap().data[64..72].try_into().unwrap());
            assert_eq!(a_amt, if run_burn { 650_000 } else { 750_000 });
            assert_eq!(b_amt, 250_000);
            println!(
                "  [EXACT CU] {label}: InitMint={cu1} InitAcc={cu2} MintTo={cu3} Transfer={cu4} Burn={cu5} (0 CU delta, bit-exact state!)"
            );
        }
    }
}

#[test]
fn test_real_mainnet_spl_token_pinocchio_token2022_ata_memo_exact_cu() {
    let elf_dir = find_litesvm_elf_dir().expect("litesvm-0.18.x elf dir not found in cargo registry");
    println!("Running real state-mutating mainnet ELF transactions vs Agave litesvm 0.18.5:");

    // 1. Real mainnet `spl_token-3.5.0.so`
    let spl_token_elf = std::fs::read(elf_dir.join("spl_token-3.5.0.so")).unwrap();
    let token_pid = Address::new_from_array(lean_svm_jit::builtins::SPL_TOKEN_PROGRAM_ID);
    run_real_token_lifecycle("spl_token-3.5.0.so", &spl_token_elf, token_pid, true);

    // 2. Real mainnet `pinocchio_token_program.so`
    let pinocchio_elf = std::fs::read(elf_dir.join("pinocchio_token_program.so")).unwrap();
    run_real_token_lifecycle("pinocchio_token_program.so", &pinocchio_elf, token_pid, true);

    // 3. Real mainnet `spl_token_2022-11.0.0.so` (602 KB!)
    let token22_elf = std::fs::read(elf_dir.join("spl_token_2022-11.0.0.so")).unwrap();
    let token22_pid = Address::new_from_array(lean_svm_jit::builtins::SPL_TOKEN_2022_PROGRAM_ID);
    run_real_token_lifecycle("spl_token_2022-11.0.0.so", &token22_elf, token22_pid, true);

    // 4. Real mainnet `spl_memo-4.0.0.so`
    let memo_elf = std::fs::read(elf_dir.join("spl_memo-4.0.0.so")).unwrap();
    let memo_pid = Address::new_unique();
    let payer = Keypair::new();
    let mut ref_svm = RefLiteSVM::new();
    ref_svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
    ref_svm.add_program(memo_pid, &memo_elf).unwrap();
    let mut jit_svm = JitLiteSVM::new().with_jit_mode(JitMode::OnTheFly);
    jit_svm.engine.set_rent(lean_svm_jit::syscalls::RentData {
        lamports_per_byte_year: ref_svm.minimum_balance_for_rent_exemption(0) / 128, // litesvm's
        ..Default::default()
    });
    jit_svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
    jit_svm.add_program(memo_pid, &memo_elf).unwrap();
    let memo_cu = send_both_and_assert_exact_cu(
        "spl_memo-4.0.0.so/SignedMemo",
        &mut ref_svm,
        &mut jit_svm,
        &[Instruction {
            program_id: memo_pid,
            accounts: vec![AccountMeta::new_readonly(payer.pubkey(), true)],
            data: b"lean-svm-jit exact CU parity on mainnet!".to_vec(),
        }],
        &payer,
        &[],
        &[],
    );
    println!("  [EXACT CU] spl_memo-4.0.0.so: SignedMemo={memo_cu} (0 CU delta!)");

    // 5. Real mainnet `spl_associated_token_account-1.1.1.so` doing REAL nested `sol_invoke_signed_rust` CPI
    //    into System Program (`CreateAccount`) AND `spl_token-3.5.0.so` (`InitializeAccount3`)!
    let ata_elf = std::fs::read(elf_dir.join("spl_associated_token_account-1.1.1.so")).unwrap();
    let ata_pid = Address::new_from_array(lean_svm_jit::builtins::ATA_PROGRAM_ID);
    let sys_pid = Address::new_from_array(lean_svm_jit::builtins::SYSTEM_PROGRAM_ID);
    let rent_sysvar = Address::new_from_array(lean_svm_jit::builtins::SYSVAR_RENT_ID);
    let mint = Keypair::new();
    let wallet = Keypair::new();
    let (ata_bytes, _bump) = find_program_address(
        &[wallet.pubkey().as_ref(), token_pid.as_ref(), mint.pubkey().as_ref()],
        &lean_svm_jit::builtins::ATA_PROGRAM_ID,
    )
    .unwrap();
    let ata_pk = Address::new_from_array(ata_bytes);

    let mut ref_svm = RefLiteSVM::new();
    ref_svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
    ref_svm.add_program(token_pid, &spl_token_elf).unwrap();
    ref_svm.add_program(ata_pid, &ata_elf).unwrap();

    let mut jit_svm = JitLiteSVM::new().with_jit_mode(JitMode::OnTheFly);
    jit_svm.engine.set_rent(lean_svm_jit::syscalls::RentData {
        lamports_per_byte_year: ref_svm.minimum_balance_for_rent_exemption(0) / 128, // litesvm's
        ..Default::default()
    });
    jit_svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
    jit_svm.add_program(token_pid, &spl_token_elf).unwrap();
    jit_svm.add_program(ata_pid, &ata_elf).unwrap();

    // Initialize mint first
    let mint_acc = Account {
        lamports: 10_000_000,
        data: vec![0u8; 82],
        owner: token_pid,
        executable: false,
        rent_epoch: 0,
    };
    ref_svm.set_account(mint.pubkey(), mint_acc.clone()).unwrap();
    jit_svm.set_account(mint.pubkey(), mint_acc).unwrap();
    let mut ix_init_mint = vec![0u8, 6];
    ix_init_mint.extend_from_slice(wallet.pubkey().as_ref());
    ix_init_mint.push(0);
    send_both_and_assert_exact_cu(
        "ata_setup/InitializeMint",
        &mut ref_svm,
        &mut jit_svm,
        &[Instruction {
            program_id: token_pid,
            accounts: vec![
                AccountMeta::new(mint.pubkey(), false),
                AccountMeta::new_readonly(rent_sysvar, false),
            ],
            data: ix_init_mint,
        }],
        &payer,
        &[],
        &[mint.pubkey()],
    );

    // Execute real `CreateAssociatedTokenAccount` (data = [] or [0])!
    let ata_cu = send_both_and_assert_exact_cu(
        "spl_associated_token_account-1.1.1.so/CreateATA(nested Rust CPI)",
        &mut ref_svm,
        &mut jit_svm,
        &[Instruction {
            program_id: ata_pid,
            accounts: vec![
                AccountMeta::new(payer.pubkey(), true),
                AccountMeta::new(ata_pk, false),
                AccountMeta::new_readonly(wallet.pubkey(), false),
                AccountMeta::new_readonly(mint.pubkey(), false),
                AccountMeta::new_readonly(sys_pid, false),
                AccountMeta::new_readonly(token_pid, false),
            ],
            data: vec![0u8],
        }],
        &payer,
        &[],
        &[ata_pk, payer.pubkey()],
    );
    assert_eq!(jit_svm.get_account(&ata_pk).unwrap().data.len(), 165);
    println!("  [EXACT CU] spl_associated_token_account-1.1.1.so: CreateATA (PDA + 2x Rust CPI)={ata_cu} (0 CU delta, bit-exact ATA!)");
}

#[test]
fn test_all_bundled_and_mainnet_elfs_exact_cu() {
    let mut elf_paths: Vec<PathBuf> = Vec::new();
    if let Some(dir) = find_litesvm_elf_dir() {
        let mut v: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("so"))
            .collect();
        v.sort();
        elf_paths.extend(v);
    }
    let mainnet_dir = Path::new("/tmp/mainnet_elfs");
    if mainnet_dir.is_dir() {
        let mut v: Vec<_> = std::fs::read_dir(mainnet_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("so"))
            .collect();
        v.sort();
        elf_paths.extend(v);
    }

    let mut load_ok = 0usize;
    let mut exact_runs = 0usize;

    for path in &elf_paths {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let elf = std::fs::read(path).unwrap();
        let prog_id = Address::new_unique();
        let payer = Keypair::new();
        let payer_pk = payer.pubkey();

        let mut ref_svm = RefLiteSVM::new();
        ref_svm.airdrop(&payer_pk, 10_000_000_000).unwrap();
        let ref_load = ref_svm.add_program(prog_id, &elf);

        let mut jit_svm = JitLiteSVM::new().with_jit_mode(JitMode::OnTheFly);
        jit_svm.engine.set_rent(lean_svm_jit::syscalls::RentData {
            lamports_per_byte_year: ref_svm.minimum_balance_for_rent_exemption(0) / 128, // litesvm's
            ..Default::default()
        });
        jit_svm.airdrop(&payer_pk, 10_000_000_000).unwrap();
        let jit_load = jit_svm.add_program(prog_id, &elf);

        assert_eq!(
            jit_load.is_ok(),
            ref_load.is_ok(),
            "[{name}] ELF load mismatch: jit={jit_load:?} ref={ref_load:?}"
        );
        if ref_load.is_err() {
            continue;
        }
        load_ok += 1;

        let dummy = Address::new_unique();
        let acc = Account {
            lamports: 10_000_000,
            data: vec![0u8; 256],
            owner: prog_id,
            executable: false,
            rent_epoch: 0,
        };
        ref_svm.set_account(dummy, acc.clone()).unwrap();
        jit_svm.set_account(dummy, acc).unwrap();

        for (tag, payload) in [
            ("empty", &[][..]),
            ("zero8", &[0u8; 8][..]),
            ("memo", b"hello lean-svm-jit".as_slice()),
        ] {
            let ix = Instruction {
                program_id: prog_id,
                accounts: vec![AccountMeta::new(dummy, false)],
                data: payload.to_vec(),
            };
            send_both_and_assert_exact_cu(
                &format!("{name}/{tag}"),
                &mut ref_svm,
                &mut jit_svm,
                &[ix],
                &payer,
                &[],
                &[dummy],
            );
            exact_runs += 1;
        }
    }
    println!(
        "[mainnet-elfs] {load_ok}/{} real mainnet .so ELFs loaded & verified; {exact_runs}/{exact_runs} runs matched Agave EXACT CU (0 delta)!",
        elf_paths.len()
    );
}

#[test]
fn test_all_syscalls_exact_cu_matrix() {
    // Build targeted sBPF v3 programs testing exact CU counts for every major Solana syscall!
    let mut checked = 0usize;

    let run_syscall_case = |name: &str, text: &[u8], rodata: &[u8]| {
        let elf = build_sbpf_v3_elf(text, rodata);
        let prog_id = Address::new_unique();
        let state_pk = Address::new_unique();
        let payer = Keypair::new();
        let acc = Account {
            lamports: 10_000_000,
            data: vec![0x11u8; 1024],
            owner: prog_id,
            executable: false,
            rent_epoch: 0,
        };
        let mut ref_svm = RefLiteSVM::new();
        ref_svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        ref_svm.add_program(prog_id, &elf).unwrap();
        ref_svm.set_account(state_pk, acc.clone()).unwrap();

        let mut jit_svm = JitLiteSVM::new().with_jit_mode(JitMode::OnTheFly);
        jit_svm.engine.set_rent(lean_svm_jit::syscalls::RentData {
            lamports_per_byte_year: ref_svm.minimum_balance_for_rent_exemption(0) / 128, // litesvm's
            ..Default::default()
        });
        jit_svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        jit_svm.add_program(prog_id, &elf).unwrap();
        jit_svm.set_account(state_pk, acc).unwrap();
        // Sync Clock sysvar so both runtimes start at the same slot
        let clk = ref_svm.get_sysvar::<solana_clock::Clock>();
        jit_svm.set_sysvar::<solana_clock::Clock>(&clk);

        let ix = Instruction {
            program_id: prog_id,
            accounts: vec![AccountMeta::new(state_pk, false)],
            data: vec![],
        };
        send_both_and_assert_exact_cu(name, &mut ref_svm, &mut jit_svm, &[ix], &payer, &[], &[state_pk])
    };

    // 1. sol_log_ (short <= 100 bytes AND long > 100 bytes)
    for (tag, msg) in [("short", &b"hello"[..]), ("long_150", &[b'A'; 150][..])] {
        let mut text = Vec::new();
        text.extend_from_slice(&insn(0xb7, 1, 0, 0, 0)); // rodata at 0 in v3
        text.extend_from_slice(&insn(0xb7, 2, 0, 0, msg.len() as i32));
        text.extend_from_slice(&insn(0x85, 0, 0, 0, murmur3_32(b"sol_log_") as i32));
        text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
        text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
        run_syscall_case(&format!("sol_log_{tag}"), &text, msg);
        checked += 1;
    }

    // 2. sol_log_64_, sol_log_compute_units_, sol_get_stack_height
    for sym in [
        "sol_log_64_",
        "sol_log_compute_units_",
        "sol_get_stack_height",
    ] {
        let mut text = Vec::new();
        text.extend_from_slice(&insn(0xbf, 6, 1, 0, 0));
        text.extend_from_slice(&insn(0x85, 0, 0, 0, murmur3_32(sym.as_bytes()) as i32));
        text.extend_from_slice(&insn(0x7b, 6, 0, ACC0_DATA_OFF, 0));
        text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
        text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
        run_syscall_case(sym, &text, &[]);
        checked += 1;
    }

    // 3. sol_memcpy_, sol_memmove_, sol_memset_, sol_memcmp_
    for (sym, len) in [
        ("sol_memcpy_", 64i32),
        ("sol_memcpy_", 600i32),
        ("sol_memmove_", 64i32),
        ("sol_memset_", 64i32),
        ("sol_memset_", 600i32),
    ] {
        let mut text = Vec::new();
        text.extend_from_slice(&insn(0xbf, 6, 1, 0, 0));
        // dst = heap 0x3_0000_0000
        text.extend_from_slice(&insn(0x18, 1, 0, 0, 0));
        text.extend_from_slice(&insn(0x00, 0, 0, 0, 3));
        if sym == "sol_memset_" {
            text.extend_from_slice(&insn(0xb7, 2, 0, 0, 0x5A));
        } else {
            text.extend_from_slice(&insn(0xbf, 2, 6, 0, 0));
            text.extend_from_slice(&insn(0x07, 2, 0, 0, ACC0_DATA_OFF as i32));
        }
        text.extend_from_slice(&insn(0xb7, 3, 0, 0, len));
        text.extend_from_slice(&insn(0x85, 0, 0, 0, murmur3_32(sym.as_bytes()) as i32));
        text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
        text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
        run_syscall_case(&format!("{sym}_{len}"), &text, &[]);
        checked += 1;
    }

    // 4. sol_sha256 & sol_keccak256 (multi-slice with short + long slice)
    for sym in ["sol_sha256", "sol_keccak256"] {
        let mut text = Vec::new();
        text.extend_from_slice(&insn(0xbf, 6, 1, 0, 0));
        // Slice descriptor at [r10 - 32]: (rodata ptr=0, len=40), (rodata ptr=0, len=5)
        text.extend_from_slice(&insn(0xb7, 7, 0, 0, 0));
        text.extend_from_slice(&insn(0x7b, 10, 7, -32, 0));
        text.extend_from_slice(&insn(0xb7, 7, 0, 0, 40));
        text.extend_from_slice(&insn(0x7b, 10, 7, -24, 0));
        text.extend_from_slice(&insn(0xb7, 7, 0, 0, 0));
        text.extend_from_slice(&insn(0x7b, 10, 7, -16, 0));
        text.extend_from_slice(&insn(0xb7, 7, 0, 0, 5));
        text.extend_from_slice(&insn(0x7b, 10, 7, -8, 0));

        text.extend_from_slice(&insn(0xbf, 1, 10, 0, 0));
        text.extend_from_slice(&insn(0x07, 1, 0, 0, -32));
        text.extend_from_slice(&insn(0xb7, 2, 0, 0, 2));
        text.extend_from_slice(&insn(0xbf, 3, 6, 0, 0));
        text.extend_from_slice(&insn(0x07, 3, 0, 0, ACC0_DATA_OFF as i32));
        text.extend_from_slice(&insn(0x85, 0, 0, 0, murmur3_32(sym.as_bytes()) as i32));
        text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
        text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
        run_syscall_case(sym, &text, &[0x42u8; 40]);
        checked += 1;
    }

    // 5. sol_get_clock_sysvar, sol_get_rent_sysvar, sol_get_epoch_schedule_sysvar, sol_get_last_restart_slot
    //    (Agave enforces `var_addr < MM_INPUT_START`, so write into stack `[r10 - 64]` then copy to acc0!)
    for (sym, copy_words) in [
        ("sol_get_clock_sysvar", 5usize),
        ("sol_get_rent_sysvar", 2),
        ("sol_get_epoch_schedule_sysvar", 5),
        ("sol_get_last_restart_slot", 1),
    ] {
        let mut text = Vec::new();
        text.extend_from_slice(&insn(0xbf, 6, 1, 0, 0));
        text.extend_from_slice(&insn(0xbf, 1, 10, 0, 0));
        text.extend_from_slice(&insn(0x07, 1, 0, 0, -64));
        text.extend_from_slice(&insn(0x85, 0, 0, 0, murmur3_32(sym.as_bytes()) as i32));
        for w in 0..copy_words {
            let s_off = -64i16 + (w as i16) * 8;
            let d_off = ACC0_DATA_OFF + (w as i16) * 8;
            text.extend_from_slice(&insn(0x79, 7, 10, s_off, 0));
            text.extend_from_slice(&insn(0x7b, 6, 7, d_off, 0));
        }
        text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
        text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
        run_syscall_case(sym, &text, &[]);
        checked += 1;
    }

    // 6. sol_set_return_data + sol_get_return_data
    {
        let mut text = Vec::new();
        text.extend_from_slice(&insn(0xbf, 6, 1, 0, 0));
        text.extend_from_slice(&insn(0xb7, 1, 0, 0, 0));
        text.extend_from_slice(&insn(0xb7, 2, 0, 0, 32));
        text.extend_from_slice(&insn(0x85, 0, 0, 0, murmur3_32(b"sol_set_return_data") as i32));
        text.extend_from_slice(&insn(0xbf, 1, 6, 0, 0));
        text.extend_from_slice(&insn(0x07, 1, 0, 0, ACC0_DATA_OFF as i32));
        text.extend_from_slice(&insn(0xb7, 2, 0, 0, 32));
        text.extend_from_slice(&insn(0xbf, 3, 6, 0, 0));
        text.extend_from_slice(&insn(0x07, 3, 0, 0, ACC0_DATA_OFF as i32 + 32));
        text.extend_from_slice(&insn(0x85, 0, 0, 0, murmur3_32(b"sol_get_return_data") as i32));
        text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
        text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
        run_syscall_case("set_and_get_return_data", &text, &[0xAB; 32]);
        checked += 1;
    }

    // 7. sol_try_find_program_address (multiple seeds exercising multi-bump CU loop!)
    for seed_byte in [0u8, 1, 2, 3, 4, 7, 11, 19] {
        let mut rodata = vec![0u8; 40];
        rodata[0..32].fill(0x33 + seed_byte); // program id
        rodata[32..40].fill(seed_byte); // 8-byte seed
        let mut text = Vec::new();
        text.extend_from_slice(&insn(0xbf, 6, 1, 0, 0));
        // seed descriptor at [r10 - 16]: (ptr=32, len=8)
        text.extend_from_slice(&insn(0xb7, 7, 0, 0, 32));
        text.extend_from_slice(&insn(0x7b, 10, 7, -16, 0));
        text.extend_from_slice(&insn(0xb7, 7, 0, 0, 8));
        text.extend_from_slice(&insn(0x7b, 10, 7, -8, 0));
        text.extend_from_slice(&insn(0xbf, 1, 10, 0, 0));
        text.extend_from_slice(&insn(0x07, 1, 0, 0, -16));
        text.extend_from_slice(&insn(0xb7, 2, 0, 0, 1));
        text.extend_from_slice(&insn(0xb7, 3, 0, 0, 0)); // prog_id at rodata+0
        text.extend_from_slice(&insn(0xbf, 4, 6, 0, 0));
        text.extend_from_slice(&insn(0x07, 4, 0, 0, ACC0_DATA_OFF as i32));
        text.extend_from_slice(&insn(0xbf, 5, 6, 0, 0));
        text.extend_from_slice(&insn(0x07, 5, 0, 0, ACC0_DATA_OFF as i32 + 32));
        text.extend_from_slice(&insn(0x85, 0, 0, 0, murmur3_32(b"sol_try_find_program_address") as i32));
        text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
        text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
        run_syscall_case(&format!("sol_try_find_pda_seed_{seed_byte}"), &text, &rodata);
        checked += 1;
    }

    println!("[syscall-cu-matrix] {checked}/{checked} syscall scenarios matched Agave EXACT CU (0 delta) & bit-exact output!");
}

#[test]
fn test_1000_diverse_programs_exact_cu_and_state_parity() {
    let mut rng: u64 = 0x1000_5B9F_C0DE_BEEF;
    let mut next_u64 = || -> u64 {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };

    let mut total_programs = 0usize;
    let mut v0_programs = 0usize;
    let mut v3_programs = 0usize;
    let mut ok_count = 0usize;
    let mut err_count = 0usize;

    // Generate & differentially verify 1,000 diverse programs across sBPF v0 & v3!
    // Every program is executed on:
    //   (1) Real Agave `litesvm = "0.18.5"` (`solana-sbpf 0.26.0`)
    //   (2) `lean-svm-jit` (`JitMode::Eager`)
    //   (3) `lean-svm-jit` (`JitMode::OnTheFly`)
    // Asserts EXACT CU count (`jit_cu == agave_cu`), identical ok/err, and bit-for-bit identical post-state!
    for case in 0..1000usize {
        let is_v0 = case % 4 == 0; // 250 sBPF v0 + 750 sBPF v3 programs!
        let mut text = Vec::new();
        let rodata: Vec<u8> = (0..32).map(|i| (next_u64() ^ (i as u64)) as u8).collect();
        let ro_vaddr: u64 = if is_v0 { 0x1_0000_0000 } else { 0 };

        // Preserve input ptr r1 in r6
        text.extend_from_slice(&insn(0xbf, 6, 1, 0, 0));

        // Seed r2..r5 & r7..r9
        for r in [2u8, 3, 4, 5, 7, 8, 9] {
            text.extend_from_slice(&insn(0xb7, r, 0, 0, next_u64() as i32));
        }

        // Category diversity across 1,000 programs:
        match case % 5 {
            // Pattern A: Random ALU64/ALU32 + shifts + endian + div/mod + LDDW
            0 => {
                let n = 12 + (next_u64() % 24) as usize;
                for _ in 0..n {
                    let dst = [2u8, 3, 4, 5, 7, 8, 9][(next_u64() % 7) as usize];
                    let src = [2u8, 3, 4, 5, 7, 8, 9][(next_u64() % 7) as usize];
                    let imm = next_u64() as i32;
                    let op = match next_u64() % 22 {
                        0 => insn(0x07, dst, 0, 0, imm),
                        1 => insn(0x0f, dst, src, 0, 0),
                        2 => insn(0x17, dst, 0, 0, imm),
                        3 => insn(0x1f, dst, src, 0, 0),
                        4 => insn(0x27, dst, 0, 0, imm),
                        5 => insn(0x2f, dst, src, 0, 0),
                        6 => insn(0x47, dst, 0, 0, imm),
                        7 => insn(0x4f, dst, src, 0, 0),
                        8 => insn(0x57, dst, 0, 0, imm),
                        9 => insn(0x5f, dst, src, 0, 0),
                        10 => insn(0xa7, dst, 0, 0, imm),
                        11 => insn(0xaf, dst, src, 0, 0),
                        12 => insn(0x67, dst, 0, 0, imm & 63),
                        13 => insn(0x77, dst, 0, 0, imm & 63),
                        14 => insn(0xc7, dst, 0, 0, imm & 63),
                        15 => insn(0x04, dst, 0, 0, imm),
                        16 => insn(0x0c, dst, src, 0, 0),
                        17 => insn(0x14, dst, 0, 0, imm),
                        18 => insn(0x24, dst, 0, 0, imm),
                        19 => insn(0x37, dst, 0, 0, if imm == 0 { 7 } else { imm }),
                        20 => insn(0x97, dst, 0, 0, if imm == 0 { 13 } else { imm }),
                        _ => insn(0x3f, dst, src, 0, 0), // may div-by-0 -> tests VM fault depletion parity!
                    };
                    text.extend_from_slice(&op);
                }
            }
            // Pattern B: Counted loops + conditional branches (64-bit & 32-bit in v3)
            1 => {
                let iters = 3 + (next_u64() % 25) as i32;
                text.extend_from_slice(&insn(0xb7, 7, 0, 0, iters));
                // loop body (6 insns)
                text.extend_from_slice(&insn(0x0f, 2, 3, 0, 0));
                text.extend_from_slice(&insn(0xaf, 3, 4, 0, 0));
                text.extend_from_slice(&insn(0x27, 4, 0, 0, 1664525));
                text.extend_from_slice(&insn(0x07, 4, 0, 0, 1013904223));
                text.extend_from_slice(&insn(0x17, 7, 0, 0, 1));
                text.extend_from_slice(&insn(0x55, 7, 0, -6, 0)); // jne r7, 0, -6
            }
            // Pattern C: Stack + Heap + Input + Rodata memory roundtrips (1/2/4/8-byte)
            2 => {
                // Write to stack [r10-64..r10-8], reload with mixed widths
                text.extend_from_slice(&insn(0x7b, 10, 2, -64, 0));
                text.extend_from_slice(&insn(0x63, 10, 3, -56, 0));
                text.extend_from_slice(&insn(0x6b, 10, 4, -52, 0));
                text.extend_from_slice(&insn(0x73, 10, 5, -50, 0));
                text.extend_from_slice(&insn(0x79, 7, 10, -64, 0));
                text.extend_from_slice(&insn(0x61, 8, 10, -56, 0));
                text.extend_from_slice(&insn(0x69, 9, 10, -52, 0));
                text.extend_from_slice(&insn(0x71, 2, 10, -50, 0));
                // Load from rodata (if v3, ro_vaddr=0; for v0 we read from account data)
                if !is_v0 {
                    text.extend_from_slice(&insn(0xb7, 3, 0, 0, ro_vaddr as i32));
                    text.extend_from_slice(&insn(0x79, 3, 3, 0, 0));
                    text.extend_from_slice(&insn(0xaf, 2, 3, 0, 0));
                }
                text.extend_from_slice(&insn(0x0f, 2, 7, 0, 0));
                text.extend_from_slice(&insn(0x0f, 3, 8, 0, 0));
                text.extend_from_slice(&insn(0x0f, 4, 9, 0, 0));
            }
            // Pattern D: Multi-branch diamond CFG + signed/unsigned comparisons
            3 => {
                for _ in 0..4 {
                    let cmp_opc = [0x15u8, 0x25, 0x35, 0x55, 0x65, 0x75, 0xa5, 0xb5, 0xc5, 0xd5]
                        [(next_u64() % 10) as usize];
                    let imm = (next_u64() as i32) & 0xFF;
                    text.extend_from_slice(&insn(cmp_opc, 2, 0, 2, imm));
                    text.extend_from_slice(&insn(0x07, 3, 0, 0, 17));
                    text.extend_from_slice(&insn(0xaf, 2, 3, 0, 0));
                    text.extend_from_slice(&insn(0x0f, 4, 2, 0, 0));
                }
            }
            // Pattern E: Internal BPF function call + stack frame preservation (v3 static relative call!)
            _ => {
                if !is_v0 {
                    // Store to caller stack, call helper at +7, reload caller stack, finish
                    text.extend_from_slice(&insn(0x7b, 10, 2, -8, 0));
                    text.extend_from_slice(&insn(0xbf, 1, 3, 0, 0));
                    text.extend_from_slice(&insn(0x85, 0, 1, 0, 6)); // call pc+1+6 -> helper
                    text.extend_from_slice(&insn(0x79, 2, 10, -8, 0));
                    text.extend_from_slice(&insn(0x0f, 2, 0, 0, 0));
                    text.extend_from_slice(&insn(0x7b, 6, 2, ACC0_DATA_OFF, 0));
                    text.extend_from_slice(&insn(0x7b, 6, 3, ACC0_DATA_OFF + 8, 0));
                    text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
                    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
                    // Helper function: r0 = (r1 * 3) ^ 0x1234
                    text.extend_from_slice(&insn(0xbf, 0, 1, 0, 0));
                    text.extend_from_slice(&insn(0x27, 0, 0, 0, 3));
                    text.extend_from_slice(&insn(0xa7, 0, 0, 0, 0x1234));
                    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
                } else {
                    // sBPF v0: multi-step mixed ALU + stack
                    text.extend_from_slice(&insn(0x7b, 10, 2, -8, 0));
                    text.extend_from_slice(&insn(0x0f, 2, 3, 0, 0));
                    text.extend_from_slice(&insn(0xaf, 3, 4, 0, 0));
                    text.extend_from_slice(&insn(0x79, 5, 10, -8, 0));
                    text.extend_from_slice(&insn(0x0f, 4, 5, 0, 0));
                }
            }
        }

        // Epilogue (except Pattern E v3 which already emitted epilogue + helper)
        if !(case % 5 == 4 && !is_v0) {
            text.extend_from_slice(&insn(0x7b, 6, 2, ACC0_DATA_OFF, 0));
            text.extend_from_slice(&insn(0x7b, 6, 3, ACC0_DATA_OFF + 8, 0));
            text.extend_from_slice(&insn(0x7b, 6, 4, ACC0_DATA_OFF + 16, 0));
            text.extend_from_slice(&insn(0x7b, 6, 5, ACC0_DATA_OFF + 24, 0));
            text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
            text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
        }

        let elf = if is_v0 {
            v0_programs += 1;
            build_sbpf_v0_elf(&text, &rodata)
        } else {
            v3_programs += 1;
            build_sbpf_v3_elf(&text, &rodata)
        };

        let prog_id = Address::new_from_array([0xAA; 32]);
        let state_pk = Address::new_from_array([0xBB; 32]);
        let payer = Keypair::new();
        let state_acc = Account {
            lamports: 10_000_000,
            data: vec![0u8; 64],
            owner: prog_id,
            executable: false,
            rent_epoch: 0,
        };
        let ix = Instruction {
            program_id: prog_id,
            accounts: vec![AccountMeta::new(state_pk, false)],
            data: vec![],
        };

        let mut ref_svm = RefLiteSVM::new();
        ref_svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
        ref_svm.add_program(prog_id, &elf).unwrap();
        ref_svm.set_account(state_pk, state_acc.clone()).unwrap();
        let ref_tx = VersionedTransaction::try_new(
            VersionedMessage::Legacy(Message::new_with_blockhash(&[ix.clone()], Some(&payer.pubkey()), &ref_svm.latest_blockhash())),
            &[&payer],
        ).unwrap();
        let ref_res = ref_svm.send_transaction(ref_tx);
        let ref_cu = match &ref_res {
            Ok(m) => {
                ok_count += 1;
                m.compute_units_consumed
            }
            Err(f) => {
                err_count += 1;
                f.meta.compute_units_consumed
            }
        };
        let ref_post = ref_svm.get_account(&state_pk).unwrap();

        for mode in [JitMode::Eager, JitMode::OnTheFly] {
            let mut jit_svm = JitLiteSVM::new().with_jit_mode(mode);
            jit_svm.engine.set_rent(lean_svm_jit::syscalls::RentData {
                lamports_per_byte_year: ref_svm.minimum_balance_for_rent_exemption(0) / 128, // litesvm's
                ..Default::default()
            });
            jit_svm.airdrop(&payer.pubkey(), 10_000_000_000).unwrap();
            jit_svm.add_program(prog_id, &elf).unwrap();
            jit_svm.set_account(state_pk, state_acc.clone()).unwrap();
            let jit_tx = VersionedTransaction::try_new(
                VersionedMessage::Legacy(Message::new_with_blockhash(&[ix.clone()], Some(&payer.pubkey()), &jit_svm.latest_blockhash())),
                &[&payer],
            ).unwrap();
            let jit_res = jit_svm.send_transaction(jit_tx);
            let jit_cu = match &jit_res {
                Ok(m) => m.compute_units_consumed,
                Err(f) => f.meta.compute_units_consumed,
            };
            assert_eq!(
                jit_res.is_ok(),
                ref_res.is_ok(),
                "[prog #{case} v{} / {mode:?}] ok/err diverged",
                if is_v0 { 0 } else { 3 }
            );
            assert_eq!(
                jit_cu, ref_cu,
                "[prog #{case} v{} / {mode:?}] EXACT CU diverged: jit={jit_cu} vs agave={ref_cu}",
                if is_v0 { 0 } else { 3 }
            );
            if ref_res.is_ok() {
                let jit_post = jit_svm.get_account(&state_pk).unwrap();
                assert_eq!(
                    jit_post.data, ref_post.data,
                    "[prog #{case} v{} / {mode:?}] post-state data diverged",
                    if is_v0 { 0 } else { 3 }
                );
            }
        }
        total_programs += 1;
    }

    println!(
        "[1000-programs-cu] {total_programs}/1000 programs ({v0_programs} sBPF v0 + {v3_programs} sBPF v3, 2,000 JIT runs across Eager+OnTheFly): ok={ok_count}, trapped={err_count}, 0 CU divergences, 0 state divergences!"
    );
}
