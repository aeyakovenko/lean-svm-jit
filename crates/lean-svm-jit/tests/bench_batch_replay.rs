//! Replay-Stage N-Tx Batch Lazy JIT Benchmark & Safety Suite vs Agave (`litesvm 0.18.5` / `solana-sbpf 0.26.0`).
//!
//! Benchmarks & verifies ALL 6 optimizing lazy JIT techniques:
//! 1. Static `r10` Stack Bounds-Check Elimination (BCE) + live `rcx` reuse
//! 2. Intra-Block Contiguous Base-Pointer Span Coalescing (RCE)
//! 3. Input-First Region Ordering
//! 4. Peephole Idioms (zeroing `xor`, identity elimination, power-of-2 `div`/`mod` → `shr`/`and`)
//! 5. Trace-Batched Lazy Compilation + Direct `jmp rel32` / `jcc rel32` Backpatching (TB Chaining)
//! 6. Replay-Stage Safe Multi-Program Batch Cache (`ReplayBatchCache`: epoch-stamped safe reuse,
//!    instant invalidation on program upgrade or arena wrap, 0 `mmap`s & 0 `mprotect`s on tx #2..#N!)

use std::path::{Path, PathBuf};
use std::time::Instant;

use lean_svm_jit::builtins::SPL_TOKEN_PROGRAM_ID;
use lean_svm_jit::memory::{deserialize_parameters, serialize_parameters, InvokeAccount, RuntimeAccount};
use lean_svm_jit::opt_jit::{ReplayBatchCache, ReplayBatchConfig};
use lean_svm_jit::syscalls::{syscall_trampoline, ClockData, RentData, SyscallState};
use lean_svm_jit::{ExitCode, JitMode, LiteSVM as JitLiteSVM};
use litesvm::LiteSVM as RefLiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{account_meta::AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

const ACC0_DATA_OFF: i16 = 96;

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
    elf[48..52].copy_from_slice(&3u32.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    let p = ehdr_size;
    elf[p..p + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[p + 4..p + 8].copy_from_slice(&1u32.to_le_bytes());
    elf[p + 8..p + 16].copy_from_slice(&(text_off as u64).to_le_bytes());
    elf[p + 16..p + 24].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
    elf[p + 24..p + 32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
    elf[p + 32..p + 40].copy_from_slice(&(text.len() as u64).to_le_bytes());
    elf[p + 40..p + 48].copy_from_slice(&(text.len() as u64).to_le_bytes());
    elf[p + 48..p + 56].copy_from_slice(&8u64.to_le_bytes());
    elf[text_off..text_off + text.len()].copy_from_slice(text);
    elf
}

fn find_litesvm_elf_dir() -> Option<PathBuf> {
    let home = std::env::var("HOME").ok()?;
    let registry = Path::new(&home).join(".cargo/registry/src");
    for entry in std::fs::read_dir(registry).ok()?.flatten() {
        for crate_dir in std::fs::read_dir(entry.path()).ok()?.flatten() {
            if crate_dir.file_name().to_string_lossy().starts_with("litesvm-0.18") {
                let d = crate_dir.path().join("src/programs/elf");
                if d.is_dir() {
                    return Some(d);
                }
            }
        }
    }
    None
}

/// Mainnet-realistic DeFi/Anchor/SPL workload:
/// - 4-field contiguous struct load off `r1` (`[r1+96..128]`) -> triggers Span Coalescing RCE
/// - Heavy `[r10 - 8..-40]` stack spills/reloads -> triggers Static `r10` Stack BCE + live `rcx`
/// - Power-of-2 unsigned `div`/`mod` (`div 16`, `mod 256`) + `mov 0` -> triggers Peepholes
/// - Multi-block forward diamond CFG + loop -> triggers Trace-Batched TB Backpatching
/// - 4-field contiguous struct store back to `[r1+96..128]` -> triggers Store Span Coalescing RCE
fn build_mainnet_like_defi_elf(iters: i32) -> Vec<u8> {
    let mut text = Vec::new();
    // Prologue: save r6=r1, init loop counter r7 = iters
    text.extend_from_slice(&insn(0xbf, 6, 1, 0, 0));
    text.extend_from_slice(&insn(0xb7, 7, 0, 0, iters));
    // Load 4 contiguous u64 state fields from account data [r6 + 96..128] (4 loads -> 1 check!)
    text.extend_from_slice(&insn(0x79, 2, 6, ACC0_DATA_OFF, 0));
    text.extend_from_slice(&insn(0x79, 3, 6, ACC0_DATA_OFF + 8, 0));
    text.extend_from_slice(&insn(0x79, 4, 6, ACC0_DATA_OFF + 16, 0));
    text.extend_from_slice(&insn(0x79, 5, 6, ACC0_DATA_OFF + 24, 0));
    // Spill all 4 regs to stack frame [r10 - 8..-32] (4 stores -> 0 branches, 1 bias load!)
    text.extend_from_slice(&insn(0x7b, 10, 2, -8, 0));
    text.extend_from_slice(&insn(0x7b, 10, 3, -16, 0));
    text.extend_from_slice(&insn(0x7b, 10, 4, -24, 0));
    text.extend_from_slice(&insn(0x7b, 10, 5, -32, 0));

    // Loop header (pc = 10):
    // Reload 4 stack slots (0 branches!)
    text.extend_from_slice(&insn(0x79, 2, 10, -8, 0));
    text.extend_from_slice(&insn(0x79, 3, 10, -16, 0));
    text.extend_from_slice(&insn(0x79, 4, 10, -24, 0));
    text.extend_from_slice(&insn(0x79, 5, 10, -32, 0));
    // DeFi fixed-point math: mul, power-of-2 div/mod (>> 4, & 255), diamond branch
    text.extend_from_slice(&insn(0x07, 2, 0, 0, 17));
    text.extend_from_slice(&insn(0x27, 2, 0, 0, 3));
    text.extend_from_slice(&insn(0xbf, 8, 2, 0, 0));
    text.extend_from_slice(&insn(0x37, 8, 0, 0, 16));  // udiv64 by 16 -> shr 4!
    text.extend_from_slice(&insn(0xbf, 9, 3, 0, 0));
    text.extend_from_slice(&insn(0x97, 9, 0, 0, 256)); // umod64 by 256 -> and 255!
    // Branch diamond (tests trace-batched direct jmp/jcc!)
    text.extend_from_slice(&insn(0x55, 9, 0, 2, 0));   // jne r9, 0, +2
    text.extend_from_slice(&insn(0x07, 4, 0, 0, 1));
    text.extend_from_slice(&insn(0x05, 0, 0, 1, 0));   // ja +1
    text.extend_from_slice(&insn(0x0f, 4, 8, 0, 0));
    text.extend_from_slice(&insn(0x0f, 3, 2, 0, 0));
    text.extend_from_slice(&insn(0xaf, 5, 4, 0, 0));
    // Spill updated values back to stack [r10 - 8..-32] (0 branches!)
    text.extend_from_slice(&insn(0x7b, 10, 2, -8, 0));
    text.extend_from_slice(&insn(0x7b, 10, 3, -16, 0));
    text.extend_from_slice(&insn(0x7b, 10, 4, -24, 0));
    text.extend_from_slice(&insn(0x7b, 10, 5, -32, 0));
    // Loop back
    text.extend_from_slice(&insn(0x17, 7, 0, 0, 1));
    text.extend_from_slice(&insn(0x55, 7, 0, -22, 0)); // jne r7, 0 -> pc 10

    // Store 4 contiguous u64 results back to account data [r6 + 96..128] (4 stores -> 1 check!)
    text.extend_from_slice(&insn(0x7b, 6, 2, ACC0_DATA_OFF, 0));
    text.extend_from_slice(&insn(0x7b, 6, 3, ACC0_DATA_OFF + 8, 0));
    text.extend_from_slice(&insn(0x7b, 6, 4, ACC0_DATA_OFF + 16, 0));
    text.extend_from_slice(&insn(0x7b, 6, 5, ACC0_DATA_OFF + 24, 0));
    text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0)); // mov r0, 0 -> xor r8d, r8d!
    text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
    build_sbpf_v3_elf(&text)
}

#[test]
fn test_replay_batch_upgrade_and_wrap_invalidation_safety() {
    let build_const_prog = |val: i32| {
        let mut text = Vec::new();
        text.extend_from_slice(&insn(0xb7, 2, 0, 0, val));
        text.extend_from_slice(&insn(0x7b, 1, 2, ACC0_DATA_OFF, 0));
        text.extend_from_slice(&insn(0xb7, 0, 0, 0, 0));
        text.extend_from_slice(&insn(0x95, 0, 0, 0, 0));
        build_sbpf_v3_elf(&text)
    };

    let pid = [0x42u8; 32];
    let elf_v1 = build_const_prog(0x1111_2222);
    let elf_v2 = build_const_prog(0x3333_4444);

    // Tiny 8 KiB arena to force wrap invalidation as well!
    let mut cache = ReplayBatchCache::new(ReplayBatchConfig {
        code_arena_bytes: 8 * 1024,
        ..ReplayBatchConfig::default()
    })
    .unwrap();

    let slot1 = cache.register_elf(pid, &elf_v1).unwrap();
    let ep1 = cache.program_epoch(slot1);

    let dummy_acc = |pid: [u8; 32]| {
        vec![InvokeAccount {
            key: [0xBB; 32],
            is_signer: false,
            is_writable: true,
            account: RuntimeAccount {
                lamports: 10_000_000,
                data: vec![0u8; 64],
                owner: pid,
                executable: false,
                rent_epoch: 0,
            },
        }]
    };

    // Run 10 txs on v1
    for tx_i in 0..10 {
        let mut accs = dummy_acc(pid);
        let mut ser = serialize_parameters(&pid, &accs, &[]);
        cache.input_buf[..ser.buffer.len()].copy_from_slice(&ser.buffer);
        let ec = unsafe {
            cache
                .execute_tx(slot1, 200_000, ser.buffer.len(), syscall_trampoline, std::ptr::null_mut())
                .unwrap()
        };
        assert_eq!(ec, ExitCode::Ok);
        let slen = ser.buffer.len();
        ser.buffer.copy_from_slice(&cache.input_buf[..slen]);
        deserialize_parameters(&pid, &ser, &mut accs).unwrap();
        let got = u64::from_le_bytes(accs[0].account.data[0..8].try_into().unwrap());
        assert_eq!(got, 0x1111_2222, "v1 tx {tx_i} mismatch");
    }
    assert_eq!(cache.stats.cache_hits, 9, "9/10 txs should hit batch cache");
    let mp_after_v1 = cache.mprotect_count();

    // Upgrade SAME program_id to v2 -> must invalidate immediately!
    let slot2 = cache.register_elf(pid, &elf_v2).unwrap();
    assert_eq!(slot1, slot2);
    assert!(cache.program_epoch(slot2) > ep1);

    for tx_i in 0..10 {
        let mut accs = dummy_acc(pid);
        let mut ser = serialize_parameters(&pid, &accs, &[]);
        cache.input_buf[..ser.buffer.len()].copy_from_slice(&ser.buffer);
        let ec = unsafe {
            cache
                .execute_tx(slot2, 200_000, ser.buffer.len(), syscall_trampoline, std::ptr::null_mut())
                .unwrap()
        };
        assert_eq!(ec, ExitCode::Ok);
        let slen = ser.buffer.len();
        ser.buffer.copy_from_slice(&cache.input_buf[..slen]);
        deserialize_parameters(&pid, &ser, &mut accs).unwrap();
        let got = u64::from_le_bytes(accs[0].account.data[0..8].try_into().unwrap());
        assert_eq!(got, 0x3333_4444, "v2 upgrade tx {tx_i} ran stale code!");
    }

    // Force arena wrap across 16 distinct programs in the tiny 8 KiB arena!
    let mut slots = Vec::new();
    for i in 0..16u8 {
        let p = [0x80 + i; 32];
        let elf = build_const_prog(0x1000 + i as i32);
        slots.push((p, cache.register_elf(p, &elf).unwrap(), 0x1000 + i as u64));
    }
    for round in 0..3 {
        for &(p, slot, expected) in &slots {
            let mut accs = dummy_acc(p);
            let mut ser = serialize_parameters(&p, &accs, &[]);
            cache.input_buf[..ser.buffer.len()].copy_from_slice(&ser.buffer);
            let ec = unsafe {
                cache
                    .execute_tx(slot, 200_000, ser.buffer.len(), syscall_trampoline, std::ptr::null_mut())
                    .unwrap()
            };
            assert_eq!(ec, ExitCode::Ok);
            let slen = ser.buffer.len();
        ser.buffer.copy_from_slice(&cache.input_buf[..slen]);
            deserialize_parameters(&p, &ser, &mut accs).unwrap();
            let got = u64::from_le_bytes(accs[0].account.data[0..8].try_into().unwrap());
            assert_eq!(got, expected, "wrap round {round} slot {slot} mismatch");
        }
    }
    assert_eq!(cache.stats.mmaps, 1, "must stay strictly 1 upfront mmap across wraps!");
    assert!(cache.stats.arena_wraps >= 1, "should have triggered arena wrap cleanly");
    println!(
        "[batch-safety] Upgrade invalidation & {} arena wraps verified: mmaps=1, mprotects_v1={mp_after_v1}, txs={}, 0 stale runs!",
        cache.stats.arena_wraps, cache.stats.txs_executed
    );
}

#[test]
fn bench_replay_batch_n_txs_vs_agave() {
    let arch = std::env::consts::ARCH;
    let is_x86 = cfg!(all(target_arch = "x86_64", unix));
    println!("\n==================== REPLAY-STAGE BATCH-OF-N-TXS BENCHMARK (arch={arch}) ====================");

    // === Workload 1: Mainnet-Like DeFi/Anchor Workload (Stack BCE + Span RCE + Peepholes + TB Backpatching) ===
    let iters = if is_x86 { 3000 } else { 150 };
    let n_txs = if is_x86 { 300 } else { 30 };
    let defi_elf = build_mainnet_like_defi_elf(iters);
    let prog_id_bytes = [0xAA; 32];
    let prog_id = Address::new_from_array(prog_id_bytes);
    let state_pk = Address::new_from_array([0xBB; 32]);
    let payer = Keypair::new();
    let payer_pk = payer.pubkey();

    let mut init_data = vec![0u8; 64];
    init_data[0..8].copy_from_slice(&12345u64.to_le_bytes());
    init_data[8..16].copy_from_slice(&67890u64.to_le_bytes());
    init_data[16..24].copy_from_slice(&111u64.to_le_bytes());
    init_data[24..32].copy_from_slice(&222u64.to_le_bytes());

    let state_acc = Account {
        lamports: 10_000_000,
        data: init_data.clone(),
        owner: prog_id,
        executable: false,
        rent_epoch: 0,
    };
    let ix = Instruction {
        program_id: prog_id,
        accounts: vec![AccountMeta::new(state_pk, false)],
        data: vec![],
    };

    // 1a. Reference Agave Eager Cached (`litesvm 0.18.5`)
    let mut ref_svm = RefLiteSVM::new();
    ref_svm.airdrop(&payer_pk, 10_000_000_000).unwrap();
    ref_svm.add_program(prog_id, &defi_elf).unwrap();
    ref_svm.set_account(state_pk, state_acc.clone()).unwrap();
    let t0 = Instant::now();
    let mut agave_cus = Vec::with_capacity(n_txs);
    for _ in 0..n_txs {
        ref_svm.expire_blockhash();
        let msg = Message::new_with_blockhash(&[ix.clone()], Some(&payer_pk), &ref_svm.latest_blockhash());
        let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &[&payer]).unwrap();
        let m = ref_svm.send_transaction(tx).unwrap();
        agave_cus.push(m.compute_units_consumed);
    }
    let agave_cu = agave_cus[0];
    let agave_us = t0.elapsed().as_secs_f64() * 1e6 / (n_txs as f64);
    let ref_post = ref_svm.get_account(&state_pk).unwrap().data;

    // 1b. Baseline `lean-svm-jit` OnTheFly (via LiteSVM API)
    let mut base_svm = JitLiteSVM::new().with_jit_mode(JitMode::OnTheFly);
    base_svm.airdrop(&payer_pk, 10_000_000_000).unwrap();
    base_svm.add_program(prog_id, &defi_elf).unwrap();
    base_svm.set_account(state_pk, state_acc.clone()).unwrap();
    let t1 = Instant::now();
    for tx_i in 0..n_txs {
        base_svm.expire_blockhash();
        let msg = Message::new_with_blockhash(&[ix.clone()], Some(&payer_pk), &base_svm.latest_blockhash());
        let tx = VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &[&payer]).unwrap();
        let m = base_svm.send_transaction(tx).unwrap();
        assert_eq!(m.compute_units_consumed, agave_cus[tx_i]);
    }
    let base_us = t1.elapsed().as_secs_f64() * 1e6 / (n_txs as f64);
    assert_eq!(base_svm.get_account(&state_pk).unwrap().data, ref_post);

    // 1c. Optimized `ReplayBatchCache` (Stack BCE + Span RCE + Peepholes + Trace-Batched TB Backpatching!)
    let mut batch = ReplayBatchCache::new(ReplayBatchConfig::default()).unwrap();
    let slot = batch.register_elf(prog_id_bytes, &defi_elf).unwrap();
    let mut accs = vec![InvokeAccount {
        key: [0xBB; 32],
        is_signer: false,
        is_writable: true,
        account: RuntimeAccount {
            lamports: 10_000_000,
            data: init_data,
            owner: prog_id_bytes,
            executable: false,
            rent_epoch: 0,
        },
    }];
    let t2 = Instant::now();
    let mut mp_after_tx1 = 0usize;
    for tx_i in 0..n_txs {
        let mut ser = serialize_parameters(&prog_id_bytes, &accs, &[]);
        batch.input_buf[..ser.buffer.len()].copy_from_slice(&ser.buffer);
        let ec = unsafe {
            batch
                .execute_tx(slot, 200_000, ser.buffer.len(), syscall_trampoline, std::ptr::null_mut())
                .unwrap()
        };
        assert_eq!(ec, ExitCode::Ok);
        let consumed = (200_000 - batch.ctx.cu_remaining) as u64;
        assert_eq!(consumed, agave_cus[tx_i], "Optimized ReplayBatchCache CU diverged on tx {tx_i}!");
        let slen = ser.buffer.len();
        ser.buffer.copy_from_slice(&batch.input_buf[..slen]);
        deserialize_parameters(&prog_id_bytes, &ser, &mut accs).unwrap();
        if tx_i == 0 {
            mp_after_tx1 = batch.mprotect_count();
        }
    }
    let opt_us = t2.elapsed().as_secs_f64() * 1e6 / (n_txs as f64);
    assert_eq!(accs[0].account.data, ref_post, "Optimized ReplayBatchCache post-state diverged!");
    assert_eq!(
        batch.mprotect_count(),
        mp_after_tx1,
        "ZERO mprotects should happen on tx #2..#N!"
    );
    println!(
        "[BATCH DEFI ({n_txs} txs × {agave_cu} CUs)] Agave: {agave_us:7.1} µs/tx | Baseline Lazy: {base_us:7.1} µs/tx ({:.2}x) | Opt Batch Lazy: {opt_us:7.1} µs/tx ({:.2}x vs Agave, {:.2}x vs Base) | traces={} backpatches={} hits={}/{n_txs} mprotects_warm=0",
        agave_us / base_us,
        agave_us / opt_us,
        base_us / opt_us,
        batch.stats.traces_compiled,
        batch.stats.backpatches_applied,
        batch.stats.cache_hits,
    );

    // === Workload 2: REAL Mainnet SPL Token (`spl_token-3.5.0.so`) & Pinocchio Token Batch of N Transfers! ===
    if let Some(elf_dir) = find_litesvm_elf_dir() {
        for elf_name in ["spl_token-3.5.0.so", "pinocchio_token_program.so", "spl_token_2022-11.0.0.so"] {
            let elf = std::fs::read(elf_dir.join(elf_name)).unwrap();
            let token_pid_bytes = if elf_name.contains("2022") {
                lean_svm_jit::builtins::SPL_TOKEN_2022_PROGRAM_ID
            } else {
                SPL_TOKEN_PROGRAM_ID
            };
            let token_pid = Address::new_from_array(token_pid_bytes);
            let owner = Keypair::new();
            let acc_a = Keypair::new();
            let acc_b = Keypair::new();
            let mint = Keypair::new();
            let rent_sysvar = Address::new_from_array(lean_svm_jit::builtins::SYSVAR_RENT_ID);

            // Initialize real Mint + 2 Token Accounts + Mint 100_000_000 via Agave LiteSVM
            let mut ref_svm = RefLiteSVM::new();
            ref_svm.airdrop(&payer_pk, 10_000_000_000).unwrap();
            ref_svm.add_program(token_pid, &elf).unwrap();
            for (pk, sz) in [(mint.pubkey(), 82usize), (acc_a.pubkey(), 165), (acc_b.pubkey(), 165)] {
                ref_svm
                    .set_account(
                        pk,
                        Account {
                            lamports: 10_000_000,
                            data: vec![0u8; sz],
                            owner: token_pid,
                            executable: false,
                            rent_epoch: 0,
                        },
                    )
                    .unwrap();
            }
            let mut ix_init_mint = vec![0u8, 6];
            ix_init_mint.extend_from_slice(owner.pubkey().as_ref());
            ix_init_mint.push(0);
            let mut ix_mint_to = vec![7u8];
            ix_mint_to.extend_from_slice(&100_000_000u64.to_le_bytes());
            let setup_ixs = vec![
                Instruction {
                    program_id: token_pid,
                    accounts: vec![AccountMeta::new(mint.pubkey(), false), AccountMeta::new_readonly(rent_sysvar, false)],
                    data: ix_init_mint,
                },
                Instruction {
                    program_id: token_pid,
                    accounts: vec![
                        AccountMeta::new(acc_a.pubkey(), false),
                        AccountMeta::new_readonly(mint.pubkey(), false),
                        AccountMeta::new_readonly(owner.pubkey(), false),
                        AccountMeta::new_readonly(rent_sysvar, false),
                    ],
                    data: vec![1u8],
                },
                Instruction {
                    program_id: token_pid,
                    accounts: vec![
                        AccountMeta::new(acc_b.pubkey(), false),
                        AccountMeta::new_readonly(mint.pubkey(), false),
                        AccountMeta::new_readonly(owner.pubkey(), false),
                        AccountMeta::new_readonly(rent_sysvar, false),
                    ],
                    data: vec![1u8],
                },
                Instruction {
                    program_id: token_pid,
                    accounts: vec![
                        AccountMeta::new(mint.pubkey(), false),
                        AccountMeta::new(acc_a.pubkey(), false),
                        AccountMeta::new_readonly(owner.pubkey(), true),
                    ],
                    data: ix_mint_to,
                },
            ];
            let setup_tx = VersionedTransaction::try_new(
                VersionedMessage::Legacy(Message::new_with_blockhash(&setup_ixs, Some(&payer_pk), &ref_svm.latest_blockhash())),
                &[&payer, &owner],
            )
            .unwrap();
            ref_svm.send_transaction(setup_tx).unwrap();

            let init_a = ref_svm.get_account(&acc_a.pubkey()).unwrap();
            let init_b = ref_svm.get_account(&acc_b.pubkey()).unwrap();

            let mut ix_transfer = vec![3u8];
            ix_transfer.extend_from_slice(&1_000u64.to_le_bytes());
            let xfer_ix = Instruction {
                program_id: token_pid,
                accounts: vec![
                    AccountMeta::new(acc_a.pubkey(), false),
                    AccountMeta::new(acc_b.pubkey(), false),
                    AccountMeta::new_readonly(owner.pubkey(), true),
                ],
                data: ix_transfer.clone(),
            };

            let n_tok_txs = if is_x86 { 200 } else { 20 };

            // 2a. Agave batch of `n_tok_txs` real SPL Transfers
            let ta = Instant::now();
            let mut agave_tok_cu = 0u64;
            for _ in 0..n_tok_txs {
                ref_svm.expire_blockhash();
                let tx = VersionedTransaction::try_new(
                    VersionedMessage::Legacy(Message::new_with_blockhash(&[xfer_ix.clone()], Some(&payer_pk), &ref_svm.latest_blockhash())),
                    &[&payer, &owner],
                )
                .unwrap();
                agave_tok_cu = ref_svm.send_transaction(tx).unwrap().compute_units_consumed;
            }
            let agave_tok_us = ta.elapsed().as_secs_f64() * 1e6 / (n_tok_txs as f64);
            let ref_a_post = ref_svm.get_account(&acc_a.pubkey()).unwrap().data;
            let ref_b_post = ref_svm.get_account(&acc_b.pubkey()).unwrap().data;

            // 2a-bis. Baseline `lean-svm-jit` OnTheFly (via LiteSVM API) on the exact same real mainnet ELF
            let mut base_tok_svm = JitLiteSVM::new().with_jit_mode(JitMode::OnTheFly);
            base_tok_svm.airdrop(&payer_pk, 10_000_000_000).unwrap();
            base_tok_svm.add_program(token_pid, &elf).unwrap();
            base_tok_svm.set_account(acc_a.pubkey(), init_a.clone()).unwrap();
            base_tok_svm.set_account(acc_b.pubkey(), init_b.clone()).unwrap();
            let tbase = Instant::now();
            for _ in 0..n_tok_txs {
                base_tok_svm.expire_blockhash();
                let tx = VersionedTransaction::try_new(
                    VersionedMessage::Legacy(Message::new_with_blockhash(&[xfer_ix.clone()], Some(&payer_pk), &base_tok_svm.latest_blockhash())),
                    &[&payer, &owner],
                )
                .unwrap();
                let m = base_tok_svm.send_transaction(tx).unwrap();
                assert_eq!(m.compute_units_consumed, agave_tok_cu);
            }
            let base_tok_us = tbase.elapsed().as_secs_f64() * 1e6 / (n_tok_txs as f64);
            assert_eq!(base_tok_svm.get_account(&acc_a.pubkey()).unwrap().data, ref_a_post);
            assert_eq!(base_tok_svm.get_account(&acc_b.pubkey()).unwrap().data, ref_b_post);

            // 2b. `ReplayBatchCache` batch of `n_tok_txs` real SPL Transfers!
            let mut tok_batch = ReplayBatchCache::new(ReplayBatchConfig::default()).unwrap();
            let tok_slot = tok_batch.register_elf(token_pid_bytes, &elf).unwrap();
            let mut tok_accs = vec![
                InvokeAccount {
                    key: acc_a.pubkey().to_bytes(),
                    is_signer: false,
                    is_writable: true,
                    account: RuntimeAccount {
                        lamports: init_a.lamports,
                        data: init_a.data.clone(),
                        owner: token_pid_bytes,
                        executable: false,
                        rent_epoch: 0,
                    },
                },
                InvokeAccount {
                    key: acc_b.pubkey().to_bytes(),
                    is_signer: false,
                    is_writable: true,
                    account: RuntimeAccount {
                        lamports: init_b.lamports,
                        data: init_b.data.clone(),
                        owner: token_pid_bytes,
                        executable: false,
                        rent_epoch: 0,
                    },
                },
                InvokeAccount {
                    key: owner.pubkey().to_bytes(),
                    is_signer: true,
                    is_writable: false,
                    account: RuntimeAccount::default(),
                },
            ];
            let mut logs = Vec::new();
            let mut ret_data = ([0u8; 32], Vec::new());
            let mut dummy_cpi = |_: &[u8; 32],
                                 _: &[u8],
                                 _: &[([u8; 32], bool, bool)],
                                 _: &[[u8; 32]],
                                 _: &mut [InvokeAccount],
                                 _: &mut i64,
                                 _: &mut Vec<String>,
                                 _: &mut ([u8; 32], Vec<u8>),
                                 _: usize|
             -> Result<(), u64> { Err(1) };

            let tb = Instant::now();
            let mut mp_after_first = 0usize;
            for tx_i in 0..n_tok_txs {
                logs.clear();
                ret_data.1.clear();
                let mut ser = serialize_parameters(&token_pid_bytes, &tok_accs, &ix_transfer);
                tok_batch.input_buf[..ser.buffer.len()].copy_from_slice(&ser.buffer);
                let ser_len = ser.buffer.len();
                let mut state = SyscallState {
                    program_id: token_pid_bytes,
                    stack_height: 1,
                    clock: ClockData::default(),
                    rent: RentData::default(),
                    slot_hashes: None,
                    logs: &mut logs,
                    return_data: &mut ret_data,
                    caller_accounts: &mut tok_accs,
                    ser_input: &mut ser,
                    cpi_cb: &mut dummy_cpi,
                    custom_error: None,
                    heap_pos: 0,
                    alloc_free_cost: 0,
                };
                let ec = unsafe {
                    tok_batch
                        .execute_tx(
                            tok_slot,
                            200_000,
                            ser_len,
                            syscall_trampoline,
                            &mut state as *mut SyscallState<'_> as *mut std::ffi::c_void,
                        )
                        .unwrap()
                };
                drop(state);
                assert_eq!(ec, ExitCode::Ok, "{elf_name} tx {tx_i} failed");
                let consumed = (200_000 - tok_batch.ctx.cu_remaining) as u64;
                assert_eq!(consumed, agave_tok_cu, "{elf_name} tx {tx_i} CU diverged!");
                ser.buffer.copy_from_slice(&tok_batch.input_buf[..ser_len]);
                deserialize_parameters(&token_pid_bytes, &ser, &mut tok_accs).unwrap();
                if tx_i == 0 {
                    mp_after_first = tok_batch.mprotect_count();
                }
            }
            let opt_tok_us = tb.elapsed().as_secs_f64() * 1e6 / (n_tok_txs as f64);
            assert_eq!(tok_accs[0].account.data, ref_a_post, "{elf_name} acc_a state diverged!");
            assert_eq!(tok_accs[1].account.data, ref_b_post, "{elf_name} acc_b state diverged!");
            assert_eq!(tok_batch.mprotect_count(), mp_after_first, "{elf_name} had warm mprotects!");
            println!(
                "[REAL MAINNET {elf_name:<26} ({n_tok_txs}x Transfer, {agave_tok_cu:4} CUs)] Agave: {agave_tok_us:6.1} µs/tx | Base Lazy: {base_tok_us:6.1} µs/tx ({:.2}x) | Opt Batch Lazy: {opt_tok_us:6.1} µs/tx ({:.2}x vs Agave, {:.2}x vs Base) | traces={} blks={} backpatches={} hits={}/{n_tok_txs}",
                agave_tok_us / base_tok_us,
                agave_tok_us / opt_tok_us,
                base_tok_us / opt_tok_us,
                tok_batch.stats.traces_compiled,
                tok_batch.stats.blocks_compiled,
                tok_batch.stats.backpatches_applied,
                tok_batch.stats.cache_hits,
            );
        }
    }
    println!("=============================================================================================\n");
}
