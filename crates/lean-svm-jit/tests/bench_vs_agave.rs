//! Head-to-head benchmark suite comparing `lean-svm-jit` (Eager, Lazy On-the-Fly Cached,
//! and Lazy On-the-Fly Uncached / zero global program cache) against Agave's production JIT
//! (`litesvm = "0.18.5"` / `solana-sbpf 0.26.0`).
//!
//! On `x86_64` Linux (e.g. GitHub Actions `ubuntu-latest`), BOTH `litesvm` (`solana-sbpf`)
//! AND `lean-svm-jit` compile and execute real native x86-64 machine code on hardware!
//!
//! Every benchmark asserts bit-for-bit identical post-state account data against Agave before
//! reporting timings.

use std::time::Instant;

use lean_svm_jit::{JitMode, LiteSVM as JitLiteSVM};
use litesvm::LiteSVM as AgaveLiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{account_meta::AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{Message, VersionedMessage};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;

/// Build a valid strict sBPF v3 ELF64 `.so` (SIMD-0189) accepted by BOTH Agave and `lean-svm-jit`.
fn build_sbpf_v3_elf(text: &[u8]) -> Vec<u8> {
    assert_eq!(text.len() % 8, 0);
    let ehdr_size = 64usize;
    let phdr_size = 56usize;
    let text_off = ehdr_size + phdr_size;
    let mut elf = vec![0u8; text_off + text.len()];

    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2; // ELFCLASS64
    elf[5] = 1; // ELFDATA2LSB
    elf[6] = 1; // EV_CURRENT
    elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    elf[18..20].copy_from_slice(&247u16.to_le_bytes()); // EM_BPF
    elf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    elf[24..32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes()); // e_entry
    elf[32..40].copy_from_slice(&(ehdr_size as u64).to_le_bytes()); // e_phoff
    elf[48..52].copy_from_slice(&3u32.to_le_bytes()); // e_flags = SBPFv3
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

    elf[text_off..].copy_from_slice(text);
    elf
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

/// 1. Large 100 KB (12,500-slot, 100-handler) multi-handler program.
///    Entry dispatches straight to handler 0 (writes result into account data at [r1 + 96])
///    while 99 cold handlers (~124 instructions each) sit untouched in `.text`.
fn make_large_cold_elf() -> Vec<u8> {
    let mut code: Vec<[u8; 8]> = Vec::with_capacity(12_500);
    // Entry (pc=0..3): read ix tag (or just compute & write state[0..8]), exit
    // Account 0 data starts at r1 + 96 (8 num_accs + 1 dup + 1 signer + 1 writable + 1 exec
    // + 4 pad + 32 pubkey + 32 owner + 8 lamports + 8 data_len = 96).
    code.push(insn(0xb7, 2, 0, 0, 0)); // mov64 r2, 0
    code.push(insn(0x15, 2, 0, 1, 0)); // jeq r2, 0, +1 (jump over cold trampoline to handler 0)
    code.push(insn(0x05, 0, 0, 10, 0)); // ja +10 (cold)
    // Handler 0 (pc=3..8): small computation + write [r1+96] + exit
    code.push(insn(0xb7, 3, 0, 0, 12345)); // mov64 r3, 12345
    code.push(insn(0x07, 3, 0, 0, 54321)); // add64 r3, 54321
    code.push(insn(0x7b, 1, 3, 96, 0)); // stxdw [r1+96], r3
    code.push(insn(0xb7, 0, 0, 0, 0)); // mov64 r0, 0
    code.push(insn(0x95, 0, 0, 0, 0)); // exit

    // 99 cold handlers (~125 insns each = ~12,492 insns -> total ~100 KB `.text`)
    for h in 0..99 {
        code.push(insn(0xb7, 2, 0, 0, h + 1));
        for k in 0..40 {
            code.push(insn(0x07, 2, 0, 0, k + 1)); // add64
            code.push(insn(0xa7, 2, 0, 0, (k * 7) ^ h)); // xor64
            code.push(insn(0x15, 2, 0, 1, -1)); // jeq r2, -1, +1 (creates realistic basic blocks!)
        }
        code.push(insn(0x7b, 1, 2, 96, 0));
        code.push(insn(0xb7, 0, 0, 0, 0));
        code.push(insn(0x95, 0, 0, 0, 0));
    }
    let text: Vec<u8> = code.into_iter().flatten().collect();
    build_sbpf_v3_elf(&text)
}

/// 2. Hot tight ALU + branch loop: `iters` iterations of 64-bit arithmetic/xor/shift (self-loop).
///    5 insns/iter -> 30,000 iters = 150,000 CUs!
fn make_hot_alu_loop_elf(iters: i32) -> Vec<u8> {
    let code: &[[u8; 8]] = &[
        insn(0xb7, 2, 0, 0, iters), // mov64 r2, iters
        insn(0xb7, 3, 0, 0, 1),     // mov64 r3, 1 (accumulator)
        // Loop header (pc=2):
        insn(0x07, 3, 0, 0, 17),    // add64 r3, 17
        insn(0xaf, 3, 2, 0, 0),     // xor64 r3, r2
        insn(0x67, 3, 0, 0, 1),     // lsh64 r3, 1
        insn(0x07, 2, 0, 0, -1),    // add64 r2, -1
        insn(0x55, 2, 0, -5, 0),    // jne r2, 0, -5 (back to pc=2!)
        // Store result into account 0 data[0..8] and exit
        insn(0x7b, 1, 3, 96, 0),    // stxdw [r1 + 96], r3
        insn(0xb7, 0, 0, 0, 0),     // mov64 r0, 0
        insn(0x95, 0, 0, 0, 0),     // exit
    ];
    let text: Vec<u8> = code.iter().copied().flatten().collect();
    build_sbpf_v3_elf(&text)
}

/// 3. Multi-block branching + internal function call loop:
///    Every iteration executes 4 distinct basic blocks (`loop_hdr -> even/odd branch -> call helper -> merge -> loop_hdr`)
///    so this strictly stresses cross-block native chaining + `callImm`/`exit` frame chaining!
///    ~15 insns/iter -> 8,000 iters = ~120,000 CUs!
fn make_multiblock_call_loop_elf(iters: i32) -> Vec<u8> {
    let code: &[[u8; 8]] = &[
        // pc=0: setup
        insn(0xb7, 6, 0, 0, iters), // mov64 r6, iters (callee-saved!)
        insn(0xb7, 7, 0, 0, 42),    // mov64 r7, 42    (callee-saved acc!)
        insn(0xbf, 8, 1, 0, 0),     // mov64 r8, r1    (save input ptr!)
        // pc=3: loop_hdr (block A)
        insn(0x45, 6, 0, 2, 1),     // jset r6, 1, +2 (if odd -> pc=6)
        // pc=4: even branch (block B1)
        insn(0x07, 7, 0, 0, 13),    // add64 r7, 13
        insn(0x05, 0, 0, 1, 0),     // ja +1 (to pc=7)
        // pc=6: odd branch (block B2)
        insn(0xa7, 7, 0, 0, 0x55AA), // xor64 r7, 0x55AA
        // pc=7: call helper(r7, r6) (block C)
        insn(0xbf, 1, 7, 0, 0),     // mov64 r1, r7
        insn(0xbf, 2, 6, 0, 0),     // mov64 r2, r6
        insn(0x85, 0, 1, 0, 6),     // call +6 (src=1 in sBPF v3; pc = 9 + 1 + 6 = 16 -> helper!)
        // pc=10: merge & loop back (block D)
        insn(0xbf, 7, 0, 0, 0),     // mov64 r7, r0
        insn(0x07, 6, 0, 0, -1),    // add64 r6, -1
        insn(0x55, 6, 0, -10, 0),   // jne r6, 0, -10 (pc = 12 + 1 - 10 = 3 -> loop_hdr!)
        // pc=13: finish
        insn(0x7b, 8, 7, 96, 0),    // stxdw [r8 + 96], r7
        insn(0xb7, 0, 0, 0, 0),     // mov64 r0, 0
        insn(0x95, 0, 0, 0, 0),     // exit
        // pc=16: helper(r1, r2) -> ((r1 * 3) + r2) ^ 7 (block E)
        insn(0xbf, 0, 1, 0, 0),     // mov64 r0, r1
        insn(0x36, 0, 0, 0, 3),     // lmul64 r0, 3 (sBPF v3 PQR opcode 0x36)
        insn(0x0f, 0, 2, 0, 0),     // add64 r0, r2
        insn(0xa7, 0, 0, 0, 7),     // xor64 r0, 7
        insn(0x95, 0, 0, 0, 0),     // exit (nested return to pc=10!)
    ];
    let text: Vec<u8> = code.iter().copied().flatten().collect();
    build_sbpf_v3_elf(&text)
}

/// 4. Hot stack + account input memory load/store loop (10,000 iters ≈ 100,000 CUs).
fn make_hot_mem_loop_elf(iters: i32) -> Vec<u8> {
    let code: &[[u8; 8]] = &[
        insn(0xb7, 2, 0, 0, iters), // mov64 r2, iters
        insn(0xb7, 3, 0, 0, 7),     // mov64 r3, 7
        insn(0x7b, 10, 3, -8, 0),   // stxdw [r10 - 8], r3 (init stack slot)
        insn(0x7b, 1, 3, 96, 0),    // stxdw [r1 + 96], r3 (init account slot)
        // Loop header (pc=4):
        insn(0x79, 3, 10, -8, 0),   // ldxdw r3, [r10 - 8] (stack read)
        insn(0x79, 4, 1, 96, 0),    // ldxdw r4, [r1 + 96] (input read)
        insn(0x0f, 3, 4, 0, 0),     // add64 r3, r4
        insn(0x07, 3, 0, 0, 1),     // add64 r3, 1
        insn(0x7b, 10, 3, -8, 0),   // stxdw [r10 - 8], r3 (stack write)
        insn(0x7b, 1, 3, 96, 0),    // stxdw [r1 + 96], r3 (input write)
        insn(0x07, 2, 0, 0, -1),    // add64 r2, -1
        insn(0x55, 2, 0, -8, 0),    // jne r2, 0, -8 (back to pc=4!)
        insn(0xb7, 0, 0, 0, 0),     // mov64 r0, 0
        insn(0x95, 0, 0, 0, 0),     // exit
    ];
    let text: Vec<u8> = code.iter().copied().flatten().collect();
    build_sbpf_v3_elf(&text)
}

struct TxFixture {
    prog_id: Address,
    state_pk: Address,
    payer: Keypair,
    state_acc: Account,
    ix: Instruction,
}

impl TxFixture {
    fn new() -> Self {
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
            data: vec![1, 2, 3, 4],
        };
        Self {
            prog_id,
            state_pk,
            payer,
            state_acc,
            ix,
        }
    }

    fn make_txs(&self, bh: solana_message::Hash, count: usize) -> Vec<VersionedTransaction> {
        (0..count)
            .map(|i| {
                let mut ix = self.ix.clone();
                ix.data[0] = (i & 0xFF) as u8;
                ix.data[1] = ((i >> 8) & 0xFF) as u8;
                let msg = Message::new_with_blockhash(&[ix], Some(&self.payer.pubkey()), &bh);
                VersionedTransaction::try_new(VersionedMessage::Legacy(msg), &[&self.payer]).unwrap()
            })
            .collect()
    }
}

fn bench_warm_workload(name: &str, elf: &[u8], rounds: usize) {
    let fx = TxFixture::new();

    // 1. Agave `litesvm` (`solana-sbpf 0.26.0` Eager Cached)
    let mut agave = AgaveLiteSVM::new().with_sigverify(false);
    agave.airdrop(&fx.payer.pubkey(), 100_000_000_000).unwrap();
    agave.add_program(fx.prog_id, elf).unwrap();
    agave.set_account(fx.state_pk, fx.state_acc.clone()).unwrap();
    let tx_w = fx.make_txs(agave.latest_blockhash(), 1).pop().unwrap();
    agave.send_transaction(tx_w).unwrap();
    let expected_data = agave.get_account(&fx.state_pk).unwrap().data.clone();
    agave.expire_blockhash();
    let agave_txs = fx.make_txs(agave.latest_blockhash(), rounds);

    let t0 = Instant::now();
    for tx in agave_txs {
        agave.send_transaction(tx).unwrap();
    }
    let agave_us = t0.elapsed().as_secs_f64() * 1e6 / (rounds as f64);

    // 2. `lean-svm-jit` Eager Cached
    let mut jit_eager = JitLiteSVM::new().with_jit_mode(JitMode::Eager);
    jit_eager.airdrop(&fx.payer.pubkey(), 100_000_000_000).unwrap();
    jit_eager.add_program(fx.prog_id, elf).unwrap();
    jit_eager.set_account(fx.state_pk, fx.state_acc.clone()).unwrap();
    let tx_w = fx.make_txs(jit_eager.latest_blockhash(), 1).pop().unwrap();
    jit_eager.send_transaction(tx_w).unwrap();
    assert_eq!(
        jit_eager.get_account(&fx.state_pk).unwrap().data,
        expected_data,
        "[{name}] Eager post-state mismatch vs Agave!"
    );
    jit_eager.expire_blockhash();
    let eager_txs = fx.make_txs(jit_eager.latest_blockhash(), rounds);

    let t1 = Instant::now();
    for tx in eager_txs {
        jit_eager.send_transaction(tx).unwrap();
    }
    let eager_us = t1.elapsed().as_secs_f64() * 1e6 / (rounds as f64);

    // 3. `lean-svm-jit` Lazy On-the-Fly Cached (block-chaining arena!)
    let mut jit_lazy = JitLiteSVM::new().with_jit_mode(JitMode::OnTheFly);
    jit_lazy.airdrop(&fx.payer.pubkey(), 100_000_000_000).unwrap();
    jit_lazy.add_program(fx.prog_id, elf).unwrap();
    jit_lazy.set_account(fx.state_pk, fx.state_acc.clone()).unwrap();
    let tx_w = fx.make_txs(jit_lazy.latest_blockhash(), 1).pop().unwrap();
    jit_lazy.send_transaction(tx_w).unwrap();
    assert_eq!(
        jit_lazy.get_account(&fx.state_pk).unwrap().data,
        expected_data,
        "[{name}] Lazy post-state mismatch vs Agave!"
    );
    jit_lazy.expire_blockhash();
    let lazy_txs = fx.make_txs(jit_lazy.latest_blockhash(), rounds);

    let t2 = Instant::now();
    for tx in lazy_txs {
        jit_lazy.send_transaction(tx).unwrap();
    }
    let lazy_cached_us = t2.elapsed().as_secs_f64() * 1e6 / (rounds as f64);

    // 4. `lean-svm-jit` Lazy On-the-Fly ZERO-CODE-CACHE (discards ALL compiled native code before EVERY tx,
    //    re-compiling ONLY the executed blocks on the fly into the reusable W^X arena!)
    jit_lazy.expire_blockhash();
    let lazy_nocache_txs = fx.make_txs(jit_lazy.latest_blockhash(), rounds);
    let pid_bytes = fx.prog_id.to_bytes();

    let t3 = Instant::now();
    for tx in lazy_nocache_txs {
        jit_lazy
            .engine
            .programs
            .get_mut(&pid_bytes)
            .unwrap()
            .clear_lazy_cache();
        jit_lazy.send_transaction(tx).unwrap();
    }
    let lazy_nocache_us = t3.elapsed().as_secs_f64() * 1e6 / (rounds as f64);

    eprintln!(
        "[BENCH] {name:<32} | Agave Eager Cached: {:7.1} µs | LeanJIT Eager: {:7.1} µs ({:4.2}x) | LeanJIT Lazy Cached: {:7.1} µs ({:4.2}x) | LeanJIT Lazy ZERO-CACHE: {:7.1} µs ({:4.2}x)",
        agave_us,
        eager_us,
        agave_us / eager_us,
        lazy_cached_us,
        agave_us / lazy_cached_us,
        lazy_nocache_us,
        agave_us / lazy_nocache_us,
    );
}

#[test]
fn bench_head_to_head_vs_agave_jit() {
    eprintln!("\n==================== HEAD-TO-HEAD BENCHMARK: lean-svm-jit vs Agave (litesvm 0.18.5 / solana-sbpf 0.26.0) ====================");
    eprintln!("arch={} (native x86_64 hardware JIT when arch=x86_64)", std::env::consts::ARCH);

    // --- Benchmark 1: Cold-start 100 KB (12,500-slot, 100-handler) ELF ---
    let large_elf = make_large_cold_elf();
    let fx = TxFixture::new();
    let cold_rounds = 10usize;

    let mut agave_cold = AgaveLiteSVM::new().with_sigverify(false);
    agave_cold.airdrop(&fx.payer.pubkey(), 100_000_000_000).unwrap();
    agave_cold.set_account(fx.state_pk, fx.state_acc.clone()).unwrap();
    let agave_cold_txs = fx.make_txs(agave_cold.latest_blockhash(), cold_rounds);
    let t0 = Instant::now();
    for tx in agave_cold_txs {
        agave_cold.add_program(fx.prog_id, &large_elf).unwrap();
        agave_cold.send_transaction(tx).unwrap();
    }
    let agave_cold_us = t0.elapsed().as_secs_f64() * 1e6 / (cold_rounds as f64);
    let expected_large = agave_cold.get_account(&fx.state_pk).unwrap().data.clone();

    let mut eager_cold = JitLiteSVM::new().with_jit_mode(JitMode::Eager);
    eager_cold.airdrop(&fx.payer.pubkey(), 100_000_000_000).unwrap();
    eager_cold.set_account(fx.state_pk, fx.state_acc.clone()).unwrap();
    let eager_cold_txs = fx.make_txs(eager_cold.latest_blockhash(), cold_rounds);
    let t1 = Instant::now();
    for tx in eager_cold_txs {
        eager_cold.add_program(fx.prog_id, &large_elf).unwrap();
        eager_cold.send_transaction(tx).unwrap();
    }
    let eager_cold_us = t1.elapsed().as_secs_f64() * 1e6 / (cold_rounds as f64);
    assert_eq!(eager_cold.get_account(&fx.state_pk).unwrap().data, expected_large);

    let mut lazy_cold = JitLiteSVM::new().with_jit_mode(JitMode::OnTheFly);
    lazy_cold.airdrop(&fx.payer.pubkey(), 100_000_000_000).unwrap();
    lazy_cold.set_account(fx.state_pk, fx.state_acc.clone()).unwrap();
    let lazy_cold_txs = fx.make_txs(lazy_cold.latest_blockhash(), cold_rounds);
    let t2 = Instant::now();
    for tx in lazy_cold_txs {
        lazy_cold.add_program(fx.prog_id, &large_elf).unwrap();
        lazy_cold.send_transaction(tx).unwrap();
    }
    let lazy_cold_us = t2.elapsed().as_secs_f64() * 1e6 / (cold_rounds as f64);
    assert_eq!(lazy_cold.get_account(&fx.state_pk).unwrap().data, expected_large);
    let blocks_compiled = lazy_cold
        .engine
        .programs
        .get(&fx.prog_id.to_bytes())
        .unwrap()
        .blocks_compiled();
    let total_blocks = lazy_cold
        .engine
        .programs
        .get(&fx.prog_id.to_bytes())
        .unwrap()
        .verified
        .blocks
        .len();

    eprintln!(
        "[COLD 100KB ELF ({}B, {} blocks, lazy compiled {}/{})]",
        large_elf.len(),
        total_blocks,
        blocks_compiled,
        total_blocks
    );
    eprintln!(
        "  Agave Cold (add+run): {:8.1} µs | LeanJIT Eager Cold: {:8.1} µs ({:5.2}x) | LeanJIT Lazy Cold: {:8.1} µs ({:5.2}x vs Agave!)",
        agave_cold_us,
        eager_cold_us,
        agave_cold_us / eager_cold_us,
        lazy_cold_us,
        agave_cold_us / lazy_cold_us,
    );

    // --- Benchmarks 2..5: Warm / Zero-Cache Head-to-Head vs Agave Eager Cached ---
    let is_native_x64 = cfg!(target_arch = "x86_64");
    let rounds = if is_native_x64 { 100 } else { 5 };
    let alu_iters = if is_native_x64 { 30_000 } else { 1_000 };
    let call_iters = if is_native_x64 { 8_000 } else { 400 };
    let mem_iters = if is_native_x64 { 10_000 } else { 500 };

    bench_warm_workload(
        &format!("Hot ALU self-loop ({alu_iters} iters)"),
        &make_hot_alu_loop_elf(alu_iters),
        rounds,
    );
    bench_warm_workload(
        &format!("Multi-blk+call ({call_iters} iters)"),
        &make_multiblock_call_loop_elf(call_iters),
        rounds,
    );
    bench_warm_workload(
        &format!("Hot stack+input mem ({mem_iters})"),
        &make_hot_mem_loop_elf(mem_iters),
        rounds,
    );
    bench_warm_workload("100KB ELF warm dispatch", &large_elf, rounds);
    eprintln!("=============================================================================================================================\n");
}
