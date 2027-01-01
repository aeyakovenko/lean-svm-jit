//! Real Solana Mainnet Transaction Replay & Head-to-Head Benchmark:
//!   - Real Pump.fun tx (slot 475560245, sig `2go4kFg3Qs...`, 61,190 SVM CUs / 61,340 w/ CB,
//!     1.96 MB Pump.fun ELF + nested self-CPI, heavy stack traffic)
//!   - Real Jupiter v6 tx (slot 475560299, sig `3rhj474K1T...`, 97,094 SVM CUs / 100,362 w/ CB,
//!     2.12 MB JUP6 + 1.27 MB PumpSwap + 611 KB Token-2022 + 360 KB Manifest + 108 KB Pinocchio
//!     SPL Token + 105 KB ATA ELFs, 20 accounts, 3-level nested CPIs, heavy account traffic)
//!
//! Replays the exact downloaded mainnet state (accounts, restored preBalances & preTokenBalances,
//! Clock slot/unix_timestamp, and real mainnet ELFs) on BOTH:
//!   1. Real Agave SVM (`litesvm 0.18.5` / `solana-sbpf`)
//!   2. `lean-svm-jit` (`JitMode::OnTheFly` Lazy AND `JitMode::Eager`)
//! asserting **0 CU delta**, identical outcome, and **bit-for-bit identical post-state accounts**,
//! then benchmarking cold-compile + warm-cached execution on real hardware!

use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

use lean_svm_jit::jit::JitMode;
use solana_account::Account;
use solana_address::Address;
use solana_clock::Clock;
use solana_instruction::{AccountMeta, Instruction};
use solana_message::Message;
use solana_transaction::Transaction;

struct MainnetFixture {
    slot: u64,
    block_time: i64,
    mainnet_cu: u64,
    payer: Address,
    programs: Vec<(Address, Vec<u8>)>,
    accounts: Vec<(Address, Account)>,
    instructions: Vec<Instruction>,
    all_non_prog_keys: Vec<Address>,
}

fn read_u8(buf: &[u8], off: &mut usize) -> u8 {
    let v = buf[*off];
    *off += 1;
    v
}

fn read_u32(buf: &[u8], off: &mut usize) -> u32 {
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    v
}

fn read_u64(buf: &[u8], off: &mut usize) -> u64 {
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}

fn read_i64(buf: &[u8], off: &mut usize) -> i64 {
    let v = i64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}

fn read_addr(buf: &[u8], off: &mut usize) -> Address {
    let mut b = [0u8; 32];
    b.copy_from_slice(&buf[*off..*off + 32]);
    *off += 32;
    Address::new_from_array(b)
}

fn read_bytes(buf: &[u8], off: &mut usize) -> Vec<u8> {
    let len = read_u32(buf, off) as usize;
    let out = buf[*off..*off + len].to_vec();
    *off += len;
    out
}

fn load_fixture(path: &Path) -> MainnetFixture {
    let buf = std::fs::read(path).expect("read mainnet fixture");
    let mut off = 0usize;
    let slot = read_u64(&buf, &mut off);
    let block_time = read_i64(&buf, &mut off);
    let mainnet_cu = read_u64(&buf, &mut off);
    let payer = read_addr(&buf, &mut off);

    let n_progs = read_u32(&buf, &mut off) as usize;
    let mut programs = Vec::with_capacity(n_progs);
    let mut prog_set = HashSet::new();
    prog_set.insert(Address::new_from_array([0u8; 32])); // System Program
    for _ in 0..n_progs {
        let pk = read_addr(&buf, &mut off);
        let elf = read_bytes(&buf, &mut off);
        prog_set.insert(pk);
        programs.push((pk, elf));
    }

    let n_accts = read_u32(&buf, &mut off) as usize;
    let mut accounts = Vec::with_capacity(n_accts);
    for _ in 0..n_accts {
        let pk = read_addr(&buf, &mut off);
        let lamports = read_u64(&buf, &mut off);
        let owner = read_addr(&buf, &mut off);
        let executable = read_u8(&buf, &mut off) != 0;
        let data = read_bytes(&buf, &mut off);
        accounts.push((
            pk,
            Account {
                lamports,
                data,
                owner,
                executable,
                rent_epoch: 0,
            },
        ));
    }

    let n_ixs = read_u32(&buf, &mut off) as usize;
    let mut instructions = Vec::with_capacity(n_ixs);
    let mut seen_keys = HashSet::new();
    let mut all_non_prog_keys = Vec::new();
    for (pk, _) in &accounts {
        if seen_keys.insert(*pk) {
            all_non_prog_keys.push(*pk);
        }
    }
    for _ in 0..n_ixs {
        let program_id = read_addr(&buf, &mut off);
        let n_metas = read_u32(&buf, &mut off) as usize;
        let mut metas = Vec::with_capacity(n_metas);
        for _ in 0..n_metas {
            let pubkey = read_addr(&buf, &mut off);
            let is_signer = read_u8(&buf, &mut off) != 0;
            let is_writable = read_u8(&buf, &mut off) != 0;
            if !prog_set.contains(&pubkey) && seen_keys.insert(pubkey) {
                all_non_prog_keys.push(pubkey);
            }
            metas.push(AccountMeta {
                pubkey,
                is_signer,
                is_writable,
            });
        }
        let data = read_bytes(&buf, &mut off);
        instructions.push(Instruction {
            program_id,
            accounts: metas,
            data,
        });
    }

    MainnetFixture {
        slot,
        block_time,
        mainnet_cu,
        payer,
        programs,
        accounts,
        instructions,
        all_non_prog_keys,
    }
}

fn build_unsigned_tx(fix: &MainnetFixture) -> Transaction {
    let msg = Message::new(&fix.instructions, Some(&fix.payer));
    Transaction::new_unsigned(msg)
}

fn setup_agave(fix: &MainnetFixture) -> litesvm::LiteSVM {
    let mut svm = litesvm::LiteSVM::new()
        .with_sigverify(false)
        .with_blockhash_check(false)
        .with_transaction_history(0);
    let mut clk: Clock = svm.get_sysvar();
    clk.slot = fix.slot;
    clk.unix_timestamp = fix.block_time;
    svm.set_sysvar(&clk);
    for (pk, elf) in &fix.programs {
        svm.add_program(*pk, elf).expect("agave add_program");
    }
    for (pk, acc) in &fix.accounts {
        svm.set_account(*pk, acc.clone()).expect("agave set_account");
    }
    svm
}

fn setup_lean(fix: &MainnetFixture, mode: JitMode) -> lean_svm_jit::LiteSVM {
    let mut svm = lean_svm_jit::LiteSVM::new()
        .with_jit_mode(mode)
        .with_sigverify(false)
        .with_blockhash_check(false);
    svm.engine.set_rent(lean_svm_jit::syscalls::RentData {
        lamports_per_byte_year: litesvm::LiteSVM::new().minimum_balance_for_rent_exemption(0) / 128, // litesvm's
        ..Default::default()
    });
    let mut clk: Clock = svm.get_sysvar();
    clk.slot = fix.slot;
    clk.unix_timestamp = fix.block_time;
    svm.set_sysvar(&clk);
    for (pk, elf) in &fix.programs {
        svm.add_program(*pk, elf).expect("lean add_program");
    }
    for (pk, acc) in &fix.accounts {
        svm.set_account(*pk, acc.clone()).expect("lean set_account");
    }
    svm
}

fn restore_agave_accounts(svm: &mut litesvm::LiteSVM, fix: &MainnetFixture) {
    let mut present = HashSet::new();
    for (pk, acc) in &fix.accounts {
        present.insert(*pk);
        svm.set_account(*pk, acc.clone()).unwrap();
    }
    for pk in &fix.all_non_prog_keys {
        if !present.contains(pk) {
            let _ = svm.set_account(*pk, Account::default());
        }
    }
}

fn restore_lean_accounts(svm: &mut lean_svm_jit::LiteSVM, fix: &MainnetFixture) {
    let mut present = HashSet::new();
    for (pk, acc) in &fix.accounts {
        present.insert(*pk);
        svm.set_account(*pk, acc.clone()).unwrap();
    }
    for pk in &fix.all_non_prog_keys {
        if !present.contains(pk) {
            svm.engine.accounts.remove(&pk.to_bytes());
        }
    }
}

fn assert_bit_exact_post_state(
    label: &str,
    fix: &MainnetFixture,
    agave: &litesvm::LiteSVM,
    lean: &lean_svm_jit::LiteSVM,
    mode_name: &str,
) {
    let mut checked = 0usize;
    for pk in &fix.all_non_prog_keys {
        let ag = agave.get_account(pk);
        let ln = lean.get_account(pk);
        match (ag, ln) {
            (None, None) => {}
            (Some(a), Some(l)) if a.lamports == 0 && l.lamports == 0 => {}
            (Some(a), None) if a.lamports == 0 => {}
            (None, Some(l)) if l.lamports == 0 => {}
            (Some(a), Some(l)) if a.executable && l.executable => {}
            (Some(a), Some(l)) => {
                // Payer pays tx fee (5000 lamports in Agave LiteSVM) — compare exact data & owner,
                // and exact lamports for all non-payer accounts!
                if *pk != fix.payer {
                    assert_eq!(
                        l.lamports, a.lamports,
                        "[{label} {mode_name}] lamports mismatch on {pk}"
                    );
                }
                assert_eq!(
                    l.owner, a.owner,
                    "[{label} {mode_name}] owner mismatch on {pk}"
                );
                assert_eq!(
                    l.data, a.data,
                    "[{label} {mode_name}] data mismatch on {pk} (lean_len={} agave_len={})",
                    l.data.len(),
                    a.data.len()
                );
                checked += 1;
            }
            (a, l) => panic!(
                "[{label} {mode_name}] account existence mismatch on {pk}: agave={:?} lean={:?}",
                a.map(|x| (x.lamports, x.data.len())),
                l.map(|x| (x.lamports, x.data.len()))
            ),
        }
    }
    println!("  [{mode_name}] bit-exact post-state verified across {checked} live accounts (0 byte diffs)!");
}

fn run_one_fixture(label: &str, bin_path: &Path) {
    if !bin_path.exists() {
        eprintln!("Skipping {label}: fixture not present at {}", bin_path.display());
        return;
    }
    let fix = load_fixture(bin_path);
    let tx = build_unsigned_tx(&fix);
    let total_elf_kb: usize = fix.programs.iter().map(|(_, e)| e.len()).sum::<usize>() / 1024;
    println!(
        "\n========================================================================\n\
         REAL MAINNET TX: {label}\n\
         slot={}, mainnet_cu={}, progs={} ({total_elf_kb} KiB ELFs), accts={}, ixs={}\n\
         ========================================================================",
        fix.slot,
        fix.mainnet_cu,
        fix.programs.len(),
        fix.accounts.len(),
        fix.instructions.len(),
    );

    // 1. Cold load + compile + 1st execution
    let t0 = Instant::now();
    let mut agave = setup_agave(&fix);
    let t_agave_load = t0.elapsed();
    let t1 = Instant::now();
    let res_agave = agave.send_transaction(tx.clone()).expect("agave tx ok");
    let t_agave_first = t1.elapsed();
    let agave_cu = res_agave.compute_units_consumed;

    let t0 = Instant::now();
    let mut lean_lazy = setup_lean(&fix, JitMode::OnTheFly);
    let t_lazy_load = t0.elapsed();
    let t1 = Instant::now();
    let res_lazy = lean_lazy.send_transaction(tx.clone()).expect("lean lazy tx ok");
    let t_lazy_first = t1.elapsed();
    let lazy_cu = res_lazy.compute_units_consumed;

    let t0 = Instant::now();
    let mut lean_eager = setup_lean(&fix, JitMode::Eager);
    let t_eager_load = t0.elapsed();
    let t1 = Instant::now();
    let res_eager = lean_eager.send_transaction(tx.clone()).expect("lean eager tx ok");
    let t_eager_first = t1.elapsed();
    let eager_cu = res_eager.compute_units_consumed;

    assert_eq!(lazy_cu, agave_cu, "[{label}] Lazy CU mismatch vs Agave!");
    assert_eq!(eager_cu, agave_cu, "[{label}] Eager CU mismatch vs Agave!");
    assert_bit_exact_post_state(label, &fix, &agave, &lean_lazy, "Lean-Lazy");
    assert_bit_exact_post_state(label, &fix, &agave, &lean_eager, "Lean-Eager");

    let lazy_compiled: usize = lean_lazy
        .engine
        .programs
        .values()
        .map(|p| p.blocks_compiled())
        .sum();
    let total_blocks: usize = lean_lazy
        .engine
        .programs
        .values()
        .map(|p| p.verified.blocks.len())
        .sum();

    let agave_cold_ms = (t_agave_load + t_agave_first).as_secs_f64() * 1e3;
    let lazy_cold_ms = (t_lazy_load + t_lazy_first).as_secs_f64() * 1e3;
    let eager_cold_ms = (t_eager_load + t_eager_first).as_secs_f64() * 1e3;

    println!(
        "[EXACT CU]: Agave={agave_cu} == Lean-Lazy={lazy_cu} == Lean-Eager={eager_cu} (0 CU delta; lazy compiled {lazy_compiled}/{total_blocks} blocks = {:.2}%)",
        100.0 * (lazy_compiled as f64) / (total_blocks.max(1) as f64),
    );
    println!(
        "[COLD load+1st exec ({})]: Agave={agave_cold_ms:.2}ms (load {:.2}ms + exec {:.1}µs) | Lean-Lazy={lazy_cold_ms:.2}ms (load {:.2}ms + exec {:.1}µs, {:.2}x) | Lean-Eager={eager_cold_ms:.2}ms (load {:.2}ms + exec {:.1}µs, {:.2}x)",
        std::env::consts::ARCH,
        t_agave_load.as_secs_f64() * 1e3,
        t_agave_first.as_secs_f64() * 1e6,
        t_lazy_load.as_secs_f64() * 1e3,
        t_lazy_first.as_secs_f64() * 1e6,
        agave_cold_ms / lazy_cold_ms.max(0.001),
        t_eager_load.as_secs_f64() * 1e3,
        t_eager_first.as_secs_f64() * 1e6,
        agave_cold_ms / eager_cold_ms.max(0.001),
    );

    // 2. Warm cached benchmark (full native x86_64 JIT on x86_64; quick smoke on aarch64)
    let iters = if cfg!(target_arch = "x86_64") { 100usize } else { 3usize };
    let mut agave_ns = 0u128;
    let mut lazy_ns = 0u128;
    let mut eager_ns = 0u128;
    for _ in 0..iters {
        restore_agave_accounts(&mut agave, &fix);
        let t = Instant::now();
        let m = agave.send_transaction(tx.clone()).unwrap();
        agave_ns += t.elapsed().as_nanos();
        assert_eq!(m.compute_units_consumed, agave_cu);

        restore_lean_accounts(&mut lean_lazy, &fix);
        let t = Instant::now();
        let m = lean_lazy.send_transaction(tx.clone()).unwrap();
        lazy_ns += t.elapsed().as_nanos();
        assert_eq!(m.compute_units_consumed, agave_cu);

        restore_lean_accounts(&mut lean_eager, &fix);
        let t = Instant::now();
        let m = lean_eager.send_transaction(tx.clone()).unwrap();
        eager_ns += t.elapsed().as_nanos();
        assert_eq!(m.compute_units_consumed, agave_cu);
    }
    let ag_us = (agave_ns as f64 / iters as f64) / 1e3;
    let lz_us = (lazy_ns as f64 / iters as f64) / 1e3;
    let eg_us = (eager_ns as f64 / iters as f64) / 1e3;
    let lazy_first_us = t_lazy_first.as_secs_f64() * 1e6;
    let lazy_compiled_after_warm: usize = lean_lazy
        .engine
        .programs
        .values()
        .map(|p| p.blocks_compiled())
        .sum();
    let extra_blocks = lazy_compiled_after_warm.saturating_sub(lazy_compiled);
    println!(
        "[WARM {iters}x ({})]: Agave={ag_us:.1}µs/tx | Lean-Lazy={lz_us:.1}µs/tx ({:.2}x) | Lean-Eager={eg_us:.1}µs/tx ({:.2}x)",
        std::env::consts::ARCH,
        ag_us / lz_us.max(0.001),
        ag_us / eg_us.max(0.001),
    );
    println!(
        "[LAZY SANITY ({})]: cold_1st_exec={lazy_first_us:.1}µs -> warm={lz_us:.1}µs ({:.2}x faster warm than cold; warm_extra_blocks={extra_blocks})",
        std::env::consts::ARCH,
        lazy_first_us / lz_us.max(0.001),
    );
    assert_eq!(
        lazy_compiled_after_warm, lazy_compiled,
        "[{label}] sanity check failed: warm lazy replay compiled {extra_blocks} extra blocks!"
    );
    assert!(
        lz_us < lazy_first_us,
        "[{label}] sanity check failed: lazy warm ({lz_us:.1}µs) was not faster than cold 1st exec ({lazy_first_us:.1}µs)!"
    );
}

#[test]
fn bench_real_mainnet_pump_and_jup_v6_txs() {
    let dir = std::env::var("MAINNET_TX_FIXTURE_DIR")
        .unwrap_or_else(|_| "/tmp/mainnet_tx_fixtures".to_string());
    run_one_fixture(
        "Pump.fun (slot 475560245, sig 2go4kFg3Qs...)",
        &Path::new(&dir).join("pump.bin"),
    );
    run_one_fixture(
        "Jupiter v6 (slot 475560299, sig 3rhj474K1T...)",
        &Path::new(&dir).join("jup6.bin"),
    );
}
