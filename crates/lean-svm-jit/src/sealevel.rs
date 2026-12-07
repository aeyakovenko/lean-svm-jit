//! Zero-dependency Solana Sealevel Account-Lock Parallel Block Scheduler.
//!
//! Partitions a block's transactions into strictly conflict-free parallel execution waves
//! preserving exact sequential-execution semantics under Solana's account-lock rules:
//! - Every transaction declares `read_keys` and `write_keys` (with fee payer + all
//!   `is_writable` instruction accounts in `write_keys`).
//! - Two transactions `i < j` have a dependency edge `i -> j` iff:
//!   - `W(i) ∩ W(j) != ∅` (Write-After-Write),
//!   - `W(i) ∩ R(j) != ∅` (Read-After-Write), or
//!   - `R(i) ∩ W(j) != ∅` (Write-After-Read).
//! - Each transaction is assigned to the earliest wave strictly greater than all its
//!   predecessors' waves (`O(N · K)` single pass, zero external dependencies).
//! - Within every wave, all transactions have pairwise-disjoint write sets and no writer
//!   touches any reader's key — enabling 100% lock-free parallel execution over shared
//!   read-only state with deterministic post-wave commit identical to sequential execution.

use std::collections::{hash_map::RandomState, BinaryHeap, HashMap};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

/// Account-lock declaration for a single Solana transaction.
#[derive(Clone, Debug, Default)]
pub struct TxLocks {
    /// Accounts locked read-only (excluding keys already in `write_keys` and per-tx sysvars).
    pub read_keys: Vec<[u8; 32]>,
    /// Accounts locked writable (fee payer + every `is_writable` instruction account).
    pub write_keys: Vec<[u8; 32]>,
    /// Optional work-weight hint (e.g., instruction count) so heavier txs start first in each wave.
    pub weight: u32,
}

/// Conflict-free Sealevel parallel wave schedule for a block of transactions.
#[derive(Clone, Debug)]
pub struct SealevelSchedule {
    /// Ordered waves; each wave holds transaction indices (`0..num_txs`) that are mutually
    /// conflict-free and safe to execute concurrently without per-account locks.
    pub waves: Vec<Vec<usize>>,
    /// Total transactions scheduled.
    pub num_txs: usize,
    /// Maximum concurrency width (largest wave size).
    pub max_wave_width: usize,
}

impl SealevelSchedule {
    /// Average wave width (`num_txs / waves.len()`), representing theoretical block parallelism.
    pub fn avg_wave_width(&self) -> f64 {
        if self.waves.is_empty() {
            0.0
        } else {
            self.num_txs as f64 / self.waves.len() as f64
        }
    }
}

/// Partition `tx_locks` (`0..N`) into minimum-depth conflict-free parallel execution waves
/// preserving 100% exact sequential-execution semantics (RAW, WAR, WAW dependencies).
pub fn schedule_sealevel_waves(tx_locks: &[TxLocks]) -> SealevelSchedule {
    let n = tx_locks.len();
    if n == 0 {
        return SealevelSchedule {
            waves: Vec::new(),
            num_txs: 0,
            max_wave_width: 0,
        };
    }

    let cap = (n * 4).max(64);
    let mut last_writer: HashMap<[u8; 32], usize, RandomState> =
        HashMap::with_capacity_and_hasher(cap, RandomState::new());
    let mut last_accessor: HashMap<[u8; 32], usize, RandomState> =
        HashMap::with_capacity_and_hasher(cap, RandomState::new());

    let mut waves: Vec<Vec<usize>> = Vec::new();
    for (tx_idx, locks) in tx_locks.iter().enumerate() {
        let mut wave = 0usize;
        for k in &locks.read_keys {
            if let Some(&w) = last_writer.get(k) {
                if w + 1 > wave {
                    wave = w + 1;
                }
            }
        }
        for k in &locks.write_keys {
            if let Some(&w) = last_accessor.get(k) {
                if w + 1 > wave {
                    wave = w + 1;
                }
            }
        }
        if wave >= waves.len() {
            waves.resize_with(wave + 1, Vec::new);
        }
        waves[wave].push(tx_idx);

        for &k in &locks.read_keys {
            last_accessor
                .entry(k)
                .and_modify(|v| {
                    if wave > *v {
                        *v = wave;
                    }
                })
                .or_insert(wave);
        }
        for &k in &locks.write_keys {
            last_writer.insert(k, wave);
            last_accessor
                .entry(k)
                .and_modify(|v| {
                    if wave > *v {
                        *v = wave;
                    }
                })
                .or_insert(wave);
        }
    }

    // Order transactions inside each wave heaviest-first so long Jupiter/DEX txs start immediately
    // while short txs backfill around them (minimizing wave tail stragglers!).
    let mut max_wave_width = 0usize;
    for w in &mut waves {
        if w.len() > max_wave_width {
            max_wave_width = w.len();
        }
        if w.len() > 2 {
            w.sort_unstable_by(|&a, &b| tx_locks[b].weight.cmp(&tx_locks[a].weight));
        }
    }

    SealevelSchedule {
        waves,
        num_txs: n,
        max_wave_width,
    }
}

/// Execute a single conflict-free wave in parallel across up to `max_workers` threads using
/// zero-dep `std::thread::scope` dynamic work-stealing, invoking `worker_init` once per thread
/// and returning `(tx_idx, R)` for every transaction in the wave.
pub fn execute_wave_parallel<W, R, Init, F>(
    wave: &[usize],
    max_workers: usize,
    worker_init: &Init,
    exec_tx: &F,
) -> Vec<(usize, R)>
where
    R: Send,
    Init: Fn() -> W + Sync,
    F: Fn(&mut W, usize) -> R + Sync,
{
    if wave.is_empty() {
        return Vec::new();
    }
    if wave.len() == 1 || max_workers <= 1 {
        let mut w = worker_init();
        return wave.iter().map(|&idx| (idx, exec_tx(&mut w, idx))).collect();
    }

    let n_threads = max_workers.min(wave.len());
    let next = AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<(usize, R)>>> =
        (0..wave.len()).map(|_| std::sync::Mutex::new(None)).collect();

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| {
                let mut w = worker_init();
                loop {
                    let pos = next.fetch_add(1, Ordering::Relaxed);
                    if pos >= wave.len() {
                        break;
                    }
                    let tx_idx = wave[pos];
                    let res = exec_tx(&mut w, tx_idx);
                    *slots[pos].lock().unwrap() = Some((tx_idx, res));
                }
            });
        }
    });

    slots
        .into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect()
}

/// Barrier-free Solana Sealevel Conflict-DAG for critical-path-first parallel block execution.
///
/// Contains every RAW, WAR, and WAW account-lock dependency (transitively reduced per account)
/// plus bottom-up critical-path priority so the longest serial chain starts immediately and
/// never stalls behind unrelated slow transactions!
#[derive(Clone, Debug)]
pub struct SealevelDag {
    pub num_txs: usize,
    /// Number of immediate predecessors for each transaction `0..num_txs`.
    pub in_degree: Vec<u32>,
    /// Immediate successors `dependents[u]` unlocked when transaction `u` commits.
    pub dependents: Vec<Vec<usize>>,
    /// Bottom-up critical-path priority `(remaining_chain_len, weight)` for optimal list scheduling.
    pub priority: Vec<u64>,
    /// Length of the longest dependency chain in the block (critical path depth).
    pub critical_path_len: usize,
    /// Initial ready transactions (`in_degree == 0`).
    pub initial_ready: Vec<usize>,
}

/// Build the exact RAW/WAR/WAW conflict DAG for a block in `O(N · K)` time (zero external deps).
pub fn build_sealevel_dag(tx_locks: &[TxLocks]) -> SealevelDag {
    let n = tx_locks.len();
    if n == 0 {
        return SealevelDag {
            num_txs: 0,
            in_degree: Vec::new(),
            dependents: Vec::new(),
            priority: Vec::new(),
            critical_path_len: 0,
            initial_ready: Vec::new(),
        };
    }

    let cap = (n * 4).max(64);
    let mut last_writer: HashMap<[u8; 32], usize, RandomState> =
        HashMap::with_capacity_and_hasher(cap, RandomState::new());
    let mut readers_since_writer: HashMap<[u8; 32], Vec<usize>, RandomState> =
        HashMap::with_capacity_and_hasher(cap, RandomState::new());

    let mut in_degree = vec![0u32; n];
    let mut dependents: Vec<Vec<usize>> = (0..n).map(|_| Vec::new()).collect();
    let mut preds_scratch: Vec<usize> = Vec::with_capacity(32);

    for (tx_idx, locks) in tx_locks.iter().enumerate() {
        preds_scratch.clear();

        // RAW: read after last writer
        for &k in &locks.read_keys {
            if let Some(&w) = last_writer.get(&k) {
                if !preds_scratch.contains(&w) {
                    preds_scratch.push(w);
                }
            }
            readers_since_writer.entry(k).or_default().push(tx_idx);
        }

        // WAR + WAW: write after all readers since last writer (or after last writer if no readers)
        for &k in &locks.write_keys {
            if let Some(readers) = readers_since_writer.get_mut(&k) {
                if !readers.is_empty() {
                    for &r in readers.iter() {
                        if r != tx_idx && !preds_scratch.contains(&r) {
                            preds_scratch.push(r);
                        }
                    }
                    readers.clear();
                } else if let Some(&w) = last_writer.get(&k) {
                    if w != tx_idx && !preds_scratch.contains(&w) {
                        preds_scratch.push(w);
                    }
                }
            } else if let Some(&w) = last_writer.get(&k) {
                if w != tx_idx && !preds_scratch.contains(&w) {
                    preds_scratch.push(w);
                }
            }
            last_writer.insert(k, tx_idx);
        }

        in_degree[tx_idx] = preds_scratch.len() as u32;
        for &p in &preds_scratch {
            dependents[p].push(tx_idx);
        }
    }

    // Bottom-up critical-path depth (topological order is simply `n-1 ..= 0` since edges go `p < tx_idx`)
    let mut depth = vec![1u32; n];
    let mut critical_path_len = 1usize;
    for u in (0..n).rev() {
        let mut max_child = 0u32;
        for &v in &dependents[u] {
            if depth[v] > max_child {
                max_child = depth[v];
            }
        }
        depth[u] = max_child + 1;
        if (depth[u] as usize) > critical_path_len {
            critical_path_len = depth[u] as usize;
        }
    }

    let priority: Vec<u64> = (0..n)
        .map(|i| ((depth[i] as u64) << 32) | (tx_locks[i].weight as u64))
        .collect();
    let initial_ready: Vec<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();

    SealevelDag {
        num_txs: n,
        in_degree,
        dependents,
        priority,
        critical_path_len,
        initial_ready,
    }
}

/// Execute an entire block DAG in parallel across `n_workers` persistent threads using
/// critical-path-first priority scheduling and local critical-path continuation (zero wave barriers!).
///
/// Contract: `exec_and_commit(&mut worker, tx_idx)` MUST commit all writable account deltas for
/// `tx_idx` BEFORE returning so any dependent unlocked via `Release`/`Acquire` sees exact state.
pub fn execute_dag_parallel<W, R, Init, F>(
    dag: &SealevelDag,
    n_workers: usize,
    worker_init: &Init,
    exec_and_commit: &F,
) -> Vec<R>
where
    R: Send,
    Init: Fn() -> W + Sync,
    F: Fn(&mut W, usize) -> R + Sync,
{
    let n = dag.num_txs;
    if n == 0 {
        return Vec::new();
    }
    if n == 1 || n_workers <= 1 {
        let mut w = worker_init();
        return (0..n).map(|i| exec_and_commit(&mut w, i)).collect();
    }

    let remaining_in: Vec<AtomicU32> = dag.in_degree.iter().map(|&d| AtomicU32::new(d)).collect();
    let completed = AtomicUsize::new(0);
    let ready_count = AtomicUsize::new(dag.initial_ready.len());

    let mut init_heap: BinaryHeap<(u64, usize)> = BinaryHeap::with_capacity(n);
    for &idx in &dag.initial_ready {
        init_heap.push((dag.priority[idx], idx));
    }
    let ready_queue: Mutex<BinaryHeap<(u64, usize)>> = Mutex::new(init_heap);
    let results: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();

    let active_workers = n_workers.min(n);

    std::thread::scope(|s| {
        for _ in 0..active_workers {
            s.spawn(|| {
                let mut w = worker_init();
                let mut local_next: Option<usize> = None;
                let mut spins = 0u32;
                loop {
                    let tx_idx = if let Some(next) = local_next.take() {
                        spins = 0;
                        next
                    } else {
                        if completed.load(Ordering::Acquire) >= n {
                            break;
                        }
                        if ready_count.load(Ordering::Acquire) == 0 {
                            spins = spins.saturating_add(1);
                            if spins < 256 {
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                            }
                            continue;
                        }
                        let popped = {
                            let mut q = ready_queue.lock().unwrap();
                            if let Some((_, idx)) = q.pop() {
                                ready_count.fetch_sub(1, Ordering::Release);
                                Some(idx)
                            } else {
                                None
                            }
                        };
                        match popped {
                            Some(idx) => {
                                spins = 0;
                                idx
                            }
                            None => {
                                std::hint::spin_loop();
                                continue;
                            }
                        }
                    };

                    // Execute tx and commit its writable deltas BEFORE unlocking dependents!
                    let res = exec_and_commit(&mut w, tx_idx);
                    *results[tx_idx].lock().unwrap() = Some(res);

                    // Unlock dependents: keep the highest-priority newly ready dependent locally
                    // on this core (zero queue lock, warm L1 cache on hot chains!) and push any
                    // additional ready dependents to the shared priority queue.
                    let mut extra_ready: Vec<(u64, usize)> = Vec::new();
                    let mut best_local: Option<(u64, usize)> = None;
                    for &dep in &dag.dependents[tx_idx] {
                        if remaining_in[dep].fetch_sub(1, Ordering::AcqRel) == 1 {
                            let prio = dag.priority[dep];
                            match best_local {
                                None => best_local = Some((prio, dep)),
                                Some((bp, bi)) if prio > bp => {
                                    extra_ready.push((bp, bi));
                                    best_local = Some((prio, dep));
                                }
                                Some(_) => extra_ready.push((prio, dep)),
                            }
                        }
                    }
                    if !extra_ready.is_empty() {
                        let add_n = extra_ready.len();
                        let mut q = ready_queue.lock().unwrap();
                        for item in extra_ready {
                            q.push(item);
                        }
                        ready_count.fetch_add(add_n, Ordering::Release);
                    }
                    if let Some((_, next)) = best_local {
                        local_next = Some(next);
                    }
                    completed.fetch_add(1, Ordering::Release);
                }
            });
        }
    });

    results
        .into_iter()
        .map(|m| m.into_inner().unwrap().unwrap())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: u8) -> [u8; 32] {
        let mut k = [0u8; 32];
        k[0] = id;
        k
    }

    #[test]
    fn test_sealevel_waves_respect_raw_war_waw_and_match_sequential() {
        // Adversarial synthetic block with 12 txs testing RAW, WAR, WAW, independent pairs, and chains:
        // tx0: W(1)
        // tx1: R(1), W(2) -> depends on tx0 (RAW on 1) -> wave >= 1
        // tx2: R(1), W(3) -> depends on tx0 (RAW on 1), disjoint from tx1 -> wave 1!
        // tx3: W(1)       -> depends on tx1 & tx2 (WAR on 1) -> wave >= 2!
        // tx4: W(4)       -> completely independent -> wave 0!
        // tx5: R(4), W(5) -> RAW on 4 -> wave 1!
        // tx6: W(5)       -> WAW on 5 -> wave 2!
        // tx7: R(2), R(3), W(6) -> RAW on 2 & 3 -> wave 2!
        let locks = vec![
            TxLocks { read_keys: vec![], write_keys: vec![key(1)], weight: 1 },
            TxLocks { read_keys: vec![key(1)], write_keys: vec![key(2)], weight: 2 },
            TxLocks { read_keys: vec![key(1)], write_keys: vec![key(3)], weight: 3 },
            TxLocks { read_keys: vec![], write_keys: vec![key(1)], weight: 1 },
            TxLocks { read_keys: vec![], write_keys: vec![key(4)], weight: 5 },
            TxLocks { read_keys: vec![key(4)], write_keys: vec![key(5)], weight: 2 },
            TxLocks { read_keys: vec![], write_keys: vec![key(5)], weight: 1 },
            TxLocks { read_keys: vec![key(2), key(3)], write_keys: vec![key(6)], weight: 4 },
        ];
        let sched = schedule_sealevel_waves(&locks);
        assert_eq!(sched.num_txs, 8);
        assert_eq!(sched.waves.len(), 3);

        // Verify strict conflict-freedom within every wave
        for wave in &sched.waves {
            for (a_i, &tx_a) in wave.iter().enumerate() {
                for &tx_b in &wave[a_i + 1..] {
                    for w in &locks[tx_a].write_keys {
                        assert!(!locks[tx_b].write_keys.contains(w), "WAW conflict inside wave!");
                        assert!(!locks[tx_b].read_keys.contains(w), "RAW/WAR conflict inside wave!");
                    }
                    for w in &locks[tx_b].write_keys {
                        assert!(!locks[tx_a].read_keys.contains(w), "RAW/WAR conflict inside wave!");
                    }
                }
            }
        }

        // Simulate deterministic stateful execution sequentially vs parallel waves!
        let mut seq_state = [10u64; 8];
        let apply_tx = |state: &[u64; 8], tx: usize| -> (usize, u64) {
            match tx {
                0 => (1, state[1] * 2 + 1),
                1 => (2, state[1] + 5),
                2 => (3, state[1] + 7),
                3 => (1, state[1] + 100),
                4 => (4, state[4] + 3),
                5 => (5, state[4] * 3),
                6 => (5, state[5] + 1),
                7 => (6, state[2] + state[3]),
                _ => unreachable!(),
            }
        };
        for tx in 0..8 {
            let (slot, val) = apply_tx(&seq_state, tx);
            seq_state[slot] = val;
        }

        let mut par_state = [10u64; 8];
        for wave in &sched.waves {
            let snap = par_state;
            let results = execute_wave_parallel(wave, 4, &|| (), &|_, tx| apply_tx(&snap, tx));
            for (_tx, (slot, val)) in results {
                par_state[slot] = val;
            }
        }
        assert_eq!(seq_state, par_state, "Parallel Sealevel state must match sequential bit-for-bit!");

        // Also test barrier-free Conflict-DAG scheduler with sharded atomic state!
        let dag = build_sealevel_dag(&locks);
        assert_eq!(dag.critical_path_len, 3);
        let shared_state: Vec<Mutex<u64>> = (0..8).map(|_| Mutex::new(10u64)).collect();
        let dag_out = execute_dag_parallel(&dag, 4, &|| (), &|_, tx| {
            let snap: [u64; 8] = core::array::from_fn(|i| *shared_state[i].lock().unwrap());
            let (slot, val) = apply_tx(&snap, tx);
            *shared_state[slot].lock().unwrap() = val;
            (tx, slot, val)
        });
        assert_eq!(dag_out.len(), 8);
        let final_dag: [u64; 8] = core::array::from_fn(|i| *shared_state[i].lock().unwrap());
        assert_eq!(seq_state, final_dag, "Sealevel DAG state must match sequential bit-for-bit!");
    }

    #[test]
    fn test_sealevel_duplicate_write_keys_and_seeded_32b_hash() {
        use std::hash::BuildHasher;
        let b1 = RandomState::new();
        let b2 = RandomState::new();
        let mut k_a = [0xAAu8; 32];
        let mut k_b = [0xAAu8; 32];
        k_b[31] = 0xAB; // differs only in tail bytes 16..32
        let h_a1 = b1.hash_one(k_a);
        let h_b1 = b1.hash_one(k_b);
        let h_a2 = b2.hash_one(k_a);
        assert_ne!(h_a1, h_b1, "hasher must mix bytes 16..32");
        assert_ne!(h_a1, h_a2, "hasher must use per-map random seed");

        k_a[0] = 1;
        let locks = vec![
            TxLocks {
                read_keys: vec![k_a],
                write_keys: vec![k_a, k_a],
                weight: 1,
            },
            TxLocks {
                read_keys: vec![],
                write_keys: vec![k_a],
                weight: 1,
            },
        ];
        let dag = build_sealevel_dag(&locks);
        assert_eq!(dag.in_degree, vec![0, 1]);
        assert_eq!(dag.dependents[0], vec![1]);
        let out = execute_dag_parallel(&dag, 2, &|| (), &|_, i| i);
        assert_eq!(out, vec![0, 1]);
    }
}
