/-
  LeanSvmJit.LazyArenaConcurrency
  ===============================

  Formal concurrency & memory-ordering safety proof for `LazySbpfArena`
  in multi-threaded Agave `replay_stage` execution (`crates/lean-svm-jit/src/sbpf_jit.rs`,
  commit `b29f95b`), PLUS a concrete 2-thread counterexample proving that the
  pre-fix `3539e8f4` protocol (unlock-before-`fetch_add`, unconditional backpatch)
  was unsafe.

  Since then a warm start takes no lock. `LazyArenaFlag` has the protocol that runs today, without
  offsets and batches; what this file says about those is about `b29f95b`.

  Main verified theorems (zero `sorry`, strictly standard Lean axioms):
  1. `no_use_after_reset`: For every reachable state and every thread `t`
     executing or in fault lookup at `(g, off)`, `g = s.gen` and `0 < off < s.usedBytes`.
  2. `no_concurrent_cross_modifying_patch`: For every reachable state, no
     in-place backpatch (`append_two_and_patch` with non-empty `incoming`) ever
     executes while any *other* thread holds an active `LazyDepthGuard`.
  3. `published_pc_offsets_valid`: For every reachable state and every `pc`,
     whenever `pcOffsets pc > 0`, `pcOffsets pc < s.usedBytes` and
     `(pcOffsets pc, pc) ∈ s.blockEntries`.
  4. `old_3539e8f4_protocol_unsafe`: Concrete 2-thread trace proving that the
     pre-fix `3539e8f4` protocol reaches a use-after-reset state (`g ≠ s.gen`).
-/

namespace LeanSvmJit.LazyArenaConcurrency

abbrev Tid := Nat

/-- Per-thread control state in the `b29f95b` `LazySbpfArena` protocol. -/
inductive ThreadState where
  | idle
  | lockedEntry
  | executing (gen : Nat) (codeOff : Nat)
  | lockedCallback (gen : Nat) (codeOff : Nat)
  deriving DecidableEq, Repr

/-- Whether thread `t` currently holds a live `LazyDepthGuard`. -/
def ThreadState.holdsGuard : ThreadState → Bool
  | .idle => false
  | .lockedEntry => false
  | .executing _ _ => true
  | .lockedCallback _ _ => true

/-- Global state of a shared `LazySbpfArena` + `N` replay threads. -/
structure ArenaProtoState where
  lockOwner : Option Tid
  activeDepth : Nat
  gen : Nat
  usedBytes : Nat
  pcOffsets : Nat → Nat
  blockEntries : List (Nat × Nat)
  threads : Tid → ThreadState
  /-- Finite list of participating thread IDs (e.g. `List.range N`, nodup). -/
  allTids : List Tid
  /-- Ghost latch: true iff a cross-modifying patch ever ran while another thread held a guard. -/
  unsafeConcurrentPatch : Bool

/-- Initial state for `N` threads (`allTids`, nodup). -/
def initState (tids : List Tid) : ArenaProtoState where
  lockOwner := none
  activeDepth := 0
  gen := 0
  usedBytes := 0
  pcOffsets := fun _ => 0
  blockEntries := []
  threads := fun _ => .idle
  allTids := tids
  unsafeConcurrentPatch := false

/-- Count of threads in `tids` currently holding `LazyDepthGuard`. -/
def countGuards (threads : Tid → ThreadState) (tids : List Tid) : Nat :=
  (tids.filter (fun t => (threads t).holdsGuard)).length

/-- Whether any thread OTHER than `t` currently holds a `LazyDepthGuard`. -/
def hasOtherGuard (threads : Tid → ThreadState) (t : Tid) (tids : List Tid) : Bool :=
  (tids.filter (fun u => decide (u ≠ t) && (threads u).holdsGuard)).length > 0

/-- Next non-zero bump-allocated offset in the arena. -/
def nextAllocOff (usedBytes : Nat) : Nat :=
  if usedBytes = 0 then 1 else usedBytes

/-- Update a thread map at a single thread ID. -/
def setThread (f : Tid → ThreadState) (t : Tid) (st : ThreadState) : Tid → ThreadState :=
  fun x => if x = t then st else f x

/-- Update `pcOffsets` at a single PC. -/
def setPcOff (f : Nat → Nat) (pc : Nat) (off : Nat) : Nat → Nat :=
  fun x => if x = pc then off else f x

/-- Exact atomic transition relation of the fixed `b29f95b` `LazySbpfArena` protocol. -/
inductive Step : ArenaProtoState → ArenaProtoState → Prop where
  /-- Thread `t` acquires `lazy_arena.lock()` upon entering `run_with_text`. -/
  | acquireEntryLock (s : ArenaProtoState) (t : Tid)
      (hMem : t ∈ s.allTids)
      (hLock : s.lockOwner = none)
      (hIdle : s.threads t = .idle) :
      Step s { s with
        lockOwner := some t
        threads := setThread s.threads t .lockedEntry }

  /-- Fast hit inside `lazy_arena.lock()`: `pcOffsets pc > 0`.
      Acquires `LazyDepthGuard` (`activeDepth += 1`) *BEFORE* releasing `lazy_arena.lock()`. -/
  | entryHitAndLaunch (s : ArenaProtoState) (t : Tid) (pc : Nat)
      (hLock : s.lockOwner = some t)
      (hSt : s.threads t = .lockedEntry)
      (hHit : s.pcOffsets pc > 0) :
      Step s { s with
        lockOwner := none
        activeDepth := s.activeDepth + 1
        threads := setThread s.threads t (.executing s.gen (s.pcOffsets pc)) }

  /-- Compile a new batch inside `lazy_arena.lock()` (no wrap).
      Appends `delta ≥ 1` bytes, pushes `(off, pc)` to `blockEntries`, then Release-publishes
      `pcOffsets[pc] = off`, optionally backpatches ONLY when `s.activeDepth = 0`,
      acquires `LazyDepthGuard` inside the lock, and releases the lock. -/
  | entryCompileAndLaunch (s : ArenaProtoState) (t : Tid) (pc delta : Nat) (doPatch : Bool)
      (hLock : s.lockOwner = some t)
      (hSt : s.threads t = .lockedEntry)
      (hDelta : delta ≥ 1)
      (hPatchGuard : doPatch = true → s.activeDepth = 0) :
      Step s { s with
        lockOwner := none
        activeDepth := s.activeDepth + 1
        usedBytes := nextAllocOff s.usedBytes + delta
        blockEntries := (nextAllocOff s.usedBytes, pc) :: s.blockEntries
        pcOffsets := setPcOff s.pcOffsets pc (nextAllocOff s.usedBytes)
        threads := setThread s.threads t (.executing s.gen (nextAllocOff s.usedBytes))
        unsafeConcurrentPatch :=
          s.unsafeConcurrentPatch || (doPatch && hasOtherGuard s.threads t s.allTids) }

  /-- Arena full inside `lazy_arena.lock()`: wrap/reset is ONLY allowed when `s.activeDepth = 0`!
      Resets `gen += 1`, clears `pcOffsets` and `blockEntries`, compiles fresh batch of size `delta ≥ 1`,
      publishes `(1, pc)`, acquires `LazyDepthGuard` inside lock, and releases lock. -/
  | entryWrapCompileAndLaunch (s : ArenaProtoState) (t : Tid) (pc delta : Nat)
      (hLock : s.lockOwner = some t)
      (hSt : s.threads t = .lockedEntry)
      (hAllowWrap : s.activeDepth = 0)
      (hDelta : delta ≥ 1) :
      Step s { s with
        lockOwner := none
        activeDepth := s.activeDepth + 1
        gen := s.gen + 1
        usedBytes := 1 + delta
        blockEntries := [(1, pc)]
        pcOffsets := setPcOff (fun _ => 0) pc 1
        threads := setThread s.threads t (.executing (s.gen + 1) 1) }

  /-- While executing (holding `LazyDepthGuard`), thread `t` jumps to an already-published
      target PC via lock-free `LBL_DISPATCH_PC` (`Acquire` load of `pcOffsets[pc] > 0`). -/
  | dispatchHit (s : ArenaProtoState) (t : Tid) (g off pc : Nat)
      (hSt : s.threads t = .executing g off)
      (hHit : s.pcOffsets pc > 0) :
      Step s { s with
        threads := setThread s.threads t (.executing g (s.pcOffsets pc)) }

  /-- While executing (holding `LazyDepthGuard`), thread `t` invokes `lazy_compile_cb`
      and acquires `lazy_arena.lock()`. -/
  | enterCallbackLock (s : ArenaProtoState) (t : Tid) (g off : Nat)
      (hLock : s.lockOwner = none)
      (hSt : s.threads t = .executing g off) :
      Step s { s with
        lockOwner := some t
        threads := setThread s.threads t (.lockedCallback g off) }

  /-- Inside `lazy_compile_cb` (`allow_wrap = false`, `allow_patch = (activeDepth ≤ 1)`):
      compiles a new batch of `delta ≥ 1` bytes, publishes `(newOff, pc)`, optionally
      backpatches ONLY when `s.activeDepth ≤ 1`, and returns to executing at `newOff`. -/
  | callbackCompile (s : ArenaProtoState) (t : Tid) (g off pc delta : Nat) (doPatch : Bool)
      (hLock : s.lockOwner = some t)
      (hSt : s.threads t = .lockedCallback g off)
      (hDelta : delta ≥ 1)
      (hPatchGuard : doPatch = true → s.activeDepth ≤ 1) :
      Step s { s with
        lockOwner := none
        usedBytes := nextAllocOff s.usedBytes + delta
        blockEntries := (nextAllocOff s.usedBytes, pc) :: s.blockEntries
        pcOffsets := setPcOff s.pcOffsets pc (nextAllocOff s.usedBytes)
        threads := setThread s.threads t (.executing g (nextAllocOff s.usedBytes))
        unsafeConcurrentPatch :=
          s.unsafeConcurrentPatch || (doPatch && hasOtherGuard s.threads t s.allTids) }

  /-- Inside `lazy_compile_cb`: another thread already compiled `pc` (`pcOffsets pc > 0`),
      so return `pcOffsets pc` without modifying arena. -/
  | callbackHit (s : ArenaProtoState) (t : Tid) (g off pc : Nat)
      (hLock : s.lockOwner = some t)
      (hSt : s.threads t = .lockedCallback g off)
      (hHit : s.pcOffsets pc > 0) :
      Step s { s with
        lockOwner := none
        threads := setThread s.threads t (.executing g (s.pcOffsets pc)) }

  /-- Thread `t` finishes BOTH JIT execution AND post-execution fault lookup
      (`lookup_entry` / `detect_header_mode`), then drops `LazyDepthGuard` (`activeDepth -= 1`). -/
  | finishAndDropGuard (s : ArenaProtoState) (t : Tid) (g off : Nat)
      (hSt : s.threads t = .executing g off) :
      Step s { s with
        activeDepth := s.activeDepth - 1
        threads := setThread s.threads t .idle }

/-- Reflexive-transitive reachability from `initState tids`. -/
inductive Reachable (tids : List Tid) : ArenaProtoState → Prop where
  | init : Reachable tids (initState tids)
  | step {s s' : ArenaProtoState} : Reachable tids s → Step s s' → Reachable tids s'

/-- Complete inductive invariant of the `b29f95b` `LazySbpfArena` protocol. -/
structure ProtocolInv (tids : List Tid) (s : ArenaProtoState) : Prop where
  tidsEq : s.allTids = tids
  /-- `activeDepth` equals the exact number of threads holding `LazyDepthGuard`. -/
  depthExact : s.activeDepth = countGuards s.threads tids
  /-- Every non-idle thread is in `tids`. -/
  activeInTids : ∀ t, s.threads t ≠ .idle → t ∈ tids
  /-- Lock owner consistency. -/
  lockConsistent : ∀ t, s.lockOwner = some t →
    s.threads t = .lockedEntry ∨ ∃ g off, s.threads t = .lockedCallback g off
  /-- Every executing or callback thread points to the CURRENT generation and in-bounds offset. -/
  execValid : ∀ t g off,
    (s.threads t = .executing g off ∨ s.threads t = .lockedCallback g off) →
    g = s.gen ∧ 0 < off ∧ off < s.usedBytes
  /-- Every published `pcOffsets[pc] > 0` is in-bounds and recorded in `blockEntries`. -/
  publishedValid : ∀ pc, s.pcOffsets pc > 0 →
    s.pcOffsets pc < s.usedBytes ∧ (s.pcOffsets pc, pc) ∈ s.blockEntries
  /-- No cross-modifying backpatch ever occurred while another thread held a guard. -/
  noConcurrentPatch : s.unsafeConcurrentPatch = false

-- ============================================================================
-- Helper theorems for `countGuards` over nodup `tids`
-- ============================================================================

private theorem filter_false_nil (l : List Tid) :
    l.filter (fun _ => false) = [] := by
  induction l with
  | nil => rfl
  | cons _ xs ih => simp [List.filter, ih]

private theorem countGuards_setThread_same (f : Tid → ThreadState) (t : Tid) (st : ThreadState)
    (hSame : st.holdsGuard = (f t).holdsGuard) :
    ∀ l : List Tid, countGuards (setThread f t st) l = countGuards f l := by
  intro l
  induction l with
  | nil => rfl
  | cons x xs ih =>
    unfold countGuards at ih ⊢
    simp only [List.filter]
    have hx : (setThread f t st x).holdsGuard = (f x).holdsGuard := by
      unfold setThread
      by_cases hxt : x = t
      · subst hxt; simp [hSame]
      · simp [hxt]
    rw [hx]
    cases (f x).holdsGuard <;> simp [ih]

private theorem countGuards_setThread_not_mem (f : Tid → ThreadState) (t : Tid) (st : ThreadState) :
    ∀ l : List Tid, t ∉ l → countGuards (setThread f t st) l = countGuards f l := by
  intro l hNotIn
  induction l with
  | nil => rfl
  | cons y ys ih =>
    have hne : y ≠ t := fun h => hNotIn (by simp [h])
    have hNotInYs : t ∉ ys := fun h => hNotIn (by simp [h])
    have ih' := ih hNotInYs
    unfold countGuards at ih' ⊢
    simp only [List.filter]
    have hy : (setThread f t st y).holdsGuard = (f y).holdsGuard := by
      unfold setThread; simp [hne]
    rw [hy]
    cases (f y).holdsGuard <;> simp [ih']

private theorem countGuards_setThread_inc (f : Tid → ThreadState) (t : Tid) (st : ThreadState)
    (hOld : (f t).holdsGuard = false) (hNew : st.holdsGuard = true) :
    ∀ l : List Tid, l.Nodup → t ∈ l →
    countGuards (setThread f t st) l = countGuards f l + 1 := by
  intro l hNodup hMem
  induction l with
  | nil => cases hMem
  | cons x xs ih =>
    rw [List.nodup_cons] at hNodup
    rcases hNodup with ⟨hNotIn, hNodupXs⟩
    unfold countGuards
    simp only [List.filter]
    by_cases hxt : x = t
    · subst hxt
      have hRest := countGuards_setThread_not_mem f x st xs hNotIn
      unfold countGuards at hRest
      have hx : (setThread f x st x).holdsGuard = true := by unfold setThread; simp [hNew]
      rw [hx, hOld]
      simp [hRest]
    · have hMemXs : t ∈ xs := by
        rcases List.mem_cons.mp hMem with h | h
        · exact absurd h.symm hxt
        · exact h
      have ih' := ih hNodupXs hMemXs
      unfold countGuards at ih'
      have hx : (setThread f t st x).holdsGuard = (f x).holdsGuard := by unfold setThread; simp [hxt]
      rw [hx]
      cases (f x).holdsGuard <;> simp [ih'] <;> omega

private theorem countGuards_setThread_dec (f : Tid → ThreadState) (t : Tid) (st : ThreadState)
    (hOld : (f t).holdsGuard = true) (hNew : st.holdsGuard = false) :
    ∀ l : List Tid, l.Nodup → t ∈ l →
    countGuards (setThread f t st) l + 1 = countGuards f l := by
  intro l hNodup hMem
  induction l with
  | nil => cases hMem
  | cons x xs ih =>
    rw [List.nodup_cons] at hNodup
    rcases hNodup with ⟨hNotIn, hNodupXs⟩
    unfold countGuards
    simp only [List.filter]
    by_cases hxt : x = t
    · subst hxt
      have hRest := countGuards_setThread_not_mem f x st xs hNotIn
      unfold countGuards at hRest
      have hx : (setThread f x st x).holdsGuard = false := by unfold setThread; simp [hNew]
      rw [hx, hOld]
      simp [hRest]
    · have hMemXs : t ∈ xs := by
        rcases List.mem_cons.mp hMem with h | h
        · exact absurd h.symm hxt
        · exact h
      have ih' := ih hNodupXs hMemXs
      unfold countGuards at ih'
      have hx : (setThread f t st x).holdsGuard = (f x).holdsGuard := by unfold setThread; simp [hxt]
      rw [hx]
      cases (f x).holdsGuard <;> simp [ih'] <;> omega

private theorem filter_other_guarded_zero_of_count_zero (f : Tid → ThreadState) (t : Tid) (l : List Tid)
    (hZero : countGuards f l = 0) :
    (l.filter (fun u => decide (u ≠ t) && (f u).holdsGuard)).length = 0 := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [countGuards, List.filter] at hZero
    cases hfx : (f x).holdsGuard with
    | true =>
      rw [hfx] at hZero
      simp at hZero
    | false =>
      rw [hfx] at hZero
      simp only [List.filter, hfx, Bool.and_false]
      exact ih hZero

private theorem filter_other_guarded_zero_of_count_le_one (f : Tid → ThreadState) (t : Tid)
    (l : List Tid) (hNodup : l.Nodup) (hMem : t ∈ l) (hSelf : (f t).holdsGuard = true)
    (hLe : countGuards f l ≤ 1) :
    (l.filter (fun u => decide (u ≠ t) && (f u).holdsGuard)).length = 0 := by
  induction l with
  | nil => cases hMem
  | cons x xs ih =>
    rw [List.nodup_cons] at hNodup
    rcases hNodup with ⟨hNotIn, hNodupXs⟩
    by_cases hxt : x = t
    · subst hxt
      unfold countGuards at hLe
      simp only [List.filter, hSelf, List.length_cons] at hLe
      have hXsZero : countGuards f xs = 0 := by
        unfold countGuards; omega
      simp only [List.filter, ne_eq, not_true_eq_false, decide_false, Bool.false_and]
      exact filter_other_guarded_zero_of_count_zero f x xs hXsZero
    · have hMemXs : t ∈ xs := by
        rcases List.mem_cons.mp hMem with h | h
        · exact absurd h.symm hxt
        · exact h
      have hXsPos : countGuards f xs ≥ 1 := by
        have hIn : t ∈ xs.filter (fun u => (f u).holdsGuard) :=
          List.mem_filter.mpr ⟨hMemXs, hSelf⟩
        unfold countGuards
        cases hFilt : xs.filter (fun u => (f u).holdsGuard) with
        | nil => rw [hFilt] at hIn; exact absurd hIn (List.not_mem_nil)
        | cons _ _ => simp
      cases hfx : (f x).holdsGuard with
      | true =>
        unfold countGuards at hLe hXsPos
        simp only [List.filter, hfx, List.length_cons] at hLe
        omega
      | false =>
        unfold countGuards at hLe
        simp only [List.filter, hfx] at hLe
        simp only [List.filter, hfx, Bool.and_false]
        exact ih hNodupXs hMemXs hLe

private theorem countGuards_zero_no_guard (f : Tid → ThreadState) (l : List Tid)
    (hZero : countGuards f l = 0) :
    ∀ t ∈ l, (f t).holdsGuard = false := by
  intro t hMem
  cases h : (f t).holdsGuard with
  | false => rfl
  | true =>
    have hIn : t ∈ l.filter (fun u => (f u).holdsGuard) :=
      List.mem_filter.mpr ⟨hMem, h⟩
    have hLen : (l.filter (fun u => (f u).holdsGuard)).length = 0 := hZero
    rw [List.length_eq_zero_iff] at hLen
    rw [hLen] at hIn
    exact absurd hIn (List.not_mem_nil)

private theorem nextAllocOff_pos (u : Nat) : 0 < nextAllocOff u := by
  unfold nextAllocOff
  split <;> omega

private theorem nextAllocOff_ge (u : Nat) : u ≤ nextAllocOff u := by
  unfold nextAllocOff
  split <;> omega

-- ============================================================================
-- Main Inductive Proof
-- ============================================================================

theorem init_protocolInv (tids : List Tid) : ProtocolInv tids (initState tids) where
  tidsEq := rfl
  depthExact := by
    simp [initState, countGuards, ThreadState.holdsGuard, filter_false_nil]
  activeInTids := by
    intro t hNe
    exact absurd rfl hNe
  lockConsistent := by
    intro t h; simp [initState] at h
  execValid := by
    intro t g off h; rcases h with h | h <;> simp [initState] at h
  publishedValid := by
    intro pc h; simp [initState] at h
  noConcurrentPatch := rfl

theorem step_preserves_protocolInv {tids : List Tid} (hNodup : tids.Nodup)
    {s s' : ArenaProtoState} (hInv : ProtocolInv tids s) (hStep : Step s s') :
    ProtocolInv tids s' := by
  cases hStep with
  | acquireEntryLock t hMem hLock hIdle =>
    refine ⟨hInv.tidsEq, ?_, ?_, ?_, ?_, hInv.publishedValid, hInv.noConcurrentPatch⟩
    · dsimp only
      rw [hInv.depthExact]
      have hSame : ThreadState.lockedEntry.holdsGuard = (s.threads t).holdsGuard := by
        rw [hIdle]; rfl
      exact (countGuards_setThread_same s.threads t .lockedEntry hSame tids).symm
    · intro u hNe
      dsimp only at hNe
      by_cases hut : u = t
      · subst hut; rw [← hInv.tidsEq]; exact hMem
      · simp [setThread, hut] at hNe
        exact hInv.activeInTids u hNe
    · intro u hu
      dsimp only at hu ⊢
      simp only [Option.some.injEq] at hu
      subst hu
      left; simp [setThread]
    · intro u g off hExec
      dsimp only at hExec ⊢
      by_cases hut : u = t
      · subst hut; simp [setThread] at hExec
      · simp [setThread, hut] at hExec
        exact hInv.execValid u g off hExec

  | entryHitAndLaunch t pc hLock hSt hHit =>
    have hMem : t ∈ tids := hInv.activeInTids t (by rw [hSt]; intro h; cases h)
    have hPub := hInv.publishedValid pc hHit
    refine ⟨hInv.tidsEq, ?_, ?_, ?_, ?_, hInv.publishedValid, hInv.noConcurrentPatch⟩
    · dsimp only
      rw [hInv.depthExact]
      have hInc := countGuards_setThread_inc s.threads t (.executing s.gen (s.pcOffsets pc))
        (by rw [hSt]; rfl) rfl tids hNodup hMem
      omega
    · intro u hNe
      dsimp only at hNe
      by_cases hut : u = t
      · subst hut; exact hMem
      · simp [setThread, hut] at hNe
        exact hInv.activeInTids u hNe
    · intro u hu; dsimp only at hu; cases hu
    · intro u g off hExec
      dsimp only at hExec ⊢
      by_cases hut : u = t
      · subst hut
        simp [setThread] at hExec
        rcases hExec with ⟨rfl, rfl⟩
        exact ⟨rfl, hHit, hPub.1⟩
      · simp [setThread, hut] at hExec
        exact hInv.execValid u g off hExec

  | entryCompileAndLaunch t pc delta doPatch hLock hSt hDelta hPatchGuard =>
    have hMem : t ∈ tids := hInv.activeInTids t (by rw [hSt]; intro h; cases h)
    have hOffPos := nextAllocOff_pos s.usedBytes
    have hOffGe := nextAllocOff_ge s.usedBytes
    refine ⟨hInv.tidsEq, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · dsimp only
      rw [hInv.depthExact]
      have hInc := countGuards_setThread_inc s.threads t (.executing s.gen (nextAllocOff s.usedBytes))
        (by rw [hSt]; rfl) rfl tids hNodup hMem
      omega
    · intro u hNe
      dsimp only at hNe
      by_cases hut : u = t
      · subst hut; exact hMem
      · simp [setThread, hut] at hNe
        exact hInv.activeInTids u hNe
    · intro u hu; dsimp only at hu; cases hu
    · intro u g off' hExec
      dsimp only at hExec ⊢
      by_cases hut : u = t
      · subst hut
        simp [setThread] at hExec
        rcases hExec with ⟨rfl, rfl⟩
        exact ⟨rfl, hOffPos, by omega⟩
      · simp [setThread, hut] at hExec
        have ⟨hg, hpos, hlt⟩ := hInv.execValid u g off' hExec
        exact ⟨hg, hpos, by omega⟩
    · intro pc' hPos
      dsimp only at hPos ⊢
      by_cases hEq : pc' = pc
      · subst hEq
        simp only [setPcOff, ↓reduceIte]
        exact ⟨by omega, List.mem_cons_self⟩
      · simp only [setPcOff, hEq, ↓reduceIte] at hPos ⊢
        have ⟨hlt, hIn⟩ := hInv.publishedValid pc' hPos
        exact ⟨by omega, List.mem_cons_of_mem _ hIn⟩
    · dsimp only
      rw [hInv.noConcurrentPatch, Bool.false_or]
      cases doPatch with
      | false => rfl
      | true =>
        have hZero := hPatchGuard rfl
        rw [hInv.depthExact] at hZero
        rw [hInv.tidsEq]
        have hOther := filter_other_guarded_zero_of_count_zero s.threads t tids hZero
        unfold hasOtherGuard
        rw [hOther]
        rfl

  | entryWrapCompileAndLaunch t pc delta hLock hSt hAllowWrap hDelta =>
    have hMem : t ∈ tids := hInv.activeInTids t (by rw [hSt]; intro h; cases h)
    have hCountZero : countGuards s.threads tids = 0 := by
      rw [← hInv.depthExact]; exact hAllowWrap
    refine ⟨hInv.tidsEq, ?_, ?_, ?_, ?_, ?_, hInv.noConcurrentPatch⟩
    · dsimp only
      rw [hInv.depthExact]
      have hInc := countGuards_setThread_inc s.threads t (.executing (s.gen + 1) 1)
        (by rw [hSt]; rfl) rfl tids hNodup hMem
      omega
    · intro u hNe
      dsimp only at hNe
      by_cases hut : u = t
      · subst hut; exact hMem
      · simp [setThread, hut] at hNe
        exact hInv.activeInTids u hNe
    · intro u hu; dsimp only at hu; cases hu
    · intro u g off hExec
      dsimp only at hExec ⊢
      by_cases hut : u = t
      · subst hut
        simp [setThread] at hExec
        rcases hExec with ⟨rfl, rfl⟩
        exact ⟨rfl, by omega, by omega⟩
      · simp [setThread, hut] at hExec
        have hUmem : u ∈ tids := by
          apply hInv.activeInTids u
          rcases hExec with h | h <;> rw [h] <;> (intro hc; cases hc)
        have hNoGuard := countGuards_zero_no_guard s.threads tids hCountZero u hUmem
        rcases hExec with h | h <;> rw [h] at hNoGuard <;> simp [ThreadState.holdsGuard] at hNoGuard
    · intro pc' hPos
      dsimp only at hPos ⊢
      by_cases hEq : pc' = pc
      · subst hEq
        simp only [setPcOff, ↓reduceIte]
        exact ⟨by omega, List.mem_cons_self⟩
      · simp only [setPcOff, hEq, ↓reduceIte] at hPos
        omega

  | dispatchHit t g off pc hSt hHit =>
    have hMem : t ∈ tids := hInv.activeInTids t (by rw [hSt]; intro h; cases h)
    have ⟨hg, _, _⟩ := hInv.execValid t g off (Or.inl hSt)
    have hPub := hInv.publishedValid pc hHit
    refine ⟨hInv.tidsEq, ?_, ?_, ?_, ?_, hInv.publishedValid, hInv.noConcurrentPatch⟩
    · dsimp only
      rw [hInv.depthExact]
      have hSame : (ThreadState.executing g (s.pcOffsets pc)).holdsGuard = (s.threads t).holdsGuard := by
        rw [hSt]; rfl
      exact (countGuards_setThread_same s.threads t (.executing g (s.pcOffsets pc)) hSame tids).symm
    · intro u hNe
      dsimp only at hNe
      by_cases hut : u = t
      · subst hut; exact hMem
      · simp [setThread, hut] at hNe
        exact hInv.activeInTids u hNe
    · intro u hu
      dsimp only at hu ⊢
      by_cases hut : u = t
      · subst hut
        have hC := hInv.lockConsistent u hu
        rw [hSt] at hC
        rcases hC with h | ⟨_, _, h⟩ <;> cases h
      · simp [setThread, hut]
        exact hInv.lockConsistent u hu
    · intro u g' off' hExec
      dsimp only at hExec ⊢
      by_cases hut : u = t
      · subst hut
        simp [setThread] at hExec
        rcases hExec with ⟨rfl, rfl⟩
        exact ⟨hg, hHit, hPub.1⟩
      · simp [setThread, hut] at hExec
        exact hInv.execValid u g' off' hExec

  | enterCallbackLock t g off hLock hSt =>
    have hMem : t ∈ tids := hInv.activeInTids t (by rw [hSt]; intro h; cases h)
    have hEv := hInv.execValid t g off (Or.inl hSt)
    refine ⟨hInv.tidsEq, ?_, ?_, ?_, ?_, hInv.publishedValid, hInv.noConcurrentPatch⟩
    · dsimp only
      rw [hInv.depthExact]
      have hSame : (ThreadState.lockedCallback g off).holdsGuard = (s.threads t).holdsGuard := by
        rw [hSt]; rfl
      exact (countGuards_setThread_same s.threads t (.lockedCallback g off) hSame tids).symm
    · intro u hNe
      dsimp only at hNe
      by_cases hut : u = t
      · subst hut; exact hMem
      · simp [setThread, hut] at hNe
        exact hInv.activeInTids u hNe
    · intro u hu
      dsimp only at hu ⊢
      simp only [Option.some.injEq] at hu
      subst hu
      right; exact ⟨g, off, by simp [setThread]⟩
    · intro u g' off' hExec
      dsimp only at hExec ⊢
      by_cases hut : u = t
      · subst hut
        simp [setThread] at hExec
        rcases hExec with ⟨rfl, rfl⟩
        exact hEv
      · simp [setThread, hut] at hExec
        exact hInv.execValid u g' off' hExec

  | callbackCompile t g off pc delta doPatch hLock hSt hDelta hPatchGuard =>
    have hMem : t ∈ tids := hInv.activeInTids t (by rw [hSt]; intro h; cases h)
    have ⟨hg, _, _⟩ := hInv.execValid t g off (Or.inr hSt)
    have hOffPos := nextAllocOff_pos s.usedBytes
    have hOffGe := nextAllocOff_ge s.usedBytes
    refine ⟨hInv.tidsEq, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · dsimp only
      rw [hInv.depthExact]
      have hSame : (ThreadState.executing g (nextAllocOff s.usedBytes)).holdsGuard = (s.threads t).holdsGuard := by
        rw [hSt]; rfl
      exact (countGuards_setThread_same s.threads t (.executing g (nextAllocOff s.usedBytes)) hSame tids).symm
    · intro u hNe
      dsimp only at hNe
      by_cases hut : u = t
      · subst hut; exact hMem
      · simp [setThread, hut] at hNe
        exact hInv.activeInTids u hNe
    · intro u hu; dsimp only at hu; cases hu
    · intro u g' off' hExec
      dsimp only at hExec ⊢
      by_cases hut : u = t
      · subst hut
        simp [setThread] at hExec
        rcases hExec with ⟨rfl, rfl⟩
        exact ⟨hg, hOffPos, by omega⟩
      · simp [setThread, hut] at hExec
        have ⟨hg', hpos', hlt'⟩ := hInv.execValid u g' off' hExec
        exact ⟨hg', hpos', by omega⟩
    · intro pc' hPos
      dsimp only at hPos ⊢
      by_cases hEq : pc' = pc
      · subst hEq
        simp only [setPcOff, ↓reduceIte]
        exact ⟨by omega, List.mem_cons_self⟩
      · simp only [setPcOff, hEq, ↓reduceIte] at hPos ⊢
        have ⟨hlt, hIn⟩ := hInv.publishedValid pc' hPos
        exact ⟨by omega, List.mem_cons_of_mem _ hIn⟩
    · dsimp only
      rw [hInv.noConcurrentPatch, Bool.false_or]
      cases doPatch with
      | false => rfl
      | true =>
        have hLe := hPatchGuard rfl
        rw [hInv.depthExact] at hLe
        rw [hInv.tidsEq]
        have hSelf : (s.threads t).holdsGuard = true := by rw [hSt]; rfl
        have hOther := filter_other_guarded_zero_of_count_le_one s.threads t tids hNodup hMem hSelf hLe
        unfold hasOtherGuard
        rw [hOther]
        rfl

  | callbackHit t g off pc hLock hSt hHit =>
    have hMem : t ∈ tids := hInv.activeInTids t (by rw [hSt]; intro h; cases h)
    have ⟨hg, _, _⟩ := hInv.execValid t g off (Or.inr hSt)
    have hPub := hInv.publishedValid pc hHit
    refine ⟨hInv.tidsEq, ?_, ?_, ?_, ?_, hInv.publishedValid, hInv.noConcurrentPatch⟩
    · dsimp only
      rw [hInv.depthExact]
      have hSame : (ThreadState.executing g (s.pcOffsets pc)).holdsGuard = (s.threads t).holdsGuard := by
        rw [hSt]; rfl
      exact (countGuards_setThread_same s.threads t (.executing g (s.pcOffsets pc)) hSame tids).symm
    · intro u hNe
      dsimp only at hNe
      by_cases hut : u = t
      · subst hut; exact hMem
      · simp [setThread, hut] at hNe
        exact hInv.activeInTids u hNe
    · intro u hu; dsimp only at hu; cases hu
    · intro u g' off' hExec
      dsimp only at hExec ⊢
      by_cases hut : u = t
      · subst hut
        simp [setThread] at hExec
        rcases hExec with ⟨rfl, rfl⟩
        exact ⟨hg, hHit, hPub.1⟩
      · simp [setThread, hut] at hExec
        exact hInv.execValid u g' off' hExec

  | finishAndDropGuard t g off hSt =>
    have hMem : t ∈ tids := hInv.activeInTids t (by rw [hSt]; intro h; cases h)
    refine ⟨hInv.tidsEq, ?_, ?_, ?_, ?_, hInv.publishedValid, hInv.noConcurrentPatch⟩
    · dsimp only
      rw [hInv.depthExact]
      have hDec := countGuards_setThread_dec s.threads t .idle
        (by rw [hSt]; rfl) rfl tids hNodup hMem
      omega
    · intro u hNe
      dsimp only at hNe
      by_cases hut : u = t
      · subst hut; simp [setThread] at hNe
      · simp [setThread, hut] at hNe
        exact hInv.activeInTids u hNe
    · intro u hu
      dsimp only at hu ⊢
      by_cases hut : u = t
      · subst hut
        have hC := hInv.lockConsistent u hu
        rw [hSt] at hC
        rcases hC with h | ⟨_, _, h⟩ <;> cases h
      · simp [setThread, hut]
        exact hInv.lockConsistent u hu
    · intro u g' off' hExec
      dsimp only at hExec ⊢
      by_cases hut : u = t
      · subst hut; simp [setThread] at hExec
      · simp [setThread, hut] at hExec
        exact hInv.execValid u g' off' hExec

theorem reachable_protocolInv {tids : List Tid} (hNodup : tids.Nodup)
    {s : ArenaProtoState} (hReach : Reachable tids s) :
    ProtocolInv tids s := by
  induction hReach with
  | init => exact init_protocolInv tids
  | step _ hStep ih => exact step_preserves_protocolInv hNodup ih hStep

-- ============================================================================
-- Top-Level Safety Theorems for `b29f95b` `LazySbpfArena`
-- ============================================================================

/-- **Theorem 1 (`no_use_after_reset`):**
    No thread can ever execute JIT code or run post-execution fault lookup
    (`lookup_entry` / `detect_header_mode`) against a stale arena generation or
    out-of-bounds offset. -/
theorem no_use_after_reset {tids : List Tid} (hNodup : tids.Nodup)
    {s : ArenaProtoState} (hReach : Reachable tids s)
    (t : Tid) (g off : Nat)
    (hActive : s.threads t = .executing g off ∨ s.threads t = .lockedCallback g off) :
    g = s.gen ∧ 0 < off ∧ off < s.usedBytes :=
  (reachable_protocolInv hNodup hReach).execValid t g off hActive

/-- **Theorem 2 (`no_concurrent_cross_modifying_patch`):**
    No RW-alias backpatch (`append_two_and_patch` with non-empty `incoming`) ever
    mutates code bytes while any other thread holds a `LazyDepthGuard`. -/
theorem no_concurrent_cross_modifying_patch {tids : List Tid} (hNodup : tids.Nodup)
    {s : ArenaProtoState} (hReach : Reachable tids s) :
    s.unsafeConcurrentPatch = false :=
  (reachable_protocolInv hNodup hReach).noConcurrentPatch

/-- **Theorem 3 (`published_pc_offsets_valid`):**
    Every published `pc_offsets[pc] > 0` points strictly within `arena.used_bytes()`
    and has already been recorded in `block_entries` before Release-publication. -/
theorem published_pc_offsets_valid {tids : List Tid} (hNodup : tids.Nodup)
    {s : ArenaProtoState} (hReach : Reachable tids s)
    (pc : Nat) (hPub : s.pcOffsets pc > 0) :
    s.pcOffsets pc < s.usedBytes ∧ (s.pcOffsets pc, pc) ∈ s.blockEntries :=
  (reachable_protocolInv hNodup hReach).publishedValid pc hPub

-- ============================================================================
-- Counterexample: Pre-fix `3539e8f4` Protocol IS UNSAFE!
-- ============================================================================

/-- Thread states of the pre-fix `3539e8f4` protocol, where `lazy_arena.lock()` was
    dropped *BEFORE* `lazy_active_depth.fetch_add(1)` (leaving an unprotected
    `unlockedPreInc g off` window between lock release and depth increment!). -/
inductive OldThreadState where
  | idle
  | lockedEntry
  | unlockedPreInc (gen : Nat) (codeOff : Nat)
  | executing (gen : Nat) (codeOff : Nat)
  deriving DecidableEq, Repr

structure OldArenaState where
  lockOwner : Option Tid
  activeDepth : Nat
  gen : Nat
  usedBytes : Nat
  threads : Tid → OldThreadState

def oldInit : OldArenaState where
  lockOwner := none
  activeDepth := 0
  gen := 0
  usedBytes := 0
  threads := fun _ => .idle

def setOldThread (f : Tid → OldThreadState) (t : Tid) (st : OldThreadState) :
    Tid → OldThreadState :=
  fun x => if x = t then st else f x

/-- Exact transition relation of the buggy `3539e8f4` protocol. -/
inductive OldStep : OldArenaState → OldArenaState → Prop where
  | acquireLock (s : OldArenaState) (t : Tid)
      (hLock : s.lockOwner = none) (hIdle : s.threads t = .idle) :
      OldStep s { s with lockOwner := some t, threads := setOldThread s.threads t .lockedEntry }
  | compileAndUnlockBeforeInc (s : OldArenaState) (t : Tid) (delta : Nat)
      (hLock : s.lockOwner = some t) (hSt : s.threads t = .lockedEntry) (hDelta : delta ≥ 1) :
      OldStep s { s with
        lockOwner := none
        usedBytes := nextAllocOff s.usedBytes + delta
        threads := setOldThread s.threads t (.unlockedPreInc s.gen (nextAllocOff s.usedBytes)) }
  | wrapAndUnlockBeforeInc (s : OldArenaState) (t : Tid) (delta : Nat)
      (hLock : s.lockOwner = some t) (hSt : s.threads t = .lockedEntry)
      (hZero : s.activeDepth = 0) (hDelta : delta ≥ 1) :
      OldStep s { s with
        lockOwner := none
        gen := s.gen + 1
        usedBytes := 1 + delta
        threads := setOldThread s.threads t (.unlockedPreInc (s.gen + 1) 1) }
  | incAndExecute (s : OldArenaState) (t : Tid) (g off : Nat)
      (hSt : s.threads t = .unlockedPreInc g off) :
      OldStep s { s with
        activeDepth := s.activeDepth + 1
        threads := setOldThread s.threads t (.executing g off) }

inductive OldReachable : OldArenaState → Prop where
  | init : OldReachable oldInit
  | step {s s'} : OldReachable s → OldStep s s' → OldReachable s'

/-- **Theorem 4 (`old_3539e8f4_protocol_unsafe`):**
    Concrete 2-thread counterexample proving that the pre-fix `3539e8f4` protocol
    violates `no_use_after_reset` (`g ≠ s.gen`). -/
theorem old_3539e8f4_protocol_unsafe :
    ∃ s : OldArenaState, OldReachable s ∧
      ∃ t g off, s.threads t = .executing g off ∧ g ≠ s.gen := by
  let s1 : OldArenaState :=
    { oldInit with lockOwner := some 0, threads := setOldThread oldInit.threads 0 .lockedEntry }
  have h1 : OldStep oldInit s1 := OldStep.acquireLock oldInit 0 rfl rfl
  let s2 : OldArenaState :=
    { s1 with lockOwner := none, usedBytes := nextAllocOff s1.usedBytes + 64,
              threads := setOldThread s1.threads 0 (.unlockedPreInc 0 (nextAllocOff s1.usedBytes)) }
  have h2 : OldStep s1 s2 :=
    OldStep.compileAndUnlockBeforeInc s1 0 64 rfl (by simp [s1, setOldThread]) (by omega)
  let s3 : OldArenaState :=
    { s2 with lockOwner := some 1, threads := setOldThread s2.threads 1 .lockedEntry }
  have h3 : OldStep s2 s3 :=
    OldStep.acquireLock s2 1 rfl (by simp [s2, s1, oldInit, setOldThread])
  let s4 : OldArenaState :=
    { s3 with lockOwner := none, gen := 1, usedBytes := 1 + 64,
              threads := setOldThread s3.threads 1 (.unlockedPreInc 1 1) }
  have h4 : OldStep s3 s4 :=
    OldStep.wrapAndUnlockBeforeInc s3 1 64 rfl (by simp [s3, setOldThread]) rfl (by omega)
  let s5 : OldArenaState :=
    { s4 with activeDepth := 1,
              threads := setOldThread s4.threads 0 (.executing 0 1) }
  have h5 : OldStep s4 s5 :=
    OldStep.incAndExecute s4 0 0 1 (by simp [s4, s3, s2, s1, oldInit, setOldThread, nextAllocOff])
  refine ⟨s5, ?_, 0, 0, 1, by simp [s5, setOldThread], by decide⟩
  exact OldReachable.step
    (OldReachable.step
      (OldReachable.step
        (OldReachable.step
          (OldReachable.step OldReachable.init h1) h2) h3) h4) h5

end LeanSvmJit.LazyArenaConcurrency
