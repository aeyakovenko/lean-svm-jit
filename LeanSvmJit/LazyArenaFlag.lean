/-!
# The lazy arena: who may run code while it is reset or patched

`LazyArenaConcurrency` models the protocol of `b29f95b`, where a thread took the lock before it ran code. Since then a
warm start takes no lock (`sbpf_jit.rs`, `lazy_fast`). This models what runs today:

* A warm start adds 1 to one of 16 counters, and then reads the flag `wrapping`. Up: it takes its 1 back and goes the
  cold way. Down: it reads where its code is and runs it, and takes its 1 back when it is done.
* A cold start, and a program that reaches code that is not there, take the lock to compile. Before it resets the arena
  or patches code in place, the holder puts the flag up and reads the counters one by one. If they hold nobody else, it
  goes on, and puts the flag down when it is done. If not, it puts it down at once and only adds code.

A `Run` is one start of a program, not a thread: a program that calls itself is two of them, and both are counted.

ASSUMED: the steps happen one after the other. In the code each side writes (its counter, the flag), then has a `SeqCst`
fence, then reads (the flag, the counters), so one of the two sees the other. Not modeled: where the code of an
instruction is, the first compilation (before it nothing can be warm), and what patching does.
-/
set_option autoImplicit false

namespace LeanSvmJit.LazyArenaFlag

abbrev Run := Nat

/-- Where a run is. `g` is the generation of the code that it runs: each reset makes a new one. A holder of the lock that
came from running code has `some g`, one that is at its start has `none`. -/
inductive At where
  | idle
  | counted
  /-- It has seen the flag down. -/
  | entered
  | running (g : Nat)
  | holding (code : Option Nat)
  /-- The flag is up, and the first `k` counters held nobody else. -/
  | looking (code : Option Nat) (k : Nat)
  /-- It may reset (if it runs no code itself) or patch. -/
  | alone (code : Option Nat)

/-- The generation of the code that a run is in. -/
def At.code : At → Option Nat
  | .running g => some g
  | .holding c | .looking c _ | .alone c => c
  | _ => none

/-- Whether it reads where code is, or is in code. -/
def At.uses : At → Bool
  | .entered => true
  | a => a.code.isSome

def At.isCounted : At → Bool
  | .counted => true
  | a => a.uses

def At.hasLock : At → Bool
  | .holding _ | .looking _ _ | .alone _ => true
  | _ => false

def At.hasFlag : At → Bool
  | .looking _ _ | .alone _ => true
  | _ => false

structure State where
  lock : Option Run
  flag : Bool
  /-- How often the arena was reset. -/
  gen : Nat
  at_ : Run → At

def init : State := ⟨none, false, 0, fun _ => .idle⟩

def State.move (s : State) (r : Run) (a : At) : State :=
  { s with at_ := fun x => if x = r then a else s.at_ x }

private theorem move_move (s : State) (r : Run) (a b : At) : (s.move r a).move r b = s.move r b := by
  simp only [State.move, State.mk.injEq, true_and]
  funext x
  split <;> rfl

/-- One step of one run. `counter` says which of the 16 counters each run uses; several can share one. With
`reads = false` a warm start does not read the flag. -/
inductive Step (reads : Bool) (counter : Run → Fin 16) : State → State → Prop where
  | count (s r) : s.at_ r = .idle → Step reads counter s (s.move r .counted)
  | turnBack (s r) : s.at_ r = .counted → s.flag = true → Step reads counter s (s.move r .idle)
  | enter (s r) : s.at_ r = .counted → (reads = true → s.flag = false) → Step reads counter s (s.move r .entered)
  /-- There is no code yet for where it starts. -/
  | miss (s r) : s.at_ r = .entered → Step reads counter s (s.move r .idle)
  | go (s r) : s.at_ r = .entered → Step reads counter s (s.move r (.running s.gen))
  | finish (s r g) : s.at_ r = .running g → Step reads counter s (s.move r .idle)
  /-- A cold start. -/
  | lock (s r) : s.at_ r = .idle → s.lock = none → Step reads counter s ({ s with lock := some r }.move r (.holding none))
  /-- The code is there now. It is counted before it gives the lock back. -/
  | start (s r) : s.at_ r = .holding none → Step reads counter s ({ s with lock := none }.move r (.running s.gen))
  | giveUp (s r) : s.at_ r = .holding none → Step reads counter s ({ s with lock := none }.move r .idle)
  /-- A running program needs code that is not there. -/
  | ask (s r g) : s.at_ r = .running g → s.lock = none →
      Step reads counter s ({ s with lock := some r }.move r (.holding (some g)))
  | goOn (s r g) : s.at_ r = .holding (some g) → Step reads counter s ({ s with lock := none }.move r (.running g))
  | flagUp (s r c) : s.at_ r = .holding c → Step reads counter s ({ s with flag := true }.move r (.looking c 0))
  | look (s r c k) : s.at_ r = .looking c k → k < 16 →
      (∀ x, x ≠ r → (s.at_ x).isCounted = true → (counter x).val ≠ k) → Step reads counter s (s.move r (.looking c (k + 1)))
  | seenAll (s r c) : s.at_ r = .looking c 16 → Step reads counter s (s.move r (.alone c))
  | reset (s r) : s.at_ r = .alone none → Step reads counter s { s with gen := s.gen + 1 }
  | flagDown (s r c) : ((∃ k, s.at_ r = .looking c k) ∨ s.at_ r = .alone c) →
      Step reads counter s ({ s with flag := false }.move r (.holding c))

inductive Reachable (reads : Bool) (counter : Run → Fin 16) : State → Prop where
  | init : Reachable reads counter init
  | step (s s') : Reachable reads counter s → Step reads counter s s' → Reachable reads counter s'

structure Inv (counter : Run → Fin 16) (s : State) : Prop where
  lock : ∀ r, (s.at_ r).hasLock = true → s.lock = some r
  flag : ∀ r, (s.at_ r).hasFlag = true → s.flag = true
  code : ∀ r g, (s.at_ r).code = some g → g = s.gen
  looked : ∀ r c k, s.at_ r = .looking c k → ∀ x, x ≠ r → (s.at_ x).uses = true → k ≤ (counter x).val
  alone : ∀ r c, s.at_ r = .alone c → ∀ x, x ≠ r → (s.at_ x).uses = false

theorem inv_step {counter s s'} (inv : Inv counter s) (step : Step true counter s s') : Inv counter s' := by
  obtain ⟨hl, hf, hc, hk, ha⟩ := inv
  have both : ∀ a : At, a.hasFlag = true → a.hasLock = true := by intro a; cases a <;> simp [At.hasFlag, At.hasLock]
  have one : ∀ r x, (s.at_ r).hasLock = true → (s.at_ x).hasFlag = true → r = x := by
    intro r x h h'
    exact Option.some.inj ((hl r h).symm.trans (hl x (both _ h')))
  cases step <;> constructor <;> simp only [State.move] <;>
    grind [At.code, At.uses, At.isCounted, At.hasLock, At.hasFlag]

theorem inv_of_reachable {counter s} (h : Reachable true counter s) : Inv counter s := by
  induction h with
  | init => constructor <;> simp [init, At.code, At.uses, At.hasLock, At.hasFlag]
  | step _ _ _ step ih => exact inv_step ih step

/-- No run is ever in code of an arena that was reset since. -/
theorem no_code_from_before_a_reset {counter s} (h : Reachable true counter s) (r : Run) (g : Nat)
    (runs : (s.at_ r).code = some g) : g = s.gen :=
  (inv_of_reachable h).code r g runs

/-- While one run may reset the arena or patch code, no other reads where code is, or is in code. -/
theorem nobody_else_while_alone {counter s} (h : Reachable true counter s) (r : Run) (c : Option Nat)
    (alone : s.at_ r = .alone c) (x : Run) (other : x ≠ r) : (s.at_ x).uses = false :=
  (inv_of_reachable h).alone r c alone x other

/-- The flag is needed: if a warm start did not read it, a run could be in code from before a reset. -/
theorem without_the_flag_old_code_runs (counter : Run → Fin 16) :
    ∃ s, Reachable false counter s ∧ ∃ r g, s.at_ r = .running g ∧ g ≠ s.gen := by
  let held : State := { init with lock := some 0 }
  let looking (k : Nat) : State := { held with flag := true }.move 0 (.looking none k)
  have first : Reachable false counter (looking 0) := by
    have one := Reachable.step _ _ .init (Step.lock (reads := false) (counter := counter) init 0 rfl rfl)
    have two := Reachable.step _ _ one (Step.flagUp _ 0 none (by simp [State.move]))
    have same : Reachable false counter (({ held with flag := true }.move 0 (.holding none)).move 0 (.looking none 0)) := two
    rwa [move_move] at same
  have all : ∀ k, k ≤ 16 → Reachable false counter (looking k) := by
    intro k
    induction k with
    | zero => exact fun _ => first
    | succ k ih =>
      intro le
      have next := Reachable.step _ _ (ih (by omega)) (Step.look _ 0 none k (by simp [looking, State.move]) (by omega)
        (by intro x ne; simp [looking, held, init, State.move, ne, At.isCounted, At.uses, At.code]))
      rwa [move_move] at next
  have a := Reachable.step _ _ (all 16 (Nat.le_refl _)) (Step.seenAll _ 0 none (by simp [looking, State.move]))
  have b := Reachable.step _ _ a (Step.count _ 1 (by simp [looking, held, init, State.move]))
  have c := Reachable.step _ _ b (Step.enter _ 1 (by simp [State.move]) (by simp))
  have d := Reachable.step _ _ c (Step.go _ 1 (by simp [State.move]))
  have e := Reachable.step _ _ d (Step.reset _ 0 (by simp [State.move]))
  exact ⟨_, e, 1, 0, by simp [State.move, looking, held, init], by simp [State.move, looking, held, init]⟩

end LeanSvmJit.LazyArenaFlag
