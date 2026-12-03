/- Finite-support verification of the shared-tail and suffix-performance bridges. -/
import Mathlib

open scoped BigOperators

set_option autoImplicit false

namespace SmpcOrdering

section Shared

variable {Scenario : Type}

/-- The probability times curvature of each branch is represented by its weight. -/
theorem weightedSquare (scenarios : Finset Scenario) (weight target : Scenario → ℝ)
    (mean u : ℝ)
    (hmean : (∑ i ∈ scenarios, weight i * target i) =
      (∑ i ∈ scenarios, weight i) * mean) :
    (∑ i ∈ scenarios, weight i * (u - target i) ^ 2) =
      (∑ i ∈ scenarios, weight i * (target i - mean) ^ 2) +
      (∑ i ∈ scenarios, weight i) * (u - mean) ^ 2 := by
  have hzero : (∑ i ∈ scenarios, weight i * (target i - mean)) = 0 := by
    simp_rw [mul_sub]
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hmean, sub_self]
  have hquad : (∑ i ∈ scenarios, weight i * (u - mean) ^ 2) =
      (∑ i ∈ scenarios, weight i) * (u - mean) ^ 2 := by
    rw [Finset.sum_mul]
  have hcross : (∑ i ∈ scenarios, (2 * (u - mean)) * (weight i * (target i - mean))) =
      (2 * (u - mean)) * (∑ i ∈ scenarios, weight i * (target i - mean)) := by
    rw [Finset.mul_sum]
  calc
    (∑ i ∈ scenarios, weight i * (u - target i) ^ 2) =
        ∑ i ∈ scenarios, (weight i * (target i - mean) ^ 2 + weight i * (u - mean) ^ 2 -
          (2 * (u - mean)) * (weight i * (target i - mean))) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by
      rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, hquad, hcross, hzero]
      ring

/-- A distance-minimizing feasible offset minimizes the conditional append cost. -/
theorem sharedAppendMinimum (scenarios : Finset Scenario)
    (weight target benefit : Scenario → ℝ) (mean nearest : ℝ) (hard : ℝ → Prop)
    (hmean : (∑ i ∈ scenarios, weight i * target i) =
      (∑ i ∈ scenarios, weight i) * mean)
    (hfeas : hard nearest)
    (hnearest : ∀ u, hard u →
      (∑ i ∈ scenarios, weight i) * (nearest - mean) ^ 2 ≤
        (∑ i ∈ scenarios, weight i) * (u - mean) ^ 2) :
    (hard nearest ∧ ∀ u, hard u →
      (∑ i ∈ scenarios, (weight i * (nearest - target i) ^ 2 - benefit i)) ≤
        (∑ i ∈ scenarios, (weight i * (u - target i) ^ 2 - benefit i))) ∧
    (∑ i ∈ scenarios, (weight i * (nearest - target i) ^ 2 - benefit i)) =
      -(∑ i ∈ scenarios, benefit i) +
      (∑ i ∈ scenarios, weight i * (target i - mean) ^ 2) +
      (∑ i ∈ scenarios, weight i) * (nearest - mean) ^ 2 := by
  constructor
  · refine ⟨hfeas, ?_⟩
    intro u hu
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib,
      weightedSquare scenarios weight target mean nearest hmean,
      weightedSquare scenarios weight target mean u hmean]
    linarith [hnearest u hu]
  · rw [Finset.sum_sub_distrib, weightedSquare scenarios weight target mean nearest hmean]
    ring

/-- The scalar root threshold compares tail relief with the physical action cost. -/
theorem rootSecant (hard : ℝ → Prop) (tail : ℝ → ℝ) (b curvature : ℝ) (hb : hard b) :
    (hard b ∧ ∀ u, hard u → tail b ≤ curvature * (u - b) ^ 2 + tail u) ↔
      (∀ u, hard u → tail b - tail u ≤ curvature * (u - b) ^ 2) := by
  constructor
  · intro h u hu
    linarith [h.2 u hu]
  · intro h
    refine ⟨hb, ?_⟩
    intro u hu
    linarith [h u hu]

/-- Every minimizer deviates from the baseline when a feasible trial crosses the threshold. -/
theorem strictRootDeviation (hard : ℝ → Prop) (tail : ℝ → ℝ) (b curvature picked trial : ℝ)
    (hc : 0 < curvature) (ht : hard trial)
    (hmin : ∀ u, hard u →
      curvature * (picked - b)^2 + tail picked ≤ curvature * (u - b)^2 + tail u)
    (htrial : curvature * (trial - b)^2 < tail b - tail trial) :
    0 < curvature * (picked - b)^2 := by
  have hne : picked ≠ b := by
    intro heq
    have hl := hmin trial ht
    rw [heq, sub_self] at hl
    nlinarith
  exact mul_pos hc (sq_pos_of_ne_zero (sub_ne_zero.mpr hne))

/-- Inner and outer quadratic models bracket the actual saving. -/
theorem replanningBracket (q lower upper : ℝ → ℝ) (hard inner outer : ℝ → Prop)
    (incumbent optimum si so : ℝ)
    (hopt : hard optimum)
    (hmin : ∀ u, hard u → q optimum ≤ q u)
    (hout : ∀ u, hard u → outer (u - incumbent))
    (hlower : ∀ u, hard u → lower (u - incumbent) ≤ q u - q incumbent)
    (houter : ∀ z, outer z → -lower z ≤ so)
    (trial : ℝ) (hinner : inner trial)
    (hin : ∀ z, inner z → hard (incumbent + z))
    (hupper : ∀ z, inner z → q (incumbent + z) - q incumbent ≤ upper z)
    (htrial : si ≤ -upper trial) :
    si ≤ q incumbent - q optimum ∧ q incumbent - q optimum ≤ so := by
  constructor
  · linarith [hmin (incumbent + trial) (hin trial hinner), hupper trial hinner]
  · linarith [hlower optimum hopt, houter (optimum - incumbent) (hout optimum hopt)]

/-- Certified residual append cost forces reversal under a finite occupation law. -/
theorem reversalFromAppend (scenarios : Finset Scenario)
    (mass appendCost saving upper error : Scenario → ℝ) (gap : ℝ)
    (hprob : ∀ i ∈ scenarios, 0 ≤ mass i)
    (hbound : ∀ i ∈ scenarios, saving i ≤ upper i)
    (hgap : gap = ∑ i ∈ scenarios, mass i * (appendCost i - saving i + error i))
    (hpositive : 0 < ∑ i ∈ scenarios, mass i * (appendCost i - upper i + error i)) :
    0 < gap := by
  rw [hgap]
  apply lt_of_lt_of_le hpositive
  apply Finset.sum_le_sum
  intro i hi
  apply mul_le_mul_of_nonneg_left _ (hprob i hi)
  linarith [hbound i hi]

/-- Conditional response variance lower-bounds actual savings, even for active rows. -/
theorem innovationSaving (scenarios : Finset Scenario)
    (weight response saving : Scenario → ℝ) (mean incumbent : ℝ)
    (hweight : 0 ≤ ∑ i ∈ scenarios, weight i)
    (hmean : (∑ i ∈ scenarios, weight i * response i) =
      (∑ i ∈ scenarios, weight i) * mean)
    (hgrowth : ∀ i ∈ scenarios, weight i * (incumbent - response i)^2 ≤ saving i) :
    (∑ i ∈ scenarios, weight i * (response i - mean)^2) ≤ ∑ i ∈ scenarios, saving i := by
  have hsum := Finset.sum_le_sum hgrowth
  rw [weightedSquare scenarios weight response mean incumbent hmean] at hsum
  linarith [mul_nonneg hweight (sq_nonneg (incumbent - mean))]

end Shared

section Suffix

variable {State Input Param Disturbance : Type}

/-- The empty option denotes execution of the baseline feedback. -/
def act (policy : State → Param → Input) (beta : State → Input)
    (x : State) : Option Param → Input
  | none => beta x
  | some p => policy x p

/-- Every disturbance branch must satisfy the hard graph and terminal condition. -/
def feasible (f : State → Input → Disturbance → State) (policy : State → Param → Input)
    (beta : State → Input) (safe : State → Input → Prop) (terminal : State → Prop) :
    List (Option Param) → State → Prop
  | [], x => terminal x
  | p :: ps, x =>
    safe x (act policy beta x p) ∧
    ∀ w, feasible f policy beta safe terminal ps (f x (act policy beta x p) w)

/-- Appending a baseline action is feasible on the entire robust subtree. -/
theorem appendFeasible (f : State → Input → Disturbance → State)
    (policy : State → Param → Input) (beta : State → Input)
    (safe : State → Input → Prop) (terminal : State → Prop)
    (hbase : ∀ x, terminal x → safe x (beta x) ∧ ∀ w, terminal (f x (beta x) w))
    (plan : List (Option Param)) (x : State)
    (hx : feasible f policy beta safe terminal plan x) :
    feasible f policy beta safe terminal (plan ++ [none]) x := by
  induction plan generalizing x with
  | nil =>
    simpa only [List.nil_append, feasible, act] using
      (hbase x (show terminal x from hx))
  | cons p ps ih =>
    change safe x (act policy beta x p) ∧
      (∀ w, feasible f policy beta safe terminal ps (f x (act policy beta x p) w)) at hx
    change safe x (act policy beta x p) ∧
      (∀ w, feasible f policy beta safe terminal (ps ++ [none]) (f x (act policy beta x p) w))
    exact ⟨hx.1, fun w => ih _ (hx.2 w)⟩

/-- Feasible shift at an observed successor, including at an active constraint. -/
theorem shiftFeasible (f : State → Input → Disturbance → State)
    (policy : State → Param → Input) (beta : State → Input)
    (safe : State → Input → Prop) (terminal : State → Prop)
    (hbase : ∀ x, terminal x → safe x (beta x) ∧ ∀ w, terminal (f x (beta x) w))
    (head : Option Param) (tail : List (Option Param)) (x : State) (w : Disturbance)
    (hx : feasible f policy beta safe terminal (head :: tail) x) :
    feasible f policy beta safe terminal (tail ++ [none]) (f x (act policy beta x head) w) :=
  appendFeasible f policy beta safe terminal hbase tail _ (hx.2 w)

/-- Finite-support conditional expectation of a scored plan. -/
def planCost (f : State → Input → Disturbance → State) (policy : State → Param → Input)
    (beta : State → Input) (scenarios : Finset Disturbance) (mass : Disturbance → ℝ)
    (score : State → Input → ℝ) : List (Option Param) → State → ℝ
  | [], _ => 0
  | p :: ps, x =>
      score x (act policy beta x p) +
        ∑ w ∈ scenarios, mass w * planCost f policy beta scenarios mass score ps
          (f x (act policy beta x p) w)

/-- A zero-score baseline append preserves a plan's conditional value. -/
theorem appendZeroCost (f : State → Input → Disturbance → State)
    (policy : State → Param → Input) (beta : State → Input)
    (scenarios : Finset Disturbance) (mass : Disturbance → ℝ) (score : State → Input → ℝ)
    (hz : ∀ x, score x (beta x) = 0) (plan : List (Option Param)) (x : State) :
    planCost f policy beta scenarios mass score (plan ++ [none]) x =
      planCost f policy beta scenarios mass score plan x := by
  induction plan generalizing x with
  | nil => simp [planCost, act, hz]
  | cons p ps ih =>
    change score x (act policy beta x p) +
        (∑ w ∈ scenarios, mass w * planCost f policy beta scenarios mass score (ps ++ [none])
          (f x (act policy beta x p) w)) =
      score x (act policy beta x p) +
        (∑ w ∈ scenarios, mass w * planCost f policy beta scenarios mass score ps
          (f x (act policy beta x p) w))
    congr 1
    exact Finset.sum_congr rfl (fun w _ => by rw [ih])

/-- Actual conditional shift removes precisely the executed score. -/
theorem conditionalShift (f : State → Input → Disturbance → State)
    (policy : State → Param → Input) (beta : State → Input)
    (scenarios : Finset Disturbance) (mass : Disturbance → ℝ) (score : State → Input → ℝ)
    (hz : ∀ x, score x (beta x) = 0)
    (head : Option Param) (tail : List (Option Param)) (x : State) :
    (∑ w ∈ scenarios, mass w * planCost f policy beta scenarios mass score (tail ++ [none])
      (f x (act policy beta x head) w)) =
    planCost f policy beta scenarios mass score (head :: tail) x -
      score x (act policy beta x head) := by
  simp_rw [appendZeroCost f policy beta scenarios mass score hz tail]
  rw [planCost]
  ring

/-- Switched drift with actual plan scores and a state-observation-dependent update. -/
theorem switchedDrift (f : State → Input → Disturbance → State)
    (policy : State → Param → Input) (beta : State → Input)
    (scenarios : Finset Disturbance) (mass : Disturbance → ℝ) (score : State → Input → ℝ)
    (hz : ∀ x, score x (beta x) = 0)
    (head : Option Param) (tail : List (Option Param)) (x : State)
    (potential : State → ℝ) (ell residual penalty reference : ℝ)
    (newShift newChosen : Disturbance → ℝ)
    (hscore : score x (act policy beta x head) =
      ell - residual + penalty +
      (∑ w ∈ scenarios, mass w * potential (f x (act policy beta x head) w)) - potential x) :
    let oldShift := fun w => planCost f policy beta scenarios mass score (tail ++ [none])
        (f x (act policy beta x head) w) + potential (f x (act policy beta x head) w)
    let oldValue := planCost f policy beta scenarios mass score (head :: tail) x + potential x
    ell - reference + (∑ w ∈ scenarios, mass w * newChosen w) - oldValue =
      residual - reference - penalty +
        (∑ w ∈ scenarios, mass w * ((newShift w - oldShift w) - (newShift w - newChosen w))) := by
  dsimp only
  have hc := conditionalShift f policy beta scenarios mass score hz head tail x
  simp_rw [sub_sub_sub_cancel_left, mul_sub, mul_add, Finset.sum_sub_distrib, Finset.sum_add_distrib]
  linarith

end Suffix

section FiniteBudget

/-- Telescoping the stored-potential increments needs no convergence hypothesis. -/
theorem sumChanges (v : ℕ → ℝ) (T : ℕ) :
    (∑ t ∈ Finset.range T, (v (t + 1) - v t)) = v T - v 0 := by
  induction T with
  | zero => simp
  | succ n ih => rw [Finset.sum_range_succ, ih]; ring

/-- Strict finite ordering whenever verified savings exceed the error and boundary. -/
theorem finiteStrictOrdering (ell r k saving storage : ℕ → ℝ)
    (T : ℕ) (J : ℝ)
    (hstep : ∀ t ∈ Finset.range T,
      ell t - J + (storage (t + 1) - storage t) = r t + k t - saving t)
    (hbudget : storage 0 - storage T + (∑ t ∈ Finset.range T, (r t + k t)) <
      (∑ t ∈ Finset.range T, saving t)) :
    (∑ t ∈ Finset.range T, (ell t - J)) < 0 := by
  have hh :
      (∑ t ∈ Finset.range T, ((ell t - J) + (storage (t + 1) - storage t))) =
        ∑ t ∈ Finset.range T, ((r t + k t) - saving t) := Finset.sum_congr rfl hstep
  have hleft :
      (∑ t ∈ Finset.range T, ((ell t - J) + (storage (t + 1) - storage t))) =
        (∑ t ∈ Finset.range T, (ell t - J)) + (storage T - storage 0) := by
    rw [Finset.sum_add_distrib, sumChanges]
  have hright :
      (∑ t ∈ Finset.range T, ((r t + k t) - saving t)) =
        (∑ t ∈ Finset.range T, (r t + k t)) - (∑ t ∈ Finset.range T, saving t) :=
    Finset.sum_sub_distrib (fun t => r t + k t) saving
  rw [hleft, hright] at hh
  linarith

/-- Discrete summation by parts for the triangular policy-evaluation weights. -/
theorem triangularDifference (z : ℕ → ℝ) (m : ℕ) :
    (∑ j ∈ Finset.range m, ((m : ℝ) - (j : ℝ)) * (z (j + 1) - z j)) =
      (∑ j ∈ Finset.range m, z (j + 1)) - (m : ℝ) * z 0 := by
  induction m with
  | zero => simp
  | succ n ih =>
    have hsum :
        (∑ j ∈ Finset.range n, (((n : ℝ) + 1) - (j : ℝ)) * (z (j + 1) - z j)) =
        (∑ j ∈ Finset.range n, ((n : ℝ) - (j : ℝ)) * (z (j + 1) - z j)) +
        (∑ j ∈ Finset.range n, (z (j + 1) - z j)) := by
      rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro j _
      ring
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Nat.cast_succ, hsum, ih, sumChanges]
    ring

end FiniteBudget

section ExactCertificates

/-- The second-moment stage cost formula for the original scalar model. -/
def scalarCost (gain : ℚ) : ℚ :=
  ((4 / 5 : ℚ) + gain^2) / (32 * (1 - (2 - gain)^2 - gain^2 / 32))

/-- The scalar example has a strictly positive exact closed-loop gap. -/
theorem originalScalarGap :
    scalarCost (64 / 41) - scalarCost (8 / 5) = 87 / 467020 ∧
      0 < scalarCost (64 / 41) - scalarCost (8 / 5) := by
  norm_num [scalarCost]

/-- The exact shared profile's excess is its quadratic distance from the selected root. -/
theorem exactSharedProfile (x u : ℚ) :
    let k : ℚ := 2 / 5
    let b : ℚ := 5 / 16
    let g := k / (1 + (1 / 4 : ℚ) * (k - b)^2)
    let profile := fun a : ℚ => (9 / 4 : ℚ) *
      ((a - k * x)^2 + (k - b)^2 * ((1 / 4 : ℚ) * a^2 + 9 / 2048))
    profile u - profile (g * x) =
      (9 / 4 : ℚ) * (1 + (1 / 4 : ℚ) * (k - b)^2) * (u - g * x)^2 := by
  dsimp only
  ring

/-- Stage excess for the exact-bias shared model at its closed-form stochastic gain. -/
theorem exactSharedGap :
    let k : ℚ := 2 / 5
    let b : ℚ := 5 / 16
    let g := k / (1 + (1 / 4 : ℚ) * (k - b)^2)
    let loss := (9 / 4 : ℚ) * (g - k)^2 * (9 / 2048 : ℚ) /
      (1 - ((1 / 10 : ℚ) + g)^2 - g^2 / 4)
    g = 10240 / 25649 ∧ loss = 7203 / 886881350144 ∧ 0 < loss := by
  norm_num

/-- The larger signed-mode witness has a stage-cost excess above 2.8 percent of its baseline. -/
theorem signedModeGap :
    let t : ℚ := 13 / 20
    let b : ℚ := 3 / 4
    let g := 1 / (1 + t * (1 - b)^2)
    let c := ((13 / 40 : ℚ) + g / 40)^2 + t * g^2
    let J : ℚ := 9 / 3200
    let excess := (8241 / 1600 : ℚ) * (g - 1)^2 * J / (1 - c)
    g = 320 / 333 ∧ c < 1 ∧ excess = 321399 / 4046211200 ∧ 28 / 1000 < excess / J := by
  norm_num

/-- The positive-mode witness has a stage-cost excess above 0.37 percent of its baseline. -/
theorem positiveModeGap :
    let t : ℚ := 11 / 40
    let b : ℚ := 5 / 4
    let g := 1 / (1 + t * (1 - b)^2)
    let c := (-(47 / 20 : ℚ) + (37 / 20 : ℚ) * g)^2 + t * g^2
    let J : ℚ := 9 / 3200
    let excess := (2379 / 400 : ℚ) * (g - 1)^2 * J / (1 - c)
    g = 640 / 651 ∧ c < 1 ∧ excess = 287859 / 27242492800 ∧ 37 / 10000 < excess / J := by
  norm_num

/-- The hard sector with positive actuator gains has an exact stage gap above 2.8 percent. -/
theorem sectorModeGap :
    let t : ℚ := 13 / 50
    let d : ℚ := 23 / 100
    let g := 1 + d^2 * ((7 / 4 : ℚ) * (13 / 20) - t) / (1 + d^2 * ((7 / 4 : ℚ)^2 + t))
    let c := (-(12 / 5 : ℚ) + (7 / 4 : ℚ) * g)^2 + t * g^2
    let J : ℚ := 1 / 1250
    let excess := (2829 / 400 : ℚ) * (g - 1)^2 * J / (1 - c)
    g = 4888720 / 4703041 ∧ 1 < g ∧ c < 1 ∧
      excess = 97534558954989 / 4220334593311220000 ∧ 28 / 1000 < excess / J := by
  norm_num

/-- Rational arithmetic in the lower bound for the softened input sector. -/
theorem sectorToleranceBound :
    let displacement : ℚ := (378 / 10000) / (5 / 8)
    let correction : ℚ := (35 / 100) * (1 / 2000) / (245 / 10000)
    correction < displacement ∧
      (25 / 1000 : ℚ) < (706 / 100 : ℚ) * displacement^2 ∧
      (2 / 100 : ℚ) < (706 / 100 : ℚ) * (displacement - correction)^2 := by
  norm_num

/-- The explicit conditional-variance constant in the active coupled certificate. -/
theorem coupledMargin :
    ((1 / 18 : ℚ)^2 / (2 * (28 / 5 : ℚ) * 128)) = 5 / 2322432 ∧
      (0 : ℚ) < 5 / 2322432 := by
  norm_num

/-- The unpenalized block has the stronger verified triangular-evaluation margin. -/
theorem coupledTriangularMargin :
    2 * (1 / 18 : ℚ)^2 / (128 * (28 / 5 : ℚ)) = 5 / 580608 ∧
      (0 : ℚ) < 5 / 580608 := by
  norm_num

/-- The stronger active-row example has the stated fixed and triangular relative margins. -/
theorem strongerCoupledMargins :
    let baseline : ℚ := 93184 / 1568367
    let fixed := 2 * (1 / 50 : ℚ)^2 / (14 / 5 : ℚ)
    let triangular := 2 * (3 / 16 : ℚ)^2 / (72 * (14 / 5 : ℚ))
    fixed = 1 / 3500 ∧ triangular = 5 / 14336 ∧
      48 / 10000 < fixed / baseline ∧ 58 / 10000 < triangular / baseline := by
  norm_num

end ExactCertificates
end SmpcOrdering

#print axioms SmpcOrdering.sharedAppendMinimum
#print axioms SmpcOrdering.rootSecant
#print axioms SmpcOrdering.strictRootDeviation
#print axioms SmpcOrdering.replanningBracket
#print axioms SmpcOrdering.reversalFromAppend
#print axioms SmpcOrdering.innovationSaving
#print axioms SmpcOrdering.shiftFeasible
#print axioms SmpcOrdering.switchedDrift
#print axioms SmpcOrdering.finiteStrictOrdering
#print axioms SmpcOrdering.triangularDifference
#print axioms SmpcOrdering.originalScalarGap
#print axioms SmpcOrdering.exactSharedProfile
#print axioms SmpcOrdering.exactSharedGap
#print axioms SmpcOrdering.signedModeGap
#print axioms SmpcOrdering.positiveModeGap
#print axioms SmpcOrdering.sectorModeGap
#print axioms SmpcOrdering.sectorToleranceBound
#print axioms SmpcOrdering.coupledMargin
#print axioms SmpcOrdering.coupledTriangularMargin
#print axioms SmpcOrdering.strongerCoupledMargins
