import Mathlib

/-!
# The error law for mergeable sketch registers

A register takes values in a finite type `R`. `p a` is its law after counting `a` items (a Poisson
rate, so real), and `op` merges two registers. Counts add under merging: for independent registers
holding `a` and `c`, the merged register has law `p (a + c)`.

* `score_transfer`: differentiating in `a` commutes with merging.
* `cov_score`: `E[S_a(X) S_b(X ∗ Z)] = I(b)` for `b = a + c`.
* `error_law`: with `e_A = S_a / I(a)`, and `h` any statistic of the larger set's register whose mean
  grows at rate 1 (locally unbiased), `E[e_A(X) h(X ∗ Z)] = 1 / I(a) = E[e_A(X)²]`.
* `Capped`: HyperLogLog's registers, rounded and capped, satisfy every hypothesis.
-/

open Finset Filter Topology

namespace ErrorLaw

variable {R : Type*} [Fintype R] [DecidableEq R]

/-- The law of `op X Z` for independent `X ~ p`, `Z ~ q`. -/
def merged (op : R → R → R) (p q : R → ℝ) (t : R) : ℝ :=
  ∑ x, ∑ z, if op x z = t then p x * q z else 0

/-- The score: the derivative of the log-likelihood. `p'` is the derivative of `p`. -/
noncomputable def score (p p' : ℝ → R → ℝ) (a : ℝ) (x : R) : ℝ := p' a x / p a x

/-- Fisher information about the count in one register. -/
noncomputable def info (p p' : ℝ → R → ℝ) (a : ℝ) : ℝ := ∑ x, p a x * score p p' a x ^ 2

/-- A mean over the merged register is a mean over the pair. -/
lemma sum_merged (op : R → R → R) (p q g : R → ℝ) :
    ∑ t, merged op p q t * g t = ∑ x, ∑ z, p x * q z * g (op x z) := by
  simp only [merged, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun x _ => ?_
  rw [sum_comm]
  refine sum_congr rfl fun z _ => ?_
  simp [ite_mul]

/-- Hypotheses: `p'` is the derivative of `p`, and counts add under merging. -/
structure Mergeable (op : R → R → R) (p p' : ℝ → R → ℝ) : Prop where
  deriv : ∀ a x, HasDerivAt (fun s => p s x) (p' a x) a
  merge : ∀ a c t, p (a + c) t = merged op (p a) (p c) t

variable {op : R → R → R} {p p' : ℝ → R → ℝ}

lemma deriv_merged (H : Mergeable op p p') (a c : ℝ) (t : R) :
    p' (a + c) t = merged op (p' a) (p c) t := by
  have h1 : HasDerivAt (fun s => p (s + c) t) (p' (a + c) t) a :=
    (H.deriv (a + c) t).comp_add_const a c
  have h2 : HasDerivAt (fun s => merged op (p s) (p c) t) (merged op (p' a) (p c) t) a := by
    unfold merged
    refine HasDerivAt.fun_sum fun x _ => HasDerivAt.fun_sum fun z _ => ?_
    split_ifs
    · exact (H.deriv a x).mul_const _
    · exact hasDerivAt_const _ _
  have h3 : (fun s => p (s + c) t) = fun s => merged op (p s) (p c) t :=
    funext fun s => H.merge s c t
  rw [h3] at h1
  exact h1.unique h2

/-- `E[S_a(X) g(X ∗ Z)]` is the rate at which the mean of `g` grows with the larger count. -/
theorem score_transfer (H : Mergeable op p p') {a : ℝ} (c : ℝ) (ha : ∀ x, p a x ≠ 0) (g : R → ℝ) :
    ∑ x, ∑ z, p a x * p c z * (score p p' a x * g (op x z)) = ∑ t, p' (a + c) t * g t := by
  simp only [deriv_merged H a c]
  rw [sum_merged]
  refine sum_congr rfl fun x _ => sum_congr rfl fun z _ => ?_
  have := ha x
  unfold score
  field_simp

/-- The covariance of the scores of nested sets is the information in the larger one's register. -/
theorem cov_score (H : Mergeable op p p') {a : ℝ} (c : ℝ) (ha : ∀ x, p a x ≠ 0)
    (hb : ∀ x, p (a + c) x ≠ 0) :
    ∑ x, ∑ z, p a x * p c z * (score p p' a x * score p p' (a + c) (op x z)) = info p p' (a + c) := by
  rw [score_transfer H c ha]
  refine sum_congr rfl fun t _ => ?_
  have := hb t
  unfold score
  field_simp

omit [DecidableEq R] in
/-- The variance of the best estimator's first-order error is `1 / I(a)`. -/
lemma var_error (a : ℝ) (hI : info p p' a ≠ 0) :
    ∑ x, p a x * (score p p' a x / info p p' a) ^ 2 = 1 / info p p' a := by
  have : ∑ x, p a x * (score p p' a x / info p p' a) ^ 2 = info p p' a / info p p' a ^ 2 := by
    conv_rhs => rw [info, sum_div]
    refine sum_congr rfl fun x _ => ?_
    rw [div_pow, mul_div_assoc]
    rfl
  rw [this]
  field_simp

/-- **The error law.** The smaller set's count uses the best estimator; the larger set's may use any
that is unbiased to first order. The covariance of the errors is the variance of the smaller one's. -/
theorem error_law (H : Mergeable op p p') {a : ℝ} (c : ℝ) (ha : ∀ x, p a x ≠ 0)
    (hI : info p p' a ≠ 0) (h : R → ℝ) (hh : ∑ t, p' (a + c) t * h t = 1) :
    ∑ x, ∑ z, p a x * p c z * (score p p' a x / info p p' a * h (op x z))
      = ∑ x, p a x * (score p p' a x / info p p' a) ^ 2 := by
  rw [var_error a hI, ← hh, ← score_transfer H c ha h, sum_div]
  refine sum_congr rfl fun x _ => ?_
  rw [sum_div]
  exact sum_congr rfl fun z _ => by ring

namespace Capped

/-! HyperLogLog: ranks `0..K` merged by `max`, with `P(M ≤ k) = exp (-s r k)`. The real registers have
`r k = 2⁻ᵏ` for `k < K` and `r K = 0`; only that `r` decreases strictly to `r K = 0` is used. -/

variable (r : ℕ → ℝ)

/-- `P(M < n)`. -/
noncomputable def below (s : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => Real.exp (-s * r n)

noncomputable def below' (s : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => Real.exp (-s * r n) * (-r n)

noncomputable def law (K : ℕ) (s : ℝ) (k : Fin (K + 1)) : ℝ := below r s (k + 1) - below r s k

noncomputable def law' (K : ℕ) (s : ℝ) (k : Fin (K + 1)) : ℝ := below' r s (k + 1) - below' r s k

lemma below_add (s c : ℝ) (n : ℕ) : below r (s + c) n = below r s n * below r c n := by
  cases n with
  | zero => simp [below]
  | succ n => simp only [below, ← Real.exp_add]; congr 1; ring

lemma sum_below (K : ℕ) (s : ℝ) {n : ℕ} (hn : n ≤ K + 1) :
    ∑ x : Fin (K + 1), (if (x : ℕ) < n then law r K s x else 0) = below r s n := by
  unfold law
  rw [Fin.sum_univ_eq_sum_range
    (fun i => if i < n then below r s (i + 1) - below r s i else 0) (K + 1), ← sum_filter]
  have : (range (K + 1)).filter (· < n) = range n := by ext i; simp; omega
  rw [this, sum_range_sub]
  simp [below]

lemma sum_pair (K : ℕ) (s c : ℝ) {n : ℕ} (hn : n ≤ K + 1) :
    ∑ x : Fin (K + 1), ∑ z : Fin (K + 1),
      (if (x : ℕ) < n ∧ (z : ℕ) < n then law r K s x * law r K c z else 0) = below r (s + c) n := by
  rw [below_add, ← sum_below r K s hn, ← sum_below r K c hn, sum_mul_sum]
  refine sum_congr rfl fun x _ => sum_congr rfl fun z _ => ?_
  by_cases hx : (x : ℕ) < n <;> by_cases hz : (z : ℕ) < n <;> simp [hx, hz]

theorem mergeable (K : ℕ) : Mergeable (max : Fin (K + 1) → _ → _) (law r K) (law' r K) where
  deriv a x := by
    have h : ∀ n, HasDerivAt (fun s => below r s n) (below' r a n) a := by
      intro n
      cases n with
      | zero => exact hasDerivAt_const _ _
      | succ n =>
        have : HasDerivAt (fun s : ℝ => -s * r n) (-r n) a := by
          simpa using ((hasDerivAt_id a).neg.mul_const (r n))
        exact this.exp
    exact (h _).sub (h _)
  merge a c t := by
    unfold merged
    conv_lhs => rw [law, ← sum_pair r K a c (Nat.succ_le_of_lt t.isLt), ← sum_pair r K a c t.isLt.le]
    simp only [← sum_sub_distrib]
    refine sum_congr rfl fun x _ => sum_congr rfl fun z _ => ?_
    have key : max x z = t ↔ ((x : ℕ) < t + 1 ∧ (z : ℕ) < t + 1) ∧ ¬((x : ℕ) < t ∧ (z : ℕ) < t) := by
      rw [Fin.ext_iff, Fin.val_max]; omega
    simp only [key]
    split_ifs <;> first | (exfalso; omega) | ring1

lemma law_pos {K : ℕ} (hr : ∀ i j, i < j → j ≤ K → r j < r i) {s : ℝ} (hs : 0 < s)
    (k : Fin (K + 1)) : 0 < law r K s k := by
  unfold law
  obtain ⟨k, hk⟩ := k
  cases k with
  | zero => simpa [below] using Real.exp_pos _
  | succ k =>
    have := hr k (k + 1) (by omega) (by omega)
    simp only [below, sub_pos, Real.exp_lt_exp]
    nlinarith

lemma sum_law {K : ℕ} (hK : r K = 0) (s : ℝ) : ∑ k, law r K s k = 1 := by
  have := sum_below r K s (le_refl (K + 1))
  simp only [Fin.is_lt, ite_true] at this
  simp [this, below, hK]

/-- The scores of HyperLogLog registers for sets of sizes `a` and `a + c` have covariance `I(a + c)`. -/
theorem cov_score {K : ℕ} (hr : ∀ i j, i < j → j ≤ K → r j < r i) {a c : ℝ} (ha : 0 < a) (hc : 0 ≤ c) :
    ∑ x, ∑ z, law r K a x * law r K c z *
      (score (law r K) (law' r K) a x * score (law r K) (law' r K) (a + c) (max x z))
      = info (law r K) (law' r K) (a + c) :=
  ErrorLaw.cov_score (mergeable r K) c (fun x => (law_pos r hr ha x).ne')
    (fun x => (law_pos r hr (by linarith) x).ne')

end Capped

end ErrorLaw

#print axioms ErrorLaw.error_law
#print axioms ErrorLaw.Capped.cov_score
