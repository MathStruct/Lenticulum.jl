import Lenticulum.UninformativeStart

/-!
# A graph on which no damping helps

`vault/Gaussian Graphs/Loopy Message Passing.md`, "When the means converge". Three variables with the prior precision
`5/4`, and three factors `½ (18 x_f - 13 ∑ w ≠ f, x_w)²`, without linear terms, so that all exact means are zero. The precisions of the
messages have the fixed point `36` (from `f` to `x_f`) and `5`. There the linear terms follow a linear map with the eigenvalues
`(198 ± i √4060) / 169`, whose real part is above `1`.

* `roundTrip_unbounded`: if the messages from factors to variables are damped and used at once, the means are unbounded for
  **every** weight `δ ∈ (0, 1]` of the new message and every start of this symmetric form but zero.
* `flooding_unbounded`: if all messages of a sweep are computed from the previous sweep, as in Mycelium's flooding, where
  only the factor-to-variable messages are damped, there is for every `δ` a start with unbounded means.

Mycelium's `damping` is `1 - δ`. Every variable has a proper prior, and the start has the converged precisions.
-/

open Finset Matrix

namespace Lenticulum.DampingFails

open ScheduledPropagation

/-- The rows of the factors. -/
noncomputable def row (f v : Fin 3) : ℝ := if f = v then 18 else -13

/-- The couplings of the factors. -/
noncomputable def A (f : Fin 3) : Matrix (Fin 3) (Fin 3) ℝ := .of fun w u => row f w * row f u

/-- The diagonal of the joint precision: the prior and the factors' own shares. -/
noncomputable def Λ (v : Fin 3) : ℝ := 5 / 4 + ∑ f, row f v ^ 2

theorem hasPriors : HasPriors Λ (fun _ => 5 / 4) (fun f v => row f v ^ 2) A where
  symm f := by ext w u; exact mul_comm _ _
  pos _ := by norm_num
  diag _ := rfl
  nonneg f y := by
    have h : form (fun v => row f v ^ 2) (A f) y = (∑ w, row f w * y w) ^ 2 := by
      rw [form, sq, sum_mul_sum]
      refine sum_congr rfl fun w _ => ?_
      rw [← add_sum_erase _ _ (mem_univ w)]
      congr 1
      · ring
      · exact sum_congr rfl fun u _ => by simp only [A, of_apply]; ring
    rw [h]; exact sq_nonneg _

/-- The fixed point of the precisions, without the factors' own shares. -/
noncomputable def precision (f v : Fin 3) : ℝ := (if f = v then 36 else 5) - row f v ^ 2

/-- Linear terms of the symmetric form: one number for the messages from `f` to `x_f`, one for the others. -/
noncomputable def linear (x : ℝ × ℝ) (f v : Fin 3) : ℝ := row f v * if f = v then x.1 else x.2

/-- The state with converged precisions. -/
noncomputable def state (x : ℝ × ℝ) : Messages (Fin 3) (Fin 3) := (precision, linear x)

/-- What a round trip does to the linear terms. -/
noncomputable def trip (x : ℝ × ℝ) : ℝ × ℝ := (16 / 13 * x.1 - 8 / 9 * x.2, 360 / 2197 * x.1 + 188 / 169 * x.2)

/-- The precision that a variable tells a factor. -/
noncomputable def cav (f v : Fin 3) : ℝ := if f = v then 45 / 4 else 169 / 4

theorem sum_erase_three (g : Fin 3 → ℝ) (w : Fin 3) : ∑ u ∈ univ.erase w, g u = g 0 + g 1 + g 2 - g w := by
  rw [← Fin.sum_univ_three, ← add_sum_erase _ _ (mem_univ w)]; ring

theorem cavity_precision (f : Fin 3) : cavity Λ precision f = fun w => row f w ^ 2 + cav f w := by
  ext w
  rw [cavity, sum_erase_three]
  simp only [Λ, Fin.sum_univ_three]
  fin_cases f <;> fin_cases w <;> norm_num [precision, row, cav]

theorem solve_eq {f v : Fin 3} {r y : Fin 3 → ℝ} (hy : Solves (A f) (fun w => row f w ^ 2 + cav f w) v r y) :
    solve (A f) (fun w => row f w ^ 2 + cav f w) v r = y := by
  have hC : ∀ w, 0 < cav f w := fun w => by unfold cav; split_ifs <;> norm_num
  have hu := fun y => full_solves_unique (v := v) (y := y) (hasPriors.nonneg f) hC
  have h1 := solve_solves_of_unique hu r
  refine sub_eq_zero.1 (hu _ ⟨?_, fun w hw => ?_⟩)
  · rw [Pi.sub_apply, h1.1, hy.1, sub_zero]
  · have h2 := h1.2 w hw
    have h3 := hy.2 w hw
    simp only [Pi.sub_apply, mul_sub, sum_sub_distrib, Pi.zero_apply]
    linarith

/-- The solution of the elimination for a factor of rank one. -/
noncomputable def sol (f v : Fin 3) (r : Fin 3 → ℝ) (w : Fin 3) : ℝ :=
  if w = v then 0 else
    (r w - row f w * ((∑ u ∈ univ.erase v, row f u * r u / cav f u) / if f = v then 9 else 169 / 5)) / cav f w

theorem sol_solves (f v : Fin 3) (r : Fin 3 → ℝ) : Solves (A f) (fun w => row f w ^ 2 + cav f w) v r (sol f v r) := by
  refine ⟨by simp [sol], fun w hw => ?_⟩
  simp only [sol, sum_erase_three, A, of_apply]
  fin_cases f <;> fin_cases v <;> fin_cases w <;> first | exact absurd rfl hw | (simp [row, cav]; ring)

/-- **One round trip**: the precisions stay, and the linear terms follow `trip`. -/
theorem message_state (x : ℝ × ℝ) (f v : Fin 3) :
    message Λ 0 A (state x) f v = (precision f v, linear (trip x) f v) := by
  simp only [message, state]
  rw [cavity_precision, solve_eq (sol_solves f v _), solve_eq (sol_solves f v _)]
  simp only [sum_erase_three, cavity, sol, A, of_apply, Prod.mk.injEq]
  constructor
  · fin_cases f <;> fin_cases v <;> norm_num [row, cav, precision]
  · fin_cases f <;> fin_cases v <;> simp [row, cav, linear, trip] <;> ring

/-- Damping of the messages from factors to variables: `δ` is the weight of the new message, computed from `m`. -/
noncomputable def mix (δ : ℝ) (old m : Messages (Fin 3) (Fin 3)) : Messages (Fin 3) (Fin 3) :=
  (fun f v => (1 - δ) * old.1 f v + δ * (message Λ 0 A m f v).1,
   fun f v => (1 - δ) * old.2 f v + δ * (message Λ 0 A m f v).2)

theorem mix_state (δ : ℝ) (x y : ℝ × ℝ) : mix δ (state x) (state y) = state ((1 - δ) • x + δ • trip y) := by
  simp only [mix, message_state]
  refine Prod.ext ?_ ?_ <;> ext f v
  · simp only [state]; ring
  · simp only [state, linear, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
    split_ifs <;> ring

/-- The run in which the damped messages are used at once. -/
noncomputable def roundTrip (δ : ℝ) (m : Messages (Fin 3) (Fin 3)) : ℕ → Messages (Fin 3) (Fin 3)
  | 0 => m
  | n + 1 => mix δ (roundTrip δ m n) (roundTrip δ m n)

/-- Flooding: the messages from factors to variables of a sweep use those from variables to factors of the sweep before, which
come from the messages of the sweep before that. -/
noncomputable def flooding (δ : ℝ) (m₀ m₁ : Messages (Fin 3) (Fin 3)) : ℕ → Messages (Fin 3) (Fin 3)
  | 0 => m₀
  | 1 => m₁
  | n + 2 => mix δ (flooding δ m₀ m₁ (n + 1)) (flooding δ m₀ m₁ n)

/-! ### The linear terms as one complex number -/

/-- The eigenvalue. -/
noncomputable def ev : ℂ := ⟨198 / 169, √4060 / 169⟩

/-- The left eigenvector. -/
noncomputable def coord (x : ℝ × ℝ) : ℂ := (360 / 2197 * x.1 : ℝ) + (ev - 16 / 13) * (x.2 : ℝ)

theorem sq_sqrt' : √4060 * √4060 = 4060 := Real.mul_self_sqrt (by norm_num)

theorem ev_sq : ev * ev = 396 / 169 * ev - 256 / 169 := by
  apply Complex.ext
  · simp [ev]; linarith [sq_sqrt']
  · simp [ev]; ring

theorem coord_trip (x : ℝ × ℝ) : coord (trip x) = ev * coord x := by
  simp only [coord, trip]
  push_cast
  linear_combination (-(x.2 : ℂ)) * ev_sq

theorem coord_add (a b : ℝ) (x y : ℝ × ℝ) : coord (a • x + b • y) = a * coord x + b * coord y := by
  simp only [coord, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]
  push_cast; ring

theorem coord_surjective (z : ℂ) : ∃ x, coord x = z := by
  have h : √4060 ≠ 0 := (Real.sqrt_pos.2 (by norm_num)).ne'
  refine ⟨(2197 / 360 * (z.re + 10 / 169 * (z.im * 169 / √4060)), z.im * 169 / √4060), ?_⟩
  apply Complex.ext
  · simp [coord, ev]; ring
  · simp [coord, ev, h]

theorem coord_ne_zero {x : ℝ × ℝ} (hx : x ≠ 0) : coord x ≠ 0 := fun h => hx <| by
  have h0 : √4060 ≠ 0 := (Real.sqrt_pos.2 (by norm_num)).ne'
  have h1 := congrArg Complex.im h
  have h2 := congrArg Complex.re h
  simp [coord, ev, h0] at h1
  simp [coord, ev, h1] at h2
  exact Prod.ext h2 h1

/-- The mean of each belief, up to the factor `189 / 4`. -/
noncomputable def sumLinear (x : ℝ × ℝ) : ℝ := 18 * x.1 - 26 * x.2

theorem mean_state (x : ℝ × ℝ) (v : Fin 3) : mean Λ 0 (state x) v = sumLinear x / (189 / 4) := by
  simp only [mean, Λ, state, Fin.sum_univ_three, sumLinear]
  congr 1
  · fin_cases v <;> simp [linear, row] <;> ring
  · fin_cases v <;> norm_num [precision, row]

/-- If the means are bounded along a sequence and one round trip after it, the linear terms are bounded. -/
theorem coord_le {x : ℝ × ℝ} {R : ℝ} (h1 : |sumLinear x| ≤ R) (h2 : |sumLinear (trip x)| ≤ R) :
    ‖coord x‖ ≤ (1 + ‖ev - 16 / 13‖) * R := by
  have e1 : x.1 = (584 * sumLinear x - 338 * sumLinear (trip x)) / 4464 := by simp only [sumLinear, trip]; ring
  have e2 : x.2 = (3024 / 13 * sumLinear x - 234 * sumLinear (trip x)) / 4464 := by simp only [sumLinear, trip]; ring
  obtain ⟨a1, a2⟩ := abs_le.1 h1
  obtain ⟨b1, b2⟩ := abs_le.1 h2
  have h3 : |360 / 2197 * x.1| ≤ R := by rw [abs_le]; constructor <;> rw [e1] <;> linarith
  have h4 : |x.2| ≤ R := by rw [abs_le]; constructor <;> rw [e2] <;> linarith
  refine (norm_add_le _ _).trans ?_
  rw [norm_mul, Complex.norm_real, Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs, add_mul, one_mul]
  exact add_le_add h3 (mul_le_mul_of_nonneg_left h4 (norm_nonneg _))

/-- A run of states whose complex coordinate grows geometrically has unbounded means. -/
theorem unbounded {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) {x : ℕ → ℝ × ℝ} {k l : ℕ → ℕ}
    (hx : ∀ n, x (k n) = (1 - δ) • x (l n) + δ • trip (x n)) {μ z : ℂ} (hμ : 1 < ‖μ‖) (hz : z ≠ 0)
    (hc : ∀ n, coord (x n) = μ ^ n * z) (v : Fin 3) (R : ℝ) : ∃ n, R < |mean Λ 0 (state (x n)) v| := by
  by_contra! h
  have hR : ∀ n, |sumLinear (x n)| ≤ 189 / 4 * R := fun n => by
    have h1 := h n
    rw [mean_state, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 189 / 4), div_le_iff₀ (by norm_num)] at h1
    linarith
  have hR0 : 0 ≤ 189 / 4 * R := (abs_nonneg _).trans (hR 0)
  have hT : ∀ n, |sumLinear (trip (x n))| ≤ 2 * (189 / 4 * R) / δ := fun n => by
    have h1 : sumLinear (x (k n)) = (1 - δ) * sumLinear (x (l n)) + δ * sumLinear (trip (x n)) := by
      rw [hx]; simp only [sumLinear, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring
    have h2 : sumLinear (trip (x n)) * δ = sumLinear (x (k n)) - (1 - δ) * sumLinear (x (l n)) := by linarith
    have h4 : |sumLinear (trip (x n))| * δ = |sumLinear (trip (x n)) * δ| := by rw [abs_mul, abs_of_pos hδ]
    rw [le_div_iff₀ hδ, h4, h2]
    refine (abs_sub _ _).trans ?_
    rw [abs_mul, abs_of_nonneg (sub_nonneg.2 hδ1)]
    have h3 := mul_le_mul (by linarith : 1 - δ ≤ 1) (hR (l n)) (abs_nonneg _) zero_le_one
    linarith [hR (k n)]
  have hle : 189 / 4 * R ≤ 2 * (189 / 4 * R) / δ := by
    rw [le_div_iff₀ hδ]; nlinarith
  obtain ⟨n, hn⟩ := pow_unbounded_of_one_lt ((1 + ‖ev - 16 / 13‖) * (2 * (189 / 4 * R) / δ) / ‖z‖) hμ
  have h1 := coord_le ((hR n).trans hle) (hT n)
  rw [hc, norm_mul, norm_pow, ← le_div_iff₀ (norm_pos_iff.2 hz)] at h1
  exact hn.not_ge h1

/-- **No damping helps**, if the damped messages are used at once. All exact means are zero. -/
theorem roundTrip_unbounded {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) {x : ℝ × ℝ} (hx : x ≠ 0) (v : Fin 3) (R : ℝ) :
    ∃ n, R < |mean Λ 0 (roundTrip δ (state x) n) v| := by
  set y : ℕ → ℝ × ℝ := fun n => (fun x => (1 - δ) • x + δ • trip x)^[n] x with hy
  have hs : ∀ n, y (n + 1) = (1 - δ) • y n + δ • trip (y n) := fun n => by
    simp only [hy, Function.iterate_succ_apply']
  have h1 : ∀ n, roundTrip δ (state x) n = state (y n) := fun n => by
    induction n with
    | zero => rfl
    | succ n ih => rw [roundTrip, ih, mix_state, hs]
  have h2 : ∀ n, coord (y n) = ((1 - δ : ℝ) + δ * ev) ^ n * coord x := fun n => by
    induction n with
    | zero => simp [hy]
    | succ n ih => rw [hs, coord_add, coord_trip, ih]; ring
  have h3 : 1 < ‖((1 - δ : ℝ) + δ * ev : ℂ)‖ := by
    refine lt_of_lt_of_le ?_ (Complex.re_le_norm _)
    simp [ev]; linarith
  simp only [h1]
  exact unbounded hδ hδ1 hs h3 (coord_ne_zero hx) h2 v R

/-- A quadratic equation whose value at `1` has a negative real part has a root outside the unit circle. -/
theorem exists_root {δ : ℝ} (hδ : 0 < δ) : ∃ μ : ℂ, μ ^ 2 = (1 - δ : ℝ) * μ + δ * ev ∧ 1 < ‖μ‖ := by
  obtain ⟨w, hw⟩ := IsAlgClosed.exists_pow_nat_eq (((1 - δ : ℝ) : ℂ) ^ 2 + 4 * δ * ev) (zero_lt_two' ℕ)
  by_contra! h
  have h1 := h ((((1 - δ : ℝ) : ℂ) + w) / 2) (by linear_combination hw / 4)
  have h2 := h ((((1 - δ : ℝ) : ℂ) - w) / 2) (by linear_combination hw / 4)
  have h3 := (Complex.re_le_norm _).trans h1
  have h4 := (Complex.re_le_norm _).trans h2
  have h5 := congrArg Complex.re hw
  simp [ev, sq] at h3 h4 h5
  nlinarith [mul_nonneg (by linarith : 0 ≤ 1 + δ - w.re) (by linarith : 0 ≤ 1 + δ + w.re), mul_self_nonneg w.im]

/-- **No damping helps in flooding either**: for every weight there is a start with converged precisions and unbounded means. -/
theorem flooding_unbounded {δ : ℝ} (hδ : 0 < δ) (hδ1 : δ ≤ 1) : ∃ x₀ x₁ : ℝ × ℝ, ∀ (v : Fin 3) (R : ℝ),
    ∃ n, R < |mean Λ 0 (flooding δ (state x₀) (state x₁) n) v| := by
  obtain ⟨μ, hμ, hμ1⟩ := exists_root hδ
  obtain ⟨x₀, h0⟩ := coord_surjective 1
  obtain ⟨x₁, h1⟩ := coord_surjective μ
  refine ⟨x₀, x₁, fun v R => ?_⟩
  have h2 : ∀ n, ∃ x, flooding δ (state x₀) (state x₁) n = state x := fun n => by
    induction n using Nat.twoStepInduction with
    | zero => exact ⟨x₀, rfl⟩
    | one => exact ⟨x₁, rfl⟩
    | more n ih1 ih2 =>
      obtain ⟨a, ha⟩ := ih1
      obtain ⟨b, hb⟩ := ih2
      exact ⟨_, by rw [flooding, ha, hb, mix_state]⟩
  -- the state determines its linear terms
  have hinj : ∀ a b : ℝ × ℝ, state a = state b → a = b := fun a b hab => by
    have e1 := congrFun (congrFun (congrArg Prod.snd hab) 0) 0
    have e2 := congrFun (congrFun (congrArg Prod.snd hab) 0) 1
    simp [state, linear, row] at e1 e2
    exact Prod.ext e1 e2
  choose y hy using h2
  have hs : ∀ n, y (n + 2) = (1 - δ) • y (n + 1) + δ • trip (y n) := fun n =>
    hinj _ _ (by rw [← hy, flooding, hy, hy, mix_state])
  have hc : ∀ n, coord (y n) = μ ^ n * 1 := fun n => by
    induction n using Nat.twoStepInduction with
    | zero => rw [hinj (y 0) x₀ (hy 0).symm, h0]; simp
    | one => rw [hinj (y 1) x₁ (hy 1).symm, h1]; simp
    | more n ih1 ih2 =>
      rw [hs, coord_add, coord_trip, ih1, ih2]
      linear_combination (-μ ^ n) * hμ
  simp only [hy]
  exact unbounded (k := fun n => n + 2) (l := fun n => n + 1) hδ hδ1 hs hμ1 one_ne_zero hc v R

end Lenticulum.DampingFails
