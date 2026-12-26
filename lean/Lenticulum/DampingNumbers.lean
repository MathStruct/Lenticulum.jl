import Lenticulum.DampingSize

/-!
# One edge between variables with several components: the numbers

For `DampingVector.lean`. The inequality for one edge between vectors comes down to an inequality in numbers: `cert` has weights `a`, `b`, `d` that do not depend on the direction `σ`. They are linear in `f`, one minus the real part
of `1 / z`. The rest is then
linear in `f` and in the squared absolute value of `1 / z`, so four polynomials in the size `c` of the coupling and in `σ` remain, `polyA` and `polyB` at the two ends of `f`. Each is a sum of products of nonnegative numbers on a
few intervals of `σ`; these sums
are from a script, and Lean checks them.
-/

namespace Lenticulum.DampingNumbers

/-- The polynomial for a real `z`. -/
noncomputable def polyA (c σ f : ℝ) : ℝ :=
  σ * (1 - c * σ) * ((1 - f * (3 / 20 + (17 / 20 - 7 / 10 * c))) * (2 + σ) + 3 / 20 * f * (4 - σ ^ 2) + (17 / 20 - 7 / 10 * c) * f * (2 - σ)) +
    (1 / 2 + c) * (2 - σ) * (3 / 20 * (2 + σ) * (1 - σ) - 2 * (17 / 20 - 7 / 10 * c) * σ) * (1 + c * σ * (1 - f))

/-- The polynomial for a `z` on the circle of the damping `1 / 15`. -/
noncomputable def polyB (c σ f : ℝ) : ℝ :=
  σ * (1 - c * σ) * (1 - c * σ / 29) * ((1 - f * (3 / 20 + (17 / 20 - 7 / 10 * c))) * (2 + σ) + 3 / 20 * f * (4 - σ ^ 2) + (17 / 20 - 7 / 10 * c) * f * (2 - σ)) +
    (1 / 2 + c) * (2 - σ) * (3 / 20 * (2 + σ) * (1 - σ) - 2 * (17 / 20 - 7 / 10 * c) * σ) * (1 + 2 * (c * σ) * (1 - f) + (c * σ) ^ 2 * (1 - 28 / 29 * f))

theorem one_zero {c σ : ℝ} (hc : 0 ≤ c) (hc1 : c ≤ 7 / 20) (h0 : -2 ≤ σ) (h1 : σ ≤ 2) : 0 ≤ polyA c σ 0 := by
  obtain ⟨d, hd⟩ : ∃ d, d = 7 / 20 - c := ⟨_, rfl⟩
  have d0 : 0 ≤ d := by linarith
  rcases le_total σ 0 with h | h
  · obtain ⟨u, hu⟩ : ∃ u, u = σ + 2 := ⟨_, rfl⟩
    obtain ⟨v, hv⟩ : ∃ v, v = 0 - σ := ⟨_, rfl⟩
    have u0 : 0 ≤ u := by linarith
    have v0 : 0 ≤ v := by linarith
    have e : polyA c σ 0 =
        3400 / 343 * d ^ 3 * v ^ 4 + 7400 / 343 * d ^ 3 * u * v ^ 3 + 4450 / 343 * d ^ 3 * u ^ 2 * v ^ 2 + 600 / 343 * d ^ 3 * u ^ 3 * v + 150 / 343 * d ^ 3 * u ^ 4 +
        9220 / 343 * c * d ^ 2 * v ^ 4 + 20730 / 343 * c * d ^ 2 * u * v ^ 3 + 14190 / 343 * c * d ^ 2 * u ^ 2 * v ^ 2 + 3025 / 343 * c * d ^ 2 * u ^ 3 * v + 555 / 343 * c * d ^ 2 * u ^ 4 +
        6574 / 343 * c ^ 2 * d * v ^ 4 + 15634 / 343 * c ^ 2 * d * u * v ^ 3 + 25601 / 686 * c ^ 2 * d * u ^ 2 * v ^ 2 + 7667 / 686 * c ^ 2 * d * u ^ 3 * v + 660 / 343 * c ^ 2 * d * u ^ 4 +
        6171 / 1715 * c ^ 3 * v ^ 4 + 30243 / 3430 * c ^ 3 * u * v ^ 3 + 16503 / 1715 * c ^ 3 * u ^ 2 * v ^ 2 + 2817 / 686 * c ^ 3 * u ^ 3 * v + 255 / 343 * c ^ 3 * u ^ 4 := by
      rw [polyA, hu, hv, hd]; ring
    rw [e]; positivity
  · obtain ⟨u, hu⟩ : ∃ u, u = σ - 0 := ⟨_, rfl⟩
    obtain ⟨v, hv⟩ : ∃ v, v = 2 - σ := ⟨_, rfl⟩
    have u0 : 0 ≤ u := by linarith
    have v0 : 0 ≤ v := by linarith
    have e : polyA c σ 0 =
        150 / 343 * d ^ 3 * v ^ 4 + 600 / 343 * d ^ 3 * u * v ^ 3 + 4450 / 343 * d ^ 3 * u ^ 2 * v ^ 2 + 8000 / 343 * d ^ 3 * u ^ 3 * v + 4000 / 343 * d ^ 3 * u ^ 4 +
        555 / 343 * c * d ^ 2 * v ^ 4 + 1415 / 343 * c * d ^ 2 * u * v ^ 3 + 9360 / 343 * c * d ^ 2 * u ^ 2 * v ^ 2 + 17490 / 343 * c * d ^ 2 * u ^ 3 * v + 9200 / 343 * c * d ^ 2 * u ^ 4 +
        660 / 343 * c ^ 2 * d * v ^ 4 + 2893 / 686 * c ^ 2 * d * u * v ^ 3 + 11279 / 686 * c ^ 2 * d * u ^ 2 * v ^ 2 + 10686 / 343 * c ^ 2 * d * u ^ 3 * v + 6400 / 343 * c ^ 2 * d * u ^ 4 +
        255 / 343 * c ^ 3 * v ^ 4 + 1263 / 686 * c ^ 3 * u * v ^ 3 + 4848 / 1715 * c ^ 3 * u ^ 2 * v ^ 2 + 14361 / 3430 * c ^ 3 * u ^ 3 * v + 1200 / 343 * c ^ 3 * u ^ 4 := by
      rw [polyA, hu, hv, hd]; ring
    rw [e]; positivity

theorem one_top {c σ : ℝ} (hc : 0 ≤ c) (hc1 : c ≤ 7 / 20) (h0 : -2 ≤ σ) (h1 : σ ≤ 2) : 0 ≤ polyA c σ (58 / 63) := by
  obtain ⟨d, hd⟩ : ∃ d, d = 7 / 20 - c := ⟨_, rfl⟩
  have d0 : 0 ≤ d := by linarith
  rcases le_total σ 0 with h | h
  · obtain ⟨u, hu⟩ : ∃ u, u = σ + 2 := ⟨_, rfl⟩
    obtain ⟨v, hv⟩ : ∃ v, v = 0 - σ := ⟨_, rfl⟩
    have u0 : 0 ≤ u := by linarith
    have v0 : 0 ≤ v := by linarith
    have e : polyA c σ (58 / 63) =
        17000 / 21609 * d ^ 3 * v ^ 4 + 400 / 441 * d ^ 3 * u * v ^ 3 + 13550 / 21609 * d ^ 3 * u ^ 2 * v ^ 2 + 6800 / 7203 * d ^ 3 * u ^ 3 * v + 150 / 343 * d ^ 3 * u ^ 4 +
        46100 / 21609 * c * d ^ 2 * v ^ 4 + 7090 / 1029 * c * d ^ 2 * u * v ^ 3 + 237700 / 21609 * c * d ^ 2 * u ^ 2 * v ^ 2 + 48155 / 7203 * c * d ^ 2 * u ^ 3 * v +
        555 / 343 * c * d ^ 2 * u ^ 4 + 32870 / 21609 * c ^ 2 * d * v ^ 4 + 23024 / 3087 * c ^ 2 * d * u * v ^ 3 + 229351 / 14406 * c ^ 2 * d * u ^ 2 * v ^ 2 +
        45723 / 4802 * c ^ 2 * d * u ^ 3 * v + 660 / 343 * c ^ 2 * d * u ^ 4 + 2057 / 7203 * c ^ 3 * v ^ 4 + 3379 / 2058 * c ^ 3 * u * v ^ 3 + 13453 / 2401 * c ^ 3 * u ^ 2 * v ^ 2 +
        18153 / 4802 * c ^ 3 * u ^ 3 * v + 255 / 343 * c ^ 3 * u ^ 4 := by
      rw [polyA, hu, hv, hd]; ring
    rw [e]; positivity
  · rcases le_total σ 1 with h | h
    · obtain ⟨u, hu⟩ : ∃ u, u = σ - 0 := ⟨_, rfl⟩
      obtain ⟨v, hv⟩ : ∃ v, v = 1 - σ := ⟨_, rfl⟩
      have u0 : 0 ≤ u := by linarith
      have v0 : 0 ≤ v := by linarith
      have e : polyA c σ (58 / 63) =
          2400 / 343 * d ^ 3 * v ^ 4 + 248000 / 7203 * d ^ 3 * u * v ^ 3 + 1361000 / 21609 * d ^ 3 * u ^ 2 * v ^ 2 + 1063000 / 21609 * d ^ 3 * u ^ 3 * v + 294800 / 21609 * d ^ 3 * u ^ 4 +
          8880 / 343 * c * d ^ 2 * v ^ 4 + 733640 / 7203 * c * d ^ 2 * u * v ^ 3 + 3302500 / 21609 * c * d ^ 2 * u ^ 2 * v ^ 2 + 768650 / 7203 * c * d ^ 2 * u ^ 3 * v +
          670340 / 21609 * c * d ^ 2 * u ^ 4 + 10560 / 343 * c ^ 2 * d * v ^ 4 + 260628 / 2401 * c ^ 2 * d * u * v ^ 3 + 983420 / 7203 * c ^ 2 * d * u ^ 2 * v ^ 2 +
          1676573 / 21609 * c ^ 2 * d * u ^ 3 * v + 458240 / 21609 * c ^ 2 * d * u ^ 4 + 4080 / 343 * c ^ 3 * v ^ 4 + 98748 / 2401 * c ^ 3 * u * v ^ 3 + 112618 / 2401 * c ^ 3 * u ^ 2 * v ^ 2 +
          146942 / 7203 * c ^ 3 * u ^ 3 * v + 28367 / 7203 * c ^ 3 * u ^ 4 := by
        rw [polyA, hu, hv, hd]; ring
      rw [e]; positivity
    · obtain ⟨u, hu⟩ : ∃ u, u = σ - 1 := ⟨_, rfl⟩
      obtain ⟨v, hv⟩ : ∃ v, v = 2 - σ := ⟨_, rfl⟩
      have u0 : 0 ≤ u := by linarith
      have v0 : 0 ≤ v := by linarith
      have e : polyA c σ (58 / 63) =
          294800 / 21609 * d ^ 3 * v ^ 4 + 431800 / 7203 * d ^ 3 * u * v ^ 3 + 2058200 / 21609 * d ^ 3 * u ^ 2 * v ^ 2 + 65600 / 1029 * d ^ 3 * u ^ 3 * v + 320000 / 21609 * d ^ 3 * u ^ 4 +
          670340 / 21609 * c * d ^ 2 * v ^ 4 + 3056770 / 21609 * c * d ^ 2 * u * v ^ 3 + 5554960 / 21609 * c * d ^ 2 * u ^ 2 * v ^ 2 + 684080 / 3087 * c * d ^ 2 * u ^ 3 * v +
          548480 / 7203 * c * d ^ 2 * u ^ 4 + 458240 / 21609 * c ^ 2 * d * v ^ 4 + 1989347 / 21609 * c ^ 2 * d * u * v ^ 3 + 1296194 / 7203 * c ^ 2 * d * u ^ 2 * v ^ 2 +
          571456 / 3087 * c ^ 2 * d * u ^ 3 * v + 1694272 / 21609 * c ^ 2 * d * u ^ 4 + 28367 / 7203 * c ^ 3 * v ^ 4 + 79994 / 7203 * c ^ 3 * u * v ^ 3 + 45670 / 2401 * c ^ 3 * u ^ 2 * v ^ 2 +
          28516 / 1029 * c ^ 3 * u ^ 3 * v + 122944 / 7203 * c ^ 3 * u ^ 4 := by
        rw [polyA, hu, hv, hd]; ring
      rw [e]; positivity

theorem two_zero {c σ : ℝ} (hc : 0 ≤ c) (hc1 : c ≤ 7 / 20) (h0 : -2 ≤ σ) (h1 : σ ≤ 2) : 0 ≤ polyB c σ 0 := by
  obtain ⟨d, hd⟩ : ∃ d, d = 7 / 20 - c := ⟨_, rfl⟩
  have d0 : 0 ≤ d := by linarith
  rcases le_total σ (-1) with h | h
  · obtain ⟨u, hu⟩ : ∃ u, u = σ + 2 := ⟨_, rfl⟩
    obtain ⟨v, hv⟩ : ∃ v, v = -1 - σ := ⟨_, rfl⟩
    have u0 : 0 ≤ u := by linarith
    have v0 : 0 ≤ v := by linarith
    have e : polyB c σ 0 =
        1088000 / 2401 * d ^ 4 * v ^ 5 + 4448000 / 2401 * d ^ 4 * u * v ^ 4 + 7124000 / 2401 * d ^ 4 * u ^ 2 * v ^ 3 + 5576000 / 2401 * d ^ 4 * u ^ 3 * v ^ 2 +
        2132000 / 2401 * d ^ 4 * u ^ 4 * v + 320000 / 2401 * d ^ 4 * u ^ 5 + 3276800 / 2401 * c * d ^ 3 * v ^ 5 + 395892800 / 69629 * c * d ^ 3 * u * v ^ 4 +
        648777200 / 69629 * c * d ^ 3 * u ^ 2 * v ^ 3 + 521770800 / 69629 * c * d ^ 3 * u ^ 3 * v ^ 2 + 205888800 / 69629 * c * d ^ 3 * u ^ 4 * v + 32029600 / 69629 * c * d ^ 3 * u ^ 5 +
        2988800 / 2401 * c ^ 2 * d ^ 2 * v ^ 5 + 366506080 / 69629 * c ^ 2 * d ^ 2 * u * v ^ 4 + 617750040 / 69629 * c ^ 2 * d ^ 2 * u ^ 2 * v ^ 3 +
        516978480 / 69629 * c ^ 2 * d ^ 2 * u ^ 3 * v ^ 2 + 214290290 / 69629 * c ^ 2 * d ^ 2 * u ^ 4 * v + 35273600 / 69629 * c ^ 2 * d ^ 2 * u ^ 5 + 1026048 / 2401 * c ^ 3 * d * v ^ 5 +
        116845808 / 69629 * c ^ 3 * d * u * v ^ 4 + 194292932 / 69629 * c ^ 3 * d * u ^ 2 * v ^ 3 + 169970120 / 69629 * c ^ 3 * d * u ^ 3 * v ^ 2 + 76677865 / 69629 * c ^ 3 * d * u ^ 4 * v +
        14025362 / 69629 * c ^ 3 * d * u ^ 5 + 592416 / 12005 * c ^ 4 * v ^ 5 + 35512728 / 348145 * c ^ 4 * u * v ^ 4 + 29283264 / 348145 * c ^ 4 * u ^ 2 * v ^ 3 +
        25325154 / 348145 * c ^ 4 * u ^ 3 * v ^ 2 + 4011360 / 69629 * c ^ 4 * u ^ 4 * v + 6044601 / 348145 * c ^ 4 * u ^ 5 := by
      rw [polyB, hu, hv, hd]; ring
    rw [e]; positivity
  · rcases le_total σ 0 with h | h
    · obtain ⟨u, hu⟩ : ∃ u, u = σ + 1 := ⟨_, rfl⟩
      obtain ⟨v, hv⟩ : ∃ v, v = 0 - σ := ⟨_, rfl⟩
      have u0 : 0 ≤ u := by linarith
      have v0 : 0 ≤ v := by linarith
      have e : polyB c σ 0 =
          320000 / 2401 * d ^ 4 * v ^ 5 + 1068000 / 2401 * d ^ 4 * u * v ^ 4 + 1320000 / 2401 * d ^ 4 * u ^ 2 * v ^ 3 + 764000 / 2401 * d ^ 4 * u ^ 3 * v ^ 2 +
          240000 / 2401 * d ^ 4 * u ^ 4 * v + 48000 / 2401 * d ^ 4 * u ^ 5 + 32029600 / 69629 * c * d ^ 3 * v ^ 5 + 114407200 / 69629 * c * d ^ 3 * u * v ^ 4 +
          155844400 / 69629 * c * d ^ 3 * u ^ 2 * v ^ 3 + 102884400 / 69629 * c * d ^ 3 * u ^ 3 * v ^ 2 + 1240000 / 2401 * c * d ^ 3 * u ^ 4 * v + 225600 / 2401 * c * d ^ 3 * u ^ 5 +
          35273600 / 69629 * c ^ 2 * d ^ 2 * v ^ 5 + 4773990 / 2401 * c ^ 2 * d ^ 2 * u * v ^ 4 + 213600160 / 69629 * c ^ 2 * d ^ 2 * u ^ 2 * v ^ 3 +
          163041880 / 69629 * c ^ 2 * d ^ 2 * u ^ 3 * v ^ 2 + 2201600 / 2401 * c ^ 2 * d ^ 2 * u ^ 4 * v + 388800 / 2401 * c ^ 2 * d ^ 2 * u ^ 5 + 14025362 / 69629 * c ^ 3 * d * v ^ 5 +
          63575755 / 69629 * c ^ 3 * d * u * v ^ 4 + 117561680 / 69629 * c ^ 3 * d * u ^ 2 * v ^ 3 + 107287988 / 69629 * c ^ 3 * d * u ^ 3 * v ^ 2 + 1643200 / 2401 * c ^ 3 * d * u ^ 4 * v +
          292800 / 2401 * c ^ 3 * d * u ^ 5 + 6044601 / 348145 * c ^ 4 * v ^ 5 + 8077842 / 69629 * c ^ 4 * u * v ^ 4 + 106654794 / 348145 * c ^ 4 * u ^ 2 * v ^ 3 +
          24974508 / 69629 * c ^ 4 * u ^ 3 * v ^ 2 + 441600 / 2401 * c ^ 4 * u ^ 4 * v + 81600 / 2401 * c ^ 4 * u ^ 5 := by
        rw [polyB, hu, hv, hd]; ring
      rw [e]; positivity
    · rcases le_total σ 1 with h | h
      · obtain ⟨u, hu⟩ : ∃ u, u = σ - 0 := ⟨_, rfl⟩
        obtain ⟨v, hv⟩ : ∃ v, v = 1 - σ := ⟨_, rfl⟩
        have u0 : 0 ≤ u := by linarith
        have v0 : 0 ≤ v := by linarith
        have e : polyB c σ 0 =
            48000 / 2401 * d ^ 4 * v ^ 5 + 240000 / 2401 * d ^ 4 * u * v ^ 4 + 764000 / 2401 * d ^ 4 * u ^ 2 * v ^ 3 + 192000 / 343 * d ^ 4 * u ^ 3 * v ^ 2 + 1116000 / 2401 * d ^ 4 * u ^ 4 * v +
            344000 / 2401 * d ^ 4 * u ^ 5 + 225600 / 2401 * c * d ^ 3 * v ^ 5 + 1016000 / 2401 * c * d ^ 3 * u * v ^ 4 + 76900400 / 69629 * c * d ^ 3 * u ^ 2 * v ^ 3 +
            2486000 / 1421 * c * d ^ 3 * u ^ 3 * v ^ 2 + 98314400 / 69629 * c * d ^ 3 * u ^ 4 * v + 30479200 / 69629 * c * d ^ 3 * u ^ 5 + 388800 / 2401 * c ^ 2 * d ^ 2 * v ^ 5 +
            1686400 / 2401 * c ^ 2 * d ^ 2 * u * v ^ 4 + 103278680 / 69629 * c ^ 2 * d ^ 2 * u ^ 2 * v ^ 3 + 661840 / 343 * c ^ 2 * d ^ 2 * u ^ 3 * v ^ 2 +
            99478830 / 69629 * c ^ 2 * d ^ 2 * u ^ 4 * v + 30816220 / 69629 * c ^ 2 * d ^ 2 * u ^ 5 + 292800 / 2401 * c ^ 3 * d * v ^ 5 + 1284800 / 2401 * c ^ 3 * d * u * v ^ 4 +
            65713588 / 69629 * c ^ 3 * d * u ^ 2 * v ^ 3 + 8827864 / 9947 * c ^ 3 * d * u ^ 3 * v ^ 2 + 35191291 / 69629 * c ^ 3 * d * u ^ 4 * v + 10456932 / 69629 * c ^ 3 * d * u ^ 5 +
            81600 / 2401 * c ^ 4 * v ^ 5 + 374400 / 2401 * c ^ 4 * u * v ^ 4 + 17179308 / 69629 * c ^ 4 * u ^ 2 * v ^ 3 + 7481778 / 49735 * c ^ 4 * u ^ 3 * v ^ 2 +
            9776514 / 348145 * c ^ 4 * u ^ 4 * v + 1206963 / 348145 * c ^ 4 * u ^ 5 := by
          rw [polyB, hu, hv, hd]; ring
        rw [e]; positivity
      · obtain ⟨u, hu⟩ : ∃ u, u = σ - 1 := ⟨_, rfl⟩
        obtain ⟨v, hv⟩ : ∃ v, v = 2 - σ := ⟨_, rfl⟩
        have u0 : 0 ≤ u := by linarith
        have v0 : 0 ≤ v := by linarith
        have e : polyB c σ 0 =
            344000 / 2401 * d ^ 4 * v ^ 5 + 332000 / 343 * d ^ 4 * u * v ^ 4 + 6176000 / 2401 * d ^ 4 * u ^ 2 * v ^ 3 + 164000 / 49 * d ^ 4 * u ^ 3 * v ^ 2 + 5120000 / 2401 * d ^ 4 * u ^ 4 * v +
            1280000 / 2401 * d ^ 4 * u ^ 5 + 30479200 / 69629 * c * d ^ 3 * v ^ 5 + 29496800 / 9947 * c * d ^ 3 * u * v ^ 4 + 554466800 / 69629 * c * d ^ 3 * u ^ 2 * v ^ 3 +
            104682000 / 9947 * c * d ^ 3 * u ^ 3 * v ^ 2 + 475905600 / 69629 * c * d ^ 3 * u ^ 4 * v + 121600000 / 69629 * c * d ^ 3 * u ^ 5 + 30816220 / 69629 * c ^ 2 * d ^ 2 * v ^ 5 +
            29811910 / 9947 * c ^ 2 * d ^ 2 * u * v ^ 4 + 571171680 / 69629 * c ^ 2 * d ^ 2 * u ^ 2 * v ^ 3 + 111521160 / 9947 * c ^ 2 * d ^ 2 * u ^ 3 * v ^ 2 +
            530008160 / 69629 * c ^ 2 * d ^ 2 * u ^ 4 * v + 142707200 / 69629 * c ^ 2 * d ^ 2 * u ^ 5 + 10456932 / 69629 * c ^ 3 * d * v ^ 5 + 9911147 / 9947 * c ^ 3 * d * u * v ^ 4 +
            198542000 / 69629 * c ^ 3 * d * u ^ 2 * v ^ 3 + 42431468 / 9947 * c ^ 3 * d * u ^ 3 * v ^ 2 + 226378672 / 69629 * c ^ 3 * d * u ^ 4 * v + 69094400 / 69629 * c ^ 3 * d * u ^ 5 +
            1206963 / 348145 * c ^ 4 * v ^ 5 + 327588 / 49735 * c ^ 4 * u * v ^ 4 + 22438854 / 348145 * c ^ 4 * u ^ 2 * v ^ 3 + 2578824 / 9947 * c ^ 4 * u ^ 3 * v ^ 2 +
            122879784 / 348145 * c ^ 4 * u ^ 4 * v + 10867200 / 69629 * c ^ 4 * u ^ 5 := by
          rw [polyB, hu, hv, hd]; ring
        rw [e]; positivity

theorem two_top {c σ : ℝ} (hc : 0 ≤ c) (hc1 : c ≤ 7 / 20) (h0 : -2 ≤ σ) (h1 : σ ≤ 2) : 0 ≤ polyB c σ (58 / 63) := by
  obtain ⟨d, hd⟩ : ∃ d, d = 7 / 20 - c := ⟨_, rfl⟩
  have d0 : 0 ≤ d := by linarith
  rcases le_total σ 0 with h | h
  · obtain ⟨u, hu⟩ : ∃ u, u = σ + 2 := ⟨_, rfl⟩
    obtain ⟨v, hv⟩ : ∃ v, v = 0 - σ := ⟨_, rfl⟩
    have u0 : 0 ≤ u := by linarith
    have v0 : 0 ≤ v := by linarith
    have e : polyB c σ (58 / 63) =
        170000 / 151263 * d ^ 4 * v ^ 5 + 122000 / 50421 * d ^ 4 * u * v ^ 4 + 110500 / 50421 * d ^ 4 * u ^ 2 * v ^ 3 + 48500 / 21609 * d ^ 4 * u ^ 3 * v ^ 2 +
        99500 / 50421 * d ^ 4 * u ^ 4 * v + 1500 / 2401 * d ^ 4 * u ^ 5 + 51600 / 16807 * c * d ^ 3 * v ^ 5 + 53611900 / 4386627 * c * d ^ 3 * u * v ^ 4 +
        109516250 / 4386627 * c * d ^ 3 * u ^ 2 * v ^ 3 + 16718650 / 626661 * c * d ^ 3 * u ^ 3 * v ^ 2 + 231950 / 16807 * c * d ^ 3 * u ^ 4 * v + 7050 / 2401 * c * d ^ 3 * u ^ 5 +
        112640 / 50421 * c ^ 2 * d ^ 2 * v ^ 5 + 72903070 / 4386627 * c ^ 2 * d ^ 2 * u * v ^ 4 + 220110365 / 4386627 * c ^ 2 * d ^ 2 * u ^ 2 * v ^ 3 +
        36876415 / 626661 * c ^ 2 * d ^ 2 * u ^ 3 * v ^ 2 + 1416070 / 50421 * c ^ 2 * d ^ 2 * u ^ 4 * v + 12150 / 2401 * c ^ 2 * d ^ 2 * u ^ 5 + 68284 / 151263 * c ^ 3 * d * v ^ 5 +
        33901937 / 4386627 * c ^ 3 * d * u * v ^ 4 + 308259295 / 8773254 * c ^ 3 * d * u ^ 2 * v ^ 3 + 58674541 / 1253322 * c ^ 3 * d * u ^ 3 * v ^ 2 +
        1142590 / 50421 * c ^ 3 * d * u ^ 4 * v + 9150 / 2401 * c ^ 3 * d * u ^ 5 + 2057 / 252105 * c ^ 4 * v ^ 5 + 29732207 / 43866270 * c ^ 4 * u * v ^ 4 +
        18656028 / 2437015 * c ^ 4 * u ^ 2 * v ^ 3 + 15546011 / 1253322 * c ^ 4 * u ^ 3 * v ^ 2 + 322870 / 50421 * c ^ 4 * u ^ 4 * v + 2550 / 2401 * c ^ 4 * u ^ 5 := by
      rw [polyB, hu, hv, hd]; ring
    rw [e]; positivity
  · rcases le_total σ 1 with h | h
    · obtain ⟨u, hu⟩ : ∃ u, u = σ - 0 := ⟨_, rfl⟩
      obtain ⟨v, hv⟩ : ∃ v, v = 1 - σ := ⟨_, rfl⟩
      have u0 : 0 ≤ u := by linarith
      have v0 : 0 ≤ v := by linarith
      have e : polyB c σ (58 / 63) =
          48000 / 2401 * d ^ 4 * v ^ 5 + 5968000 / 50421 * d ^ 4 * u * v ^ 4 + 42100000 / 151263 * d ^ 4 * u ^ 2 * v ^ 3 + 16160000 / 50421 * d ^ 4 * u ^ 3 * v ^ 2 +
          9052000 / 50421 * d ^ 4 * u ^ 4 * v + 5896000 / 151263 * d ^ 4 * u ^ 5 + 225600 / 2401 * c * d ^ 3 * v ^ 5 + 8132800 / 16807 * c * d ^ 3 * u * v ^ 4 +
          4398357200 / 4386627 * c * d ^ 3 * u ^ 2 * v ^ 3 + 4609399600 / 4386627 * c * d ^ 3 * u ^ 3 * v ^ 2 + 2469348800 / 4386627 * c * d ^ 3 * u ^ 4 * v +
          182605600 / 1462209 * c * d ^ 3 * u ^ 5 + 388800 / 2401 * c ^ 2 * d ^ 2 * v ^ 5 + 38578880 / 50421 * c ^ 2 * d ^ 2 * u * v ^ 4 +
          6220658600 / 4386627 * c ^ 2 * d ^ 2 * u ^ 2 * v ^ 3 + 199155920 / 151263 * c ^ 2 * d ^ 2 * u ^ 3 * v ^ 2 + 2813399690 / 4386627 * c ^ 2 * d ^ 2 * u ^ 4 * v +
          68071060 / 487403 * c ^ 2 * d ^ 2 * u ^ 5 + 292800 / 2401 * c ^ 3 * d * v ^ 5 + 27834560 / 50421 * c ^ 3 * d * u * v ^ 4 + 4136251468 / 4386627 * c ^ 3 * d * u ^ 2 * v ^ 3 +
          3359336296 / 4386627 * c ^ 3 * d * u ^ 3 * v ^ 2 + 1376995573 / 4386627 * c ^ 3 * d * u ^ 4 * v + 267714292 / 4386627 * c ^ 3 * d * u ^ 5 + 81600 / 2401 * c ^ 4 * v ^ 5 +
          7686080 / 50421 * c ^ 4 * u * v ^ 4 + 1093050068 / 4386627 * c ^ 4 * u ^ 2 * v ^ 3 + 438143858 / 2437015 * c ^ 4 * u ^ 3 * v ^ 2 + 1237338878 / 21933135 * c ^ 4 * u ^ 4 * v +
          18105509 / 2437015 * c ^ 4 * u ^ 5 := by
        rw [polyB, hu, hv, hd]; ring
      rw [e]; positivity
    · obtain ⟨u, hu⟩ : ∃ u, u = σ - 1 := ⟨_, rfl⟩
      obtain ⟨v, hv⟩ : ∃ v, v = 2 - σ := ⟨_, rfl⟩
      have u0 : 0 ≤ u := by linarith
      have v0 : 0 ≤ v := by linarith
      have e : polyB c σ (58 / 63) =
          5896000 / 151263 * d ^ 4 * v ^ 5 + 31804000 / 151263 * d ^ 4 * u * v ^ 4 + 67072000 / 151263 * d ^ 4 * u ^ 2 * v ^ 3 + 68716000 / 151263 * d ^ 4 * u ^ 3 * v ^ 2 +
          33952000 / 151263 * d ^ 4 * u ^ 4 * v + 6400000 / 151263 * d ^ 4 * u ^ 5 + 182605600 / 1462209 * c * d ^ 3 * v ^ 5 + 3008819200 / 4386627 * c * d ^ 3 * u * v ^ 4 +
          2255760400 / 1462209 * c * d ^ 3 * u ^ 2 * v ^ 3 + 7819013200 / 4386627 * c * d ^ 3 * u ^ 3 * v ^ 2 + 1549403200 / 1462209 * c * d ^ 3 * u ^ 4 * v +
          1135475200 / 4386627 * c * d ^ 3 * u ^ 5 + 68071060 / 487403 * c ^ 2 * d ^ 2 * v ^ 5 + 3312995710 / 4386627 * c ^ 2 * d ^ 2 * u * v ^ 4 +
          2591301920 / 1462209 * c ^ 2 * d ^ 2 * u ^ 2 * v ^ 3 + 9922042120 / 4386627 * c ^ 2 * d ^ 2 * u ^ 3 * v ^ 2 + 2254120480 / 1462209 * c ^ 2 * d ^ 2 * u ^ 4 * v +
          1913996800 / 4386627 * c ^ 2 * d ^ 2 * u ^ 5 + 267714292 / 4386627 * c ^ 3 * d * v ^ 5 + 433382449 / 1462209 * c ^ 3 * d * u * v ^ 4 +
          1017314464 / 1462209 * c ^ 3 * d * u ^ 2 * v ^ 3 + 4389015916 / 4386627 * c ^ 3 * d * u ^ 3 * v ^ 2 + 3541921424 / 4386627 * c ^ 3 * d * u ^ 4 * v +
          1172880512 / 4386627 * c ^ 3 * d * u ^ 5 + 18105509 / 2437015 * c ^ 4 * v ^ 5 + 392156932 / 21933135 * c ^ 4 * u * v ^ 4 + 562566938 / 21933135 * c ^ 4 * u ^ 2 * v ^ 3 +
          306870280 / 4386627 * c ^ 4 * u ^ 3 * v ^ 2 + 2243102488 / 21933135 * c ^ 4 * u ^ 4 * v + 69586304 / 1462209 * c ^ 4 * u ^ 5 := by
        rw [polyB, hu, hv, hd]; ring
      rw [e]; positivity

theorem polyA_nonneg {c σ f : ℝ} (hc : 0 ≤ c) (hc1 : c ≤ 7 / 20) (h0 : -2 ≤ σ) (h1 : σ ≤ 2) (hf : 0 ≤ f) (hf1 : f ≤ 58 / 63) : 0 ≤ polyA c σ f := by
  have e : polyA c σ f = (1 - 63 / 58 * f) * polyA c σ 0 + 63 / 58 * f * polyA c σ (58 / 63) := by simp only [polyA]; ring
  rw [e]; exact add_nonneg (mul_nonneg (by linarith) (one_zero hc hc1 h0 h1)) (mul_nonneg (by linarith) (one_top hc hc1 h0 h1))

theorem polyB_nonneg {c σ f : ℝ} (hc : 0 ≤ c) (hc1 : c ≤ 7 / 20) (h0 : -2 ≤ σ) (h1 : σ ≤ 2) (hf : 0 ≤ f) (hf1 : f ≤ 58 / 63) : 0 ≤ polyB c σ f := by
  have e : polyB c σ f = (1 - 63 / 58 * f) * polyB c σ 0 + 63 / 58 * f * polyB c σ (58 / 63) := by simp only [polyB]; ring
  rw [e]; exact add_nonneg (mul_nonneg (by linarith) (two_zero hc hc1 h0 h1)) (mul_nonneg (by linarith) (two_top hc hc1 h0 h1))

/-- The two polynomials together: linear in `P` between `q ^ 2` and `(1 + 28 * q) / 29`. -/
theorem between {c σ q P : ℝ} (hc : 0 ≤ c) (hc1 : c ≤ 7 / 20) (h0 : -2 ≤ σ) (h1 : σ ≤ 2) (hq : 5 / 63 ≤ q) (hq1 : q ≤ 1) (hP : q ^ 2 ≤ P) (hP1 : 29 * P ≤ 1 + 28 * q) :
    0 ≤ σ * (1 - c * σ) * (1 - q + c * σ * (q - P)) * ((1 - (1 - q) * (3 / 20 + (17 / 20 - 7 / 10 * c))) * (2 + σ) + 3 / 20 * (1 - q) * (4 - σ ^ 2) + (17 / 20 - 7 / 10 * c) * (1 - q) * (2 - σ)) +
      (1 / 2 + c) * (2 - σ) * ((1 - q) * (3 / 20 * (2 + σ) * (1 - σ) - 2 * (17 / 20 - 7 / 10 * c) * σ)) * (1 + 2 * (c * σ) * q + (c * σ) ^ 2 * P) := by
  have f0 : 0 ≤ 1 - q := by linarith
  have hA := polyA_nonneg hc hc1 h0 h1 f0 (by linarith)
  have hB := polyB_nonneg hc hc1 h0 h1 f0 (by linarith)
  have s1 : 0 ≤ 1 + c * σ * q := by
    have h2 : -(7 / 10) ≤ c * σ := by nlinarith
    nlinarith
  rcases hq1.eq_or_lt with h | h
  · have : P = 1 := by rw [h] at hP hP1; linarith
    rw [this, h]; simp
  obtain ⟨w, hw⟩ : ∃ w, w = (P - q ^ 2) / ((1 + 28 * q) / 29 - q ^ 2) := ⟨_, rfl⟩
  have hd : 0 < (1 + 28 * q) / 29 - q ^ 2 := by nlinarith
  have w0 : 0 ≤ w := by rw [hw]; exact div_nonneg (sub_nonneg.2 hP) hd.le
  have w1 : 0 ≤ 1 - w := by rw [hw, sub_nonneg, div_le_one hd]; linarith
  have hPw : P = (1 - w) * q ^ 2 + w * ((1 + 28 * q) / 29) := by
    have : w * ((1 + 28 * q) / 29 - q ^ 2) = P - q ^ 2 := by rw [hw]; exact div_mul_cancel₀ _ hd.ne'
    linarith
  have h2 := add_nonneg (mul_nonneg w1 (mul_nonneg (mul_nonneg f0 s1) hA)) (mul_nonneg w0 (mul_nonneg f0 hB))
  refine h2.trans_eq ?_
  rw [hPw]; simp only [polyA, polyB]; ring

/-- The region of the eigenvalues: `n` is the squared absolute value and `ρ` the real part. -/
theorem region {n ρ : ℝ} (h1 : 30 * (1 - ρ) ≤ n - 2 * ρ + 1) (h2 : n ≤ 9) (h3 : ρ ^ 2 ≤ n) : 1 ≤ n ∧ 5 / 63 ≤ ρ / n ∧ ρ / n ≤ 1 := by
  have n1 : 1 ≤ n := by
    rcases le_total 1 ρ with h | h
    · nlinarith
    · linarith
  have n0 : 0 < n := by linarith
  refine ⟨n1, ?_, ?_⟩
  · rw [le_div_iff₀ n0]; linarith
  · rw [div_le_one n0]; nlinarith [sq_nonneg (ρ - 1)]

/-- **The weights.** `h` is what one edge takes in the direction with the number `-(c * σ)`. -/
theorem cert {c n ρ : ℝ} (hc : 0 < c) (hc1 : c ≤ 7 / 20) (h1 : 30 * (1 - ρ) ≤ n - 2 * ρ + 1) (h2 : n ≤ 9) (h3 : ρ ^ 2 ≤ n) (hne : n ≠ ρ) :
    ∃ a b d : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ 0 ≤ d ∧ a + b + d = 1 ∧ ∀ σ : ℝ, -2 ≤ σ → σ ≤ 2 → 0 < a * (4 - σ ^ 2) + b * (2 + σ) + d * (2 - σ) ∧ 0 < n + 2 * (c * σ) * ρ + (c * σ) ^ 2 ∧
      (1 / 2 + c) * (4 - σ ^ 2) ≤ (a * (4 - σ ^ 2) + b * (2 + σ) + d * (2 - σ)) *
        ((1 / 2 + c) * (2 - σ) + σ * (1 - c * σ - (1 - (c * σ) ^ 2) * ((ρ + c * σ) / (n + 2 * (c * σ) * ρ + (c * σ) ^ 2)))) := by
  obtain ⟨n1, q0, q1⟩ := region h1 h2 h3
  have n0 : 0 < n := by linarith
  obtain ⟨q, hq⟩ : ∃ q, q = ρ / n := ⟨_, rfl⟩
  rw [← hq] at q0 q1
  have hρ : ρ = q * n := by rw [hq]; field_simp
  have q2 : q < 1 := lt_of_le_of_ne q1 fun h => hne (by rw [hρ, h, one_mul])
  have f0 : 0 < 1 - q := by linarith
  have d0 : 0 < 17 / 20 - 7 / 10 * c := by linarith
  have b0 : 0 < 1 - (1 - q) * (3 / 20 + (17 / 20 - 7 / 10 * c)) := by nlinarith [mul_nonneg f0.le hc.le]
  refine ⟨3 / 20 * (1 - q), 1 - (1 - q) * (3 / 20 + (17 / 20 - 7 / 10 * c)), (17 / 20 - 7 / 10 * c) * (1 - q), by positivity, b0.le, by positivity, by ring, fun σ s0 s1 => ?_⟩
  have t0 : 0 ≤ 4 - σ ^ 2 := by nlinarith
  have hs : (c * σ) ^ 2 ≤ 49 / 100 := by
    have : c ^ 2 ≤ 49 / 400 := by nlinarith
    rw [mul_pow]; nlinarith [sq_nonneg σ]
  have hden : 0 < n + 2 * (c * σ) * ρ + (c * σ) ^ 2 := by nlinarith [sq_nonneg (10 / 7 * (c * σ) + 7 / 10 * ρ)]
  have hB : 0 < 3 / 20 * (1 - q) * (4 - σ ^ 2) + (1 - (1 - q) * (3 / 20 + (17 / 20 - 7 / 10 * c))) * (2 + σ) + (17 / 20 - 7 / 10 * c) * (1 - q) * (2 - σ) := by
    have e1 : 0 ≤ 3 / 20 * (1 - q) * (4 - σ ^ 2) := by positivity
    rcases le_total σ 0 with h | h
    · have e2 : 0 < (17 / 20 - 7 / 10 * c) * (1 - q) * (2 - σ) := mul_pos (mul_pos d0 f0) (by linarith)
      have e3 := mul_nonneg b0.le (by linarith : 0 ≤ 2 + σ)
      linarith
    · have e2 : 0 ≤ (17 / 20 - 7 / 10 * c) * (1 - q) * (2 - σ) := mul_nonneg (mul_pos d0 f0).le (by linarith)
      have e3 := mul_pos b0 (by linarith : 0 < 2 + σ)
      linarith
  refine ⟨hB, hden, ?_⟩
  have hP : q ^ 2 ≤ 1 / n := by rw [le_div_iff₀ n0]; rw [hρ] at h3; nlinarith
  have hP1 : 29 * (1 / n) ≤ 1 + 28 * q := by
    have : 29 * (1 / n) = 29 / n := by ring
    rw [this, div_le_iff₀ n0]; rw [hρ] at h1; linarith
  have h4 := mul_nonneg n0.le (between hc.le hc1 s0 s1 q0 q1 hP hP1)
  rw [← sub_nonneg]
  obtain ⟨D, hD⟩ : ∃ D, D = n + 2 * (c * σ) * ρ + (c * σ) ^ 2 := ⟨_, rfl⟩
  rw [← hD] at hden ⊢
  refine nonneg_of_mul_nonneg_right (h4.trans_eq ?_) hden
  have e1 : D * ((ρ + c * σ) / D) = ρ + c * σ := by field_simp
  have e2 : n * (1 / n) = 1 := by field_simp
  have e3 : D = n + 2 * (c * σ) * (q * n) + (c * σ) ^ 2 := by rw [hD, hρ]
  have e4 : ρ + c * σ = q * n + c * σ := by rw [hρ]
  rw [e4] at e1
  rw [e4]
  generalize (q * n + c * σ) / D = Y at e1 ⊢
  generalize 1 / n = P at e2 ⊢
  linear_combination (exp := 1) (3 / 20 * (1 - q) * (4 - σ ^ 2) + (1 - (1 - q) * (3 / 20 + (17 / 20 - 7 / 10 * c))) * (2 + σ) + (17 / 20 - 7 / 10 * c) * (1 - q) * (2 - σ)) * σ * (1 - (c * σ) ^ 2) * e1 - ((3 / 20 * (1 - q) * (4 -
      σ ^ 2) + (1 - (1 - q) * (3 / 20 + (17 / 20 - 7 / 10 * c))) * (2 + σ) + (17 / 20 - 7 / 10 * c) * (1 - q) * (2 - σ)) * ((1 / 2 + c) * (2 - σ) + σ * (1 - c * σ)) - (1 / 2 + c) * (4 - σ ^ 2)) * e3 +
    ((1 / 2 + c) * (2 - σ) * ((1 - q) * (3 / 20 * (2 + σ) * (1 - σ) - 2 * (17 / 20 - 7 / 10 * c) * σ)) * (c * σ) ^ 2 -
      σ * (1 - c * σ) * (c * σ) * (3 / 20 * (1 - q) * (4 - σ ^ 2) + (1 - (1 - q) * (3 / 20 + (17 / 20 - 7 / 10 * c))) * (2 + σ) + (17 / 20 - 7 / 10 * c) * (1 - q) * (2 - σ))) * e2

end Lenticulum.DampingNumbers
