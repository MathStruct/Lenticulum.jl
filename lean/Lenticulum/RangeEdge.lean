import Lenticulum.FixedDamping
import Lenticulum.QuarterEdge
import Lenticulum.RangeNumbers
import Lenticulum.RangeBounds

/-!
# The inequality for one edge with a coupling up to `7 / 20`

For `RangeDamping.lean`. `P` is the matrix of the two cavity precisions of an edge, `K` its coupling, `c` the bound of `K`, and `μ` the two means. `edge_weight` is the inequality behind the energy, with an explicit weight:
`weight P K c` is a combination of `1`, `P`, `K * K`, `K`, and three products with `V = (P - K)⁻¹`, and its coefficients are functions of `c` alone. Its value at an edge with `P = 1 / 2` and `K = c` is
forced as in `QuarterEdge.lean`. The other numbers are a choice: they are rounded from a semidefinite program.

* `abstract`, `abstract_size`: the inequality and the size of the weight for a bilinear form, from the numbers in `RangeNumbers.lean` and `RangeBounds.lean`.
* `weight_symm`, `weight_act`: the weight is symmetric, and what it does to a vector.
* `edge_weight`: the inequality for one edge.
* `weight_len`: the weight makes no vector longer than `18` times.
-/

open Matrix
open scoped ComplexOrder MatrixOrder

namespace Lenticulum.RangeEdge

open DampingEdge DampingVector QuarterEdge

section Abstract

variable {V : Type*} [AddCommGroup V] [Module ℝ V]

set_option maxHeartbeats 2000000 in
/-- The inequality for a bilinear form `B`, with the coupling `c * J`. -/
theorem abstract {B : LinearMap.BilinForm ℝ V} (hs : ∀ x y, B x y = B y x) (hB : ∀ x, 0 ≤ B x x) {J P : V →ₗ[ℝ] V} (jj : ∀ x y, B (J x) y = B x (J y)) (pp : ∀ x y, B (P x) y = B x (P y)) (j1 : ∀ x, B (J x) (J x) ≤ B x x) (p1 : ∀ x, 0 ≤
    B (P x - (1 / 2 : ℝ) • x) (x - P x)) {c : ℝ} (c0 : 0 ≤ c) (c1 : c ≤ 7 / 20) {m v z w q x f : V} (hv : P v = J m) (hw : P w = z + c • J w) (hq : P q = c • (J v - (2 : ℝ) • J m) + z) (hx : P x = J z + c • J x) (hf : P f = w + c • J
    f) :
    1 / 5 * ((1 - 2 * c) ^ 2 * (1 + 2 * c)) * B z z ≤ (1 - 2 * c) ^ 2 * (1 + 2 * c) * (B m z + c * B m (J w) + 7 * ((1 / 2 + c) * B m m - (1 / 2 - c) * B m (J m) - c * B m (J v) - B m z)) +
      B ((9 - 161 / 4 * c + 107 / 2 * c ^ 2) • z + (16 * c - 40 * c ^ 2) • P z - (1 + 2 * c) • J (J z) + (19 / 2 * c - 45 / 2 * c ^ 2) • J x + (31 / 4 * c ^ 2 - 2 * c) • (J w + x) + (53 / 4 * c - 2 - 67 / 2 * c ^ 2) • J z - (c * (1 - 2
          * c)) • f) (z + J m - c • (J q + (2 * c) • J v)) := by
  obtain ⟨y, hy⟩ : ∃ y, y = m - J m := ⟨_, rfl⟩
  obtain ⟨h, hh⟩ : ∃ h, h = (2 : ℝ) • J m - v := ⟨_, rfl⟩
  obtain ⟨k, hk⟩ : ∃ k, k = J v - (2 : ℝ) • J m := ⟨_, rfl⟩
  obtain ⟨r, hr⟩ : ∃ r, r = J q := ⟨_, rfl⟩
  obtain ⟨p, hp⟩ : ∃ p, p = P z := ⟨_, rfl⟩
  obtain ⟨j, hj⟩ : ∃ j, j = J w := ⟨_, rfl⟩
  obtain ⟨a, ha⟩ : ∃ a, a = J z := ⟨_, rfl⟩
  rw [← ha] at hx ⊢
  obtain ⟨b, hb⟩ : ∃ b, b = J a := ⟨_, rfl⟩
  obtain ⟨e, he⟩ : ∃ e, e = J x := ⟨_, rfl⟩
  obtain ⟨g, hg⟩ : ∃ g, g = J f := ⟨_, rfl⟩
  have a1 : J m = m - y := by rw [hy]; abel
  have a2 : v = (2 : ℝ) • (m - y) - h := by rw [hh, a1]; abel
  have a3 : J v = k + (2 : ℝ) • (m - y) := by rw [hk, a1]; abel
  rw [← hk] at hq
  rw [a1] at hv
  rw [← hj] at hw
  rw [← he] at hx
  rw [← hg] at hf
  have fJ := fun r1 r2 r3 r4 r5 r6 r7 r8 : ℝ => j1 (r1 • m + r2 • v + r3 • w + r4 • q + r5 • z + r6 • a + r7 • x + r8 • f)
  have fP := fun r1 r2 r3 r4 r5 r6 : ℝ => p1 (r1 • v + r2 • w + r3 • q + r4 • z + r5 • x + r6 • f)
  have u12 := jj m v
  have u13 := jj m w
  have u14 := jj m q
  have u15 := jj m z
  have u16 := jj m a
  have u17 := jj m x
  have u18 := jj m f
  have u23 := jj v w
  have u24 := jj v q
  have u25 := jj v z
  have u26 := jj v a
  have u27 := jj v x
  have u28 := jj v f
  have u34 := jj w q
  have u35 := jj w z
  have u36 := jj w a
  have u37 := jj w x
  have u38 := jj w f
  have u45 := jj q z
  have u46 := jj q a
  have u47 := jj q x
  have u48 := jj q f
  have u56 := jj z a
  have u57 := jj z x
  have u58 := jj z f
  have u67 := jj a x
  have u68 := jj a f
  have u78 := jj x f
  have v12 := pp v w
  have v13 := pp v q
  have v14 := pp v z
  have v15 := pp v x
  have v16 := pp v f
  have v23 := pp w q
  have v24 := pp w z
  have v25 := pp w x
  have v26 := pp w f
  have v34 := pp q z
  have v35 := pp q x
  have v36 := pp q f
  have v45 := pp z x
  have v46 := pp z f
  have v56 := pp x f
  simp only [map_add, map_smul, hv, hw, hq, hx, hf, a1, a3, ← hr, ← hj, ← hp, ← ha, ← hb, ← he, ← hg] at fJ fP u12 u13 u14 u15 u16 u17 u18 u23 u24 u25 u26 u27 u28 u34 u35 u36 u37 u38 u45 u46 u47 u48 u56 u57 u58 u67 u68 u78
  simp only [map_add, map_smul, hv, hw, hq, hx, hf, a1, a3, ← hr, ← hj, ← hp, ← ha, ← hb, ← he, ← hg] at v12 v13 v14 v15 v16 v23 v24 v25 v26 v34 v35 v36 v45 v46 v56 ⊢
  simp only [a2] at fJ fP u12 u13 u14 u15 u16 u17 u18 u23 u24 u25 u26 u27 u28 u34 u35 u36 u37 u38 u45 u46 u47 u48 u56 u57 u58 u67 u68 u78
  simp only [a2] at v12 v13 v14 v15 v16 v23 v24 v25 v26 v34 v35 v36 v45 v46 v56
  have fH := fun r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 r13 r14 r15 r16 : ℝ => hB (r1 • m + r2 • y + r3 • h + r4 • k + r5 • z + r6 • p + r7 • w + r8 • j + r9 • q + r10 • r + r11 • a + r12 • b + r13 • x + r14 • e + r15 • f + r16 • g)
  clear hy hh hk hr a1 a2 a3 hv hq hp hj ha hb he hg hw hx hf
  simp only [map_add, map_sub, map_smul, LinearMap.add_apply, LinearMap.sub_apply, LinearMap.smul_apply, smul_eq_mul, hs y m, hs h m, hs k m, hs z m, hs p m, hs w m, hs j m, hs q m, hs r m, hs a m, hs b m, hs x m, hs e m, hs f m, hs g
      m, hs h y, hs k y, hs z y, hs p y, hs w y, hs j y, hs q y, hs r y, hs a y, hs b y, hs x y, hs e y, hs f y, hs g y, hs k h, hs z h, hs p h, hs w h, hs j h, hs q h, hs r h, hs a h, hs b h, hs x h, hs e h, hs f h, hs g h, hs z k, hs
      p k, hs w k, hs j k, hs q k, hs r k, hs a k, hs b k, hs x k, hs e k, hs f k, hs g k, hs p z, hs w z, hs j z, hs q z, hs r z, hs a z, hs b z, hs x z, hs e z, hs f z, hs g z, hs w p, hs j p, hs q p, hs r p, hs a p, hs b p, hs x p,
      hs e p, hs f p, hs g p, hs j w, hs q w, hs r w, hs a w, hs b w, hs x w, hs e w, hs f w, hs g w, hs q j, hs r j, hs a j, hs b j, hs x j, hs e j, hs f j, hs g j, hs r q, hs a q, hs b q, hs x q, hs e q, hs f q, hs g q, hs a r, hs b
      r, hs x r, hs e r, hs f r, hs g r, hs b a, hs x a, hs e a, hs f a, hs g a, hs x b, hs e b, hs f b, hs g b, hs e x, hs f x, hs g x, hs f e, hs g e, hs g
      f] at fH fJ fP u12 u13 u14 u15 u16 u17 u18 u23 u24 u25 u26 u27 u28 u34 u35 u36 u37 u38 u45 u46 u47 u48 u56 u57 u58 u67 u68 u78
  simp only [map_add, map_sub, map_smul, LinearMap.add_apply, LinearMap.sub_apply, LinearMap.smul_apply, smul_eq_mul, hs y m, hs h m, hs k m, hs z m, hs p m, hs w m, hs j m, hs q m, hs r m, hs a m, hs b m, hs x m, hs e m, hs f m, hs g
      m, hs h y, hs k y, hs z y, hs p y, hs w y, hs j y, hs q y, hs r y, hs a y, hs b y, hs x y, hs e y, hs f y, hs g y, hs k h, hs z h, hs p h, hs w h, hs j h, hs q h, hs r h, hs a h, hs b h, hs x h, hs e h, hs f h, hs g h, hs z k, hs
      p k, hs w k, hs j k, hs q k, hs r k, hs a k, hs b k, hs x k, hs e k, hs f k, hs g k, hs p z, hs w z, hs j z, hs q z, hs r z, hs a z, hs b z, hs x z, hs e z, hs f z, hs g z, hs w p, hs j p, hs q p, hs r p, hs a p, hs b p, hs x p,
      hs e p, hs f p, hs g p, hs j w, hs q w, hs r w, hs a w, hs b w, hs x w, hs e w, hs f w, hs g w, hs q j, hs r j, hs a j, hs b j, hs x j, hs e j, hs f j, hs g j, hs r q, hs a q, hs b q, hs x q, hs e q, hs f q, hs g q, hs a r, hs b
      r, hs x r, hs e r, hs f r, hs g r, hs b a, hs x a, hs e a, hs f a, hs g a, hs x b, hs e b, hs f b, hs g b, hs e x, hs f x, hs g x, hs f e, hs g e, hs g f] at v12 v13 v14 v15 v16 v23 v24 v25 v26 v34 v35 v36 v45 v46 v56 ⊢
  have key := RangeNumbers.certificate (mm := B m m) (my := B m y) (mh := B m h) (mk := B m k) (mz := B m z) (mp := B m p) (mw := B m w) (mj := B m j) (mq := B m q) (mr := B m r) (ma := B m a) (mb := B m b) (mx := B m x) (me := B m e)
      (mf := B m f) (mg := B m g) (yy := B y y) (yh := B y h) (yk := B y k) (yz := B y z) (yp := B y p) (yw := B y w) (yj := B y j) (yq := B y q) (yr := B y r) (ya := B y a) (yb := B y b) (yx := B y x) (ye := B y e) (yf := B y f) (yg
      := B y g) (hh := B h h) (hk := B h k) (hz := B h z) (hp := B h p) (hw := B h w) (hj := B h j) (hq := B h q) (hr := B h r) (ha := B h a) (hb := B h b) (hx := B h x) (he := B h e) (hf := B h f) (hg := B h g) (kk := B k k) (kz := B
      k z) (kp := B k p) (kw := B k w) (kj := B k j) (kq := B k q) (kr := B k r) (ka := B k a) (kb := B k b) (kx := B k x) (ke := B k e) (kf := B k f) (kg := B k g) (zz := B z z) (zp := B z p) (zw := B z w) (zj := B z j) (zq := B z q)
      (zr := B z r) (za := B z a) (zb := B z b) (zx := B z x) (ze := B z e) (zf := B z f) (zg := B z g) (pp := B p p) (pw := B p w) (pj := B p j) (pq := B p q) (pr := B p r) (pa := B p a) (pb := B p b) (px := B p x) (pe := B p e) (pf
      := B p f) (pg := B p g) (ww := B w w) (wj := B w j) (wq := B w q) (wr := B w r) (wa := B w a) (wb := B w b) (wx := B w x) (we := B w e) (wf := B w f) (wg := B w g) (jj := B j j) (jq := B j q) (jr := B j r) (ja := B j a) (jb := B
      j b) (jx := B j x) (je := B j e) (jf := B j f) (jg := B j g) (qq := B q q) (qr := B q r) (qa := B q a) (qb := B q b) (qx := B q x) (qe := B q e) (qf := B q f) (qg := B q g) (rr := B r r) (ra := B r a) (rb := B r b) (rx := B r x)
      (re := B r e) (rf := B r f) (rg := B r g) (aa := B a a) (ab := B a b) (ax := B a x) (ae := B a e) (af := B a f) (ag := B a g) (bb := B b b) (bx := B b x) (be := B b e) (bf := B b f) (bg := B b g) (xx := B x x) (xe := B x e) (xf
      := B x f) (xg := B x g) (ee := B e e) (ef := B e f) (eg := B e g) (ff := B f f) (fg := B f g) (gg := B g g) c0 c1 (H := fun r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 r13 r14 r15 r16 => (fH r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 r13
      r14 r15 r16).trans_eq (by ring)) (fun r1 r2 r3 r4 r5 r6 r7 r8 => by linear_combination fJ r1 r2 r3 r4 r5 r6 r7 r8) (fun r1 r2 r3 r4 r5 r6 => by linear_combination fP r1 r2 r3 r4 r5 r6) (by linear_combination u12) (by
      linear_combination u13) (by linear_combination u14) (by linear_combination u15) (by linear_combination u16) (by linear_combination u17) (by linear_combination u18) (by linear_combination u23) (by linear_combination u24) (by
      linear_combination u25) (by linear_combination u26) (by linear_combination u27) (by linear_combination u28) (by linear_combination u34) (by linear_combination u35) (by linear_combination u36) (by linear_combination u37) (by
      linear_combination u38) (by linear_combination u45) (by linear_combination u46) (by linear_combination u47) (by linear_combination u48) (by linear_combination u56) (by linear_combination u57) (by linear_combination u58) (by
      linear_combination u67) (by linear_combination u68) (by linear_combination u78) (by linear_combination v12) (by linear_combination v13) (by linear_combination v14) (by linear_combination v15) (by linear_combination v16) (by
      linear_combination v23) (by linear_combination v24) (by linear_combination v25) (by linear_combination v26) (by linear_combination v34) (by linear_combination v35) (by linear_combination v36) (by linear_combination v45) (by
      linear_combination v46) (by linear_combination v56)
  linear_combination key

set_option maxHeartbeats 2000000 in
/-- The size of the weight, for a bilinear form `B` and the coupling `c * J`. -/
theorem abstract_size {B : LinearMap.BilinForm ℝ V} (hs : ∀ x y, B x y = B y x) (hB : ∀ x, 0 ≤ B x x) {J P : V →ₗ[ℝ] V} (jj : ∀ x y, B (J x) y = B x (J y)) (pp : ∀ x y, B (P x) y = B x (P y)) (j1 : ∀ x, B (J x) (J x) ≤ B x x) (p1 : ∀
    x, 0 ≤ B (P x - (1 / 2 : ℝ) • x) (x - P x)) {c : ℝ} (c0 : 0 ≤ c) (c1 : c ≤ 7 / 20) {z w x f : V} (hw : P w = z + c • J w) (hx : P x = J z + c • J x) (hf : P f = w + c • J f) :
    -(18 * ((1 - 2 * c) ^ 2 * (1 + 2 * c)) * B z z) ≤ B ((9 - 161 / 4 * c + 107 / 2 * c ^ 2) • z + (16 * c - 40 * c ^ 2) • P z - (1 + 2 * c) • J (J z) + (19 / 2 * c - 45 / 2 * c ^ 2) • J x + (31 / 4 * c ^ 2 - 2 * c) • (J w + x) + (53 /
        4 * c - 2 - 67 / 2 * c ^ 2) • J z - (c * (1 - 2 * c)) • f) z ∧ B ((9 - 161 / 4 * c + 107 / 2 * c ^ 2) • z + (16 * c - 40 * c ^ 2) • P z - (1 + 2 * c) • J (J z) + (19 / 2 * c - 45 / 2 * c ^ 2) • J x + (31 / 4 * c ^ 2 - 2 * c) •
        (J w + x) + (53 / 4 * c - 2 - 67 / 2 * c ^ 2) • J z - (c * (1 - 2 * c)) • f) z ≤ 18 * ((1 - 2 * c) ^ 2 * (1 + 2 * c)) * B z z := by
  obtain ⟨p, hp⟩ : ∃ p, p = P z := ⟨_, rfl⟩
  obtain ⟨j, hj⟩ : ∃ j, j = J w := ⟨_, rfl⟩
  obtain ⟨a, ha⟩ : ∃ a, a = J z := ⟨_, rfl⟩
  rw [← ha] at hx ⊢
  obtain ⟨b, hb⟩ : ∃ b, b = J a := ⟨_, rfl⟩
  obtain ⟨e, he⟩ : ∃ e, e = J x := ⟨_, rfl⟩
  obtain ⟨g, hg⟩ : ∃ g, g = J f := ⟨_, rfl⟩
  rw [← hj] at hw
  rw [← he] at hx
  rw [← hg] at hf
  have fJ := fun r1 r2 r3 r4 r5 : ℝ => j1 (r1 • w + r2 • z + r3 • a + r4 • x + r5 • f)
  have fP := fun r1 r2 r3 r4 : ℝ => p1 (r1 • w + r2 • z + r3 • x + r4 • f)
  have u12 := jj w z
  have u13 := jj w a
  have u14 := jj w x
  have u15 := jj w f
  have u23 := jj z a
  have u24 := jj z x
  have u25 := jj z f
  have u34 := jj a x
  have u35 := jj a f
  have u45 := jj x f
  have v12 := pp w z
  have v13 := pp w x
  have v14 := pp w f
  have v23 := pp z x
  have v24 := pp z f
  have v34 := pp x f
  simp only [map_add, map_smul, hw, hx, hf, ← hj, ← hp, ← ha, ← hb, ← he, ← hg] at fJ fP u12 u13 u14 u15 u23 u24 u25 u34 u35 u45 v12 v13 v14 v23 v24 v34 ⊢
  have fH := fun r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 : ℝ => hB (r1 • z + r2 • p + r3 • w + r4 • j + r5 • a + r6 • b + r7 • x + r8 • e + r9 • f + r10 • g)
  clear hp hj ha hb he hg hw hx hf
  simp only [map_add, map_sub, map_smul, LinearMap.add_apply, LinearMap.sub_apply, LinearMap.smul_apply, smul_eq_mul, hs p z, hs w z, hs j z, hs a z, hs b z, hs x z, hs e z, hs f z, hs g z, hs w p, hs j p, hs a p, hs b p, hs x p, hs e
      p, hs f p, hs g p, hs j w, hs a w, hs b w, hs x w, hs e w, hs f w, hs g w, hs a j, hs b j, hs x j, hs e j, hs f j, hs g j, hs b a, hs x a, hs e a, hs f a, hs g a, hs x b, hs e b, hs f b, hs g b, hs e x, hs f x, hs g x, hs f e, hs
      g e, hs g f] at fH fJ fP u12 u13 u14 u15 u23 u24 u25 u34 u35 u45 v12 v13 v14 v23 v24 v34 ⊢
  have low := RangeBounds.weight_ge (zz := B z z) (zp := B z p) (zw := B z w) (zj := B z j) (za := B z a) (zb := B z b) (zx := B z x) (ze := B z e) (zf := B z f) (zg := B z g) (pp := B p p) (pw := B p w) (pj := B p j) (pa := B p a) (pb
      := B p b) (px := B p x) (pe := B p e) (pf := B p f) (pg := B p g) (ww := B w w) (wj := B w j) (wa := B w a) (wb := B w b) (wx := B w x) (we := B w e) (wf := B w f) (wg := B w g) (jj := B j j) (ja := B j a) (jb := B j b) (jx := B
      j x) (je := B j e) (jf := B j f) (jg := B j g) (aa := B a a) (ab := B a b) (ax := B a x) (ae := B a e) (af := B a f) (ag := B a g) (bb := B b b) (bx := B b x) (be := B b e) (bf := B b f) (bg := B b g) (xx := B x x) (xe := B x e)
      (xf := B x f) (xg := B x g) (ee := B e e) (ef := B e f) (eg := B e g) (ff := B f f) (fg := B f g) (gg := B g g) c0 c1 (H := fun r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 => (fH r1 r2 r3 r4 r5 r6 r7 r8 r9 r10).trans_eq (by ring)) (fun r1 r2
      r3 r4 r5 => by linear_combination fJ r1 r2 r3 r4 r5) (fun r1 r2 r3 r4 => by linear_combination fP r1 r2 r3 r4) (by linear_combination u12) (by linear_combination u13) (by linear_combination u14) (by linear_combination u15) (by
      linear_combination u23) (by linear_combination u24) (by linear_combination u25) (by linear_combination u34) (by linear_combination u35) (by linear_combination u45) (by linear_combination v12) (by linear_combination v13) (by
      linear_combination v14) (by linear_combination v23) (by linear_combination v24) (by linear_combination v34)
  have high := RangeBounds.weight_le (zz := B z z) (zp := B z p) (zw := B z w) (zj := B z j) (za := B z a) (zb := B z b) (zx := B z x) (ze := B z e) (zf := B z f) (zg := B z g) (pp := B p p) (pw := B p w) (pj := B p j) (pa := B p a)
      (pb := B p b) (px := B p x) (pe := B p e) (pf := B p f) (pg := B p g) (ww := B w w) (wj := B w j) (wa := B w a) (wb := B w b) (wx := B w x) (we := B w e) (wf := B w f) (wg := B w g) (jj := B j j) (ja := B j a) (jb := B j b) (jx
      := B j x) (je := B j e) (jf := B j f) (jg := B j g) (aa := B a a) (ab := B a b) (ax := B a x) (ae := B a e) (af := B a f) (ag := B a g) (bb := B b b) (bx := B b x) (be := B b e) (bf := B b f) (bg := B b g) (xx := B x x) (xe := B
      x e) (xf := B x f) (xg := B x g) (ee := B e e) (ef := B e f) (eg := B e g) (ff := B f f) (fg := B f g) (gg := B g g) c0 c1 (H := fun r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 => (fH r1 r2 r3 r4 r5 r6 r7 r8 r9 r10).trans_eq (by ring)) (fun
      r1 r2 r3 r4 r5 => by linear_combination fJ r1 r2 r3 r4 r5) (fun r1 r2 r3 r4 => by linear_combination fP r1 r2 r3 r4) (by linear_combination u12) (by linear_combination u13) (by linear_combination u14) (by linear_combination u15)
      (by linear_combination u23) (by linear_combination u24) (by linear_combination u25) (by linear_combination u34) (by linear_combination u35) (by linear_combination u45) (by linear_combination v12) (by linear_combination v13) (by
      linear_combination v14) (by linear_combination v23) (by linear_combination v24) (by linear_combination v34)
  constructor
  · linear_combination low
  · linear_combination high

end Abstract

variable {n : Type*} [Fintype n] [DecidableEq n]

/-- **The weight** of an edge, for the cavity precisions `P`, the coupling `K` and its bound `c`. -/
noncomputable def weight (P K : Matrix n n ℂ) (c : ℝ) : Matrix n n ℂ := ((1 - 2 * c) ^ 2 * (1 + 2 * c))⁻¹ • ((9 - 161 / 4 * c + 107 / 2 * c ^ 2) • (1 : Matrix n n ℂ) + (16 * c - 40 * c ^ 2) • P - ((1 + 2 * c) / c ^ 2) • (K * K) +
  ((19 / 2 - 45 / 2 * c) / c) • (K * (P - K)⁻¹ * K) + (31 / 4 * c - 2) • (K * (P - K)⁻¹ + (P - K)⁻¹ * K) + ((53 / 4 * c - 2 - 67 / 2 * c ^ 2) / c) • K - (c * (1 - 2 * c)) • ((P - K)⁻¹ * (P - K)⁻¹))

/-- The weight is symmetric. -/
theorem weight_symm {P K : Matrix n n ℂ} (hP : P.IsHermitian) (hK : K.IsHermitian) (c : ℝ) : (weight P K c).IsHermitian := by
  have hV : ((P - K)⁻¹)ᴴ = (P - K)⁻¹ := (hP.sub hK).inv
  rw [IsHermitian, weight]
  simp only [conjTranspose_smul, conjTranspose_add, conjTranspose_sub, conjTranspose_mul, conjTranspose_one, hV, hP.eq, hK.eq, star_trivial]
  rw [add_comm ((P - K)⁻¹ * K), ← Matrix.mul_assoc]

omit [DecidableEq n] in
/-- The precisions minus the coupling are positive definite. -/
theorem gap_pos {P K : Matrix n n ℂ} {c : ℝ} (h0 : 0 ≤ c) (h : c ≤ 7 / 20) (hP : P.IsHermitian) (hK : K.IsHermitian) (p1 : ∀ x, len2 x ≤ 2 * rf P x x) (k1 : ∀ x, len2 (K *ᵥ x) ≤ c ^ 2 * len2 x) : (P - K).PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos (hP.sub hK) fun x hx => ?_
  have h1 : 0 < len2 x := by
    rw [← len2_eq]; exact (Complex.pos_iff.1 (dotProduct_star_self_pos_iff.2 hx)).1
  have h2 : rf K x x ≤ c * len2 x := by
    have a1 : len (K *ᵥ x) ≤ c * len x := by
      refine le_of_sq_le_sq ?_ (mul_nonneg h0 (len_nonneg _))
      rw [mul_pow, len_sq, len_sq]; exact k1 x
    calc rf K x x ≤ len x * len (K *ᵥ x) := (le_abs_self _).trans (FixedDamping.re_len _ _)
      _ ≤ len x * (c * len x) := mul_le_mul_of_nonneg_left a1 (len_nonneg _)
      _ = c * len2 x := by rw [← len_sq]; ring
  have h3 : (star x ⬝ᵥ ((P - K) *ᵥ x)).re = rf P x x - rf K x x := by rw [sub_mulVec, dotProduct_sub, Complex.sub_re, rf, rf]
  refine Complex.pos_iff.2 ⟨?_, ((hP.sub hK).im_star_dotProduct_mulVec_self x).symm⟩
  rw [h3]
  have h4 := mul_le_mul_of_nonneg_right h h1.le
  linarith [p1 x]

section Act

variable {P K : Matrix n n ℂ} {c : ℝ}

/-- The weight in action. -/
theorem weight_act (hc : 0 < c) (hD : (1 - 2 * c) ^ 2 * (1 + 2 * c) ≠ 0) (hu : IsUnit (P - K).det) {z w x f : n → ℂ} (hw : P *ᵥ w = z + K *ᵥ w) (hx : P *ᵥ x = K *ᵥ z + K *ᵥ x) (hf : P *ᵥ f = w + K *ᵥ f) :
    c⁻¹ • ((1 - 2 * c) ^ 2 * (1 + 2 * c)) • (weight P K c *ᵥ z) = (9 - 161 / 4 * c + 107 / 2 * c ^ 2) • c⁻¹ • z + (16 * c - 40 * c ^ 2) • real P (c⁻¹ • z) - (1 + 2 * c) • (c⁻¹ • real K) ((c⁻¹ • real K) (c⁻¹ • z)) +
      (19 / 2 * c - 45 / 2 * c ^ 2) • (c⁻¹ • real K) ((c⁻¹ * c⁻¹) • x) + (31 / 4 * c ^ 2 - 2 * c) • ((c⁻¹ • real K) (c⁻¹ • w) + (c⁻¹ * c⁻¹) • x) + (53 / 4 * c - 2 - 67 / 2 * c ^ 2) • (c⁻¹ • real K) (c⁻¹ • z) - (c * (1 - 2 * c)) • c⁻¹ •
          f := by
  have inv : ∀ {y e : n → ℂ}, P *ᵥ y = e + K *ᵥ y → (P - K)⁻¹ *ᵥ e = y := fun {y e} h => by
    rw [show e = (P - K) *ᵥ y by rw [sub_mulVec, h, add_sub_cancel_right], mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have c0 := hc.ne'
  rw [weight, smul_mulVec, smul_inv_smul₀ hD]
  simp only [add_mulVec, sub_mulVec, smul_mulVec, one_mulVec, ← mulVec_mulVec, inv hw, inv hx, inv hf, map_smul, LinearMap.smul_apply, real_apply, smul_add, smul_sub, smul_smul]
  match_scalars <;> field_simp

/-- The solutions that the weight needs. -/
theorem solve (hu : IsUnit (P - K).det) (e : n → ℂ) : ∃ y, P *ᵥ y = e + K *ᵥ y := by
  refine ⟨(P - K)⁻¹ *ᵥ e, ?_⟩
  have h1 : (P - K) *ᵥ ((P - K)⁻¹ *ᵥ e) = e := by rw [mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
  rw [sub_mulVec] at h1
  exact sub_eq_iff_eq_add.1 h1

omit [DecidableEq n] in
/-- The coupling, divided by its bound. -/
theorem short (hc : 0 < c) (k1 : ∀ x, len2 (K *ᵥ x) ≤ c ^ 2 * len2 x) (x : n → ℂ) : pairing ((c⁻¹ • real K) x) ((c⁻¹ • real K) x) ≤ pairing x x := by
  simp only [LinearMap.smul_apply, map_smul, smul_eq_mul]
  have h1 := mul_le_mul_of_nonneg_left (k1 x) (sq_nonneg c⁻¹)
  rw [← mul_assoc, ← mul_pow, inv_mul_cancel₀ hc.ne', one_pow, one_mul, ← len2_eq, ← len2_eq] at h1
  exact le_of_eq_of_le (by rw [pairing_apply, real_apply]; ring) h1

variable (hc : 0 < c) (h : c ≤ 7 / 20) (hP : P.IsHermitian) (hK : K.IsHermitian) (p1 : ∀ x, len2 x ≤ 2 * rf P x x) (p2 : ∀ x, rf P x x ≤ len2 x) (k1 : ∀ x, len2 (K *ᵥ x) ≤ c ^ 2 * len2 x)

include hc h hP hK p1 p2 k1

/-- **The inequality for one edge**, for couplings up to `7 / 20`. -/
theorem edge_weight {μ z w v u : n → ℂ} (hw : P *ᵥ w = z + K *ᵥ w) (hv : P *ᵥ v = K *ᵥ μ) (hu : P *ᵥ u = P *ᵥ μ - K *ᵥ v - z) :
    1 / 5 / c * len2 z ≤ (star μ ⬝ᵥ (z + K *ᵥ w)).re + 1 / c * (star (weight P K c *ᵥ z) ⬝ᵥ (z + K *ᵥ u)).re +
      7 * (c * (1 / 2 + c) * len2 μ - (1 / 2 - c) * rf K μ μ - (star μ ⬝ᵥ (K *ᵥ v)).re - (star μ ⬝ᵥ z).re) := by
  have gu := VectorLoop.det_unit (gap_pos hc.le h hP hK p1 k1)
  obtain ⟨x, hx⟩ := solve gu (K *ᵥ z)
  obtain ⟨f, hf⟩ := solve gu w
  obtain ⟨D, hD⟩ : ∃ D, D = (1 - 2 * c) ^ 2 * (1 + 2 * c) := ⟨_, rfl⟩
  have D0 : 0 < D := by rw [hD]; have : 0 < 1 - 2 * c := by linarith
                        positivity
  have act := weight_act hc (hD ▸ D0.ne') gu hw hx hf
  obtain ⟨a, ha⟩ : ∃ a, a = c⁻¹ := ⟨_, rfl⟩
  have ac : a * c = 1 := by rw [ha]; exact inv_mul_cancel₀ hc.ne'
  have ca : c * a = 1 := by rw [mul_comm, ac]
  have hs := short hc k1
  rw [← ha] at act hs
  have key := abstract (B := pairing) (J := a • real K) (P := real P) (fun x y => re_star x y) (fun x => by rw [pairing_apply, len2_eq]; exact len2_nonneg x) (fun x y => by
      simp only [LinearMap.smul_apply, map_smul, real_symm hK]) (real_symm hP) hs (between hP p1 p2) hc.le h (m := μ) (v := a • v) (z := a • z) (w := a • w) (q := a • (μ - u) - (2 : ℝ) • v) (x := (a * a) • x) (f := a • f)
    (by simp only [map_smul, LinearMap.smul_apply, real_apply, hv]) (by
      simp only [map_smul, LinearMap.smul_apply, real_apply, hw, smul_add, smul_smul]
      rw [← mul_assoc, ca, one_mul]) (by
      simp only [map_smul, map_sub, LinearMap.smul_apply, real_apply, hv, hu, smul_sub, smul_smul]
      rw [show c * (a * a) = a by rw [← mul_assoc, ca, one_mul], show c * (2 * a) = 2 by linear_combination 2 * ca]
      module) (by
      simp only [map_smul, LinearMap.smul_apply, real_apply, hx, smul_add, smul_smul]
      rw [show c * (a * a * a) = a * a by linear_combination a * a * ca]) (by
      simp only [map_smul, LinearMap.smul_apply, real_apply, hf, smul_add, smul_smul]
      rw [← mul_assoc, ca, one_mul])
  have e : (a • z : n → ℂ) + (a • real K) μ - c • ((a • real K) (a • (μ - u) - (2 : ℝ) • v) + (2 * c) • (a • real K) (a • v)) = a • (z + K *ᵥ u) := by
    simp only [map_smul, map_sub, LinearMap.smul_apply, real_apply, smul_sub, smul_add, smul_smul]
    rw [show c * (a * a) = a by rw [← mul_assoc, ca, one_mul], show c * (2 * a) = 2 by linear_combination 2 * ca, show c * (2 * c * (a * a)) = 2 by linear_combination 2 * (c * a + 1) * ca]
    abel
  rw [e, ← act, ← hD] at key
  simp only [map_smul, map_add, LinearMap.smul_apply, smul_eq_mul, pairing_apply, real_apply, len2_eq] at key
  have t : ∀ X : ℝ, c * (a * (a * X)) = a * X := fun X => by linear_combination a * X * ca
  simp only [t] at key
  rw [div_eq_mul_inv (1 / 5 : ℝ), one_div c, ← ha, rf, dotProduct_add (star μ), Complex.add_re]
  refine le_of_mul_le_mul_left ?_ (mul_pos (ha ▸ inv_pos.2 hc : 0 < a) D0)
  simp only [dotProduct_add, Complex.add_re] at key ⊢
  linear_combination key - 7 * D * (1 / 2 + c) * len2 μ * ac

/-- The weight has at most the size `18`. -/
theorem weight_len (z : n → ℂ) : len2 (weight P K c *ᵥ z) ≤ 18 ^ 2 * len2 z := by
  have form : ∀ z, -(18 * len2 z) ≤ rf (weight P K c) z z ∧ rf (weight P K c) z z ≤ 18 * len2 z := fun z => by
    have gu := VectorLoop.det_unit (gap_pos hc.le h hP hK p1 k1)
    obtain ⟨w, hw⟩ := solve gu z
    obtain ⟨x, hx⟩ := solve gu (K *ᵥ z)
    obtain ⟨f, hf⟩ := solve gu w
    obtain ⟨D, hD⟩ : ∃ D, D = (1 - 2 * c) ^ 2 * (1 + 2 * c) := ⟨_, rfl⟩
    have D0 : 0 < D := by rw [hD]; have : 0 < 1 - 2 * c := by linarith
                          positivity
    have act := weight_act hc (hD ▸ D0.ne') gu hw hx hf
    obtain ⟨a, ha⟩ : ∃ a, a = c⁻¹ := ⟨_, rfl⟩
    have a0 : 0 < a := ha ▸ inv_pos.2 hc
    have ca : c * a = 1 := by rw [ha]; exact mul_inv_cancel₀ hc.ne'
    have hs := short hc k1
    rw [← ha] at act hs
    have key := abstract_size (B := pairing) (J := a • real K) (P := real P) (fun x y => re_star x y) (fun x => by rw [pairing_apply, len2_eq]; exact len2_nonneg x) (fun x y => by
        simp only [LinearMap.smul_apply, map_smul, real_symm hK]) (real_symm hP) hs (between hP p1 p2) hc.le h (z := a • z) (w := a • w) (x := (a * a) • x) (f := a • f) (by
        simp only [map_smul, LinearMap.smul_apply, real_apply, hw, smul_add, smul_smul]
        rw [← mul_assoc, ca, one_mul]) (by
        simp only [map_smul, LinearMap.smul_apply, real_apply, hx, smul_add, smul_smul]
        rw [show c * (a * a * a) = a * a by linear_combination a * a * ca]) (by
        simp only [map_smul, LinearMap.smul_apply, real_apply, hf, smul_add, smul_smul]
        rw [← mul_assoc, ca, one_mul])
    rw [← act, ← hD] at key
    simp only [map_smul, LinearMap.smul_apply, smul_eq_mul, pairing_apply, len2_eq, re_star (weight P K c *ᵥ z) z] at key
    rw [← rf] at key
    have q : 0 < a * a * D := by positivity
    exact ⟨le_of_mul_le_mul_left (by linear_combination key.1) q, le_of_mul_le_mul_left (by linear_combination key.2) q⟩
  have hW := weight_symm hP hK c
  have e : ∀ x, rf ((3 / 4 : ℝ) • (1 : Matrix n n ℂ) + (1 / 72 : ℝ) • weight P K c) x x = 3 / 4 * len2 x + 1 / 72 * rf (weight P K c) x x := fun x => by
    rw [rf, rf, add_mulVec, smul_mulVec, smul_mulVec, one_mulVec, dotProduct_add, dotProduct_smul, dotProduct_smul, Complex.add_re, Complex.real_smul, Complex.real_smul, Complex.re_ofReal_mul, Complex.re_ofReal_mul, len2_eq]
  have key := between (P := (3 / 4 : ℝ) • (1 : Matrix n n ℂ) + (1 / 72 : ℝ) • weight P K c) (by
      rw [IsHermitian, conjTranspose_add, conjTranspose_smul, conjTranspose_smul, conjTranspose_one, hW.eq, star_trivial, star_trivial]) (fun x => by rw [e]; linarith [(form x).1]) (fun x => by rw [e]; linarith [(form x).2]) z
  have e1 : real ((3 / 4 : ℝ) • (1 : Matrix n n ℂ) + (1 / 72 : ℝ) • weight P K c) z = (3 / 4 : ℝ) • z + (1 / 72 : ℝ) • (weight P K c *ᵥ z) := by
    rw [real_apply, add_mulVec, smul_mulVec, smul_mulVec, one_mulVec]
  rw [e1] at key
  simp only [map_sub, map_add, map_smul, LinearMap.sub_apply, LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul, pairing_apply, len2_eq, re_star (weight P K c *ᵥ z) z] at key
  linarith

end Act

end Lenticulum.RangeEdge
