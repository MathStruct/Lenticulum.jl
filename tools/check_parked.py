"""Small independent mathematical examples for Q62. Run with python3 tools/check_parked.py."""
import cmath
import math
import unittest
from fractions import Fraction as Q
from itertools import product


def _mat2_inv(a):
    det = a[0][0] * a[1][1] - a[0][1] * a[1][0]
    return [[a[1][1] / det, -a[0][1] / det], [-a[1][0] / det, a[0][0] / det]]


def _mat_mul(a, b):
    rows, inner, cols = len(a), len(b), len(b[0])
    return [[sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)] for i in range(rows)]


def _mat_vec(a, v):
    return [sum(row[j] * v[j] for j in range(len(v))) for row in a]


def _mat2_opnorm(a):
    # Spectral norm (largest singular value) of a 2x2 real matrix via A^T A eigenvalues.
    g00 = a[0][0] ** 2 + a[1][0] ** 2
    g11 = a[0][1] ** 2 + a[1][1] ** 2
    g01 = a[0][0] * a[0][1] + a[1][0] * a[1][1]
    tr = g00 + g11
    disc = math.sqrt(max(0.0, (g00 - g11) ** 2 + 4.0 * g01 * g01))
    return math.sqrt(0.5 * (tr + disc))


def _mat2_det(a):
    return a[0][0] * a[1][1] - a[0][1] * a[1][0]


def _mat_transpose(a):
    return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


class Examples(unittest.TestCase):
    def test_fold_and_certificate(self):
        # 1D shifted fold y^2 - x = 0 vs y^2 - (x - e) = 0.
        for x in (1, 4, 9):
            b, e, a = math.sqrt(x), 0.01, 0.25
            c = math.sqrt(x - e)
            M, q = 1 / (2 * b), a / b
            self.assertLess(M * e, (1 - q) * a)
            self.assertLessEqual(b - c, M * e / (1 - q))
            self.assertLessEqual(1 / (2 * c) - M, M * M * 2 * (b - c) / (1 - q))

        # 2D nonlinear system with nonzero delta_x and delta_y testing Prop. persistence.
        # r(x, y) = (y0^2 + 0.1*y1 - x0, y1^2 - 0.1*y0 - x1)
        # s(x, y) = (y0^2 + 0.105*y1 - 1.002*x0 + 0.003, y1^2 - 0.095*y0 - 0.998*x1 - 0.002)
        def r2(x, y):
            return [y[0] ** 2 + 0.1 * y[1] - x[0], y[1] ** 2 - 0.1 * y[0] - x[1]]

        def s2(x, y):
            return [
                y[0] ** 2 + 0.105 * y[1] - 1.002 * x[0] + 0.003,
                y[1] ** 2 - 0.095 * y[0] - 0.998 * x[1] - 0.002,
            ]

        def dr_dy(y):
            return [[2 * y[0], 0.1], [-0.1, 2 * y[1]]]

        def ds_dy(y):
            return [[2 * y[0], 0.105], [-0.095, 2 * y[1]]]

        dr_dx = [[-1.0, 0.0], [0.0, -1.0]]
        ds_dx = [[-1.002, 0.0], [0.0, -0.998]]
        x0 = [4.0, 9.0]

        def newton(fn, jfn, y_init):
            y = list(y_init)
            for _ in range(30):
                val = fn(x0, y)
                if math.hypot(*val) < 1e-14:
                    break
                step = _mat_vec(_mat2_inv(jfn(y)), val)
                y = [y[0] - step[0], y[1] - step[1]]
            return y

        b = newton(r2, dr_dy, [2.0, 3.0])
        c = newton(s2, ds_dy, b)
        self.assertLess(math.hypot(*r2(x0, b)), 1e-13)
        self.assertLess(math.hypot(*s2(x0, c)), 1e-13)

        A_inv = _mat2_inv(dr_dy(b))
        M = _mat2_opnorm(A_inv)
        a = 0.2
        e = math.hypot(*s2(x0, b))
        # On ||y - b|| <= a: ||ds_dy(y) - dr_dy(b)||_2 <= 2a + 0.005*sqrt(2)
        q = M * (2 * a + 0.005 * math.sqrt(2))
        self.assertLess(q, 1.0)
        self.assertLess(M * e, (1 - q) * a)
        self.assertLessEqual(math.hypot(c[0] - b[0], c[1] - b[1]), M * e / (1 - q))

        Db = [[-v for v in row] for row in _mat_mul(A_inv, dr_dx)]
        Dc = [[-v for v in row] for row in _mat_mul(_mat2_inv(ds_dy(c)), ds_dx)]
        B = _mat2_opnorm(Db)
        delta_x = _mat2_opnorm([[ds_dx[i][j] - dr_dx[i][j] for j in range(2)] for i in range(2)])
        ds_c, dr_b = ds_dy(c), dr_dy(b)
        delta_y = _mat2_opnorm([[ds_c[i][j] - dr_b[i][j] for j in range(2)] for i in range(2)])
        diff_D = [[Dc[i][j] - Db[i][j] for j in range(2)] for i in range(2)]
        self.assertGreater(delta_x, 0.0)
        self.assertLessEqual(_mat2_opnorm(diff_D), (M / (1 - q)) * (delta_x + B * delta_y))

        # Fibrewise complement root-exclusion check on D = [1, 2] x [-3, 3] for y^2 - x = 0.
        tube_a = 0.2
        min_r_outside = min(
            abs(y * y - x)
            for ix in range(21)
            for iy in range(-60, 61)
            for x in [1.0 + ix / 20.0]
            for y in [iy / 20.0]
            if abs(y - math.sqrt(x)) >= tube_a and abs(y + math.sqrt(x)) >= tube_a
        )
        self.assertGreater(min_r_outside, 0.3)
        # Negative control: x = y^2 + eps (eps > 0) loses the fibre at x = 0.
        self.assertTrue(all(y * y + 0.01 > 0 for y in (-1.0, 0.0, 1.0)))

        # Circle fold rate: |dy/dx| = |x|/sqrt(1 - x^2) ~ 1/sqrt(2*eps) as x = 1 - eps.
        eps = 1e-6
        x_near = 1.0 - eps
        slope = x_near / math.sqrt(1.0 - x_near * x_near)
        self.assertAlmostEqual(slope * math.sqrt(2 * eps), 1.0, places=4)

        # Smooth line y^2 = 0 has zero residual derivative everywhere on y = 0.
        h = 1e-6
        self.assertAlmostEqual(((h) ** 2 - (-h) ** 2) / (2 * h), 0.0, places=12)
        self.assertEqual({y for y in range(-5, 6) if y * y == 4}, {-2, 2})

    def test_monodromy(self):
        z = 1
        for j in range(1, 129):
            w = cmath.exp(2j * math.pi * j / 64)
            a = cmath.sqrt(w)
            z = min((a, -a), key=lambda v: abs(z - v))
            self.assertLess(abs(z * z - w), 1e-12)
            if j in (64, 128):
                self.assertLess(abs(z - (-1 if j == 64 else 1)), 1e-12)
        # Verify real 2x2 Jacobian determinant of (u, v) -> (u^2 - v^2, 2uv) is 4|z|^2.
        u, v, h = 1.3, -0.7, 1e-6
        f = lambda a, b: (a * a - b * b, 2 * a * b)
        du = [(f(u + h, v)[i] - f(u - h, v)[i]) / (2 * h) for i in range(2)]
        dv = [(f(u, v + h)[i] - f(u, v - h)[i]) / (2 * h) for i in range(2)]
        det_j = du[0] * dv[1] - du[1] * dv[0]
        self.assertAlmostEqual(det_j, 4 * (u * u + v * v), places=9)

    def test_change_of_measure(self):
        # Exact ratio for r(y) = y^2 - 1 vs r_tilde(y) = 2^y (y^2 - 1).
        slopes = [abs(2 * y * Q(2) ** y) for y in (-1, 1)]
        weights = [1 / s for s in slopes]
        self.assertEqual([w / sum(weights) for w in weights], [Q(4, 5), Q(1, 5)])

        # Independent small-noise Gaussian quadrature around y = -1 and y = +1.
        r_tilde = lambda y: (2.0 ** y) * (y * y - 1.0)
        sigma, span, steps = 1e-3, 0.05, 4000
        dy = (2 * span) / steps
        masses = []
        for root in (-1.0, 1.0):
            total = 0.0
            for k in range(steps + 1):
                y = root - span + k * dy
                w = 0.5 if k in (0, steps) else 1.0
                total += w * math.exp(-0.5 * (r_tilde(y) / sigma) ** 2)
            masses.append(total * dy)
        self.assertAlmostEqual(masses[0] / sum(masses), 0.8, places=4)
        self.assertAlmostEqual(masses[1] / sum(masses), 0.2, places=4)

        # Prop. scalar-root: numerical Hessian of E = 0.5 r^T M(z) r at exact root equals J^T M J.
        # z = (x0, x1, y0, y1), r = (y0^2 - x0 + 0.5*x1*y1, y1 - x1 + 0.2*y0*x0)
        def res(z):
            x0, x1, y0, y1 = z
            return [y0 * y0 - x0 + 0.5 * x1 * y1, y1 - x1 + 0.2 * y0 * x0]

        def metric(z):
            x0, x1, y0, y1 = z
            m00 = 2.0 + 0.3 * x0 * x0 + 0.1 * y1
            m11 = 3.0 + 0.2 * y0 * y0
            m01 = 0.4 * math.sin(x1 + y0)
            return [[m00, m01], [m01, m11]]

        def energy(z):
            rv = res(z)
            mv = metric(z)
            return 0.5 * sum(rv[i] * mv[i][j] * rv[j] for i in range(2) for j in range(2))

        # Fix the target coordinates and solve both residual equations for the evidence.
        # y1 - x1 + 0.2*y0*x0 = 0 => x1 = y1 + 0.2*y0*x0
        # y0^2 - x0 + 0.5*(y1 + 0.2*y0*x0)*y1 = 0 => x0*(1 - 0.1*y0*y1) = y0^2 + 0.5*y1^2
        y0, y1 = 2.0, 1.0
        x0 = (y0 * y0 + 0.5 * y1 * y1) / (1.0 - 0.1 * y0 * y1)
        x1 = y1 + 0.2 * y0 * x0
        z0 = [x0, x1, y0, y1]
        self.assertLess(math.hypot(*res(z0)), 1e-14)

        h = 1e-5
        J = [[0.0] * 4 for _ in range(2)]
        for col in range(4):
            zp, zm = list(z0), list(z0)
            zp[col] += h
            zm[col] -= h
            rp, rm = res(zp), res(zm)
            for row in range(2):
                J[row][col] = (rp[row] - rm[row]) / (2 * h)

        H_num = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                zpp, zpm, zmp, zmm = list(z0), list(z0), list(z0), list(z0)
                zpp[i] += h; zpp[j] += h
                zpm[i] += h; zpm[j] -= h
                zmp[i] -= h; zmp[j] += h
                zmm[i] -= h; zmm[j] -= h
                H_num[i][j] = (energy(zpp) - energy(zpm) - energy(zmp) + energy(zmm)) / (4 * h * h)

        H_exact = _mat_mul(_mat_mul(_mat_transpose(J), metric(z0)), J)
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(H_num[i][j], H_exact[i][j], places=5)

        Jx = [[J[r][c] for c in (0, 1)] for r in range(2)]
        Jy = [[J[r][c] for c in (2, 3)] for r in range(2)]
        S_ift = [[-v for v in row] for row in _mat_mul(_mat2_inv(Jy), Jx)]
        Hyy = [[H_num[r][c] for c in (2, 3)] for r in (2, 3)]
        Hyx = [[H_num[r][c] for c in (0, 1)] for r in (2, 3)]
        S_hess = [[-v for v in row] for row in _mat_mul(_mat2_inv(Hyy), Hyx)]
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(S_hess[i][j], S_ift[i][j], places=5)

        # Prop. chart-volume: sqrt(det(J J^T)) / |det J_y| == sqrt(det(I + S^T S))
        # and invariance under r_tilde = A r for invertible A.
        JJt = _mat_mul(J, _mat_transpose(J))
        lhs = math.sqrt(_mat2_det(JJt)) / abs(_mat2_det(Jy))
        StS = _mat_mul(_mat_transpose(S_ift), S_ift)
        I_StS = [[(1.0 if i == j else 0.0) + StS[i][j] for j in range(2)] for i in range(2)]
        rhs = math.sqrt(_mat2_det(I_StS))
        self.assertAlmostEqual(lhs, rhs, places=10)

        A = [[1.5, -0.7], [0.4, 2.2]]
        J_tilde = _mat_mul(A, J)
        Jy_tilde = _mat_mul(A, Jy)
        lhs_tilde = math.sqrt(_mat2_det(_mat_mul(J_tilde, _mat_transpose(J_tilde)))) / abs(_mat2_det(Jy_tilde))
        self.assertAlmostEqual(lhs_tilde, lhs, places=10)

    def test_linear_flow(self):
        # z = 1.5 z + 2 x has a unique root even though Picard diverges.
        s = 2 / (1 - Q(3, 2))
        xs = (-2, 2)
        zs = [s * x for x in xs]
        self.assertTrue(all(z == Q(3, 2) * z + 2 * x for z, x in zip(zs, xs)))
        self.assertEqual(sum(z * z for z in zs) / 2, s * s * 4)

        # Scalar linear flow z' = a z: Euler and RK4 relative round-trip residuals
        # at a = -5, T = 1, N = 50, plus single-step Euler collapse at ah = -1.
        a, T, N = -5.0, 1.0, 50
        h = T / N
        euler_rt = abs(1.0 - ((1.0 + a * h) * (1.0 - a * h)) ** N)
        self.assertAlmostEqual(euler_rt, 0.394994, places=5)
        rk4_step = lambda x: 1.0 + x + x**2 / 2.0 + x**3 / 6.0 + x**4 / 24.0
        rk4_rt = abs(1.0 - (rk4_step(a * h) * rk4_step(-a * h)) ** N)
        self.assertAlmostEqual(rk4_rt, 6.953127e-7, places=11)
        # At ah = -1 Euler step multiplier 1 + ah = 0 collapses the line while e^{ah} > 0.
        collapse_step = -1 / a
        starts = (-3.0, 0.5, 2.0)
        euler = {z + collapse_step * (a * z) for z in starts}
        exact = {math.exp(a * collapse_step) * z for z in starts}
        self.assertEqual(euler, {0.0})
        self.assertEqual(len(exact), len(starts))

    def test_structure(self):
        for n, d, m in [
            (10, 3, 286), (20, 3, 1771), (20, 4, 10626), (100, 3, 176851),
            (100, 4, 4598126), (784, 2, 308505), (784, 3, 80931145),
            (1000, 3, 167668501), (5, 3, 56),
        ]:
            self.assertEqual(math.comb(n + d, d), m)

        # Explicit 2x3 wide Vandermonde matrix on 2 noisy points has a 1D nullspace
        # spanned by (a*b, -(a+b), 1).
        a, b = Q(13, 10), Q(21, 10)
        V = [[Q(1), a, a * a], [Q(1), b, b * b]]
        # Eliminate first two columns to check rank 2 and exact null vector.
        det01 = V[0][0] * V[1][1] - V[0][1] * V[1][0]
        self.assertNotEqual(det01, 0)
        null_vec = [a * b, -(a + b), Q(1)]
        self.assertEqual([sum(row[j] * null_vec[j] for j in range(3)) for row in V], [0, 0])

        # Unit-circle AVI check: {x^2, xy, y^2} alone has full rank 3 on circle samples
        # (misses x^2 + y^2 - 1 = 0 unless the non-vanishing constant 1 is included).
        pts = [(Q(1), Q(0)), (Q(0), Q(1)), (Q(3, 5), Q(4, 5))]
        deg2_only = [[x * x, x * y, y * y] for x, y in pts]
        det3 = (
            deg2_only[0][0] * (deg2_only[1][1] * deg2_only[2][2] - deg2_only[1][2] * deg2_only[2][1])
            - deg2_only[0][1] * (deg2_only[1][0] * deg2_only[2][2] - deg2_only[1][2] * deg2_only[2][0])
            + deg2_only[0][2] * (deg2_only[1][0] * deg2_only[2][1] - deg2_only[1][1] * deg2_only[2][0])
        )
        self.assertNotEqual(det3, 0)
        with_const = [[Q(1), x * x, x * y, y * y] for x, y in pts]
        circle_vec = [Q(-1), Q(1), Q(0), Q(1)]
        self.assertEqual([sum(row[j] * circle_vec[j] for j in range(4)) for row in with_const], [0, 0, 0])

        # Gaussian 1-factor tetrad minor.
        t = [2, 3, 5, 7]
        cov = lambda i, j: t[i] * t[j] + int(i == j)
        self.assertEqual(cov(0, 2) * cov(1, 3), cov(0, 3) * cov(1, 2))

        # Pairwise-independent XOR triple.
        rows = [(x, y, x ^ y) for x, y in product(range(2), repeat=2)]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            self.assertEqual(len({(v[i], v[j]) for v in rows}), 4)
        self.assertEqual(len(rows), 4)

    def test_projection(self):
        # Exact set images in the proof are the punctured line, the line
        # and the empty set. Represent each by membership at zero/nonzero.
        zero, nonzero = 0, 1
        line = {zero, nonzero}
        close = lambda s: line if nonzero in s else s
        inverse = lambda s: s & {nonzero}
        clamp = lambda s: s & {zero}
        self.assertNotEqual(clamp(close(inverse(line))), close(clamp(inverse(line))))

        # Uniform law on {(0,0), (0,1), (1,0)} projects to {0, 1} with marginals (2/3, 1/3).
        projected = [x for x, _y in [(0, 0), (0, 1), (1, 0)]]
        self.assertEqual(Q(projected.count(0), len(projected)), Q(2, 3))

        # Stoichiometry S = (1, -1) with box bounds 0 <= v1, v2 <= 1 gives segment (t, t).
        grid = [Q(i, 3) for i in range(-1, 5)]
        feasible = {(u, v) for u, v in product(grid, repeat=2)
                    if 0 <= u <= 1 and 0 <= v <= 1 and u - v == 0}
        self.assertEqual(feasible, {(0, 0), (Q(1, 3), Q(1, 3)),
                                    (Q(2, 3), Q(2, 3)), (1, 1)})

        # Multivariate elimination degree > d1*d2 counterexample:
        # I1 = <x1 - y1^2 - y2^2, x2 - y1*y2> (d1=2), I2 = <z - y1> (d2=1)
        # => z^4 - x1*z^2 + x2^2 = 0 (degree 4 > 2*1 = 2).
        y1, y2 = Q(2), Q(3)
        x1, x2 = y1 * y1 + y2 * y2, y1 * y2
        roots = [y1, -y1, y2, -y2]
        self.assertEqual(len(set(roots)), 4)
        for z in roots:
            self.assertEqual(z**4 - x1 * z**2 + x2**2, 0)

    def test_pooling(self):
        p, q = (0.9, 0.1), (0.5, 0.5)
        v = [math.exp((math.log(a) + math.log(b)) / 2) for a, b in zip(p, q)]
        self.assertAlmostEqual(v[0] / sum(v), 0.75)
        self.assertNotAlmostEqual(v[0] / sum(v), (p[0] + q[0]) / 2)
        self.assertEqual(sum(a * b for a, b in zip((1, 0), (0, 1))), 0)
        self.assertAlmostEqual(-sum(pi * math.log(pi) for pi in (0.5, 0.5)), math.log(2))

    def test_game_and_cancellation(self):
        # Bilinear game u1 = x*y, u2 = -x*y: simultaneous gradient spirals out by sqrt(1+h^2),
        # while extragradient contracts by sqrt(1 - h^2 + h^4) for 0 < h < 1.
        x, y, h = Q(2), Q(3), Q(1, 2)
        norm = x * x + y * y
        u, v = x - h * y, y + h * x
        self.assertEqual(u * u + v * v, norm * (1 + h * h))
        self.assertEqual((x - h * v) ** 2 + (y + h * u) ** 2, norm * (1 - h * h + h**4))

        # Stationary point (0, 0) of costs (-x^2, y^2) is NOT a local Nash equilibrium:
        # joint gradient is (-2x, 2y) = (0, 0), yet player 1 strictly lowers -x^2 at x != 0.
        u1 = lambda a, b: -(a * a)
        u2 = lambda a, b: b * b
        for step in (Q(1, 2), Q(1, 1000)):
            dx = (u1(step, 0) - u1(-step, 0)) / (2 * step)
            dy = (u2(0, step) - u2(0, -step)) / (2 * step)
            self.assertEqual((dx, dy), (0, 0))
            self.assertLess(u1(step, 0), u1(0, 0))
            self.assertGreater(u2(0, step), u2(0, 0))

        # Alternating signed step errors cancel over long horizons despite triangle-inequality bound n*eps.
        step_eps = Q(1, 10)
        step_errs = [step_eps * ((-1) ** i) for i in range(100)]
        self.assertEqual(sum(step_errs), 0)
        self.assertEqual(sum(abs(e) for e in step_errs), 100 * step_eps)

    def test_invariant_relations_and_equivariance(self):
        # 1. F = m*a under planar rotation Q: transforming (F, a) rotates predicted a and leaves m fixed.
        th = 0.73
        c, s = math.cos(th), math.sin(th)
        Q2 = [[c, -s], [s, c]]
        m_true = 2.5
        a_vec = [1.2, -0.8]
        F_vec = [m_true * v for v in a_vec]
        F_rot = _mat_vec(Q2, F_vec)
        a_rot = _mat_vec(Q2, a_vec)
        a_from_F_rot = [v / m_true for v in F_rot]
        for u, v in zip(a_from_F_rot, a_rot):
            self.assertAlmostEqual(u, v, places=12)
        m_from_rot = (F_rot[0] * a_rot[0] + F_rot[1] * a_rot[1]) / (a_rot[0] ** 2 + a_rot[1] ** 2)
        self.assertAlmostEqual(m_from_rot, m_true, places=12)

        # 2. Sign-flip relation xy >= 0 on [-1, 1] x {-1, 1}: delta-tube fibre at x = delta/2 has error 2.
        def dist_to_sign_rel(x, y):
            if x * y >= 0:
                return 0.0
            # Nearest point in R = ([0,1]x{1}) U ([-1,0]x{-1}) is either (0, y) at distance |x|
            # or (x, -y) at distance 2.
            return min(abs(x), 2.0)

        for delta in (0.5, 0.1, 0.01):
            x_probe = delta / 2.0
            exact_fibre = [y for y in (-1, 1) if x_probe * y >= 0]
            tube_fibre = [y for y in (-1, 1) if dist_to_sign_rel(x_probe, y) <= delta]
            self.assertEqual(exact_fibre, [1])
            self.assertEqual(tube_fibre, [-1, 1])
            hausdorff = max(min(abs(y - y0) for y0 in exact_fibre) for y in tube_fibre)
            self.assertEqual(hausdorff, 2)

        # 3. Stiefel vertical velocity Omega * Theta satisfies H*Theta^T + Theta*H^T = 0,
        # yet Grassmann horizontal projection H - (H*Theta^T)*Theta kills it identically.
        Theta = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        Omega = [[0.0, -0.6], [0.6, 0.0]]
        H = _mat_mul(Omega, Theta)
        Theta_T = _mat_transpose(Theta)
        sym_check = _mat_mul(H, Theta_T)
        H_T = _mat_transpose(H)
        sym_sum = [[sym_check[i][j] + _mat_mul(Theta, H_T)[i][j] for j in range(2)] for i in range(2)]
        for row in sym_sum:
            for val in row:
                self.assertAlmostEqual(val, 0.0, places=12)
        proj_H = [[H[i][j] - _mat_mul(sym_check, Theta)[i][j] for j in range(3)] for i in range(2)]
        for row in proj_H:
            for val in row:
                self.assertAlmostEqual(val, 0.0, places=12)

        # 4. SE(3) registration invariance E(b h a^-1, a X, b Y) == E(h, X, Y) and collinear SO(2) stabilizer.
        def rot_z(ang):
            ca, sa = math.cos(ang), math.sin(ang)
            return [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]

        def rot_x(ang):
            ca, sa = math.cos(ang), math.sin(ang)
            return [[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]]

        def se3_apply(R, t, x):
            Rx = _mat_vec(R, x)
            return [Rx[i] + t[i] for i in range(3)]

        def se3_compose(R1, t1, R2, t2):
            R = _mat_mul(R1, R2)
            R1t2 = _mat_vec(R1, t2)
            return R, [R1t2[i] + t1[i] for i in range(3)]

        def se3_inv(R, t):
            RT = _mat_transpose(R)
            RTt = _mat_vec(RT, t)
            return RT, [-v for v in RTt]

        def reg_energy(R, t, X, Y):
            return sum(
                sum((se3_apply(R, t, x)[i] - y[i]) ** 2 for i in range(3))
                for x, y in zip(X, Y)
            )

        X_pts = [[0.0, 0.0, 0.0], [1.0, 0.2, -0.3], [-0.4, 1.1, 0.5]]
        Y_pts = [[0.3, -0.2, 0.8], [1.1, 0.9, 0.4], [-0.1, 1.3, 1.2]]
        Rh, th_v = rot_z(0.4), [0.2, -0.5, 0.7]
        Ra, ta = rot_x(0.9), [-1.0, 0.3, 0.6]
        Rb, tb = rot_z(-0.7), [0.4, 1.2, -0.8]
        Ra_inv, ta_inv = se3_inv(Ra, ta)
        R_bh, t_bh = se3_compose(Rb, tb, Rh, th_v)
        R_conj, t_conj = se3_compose(R_bh, t_bh, Ra_inv, ta_inv)
        aX = [se3_apply(Ra, ta, x) for x in X_pts]
        bY = [se3_apply(Rb, tb, y) for y in Y_pts]
        self.assertAlmostEqual(reg_energy(R_conj, t_conj, aX, bY), reg_energy(Rh, th_v, X_pts, Y_pts), places=11)

        # Collinear points along the x-axis remain fixed under any x-axis rotation.
        X_col = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        for ang in (0.0, 0.7, 2.3):
            self.assertAlmostEqual(reg_energy(rot_x(ang), [0.0, 0.0, 0.0], X_col, X_col), 0.0, places=12)

        # 5. RQ-031 step-defect recurrence e_k <= L^k e_0 + eps * sum_{j<k} L^j with staggered stopping.
        L, eps_step, e0 = 0.7, 0.02, 0.05
        # Scalar contractions T_x(m) = L*m + x and slightly perturbed T_{gx}(m) = L*m + gx + eps_step
        # with isometry g(m) = -m.
        x_val = 1.0
        m_orig = [0.3]
        m_trans = [-0.3 + e0]
        for _ in range(8):
            m_orig.append(L * m_orig[-1] + x_val)
            m_trans.append(L * m_trans[-1] - x_val + eps_step)
        for k in range(len(m_orig)):
            ek = abs(m_trans[k] - (-m_orig[k]))
            bound = (L ** k) * e0 + eps_step * sum(L ** j for j in range(k))
            self.assertLessEqual(ek, bound + 1e-12)
        # Staggered stopping: original stops at k=5, transformed stops at k'=7 (and vice versa).
        k_stop, kp_stop = 5, 7
        intervening_trans = sum(abs(m_trans[j + 1] - m_trans[j]) for j in range(k_stop, kp_stop))
        self.assertLessEqual(abs(m_trans[kp_stop] - (-m_orig[k_stop])), abs(m_trans[k_stop] - (-m_orig[k_stop])) + intervening_trans + 1e-12)
        intervening_orig = sum(abs(m_orig[j + 1] - m_orig[j]) for j in range(k_stop, kp_stop))
        self.assertLessEqual(abs(m_trans[k_stop] - (-m_orig[kp_stop])), abs(m_trans[k_stop] - (-m_orig[k_stop])) + intervening_orig + 1e-12)

        # 6. F84 frequency-1 vs frequency-3 planar rotations: identical on half turns, O(2)-conjugate
        # on quarter turns via reflection J = diag(1, -1), and separated by trace at eighth turn pi/4.
        rot2 = lambda ang: [[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]]
        J_refl = [[1.0, 0.0], [0.0, -1.0]]
        for ang in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2):
            R1 = rot2(ang)
            R3 = rot2(3 * ang)
            conj = _mat_mul(_mat_mul(J_refl, R1), J_refl)
            for i in range(2):
                for j in range(2):
                    self.assertAlmostEqual(R3[i][j], conj[i][j], places=12)
        R1_eighth, R3_eighth = rot2(math.pi / 4), rot2(3 * math.pi / 4)
        tr1 = R1_eighth[0][0] + R1_eighth[1][1]
        tr3 = R3_eighth[0][0] + R3_eighth[1][1]
        self.assertAlmostEqual(tr1, math.sqrt(2), places=12)
        self.assertAlmostEqual(tr3, -math.sqrt(2), places=12)

    def test_dae_and_eit(self):
        # DAE identifiability: x' = theta^2, x(0) = 0 => x(t) = theta^2 * t has two opposite
        # real roots for x(t) > 0 and none for x(t) < 0.
        t_obs, x_obs = 2.0, 8.0
        roots = (-math.sqrt(x_obs / t_obs), math.sqrt(x_obs / t_obs))
        self.assertEqual(len(set(roots)), 2)
        for th in roots:
            self.assertAlmostEqual(th * th * t_obs, x_obs, places=12)

        # Index-1 semi-explicit DAE: x' = f(x, z), 0 = g(x, z) => z' = -g_z^{-1} g_x f.
        # Take g(x, z) = z^2 + x*z - 2 = 0 at (x, z) = (1, 1), f(x, z) = x + z = 2.
        x, z = 1.0, 1.0
        f_val = x + z
        gx, gz = z, 2 * z + x
        z_dot = -(gx / gz) * f_val
        self.assertAlmostEqual(gx * f_val + gz * z_dot, 0.0, places=14)

        # EIT adjoint proposition on a 2x2 grounded conductivity matrix K(m).
        # K(m) = [[e^{m0} + e^{m1}, -e^{m1}], [-e^{m1}, e^{m1} + 0.5]] (grounded at node 2).
        def K_mat(m):
            s0, s1 = math.exp(m[0]), math.exp(m[1])
            return [[s0 + s1, -s1], [-s1, s1 + 0.5]]

        def dK_mat(m, h_dir):
            ds0, ds1 = math.exp(m[0]) * h_dir[0], math.exp(m[1]) * h_dir[1]
            return [[ds0 + ds1, -ds1], [-ds1, ds1]]

        # Difference measurement P = [[1, -1]] satisfies P * 1 = 0 (gauge-invariant).
        P = [[1.0, -1.0]]
        self.assertEqual(_mat_vec(P, [1.0, 1.0]), [0.0])
        BI = [1.0, -0.4]
        d_obs = [0.35]
        R_inv = [[4.0]]

        def loss(m):
            u = _mat_vec(_mat2_inv(K_mat(m)), BI)
            diff = _mat_vec(P, u)[0] - d_obs[0]
            return 0.5 * diff * R_inv[0][0] * diff

        m0 = [0.2, -0.3]
        h_dir = [0.7, -0.5]
        K0 = K_mat(m0)
        u0 = _mat_vec(_mat2_inv(K0), BI)
        res0 = _mat_vec(P, u0)[0] - d_obs[0]
        rhs = [P[0][i] * R_inv[0][0] * res0 for i in range(2)]
        lam = _mat_vec(_mat2_inv(_mat_transpose(K0)), rhs)
        dK_u = _mat_vec(dK_mat(m0, h_dir), u0)
        dL_adjoint = -sum(lam[i] * dK_u[i] for i in range(2))

        eps = 1e-6
        dL_fd = (
            loss([m0[0] + eps * h_dir[0], m0[1] + eps * h_dir[1]])
            - loss([m0[0] - eps * h_dir[0], m0[1] - eps * h_dir[1]])
        ) / (2 * eps)
        self.assertAlmostEqual(dL_adjoint, dL_fd, places=9)


if __name__ == "__main__":
    unittest.main()
