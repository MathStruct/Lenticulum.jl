#!/usr/bin/env python3
"""F76: which changes of the equation keep the conditional mass of a root?  Standard library only.

    python3 tools/conditional_mass.py            # the full sweep
    python3 tools/conditional_mass.py --smoke    # fewer widths, looser mesh tolerance

The expected values are in vault/Foundations/Residual Measures and Branch Weights.md, "The noise sweep: what is
expected", committed before this script was first run.  The exit status is 1 if a check fails.

The law is p(y) ~ exp(-|r(y)|^2 / 2 sigma^2) h(y) with a uniform prior on [-2, 2], which holds both roots of
q(y) = y^2 - 1; the share is the mass of [-2, 0].  Integrals are composite Simpson sums on each half.  For each width
the mesh is doubled until the change of the share is `MESH` times smaller than the difference that is reported, and
a narrower width starts from the mesh of the wider one.
"""
import argparse
import math
import sys

L = math.log(2.0)
GAMMA = 0.5772156649015329
MESH = 1e-3  # the mesh change allowed, relative to the reported difference
FLOOR = 1e-12  # and absolutely, where the difference is zero
failures = []


def check(ok, what):
    if not ok:
        failures.append(what)


def simpson(f, a, b, n):
    """Composite Simpson with n intervals, n even."""
    h = (b - a) / n
    odd = math.fsum(f(a + k * h) for k in range(1, n, 2))
    even = math.fsum(f(a + k * h) for k in range(2, n, 2))
    return (f(a) + f(b) + 4.0 * odd + 2.0 * even) * h / 3.0


def q(y):
    return y * y - 1.0


def dq(y):
    return 2.0 * y


# A residual is the list of its components (value, derivative).
PLAIN = [(q, dq)]
SCALED = [(lambda y: 2.0**y * q(y), lambda y: 2.0**y * (dq(y) + L * q(y)))]


def masses(residual, corrected, sigma, n):
    """The masses of [-2, 0] and [0, 2] with n intervals each."""
    def density(y):
        e = sum(r(y) ** 2 for r, _ in residual) / (2.0 * sigma * sigma)
        h = 1.0
        if corrected:  # one equation only
            h = abs(residual[0][1](y))
        return math.exp(-e) * h

    # |r'| has a kink where r' = 0, so the mesh is split there.
    cuts = [-2.0, 0.0, 2.0]
    if corrected:
        cuts = sorted(set(cuts + turning_points(residual[0][1])))
    left = right = 0.0
    for a, b in zip(cuts, cuts[1:]):
        m = simpson(density, a, b, max(2, 2 * round(n * (b - a) / 4.0)))
        if b <= 0.0:
            left += m
        else:
            right += m
    return left, right


def bisect(f, a, b):
    fa = f(a)
    for _ in range(80):
        c = 0.5 * (a + b)
        if (f(c) < 0) == (fa < 0):
            a, fa = c, f(c)
        else:
            b = c
    return 0.5 * (a + b)


def turning_points(dr):
    grid = [-2.0 + 4.0 * k / 401 for k in range(402)]
    return [bisect(dr, a, b) for a, b in zip(grid, grid[1:]) if (dr(a) < 0) != (dr(b) < 0)]


def converged_share(residual, corrected, sigma, n, limit):
    """Share, mesh change, scaled mass sigma^-m Z and the n used."""
    old = None
    while True:
        left, right = masses(residual, corrected, sigma, n)
        share = left / (left + right)
        if old is not None:
            change = abs(share - old)
            if change <= max(MESH * abs(share - limit), FLOOR):
                return share, change, (left + right) / sigma ** len(residual), n
        if n >= 1 << 20:
            check(False, f"mesh not converged at sigma={sigma}")
            return share, change, (left + right) / sigma ** len(residual), n
        old = share
        n *= 2


def Phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def corrected_exact_difference(sigma):
    """share - 1/2 for 2^y q with |r'|, from the change of variables v = r, written with tails so that nothing cancels."""
    y_min = turning_points(SCALED[0][1])[0]
    m = SCALED[0][0](y_min)
    left = 1.0 - Q(0.75 / sigma) - Q(1.0 / sigma)  # v from -1 to 0.75
    right = 1.0 - Q(12.0 / sigma) + Q(1.0 / sigma) - 2.0 * Q(-m / sigma)  # v from -1 down to m and up to 12
    diff = -Q(0.75 / sigma) - 2.0 * Q(1.0 / sigma) + Q(12.0 / sigma) + 2.0 * Q(-m / sigma)
    return diff / (2.0 * (left + right))


def laplace_difference(sigma):
    k_minus = 3.0 * (1.0 - 3.0 * L + 3.0 * L * L)
    k_plus = 3.0 / 16.0 * (1.0 + 3.0 * L + 3.0 * L * L)
    return 0.08 * sigma**2 * (k_minus - k_plus)


def regular(sigmas):
    print("## Regular roots: share of the negative root, prior uniform on [-2, 2]")
    print("case          sigma      share            limit  share-limit   expected      mesh change   intervals")
    cases = [("q", PLAIN, False, 0.5), ("q |r'|", PLAIN, True, 0.5), ("2^y q", SCALED, False, 0.8),
             ("2^y q |r'|", SCALED, True, 0.5)]
    for name, residual, corrected, limit in cases:
        n = 64
        for sigma in sigmas:
            share, change, _, n = converged_share(residual, corrected, sigma, n, limit)
            diff = share - limit
            if residual is PLAIN:
                expected = 0.0
                check(abs(diff) <= 1e-12, f"{name}: symmetry broken at sigma={sigma}")
            elif corrected:
                expected = corrected_exact_difference(sigma)
                check(abs(diff - expected) <= max(2 * MESH * abs(expected), 10 * FLOOR),
                      f"{name}: differs from the closed form at sigma={sigma}")
            else:
                expected = laplace_difference(sigma)
                if sigma <= 0.05:  # the next term is of order sigma^4
                    check(abs(diff / expected - 1) <= 20 * sigma**2, f"{name}: not Laplace's term at sigma={sigma}")
            check(change <= max(MESH * abs(diff), FLOOR), f"{name}: mesh change too large at sigma={sigma}")
            print(f"{name:<12}  {sigma:<9g}  {share:.12f}  {limit:.1f}  {diff:+.4e}  {expected:+.4e}  {change:.1e}"
                  f"       {2 * n}")


def erf_over_t(a):
    """F(a) = integral of erf(t)/t from 0 to a; beyond 6, erf = 1 to double precision."""
    b = min(a, 6.0)
    head = simpson(lambda t: math.erf(t) / t if t > 0 else 2.0 / math.sqrt(math.pi), 0.0, b, 4000)
    return head + (math.log(a / 6.0) if a > 6.0 else 0.0)


def crossing_masses(sigma, edge, n):
    """Integral of exp(-(xy)^2 / 2 sigma^2) over [-edge, edge]^2 by a product Simpson rule in the plane."""
    def row(x):
        return simpson(lambda y: math.exp(-0.5 * (x * y / sigma) ** 2), 0.0, edge, n)

    return 4.0 * simpson(row, 0.0, edge, n)


def crossing(sigmas, plane_sigmas, eps=0.5):
    print("\n## Crossing r = xy on [-1, 1]^2: Dr = 0 at the origin")
    print("sigma      sigma^-1 Z    share outside [-0.5, 0.5]^2   share * log(1/sigma)")
    previous = None
    for sigma in sigmas:
        a = 1.0 / (sigma * math.sqrt(2.0))
        whole, box = erf_over_t(a), erf_over_t(eps * eps * a)
        mass, away = 2.0 * math.sqrt(2.0 * math.pi) * whole, 1.0 - box / whole
        print(f"{sigma:<9g}  {mass:11.6f}   {away:.6f}                      {away * math.log(1 / sigma):.4f}")
        if previous is not None:
            check(mass > previous[0] and away < previous[1], f"crossing: not monotone at sigma={sigma}")
        previous = (mass, away)
    print("direct quadrature in the plane against the one-dimensional form:")
    for sigma in plane_sigmas:
        n, old = 64, None
        while True:
            new = crossing_masses(sigma, 1.0, n)
            if old is not None and abs(new - old) <= 1e-7 * new or n >= 512:
                break
            old, n = new, 2 * n
        exact = 2.0 * math.sqrt(2.0 * math.pi) * sigma * erf_over_t(1.0 / (sigma * math.sqrt(2.0)))
        print(f"  sigma={sigma:<6g} relative difference {abs(new / exact - 1):.1e}  (mesh change {abs(new / old - 1):.1e},"
              f" {n}^2 intervals a quadrant)")
        check(abs(new / exact - 1) <= 1e-6, f"crossing: plane quadrature differs at sigma={sigma}")


def duplicated(sigmas):
    print("\n## Duplicated constraint: two equations, one unknown, Dr of rank 1")
    pairs = [("(q, q)", PLAIN + PLAIN), ("(2^y q, 2^y q)", SCALED + SCALED), ("(q, 2^y q)", PLAIN + SCALED)]
    for name, residual in pairs:
        # det(Dr Dr^T) of the 2x1 derivative, at points off the roots.
        worst = 0.0
        for y in (-1.5, -1.0, 0.3, 1.0, 1.7):
            a, b = residual[0][1](y), residual[1][1](y)
            worst = max(worst, abs((a * a) * (b * b) - (a * b) ** 2) / max(1.0, (a * a) * (b * b)))
        check(worst <= 1e-14, f"{name}: det(Dr Dr^T) is not zero")
        print(f"{name}: det(Dr Dr^T) = 0 up to {worst:.1e} relative, so the corrected density is zero. With h = 1:")
        print("  sigma      share            sigma * (sigma^-2 Z)   mesh change")
        n = 64
        for sigma in sigmas:
            # There is no reference value; 0.0 makes the mesh criterion an absolute one of about MESH * share.
            reference = {"(q, q)": 0.5, "(2^y q, 2^y q)": 0.8, "(q, 2^y q)": 2.0 / 3.0}[name]
            share, change, mass, n = converged_share(residual, False, sigma, n, reference)
            print(f"  {sigma:<9g}  {share:.12f}  {sigma * mass:.6f}               {change:.1e}")
        if name == "(q, q)":
            one = converged_share(PLAIN, False, sigmas[-1] / math.sqrt(2.0), n, 0.5)[0]
            check(abs(share - one) <= 1e-12, f"{name}: is not one equation at sigma/sqrt(2)")


def main():
    global MESH
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--smoke", action="store_true")
    smoke = parser.parse_args().smoke
    if smoke:
        MESH = 1e-2
        sigmas, plane = [0.2, 0.05, 0.0125], [0.1]
        cross = [1e-1, 1e-3, 1e-5]
    else:
        sigmas = [0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125]
        plane = [0.2, 0.1, 0.05]
        cross = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8]
    regular(sigmas)
    crossing(cross, plane)
    duplicated(sigmas)
    if failures:
        print("\nFAILED:\n  " + "\n  ".join(failures))
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
