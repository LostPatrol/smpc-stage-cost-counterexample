"""Check the positive-actuator sector reversal and its uniform bounds over the rationals."""

from fractions import Fraction as Q
from itertools import product


# The common plant, input cost, and multiplicative support are fixed across the box.
A, NU, R = -Q(12, 5), Q(7, 4), Q(15, 4)
MINUS, PLUS = Q(7, 25), Q(19, 20)
MU = A + NU
MODES = (NU - MINUS, NU, NU + PLUS)


def calibration(t):
    """Return the calibrated stage data and the nominal inverse-recurrence constants."""
    h = R + NU**2 + t
    q, s = 1 - A**2 + h, A * NU + h
    m = 1 - MU**2 - t - (NU * MU + t)**2 / R
    c = q + (A / NU)**2 * R + 2 * A * s / NU
    return h, q, s, m, c, 1 + t / (NU * MU)


def inverse(y, m, c):
    """Invert one nominal scalar Riccati update with strictly positive weight."""
    assert m < y < c
    return R * (y - m) / (NU**2 * (c - y))


def gain_shift(t, squared_mismatch):
    """Return the excess root slope under the exact input sector."""
    return squared_mismatch * (-NU * MU - t) / (1 + squared_mismatch * (NU**2 + t))


def state_factor(gain, t):
    """Return the true second-moment transition coefficient for a linear feedback."""
    return (A + NU * gain)**2 + t * gain**2


def point():
    """Verify the exact point and the same-model comparison with the sector relaxed."""
    b, t, radius = Q(123, 100), Q(13, 50), Q(1, 25)
    sigma = radius**2 / 2
    atoms = (-MINUS, Q(0), PLUS)
    masses = (t / (MINUS * (MINUS + PLUS)), 1 - t / (MINUS * PLUS),
              t / (PLUS * (MINUS + PLUS)))
    assert all(p > 0 for p in masses) and sum(masses) == 1 and min(MODES) > 0
    assert sum(z * p for z, p in zip(atoms, masses, strict=True)) == 0
    assert sum(z**2 * p for z, p in zip(atoms, masses, strict=True)) == t

    h, q, s, m, c, p_star = calibration(t)
    assert h == Q(2829, 400) and q == Q(37, 16) and s == Q(1149, 400)
    assert q - s**2 / R == m > 0
    assert (q + A**2 - 1, 2 * (A * NU - s), R + NU**2 + t) == (h, -2 * h, h)
    p2 = inverse(p_star, m, c)
    p3 = inverse(p2, m, c)
    assert Q("1.128") < p2 < Q("1.129") and Q("3.475") < p3 < Q("3.476")
    for p, target in ((p2, p_star), (p3, p2)):
        assert q + A**2 * p - (s - A * NU * p)**2 / (R + NU**2 * p) == target
    for horizon in (2, 3):
        slope = Q(1)
        for index, p in enumerate((p_star, p2, p3)[:horizon]):
            j = (s - A * NU * p) / (R + NU**2 * p)
            if index == 0:
                assert j == 1
            u = j * slope
            slope = A * slope + NU * u
            assert abs(u) <= 1 and abs(slope) <= abs(MU)
    for p in (Q(1), p2, p3):
        descent = q + R * b**2 - 2 * s * b + p * ((A + NU * b)**2 - 1)
        assert descent == h * (b - 1)**2 - t * b**2 + (p - 1) * ((A + NU * b)**2 - 1) < 0

    # The state-action sector accommodates every gain in [1, b], but the tail offset is pinned.
    assert A + min(MODES) * b < 0 < A + max(MODES)
    assert b - 1 < Q(1, 3) and b + Q(1, 3) < 2
    robust = max(abs(A + f * j) for f, j in product(MODES, (Q(1), b))) + radius
    assert robust == Q(97, 100)
    delta = b - 1
    g = 1 + gain_shift(t, delta**2)
    assert (1 + delta**2 * (NU**2 + t)) * g == 1 - delta**2 * A * NU
    assert 1 < g < b and h * delta**2 * sigma > 0
    baseline = (q + R - 2 * s) * sigma / (1 - state_factor(Q(1), t))
    cost = (q + R * g**2 - 2 * s * g) * sigma / (1 - state_factor(g, t))
    gap = h * (g - 1)**2 * sigma / (1 - state_factor(g, t))
    assert baseline == sigma == Q(1, 1250)
    assert g == Q(4888720, 4703041) and cost - baseline == gap == Q(97534558954989, 4220334593311220000)

    # Relax only the sector. Enumerate the two-stage hard paths of the projected shared optimum.
    free = 1 / (1 + t * delta**2)
    tail_offset = -delta * (A + NU * free)
    assert free < 1 and max(abs(free - b), abs(tail_offset)) < Q(1, 3)
    noise = (-radius, Q(0), radius)
    for x, f0, d0, f1, d1 in product((-1, 1), MODES, noise, MODES, noise):
        y = (A + f0 * free) * x + d0
        u = b * y + tail_offset * x
        assert abs(y) < 1 and abs(u) < 2 and abs(A * y + f1 * u + d1) < 1
    relaxed_ratio = h * (free - 1)**2 / (1 - state_factor(free, t))
    assert Q("0.00444") < relaxed_ratio < Q("0.00445")
    assert Q("0.02888") < gap / baseline < Q("0.02889")

    print(f"Sector point: g={g}; nominal weights {float(p2):.9f}, {float(p3):.9f}; state radius {float(robust):.3f}.")
    print(f"  Nominal limit {baseline}; exact gap {gap} ({float(gap):.12g}); relative {float(gap / baseline):.9%}.")
    print(f"  Same plant with sector relaxed: g={free}; relative {float(relaxed_ratio):.9%}.")
    return g, gap, gap / baseline


def uniform_box():
    """Verify the rational inequalities for the exact and softened sector boxes."""
    t0, t1 = Q(257, 1000), Q(263, 1000)
    b0, b1 = Q(49, 40), Q(154, 125)
    d0, d1, eps = Q(7, 200), Q(11, 250), Q(1, 2000)
    f0, _, f1 = MODES
    h0, _, s0, _, _, _ = calibration(t0)
    h1, _, s1, _, _, _ = calibration(t1)
    assert 0 < t0 < t1 < MINUS * PLUS and 0 < f0 < NU < f1 and d0 > f1 * eps
    assert A + f0 * b1 < 0 < A + f1
    assert b1 + Q(1, 3) < 2 and b1 - 1 + eps < Q(1, 3)
    assert max(abs(A + f * j) for f, j in product((f0, f1), (Q(1), b1))) + d1 + f1 * eps < Q("0.976")
    assert t0 * b0**2 - h1 * (b1 - 1)**2 > Q("0.004") and abs(A + NU * b1) < 1

    # Each displayed enclosure uses monotonicity in t or in the arguments of the inverse.
    for t in (t0, t1):
        _, _, _, m, c, p_star = calibration(t)
        assert Q("0.110") < m < Q("0.114")
        assert Q("1.481") < c < Q("1.493") and Q("0.768") < p_star < Q("0.775")
    assert Q("1.10") < inverse(Q("0.768"), Q("0.114"), Q("1.493"))
    assert inverse(Q("0.775"), Q("0.110"), Q("1.481")) < Q("1.155")
    assert 3 < inverse(Q("1.10"), Q("0.114"), Q("1.493"))
    assert inverse(Q("1.155"), Q("0.110"), Q("1.481")) < 4
    assert s1 >= s0 and A * R + NU * s1 < 0 and (-A / NU) * abs(MU) < 1

    # Bound the root gains, their transition coefficients, and the soft-sector correction.
    e0, e1 = (b0 - 1)**2, (b1 - 1)**2
    free_lo = 1 / (1 + t1 * e1)
    g_lo, g_hi = 1 + gain_shift(t1, e0), 1 + gain_shift(t0, e1)
    assert Q("0.986") < free_lo < 1 < Q("1.0378") < g_lo <= g_hi < Q("1.041") < b0
    assert (b0 - 1) * (-A - NU) > 1 - free_lo
    assert 0 < (b1 - 1) * NU / (1 + e0 * (NU**2 + t0)) < Q("0.35")
    assert (NU**2 + t1) * g_hi + A * NU < 0
    assert max(abs(A + f * j) for f, j in product((f0, f1), (free_lo, g_hi))) < Q("0.952")
    cg_lo = (A + NU * g_hi)**2 + t0 * g_lo**2
    assert cg_lo > Q("0.61") and 1 - cg_lo < Q(5, 8)**2
    assert d0**2 / 2 > Q("0.0245")**2 and h0 > Q("7.06")
    factor = Q("0.0378") / Q(5, 8)
    correction = Q("0.35") * eps / Q("0.0245")
    exact_bound = Q("7.06") * factor**2
    soft_bound = Q("7.06") * (factor - correction)**2
    assert exact_bound > Q("0.025") and factor > correction and soft_bound > Q("0.02")
    print(f"Uniform box: exact-sector relative lower bound {float(exact_bound):.9%}; softened bound {float(soft_bound):.9%}.")


if __name__ == "__main__":
    point()
    uniform_box()
