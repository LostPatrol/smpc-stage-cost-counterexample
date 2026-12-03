"""Check the larger exact-bias reversals and a parameter box using rational arithmetic."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product


# The hard domain is [-1, 1]. These are the physical input and shared offset radii.
INPUT = Q(2)
OFFSET = Q(1, 3)


@dataclass(frozen=True)
class Plant:
    """Independent additive and input-multiplicative disturbance data from Supplement S12."""

    a: Q
    nu: Q
    b: Q
    r: Q
    t: Q
    minus: Q
    plus: Q
    additive: Q


def point(name, plant):
    """Verify the nominal optimum, exact bias, hard paths, and both gap identities."""
    a, nu, b, r, t = plant.a, plant.nu, plant.b, plant.r, plant.t
    minus, plus, radius = plant.minus, plant.plus, plant.additive
    assert min(nu, r, t, minus, plus, radius) > 0 and t < minus * plus
    assert abs(b) + OFFSET < INPUT

    # Check the true centered laws and their independent product moments.
    eta = ((-minus, t / (minus * (minus + plus))),
           (Q(0), 1 - t / (minus * plus)),
           (plus, t / (plus * (minus + plus))))
    additive = ((-radius, Q(1, 4)), (Q(0), Q(1, 2)), (radius, Q(1, 4)))
    sigma = radius**2 / 2
    for law, variance in ((eta, t), (additive, sigma)):
        assert all(weight > 0 for _, weight in law)
        assert sum(weight for _, weight in law) == 1
        assert sum(w * weight for w, weight in law) == 0
        assert sum(w**2 * weight for w, weight in law) == variance
    assert sum(z * d * p * w for (z, p), (d, w) in product(eta, additive)) == 0

    # The quadratic Bellman advantage has coefficients H, -2H, H in (x, u).
    h = r + nu**2 + t
    q, s = 1 - a**2 + h, a * nu + h
    mu = a + nu
    lower = q - s**2 / r
    assert lower == 1 - mu**2 - t - (mu * nu + t)**2 / r > Q(13, 100)
    assert (q + a**2 - 1, 2 * (a * nu - s), r + nu**2 + t) == (h, -2 * h, h)

    # Invert the true deterministic nominal Bellman map, then replay it in forward order.
    p_star = 1 + t / (nu * mu)
    c = q + (a / nu)**2 * r + 2 * a * s / nu
    potentials = [p_star]
    for _ in range(2):
        previous = potentials[-1]
        assert lower < previous < c
        p = r * (previous - lower) / (nu**2 * (c - previous))
        assert q + a**2 * p - (s - a * nu * p)**2 / (r + nu**2 * p) == previous
        potentials.append(p)
    assert min(potentials) > 0
    for horizon in (2, 3):
        state_slope = Q(1)
        for index, p in enumerate(potentials[:horizon]):
            gain = (s - a * nu * p) / (r + nu**2 * p)
            if index == 0:
                assert gain == 1
            nominal_input = gain * state_slope
            state_slope = a * state_slope + nu * nominal_input
            assert abs(nominal_input) < Q(21, 20) and abs(state_slope) <= Q(1, 2)
        terminal = potentials[horizon - 1]
        for p in (Q(1), terminal):
            descent = q + r * b**2 - 2 * s * b + p * ((a + nu * b)**2 - 1)
            assert descent == h * (1 - b)**2 - t * b**2 + (p - 1) * ((a + nu * b)**2 - 1) < 0

    # Minimize the variance-charged root profile and check every true path at interval endpoints.
    delta = 1 - b
    alpha = t * delta**2
    g = 1 / (1 + alpha)
    tail_offset = delta * (a + nu * g)
    assert abs(g - b) < OFFSET and abs(tail_offset) < OFFSET and g < 1
    assert h * alpha * (1 - g**2) - h * (1 - g)**2 == h * alpha**2 / (1 + alpha) > 0
    modes = tuple(nu + z for z, _ in eta)
    noise = tuple(d for d, _ in additive)
    closed_loop = tuple(max(abs((a + f * gain) * x + d)
                            for x, f, d in product((-1, 1), modes, noise))
                        for gain in (Q(1), b, g))
    tail_max = Q(0)
    append_max = Q(0)
    for x, f0, d0, f1, d1 in product((-1, 1), modes, noise, modes, noise):
        y = (a + f0 * g) * x + d0
        u1 = b * y + tail_offset * x
        assert abs(u1) < INPUT
        z = a * y + f1 * u1 + d1
        tail_max = max(tail_max, abs(z))

        # The variance-minimizing append offset is feasible after the first observation.
        append_offset = delta * (a * y + nu * u1)
        append_input = b * z + append_offset
        assert abs(append_offset) < OFFSET and abs(append_input) < INPUT
        append_max = max(append_max, *(abs(a * z + f * append_input + d) for f, d in product(modes, noise)))
    assert max(*closed_loop, tail_max) <= Q(39, 40)
    assert append_max < 1
    assert h * delta**2 * sigma > 0  # Strict surcharge for keeping the third slot shared.

    # Compare direct expected stage-cost limits with advantage and shift-reoptimization formulas.
    c_g = (a + nu * g)**2 + t * g**2
    c_beta = mu**2 + t
    assert max(c_g, c_beta) < 1
    m_g = sigma / (1 - c_g)
    j_beta = (q + r - 2 * s) * sigma / (1 - c_beta)
    j_g = (q + r * g**2 - 2 * s * g) * m_g
    gap = h * (g - 1)**2 * m_g
    assert j_beta == sigma and j_g - j_beta == gap > 0
    tail_variance = t * g**2 * m_g + sigma
    tail_mean_square = (a + nu * g)**2 * m_g
    append = h * delta**2 * (t * (tail_mean_square + b**2 * tail_variance) + sigma)
    saving = h * (1 + alpha) * ((1 - g)**2 * tail_mean_square + (b - g)**2 * tail_variance)
    assert append - saving == gap and saving > 0

    print(f"{name}: gain {g}; nominal terminal weights {[round(float(p), 8) for p in potentials[1:]]}")
    print(f"  beta {j_beta}; exact excess {gap} ({float(gap):.12g}); relative {float(gap / j_beta):.9%}")
    print(f"  robust state maxima beta/backup/root/tail {[round(float(x), 9) for x in (*closed_loop, tail_max)]}")
    print(f"  append {float(append):.12g}; saving {float(saving):.12g}; append state radius {float(append_max):.9f}")
    print(f"  actuator modes {modes}")
    return gap / j_beta, gap, modes


def signed_mode_box():
    """Check each rational enclosure used for the explicit box from Supplement S12."""
    a, nu, mu, r = Q(13, 40), Q(1, 40), Q(7, 20), Q(9, 2)
    t_min, t_max = Q(16, 25), Q(131, 200)
    b_min, b_max = Q(149, 200), Q(151, 200)
    d_min, d_max = Q(7, 100), Q(2, 25)
    f_min, f_max = -Q(47, 40), Q(23, 40)
    h_min, h_max = r + nu**2 + t_min, r + nu**2 + t_max
    s_min, s_max = a * nu + h_min, a * nu + h_max
    assert 0 < t_min < t_max < Q(33, 50) and 0 < d_min < d_max
    assert h_min > Q(257, 50)
    assert t_min * b_min**2 - h_max * (1 - b_min)**2 > Q(1, 100)
    assert abs(a + nu * b_max) < 1

    # The stage lower coefficient decreases with t. C and P* increase with t.
    for t in (t_min, t_max):
        h = r + nu**2 + t
        lower = 1 - mu**2 - t - (mu * nu + t)**2 / r
        c = 1 - a**2 + h + (a / nu)**2 * r + 2 * a * (a * nu + h) / nu
        p_star = 1 + t / (nu * mu)
        assert Q(1, 10) < lower < Q(1, 5) and 900 < c < 901 and 74 < p_star < 76
    scale = r / nu**2
    assert 640 < scale * (74 - Q(1, 5)) / (901 - 74)
    assert scale * (76 - Q(1, 10)) / (900 - 76) < 665
    assert 17600 < scale * (640 - Q(1, 5)) / (901 - 640)
    assert scale * (665 - Q(1, 10)) / (900 - 665) < 20400
    assert s_max - a * nu * 640 < 0
    assert -Q(3, 50) < (s_min - a * nu * 665) / (r + nu**2 * 640)
    assert s_max - a * nu * 17600 < 0 and 0 < a + nu * (-Q(3, 50)) < a
    assert mu < 1 and mu * a < 1 and (a / nu) * mu * a < INPUT

    # Endpoint bounds give state slack for any entire two-step path and its baseline extension.
    alpha_min, alpha_max = t_min * (1 - b_max)**2, t_max * (1 - b_min)**2
    g_min, g_max = 1 / (1 + alpha_max), 1 / (1 + alpha_min)
    assert Q(959, 1000) < g_min < g_max < Q(9631, 10000)
    assert b_max < g_min and g_max - b_min < OFFSET and b_max + OFFSET < INPUT
    tail_offset = (1 - b_min) * (a + nu * g_max)
    assert tail_offset < Q(9, 100) < OFFSET
    assert max(abs(a + f) for f in (f_min, f_max)) + d_max <= Q(49, 50)
    backup_slope = max(abs(a + f * b) for f, b in product((f_min, f_max), (b_min, b_max)))
    assert backup_slope < Q(19, 25) and backup_slope + d_max < Q(21, 25)
    root_state = max(abs(a + f * g) for f, g in product((f_min, f_max), (g_min, g_max))) + d_max
    assert root_state < Q(24, 25)
    assert backup_slope * root_state + max(abs(f_min), abs(f_max)) * tail_offset + d_max < Q(23, 25)

    # The ratio grows with curvature and displacement and with the candidate's second-moment factor.
    assert (a + nu * g_min)**2 + t_min * g_min**2 > Q(71, 100)
    ratio_bound = Q(257, 50) * Q(369, 10000)**2 / Q(29, 100)
    assert ratio_bound > Q(3, 125)
    print(f"Signed-mode box: uniform relative lower bound {float(ratio_bound):.9%}; state radius <= 0.98.")


def main():
    """Reproduce the two stronger points and their comparisons with the earlier examples."""
    signed = Plant(Q(13, 40), Q(1, 40), Q(3, 4), Q(9, 2), Q(13, 20), Q(6, 5), Q(11, 20), Q(3, 40))
    positive = Plant(-Q(47, 20), Q(37, 20), Q(5, 4), Q(9, 4), Q(11, 40), Q(3, 8), Q(3, 4), Q(3, 40))
    signed_ratio, signed_gap, signed_modes = point("Signed actuator modes", signed)
    positive_ratio, positive_gap, positive_modes = point("Positive actuator modes", positive)
    assert min(signed_modes) < 0 < max(signed_modes) and min(positive_modes) > 0
    assert signed_gap == Q(321399, 4046211200) and positive_gap == Q(287859, 27242492800)
    assert Q(28, 1000) < signed_ratio < Q(29, 1000)
    assert Q(37, 10000) < positive_ratio < Q(38, 10000)
    signed_mode_box()

    # Original relative gaps and an upper bound for the original two-step plant's slack branch.
    old_baseline = Q(9, 2048)
    old_two = Q(7203, 886881350144) / old_baseline
    old_three = Q(9, 459366406144) / old_baseline
    old_cap = Q(36, 71 * 401**2)
    assert old_two < old_cap < Q(32, 10000000)
    print(f"Earlier relative gaps N=2/N=3: {float(old_two):.9%}, {float(old_three):.9%}; slack-branch cap {float(old_cap):.9%}.")


if __name__ == "__main__":
    main()
