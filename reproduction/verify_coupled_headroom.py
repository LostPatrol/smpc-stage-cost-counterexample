"""Check the coupled models' Bellman headroom and the stronger repair constants in S14."""

from fractions import Fraction as Q
from itertools import product


def headroom(a, k, q, gamma, radius, bracket):
    """Bracket the unconstrained Bellman root and its relative performance ceiling."""
    theta = (a - k)**2 + (gamma - 1) * k**2
    p_beta = (q + k**2) / (1 - theta)
    coefficients = (gamma * (1 - a**2) + a**2, 1 - a**2 - q * gamma, -q)
    h, lin, const = coefficients
    lo, hi = bracket
    assert h > 0 and const < 0 and 0 < lo < hi < p_beta
    assert h * lo**2 + lin * lo + const < 0 < h * hi**2 + lin * hi + const
    return theta, p_beta, p_beta * radius**2 / 2, (p_beta - hi) / p_beta, (p_beta - lo) / p_beta, coefficients


def mode_moments(gamma):
    """Verify mean and the second-moment matrix from the actual seven actuator modes."""
    identity = ((Q(1), Q(0)), (Q(0), Q(1)))
    modes = [(Q(1, 2), ((Q(1, 4), Q(0)), (Q(0), Q(1, 4)))),
             (Q(1, 16), identity), (Q(3, 8), ((Q(2), Q(0)), (Q(0), Q(2))))]
    for row, column in ((0, 1), (1, 0)):
        for sign in (-1, 1):
            matrix = tuple(tuple(identity[i][j] + Q(sign, 8) * (i == row and j == column)
                                 for j in range(2)) for i in range(2))
            modes.append((Q(1, 64), matrix))
    assert sum(p for p, _ in modes) == 1 and all(p > 0 for p, _ in modes)
    for i, j in product(range(2), repeat=2):
        assert sum(p * matrix[i][j] for p, matrix in modes) == identity[i][j]
        assert sum(p * matrix[l][i] * matrix[l][j] for p, matrix in modes for l in range(2)) == gamma * identity[i][j]


def main():
    """Verify old and new headroom, feasibility, binding, and duration-specific margins."""
    old = headroom(Q(2), Q(8, 5), Q(4, 5), Q(529, 512), Q(1, 4), (Q("4.44957429"), Q("4.44957430")))
    _, p_old, j_old, old_lo, old_hi, poly_old = old
    assert p_old == Q(672, 151) and j_old == Q(21, 151)
    assert tuple(2560 * c for c in poly_old) == (2305, -9796, -2048)

    a, k, q, gamma, radius = Q(3, 5), Q(3, 10), Q(41, 50), Q(3393, 2048), Q(1, 3)
    mode_moments(gamma)
    newer = headroom(a, k, q, gamma, radius, (Q("1.05377051"), Q("1.05377052")))
    theta, p_beta, j_beta, head_lo, head_hi, _ = newer
    assert theta == Q(30537, 204800) and j_beta == Q(93184, 1568367)
    assert q + a**2 - 1 == 2 * k**2 and 2 * a == 4 * k
    assert 0 < old_lo < old_hi < Q("0.000171") and Q("0.01467") < head_lo < head_hi < Q("0.01468")

    # Bound physical paths for every feasible offset word and compute the common reset mass.
    cap_a, cap_b, norm_v, common_radius = Q(1, 4000), Q(1, 10), Q(17, 120), Q(1, 20)
    assert 2 * (cap_a**2 + cap_b**2) < norm_v**2 and k + norm_v < 1
    assert 2 * (Q(1, 10)**2 + Q(1, 10)**2) == Q(1, 5)**2 and k + Q(1, 5) == Q(1, 2)
    mode_bounds = ((a - k / 4, Q(1, 4)), (a - k, Q(1)), (a - 2 * k, Q(2)), (a - k + k / 8, Q(9, 8)))
    assert max(cl + bn * norm_v + radius for cl, bn in mode_bounds) < Q(9, 10)
    assert 2 * norm_v + common_radius == radius
    assert Q(3, 8) * (common_radius / radius)**2 == Q(27, 3200)
    assert 2 * Q(3, 100)**2 < common_radius**2 and (Q(3, 100) - Q(1, 100))**2 == Q(1, 2500)
    assert Q(22, 7) < Q(27, 8)

    # Curvature and response margins hold for every finite evaluation and triangular mixture.
    h_lo, h_hi, c_lo, c_hi = Q(53, 20), Q(14, 5), Q(3, 16), Q(1, 5)
    assert 1 < p_beta
    for p in (Q(1), p_beta):
        assert h_lo < 1 + gamma * p < h_hi
        assert c_lo < k - (a - gamma * k) * p < c_hi
    e_b = Q(1, 2) * Q(1, 4) + Q(1, 16) + Q(3, 8) * 2 + Q(1, 16) * Q(9, 8)
    assert e_b == Q(129, 128)
    q_bound = Q(3, 2) * e_b * 2 * (p_beta - 1) * theta**3
    assert q_bound < Q(1, 1000)
    assert c_lo * (Q(1, 100) - cap_a / (1 - (a - k))) - Q(1, 4000) > h_hi * cap_a
    assert c_hi * (Q(3, 4) + cap_b / (1 - (a - k))) / h_lo < cap_b
    assert radius**2 / 8 == Q(1, 72) and 72 < Q(17, 2)**2
    assert c_lo / Q(17, 2) - Q(1, 4000) > Q(1, 50)
    fixed, triangular = 2 * Q(1, 50)**2 / h_hi, 2 * c_lo**2 / (72 * h_hi)
    assert fixed == Q(1, 3500) and triangular == Q(5, 14336)
    assert 2 * h_hi * Q(1, 16)**2 - 4 * c_lo * Q(1, 16) == -Q(1, 40)
    feasible_gain = Q(1, 40) / 72
    assert Q(3, 4) / 16 < cap_b and feasible_gain == Q(1, 2880)
    assert fixed / j_beta > Q("0.0048") and triangular / j_beta > Q("0.0058")
    print(f"Original Bellman improvement ceiling in ({float(old_lo):.9%}, {float(old_hi):.9%}).")
    print(f"New Bellman improvement ceiling in ({float(head_lo):.9%}, {float(head_hi):.9%}).")
    print(f"  Actual nominal stage limit {j_beta}; feasible linear witness >= {float(feasible_gain / j_beta):.9%}.")
    print(f"  Fixed-depth stage guarantee {fixed} ({float(fixed / j_beta):.9%}); triangular average guarantee {triangular} ({float(triangular / j_beta):.9%}).")


if __name__ == "__main__":
    main()
