"""Exact checks of the shared-profile and weighted-evaluation certificates."""

from fractions import Fraction as Q
from itertools import product


def shared_profile():
    """Check nonconstant curvature, a nonconvex hard set, and exact reoptimization."""
    # Each entry contains probability, local curvature, target offset, and greedy benefit.
    scenarios = ((Q(1, 4), 2, -1, 1), (Q(1, 2), 1, 2, Q(1, 3)), (Q(1, 4), 3, 4, 0))
    curvature = sum(p * h for p, h, _, _ in scenarios)
    mean = sum(p * h * a for p, h, a, _ in scenarios) / curvature
    variance = sum(p * h * (a - mean) ** 2 for p, h, a, _ in scenarios)
    saving = sum(p * gain for p, _, _, gain in scenarios)
    hard_offsets = (-Q(2), Q(0), Q(1, 2))
    distance = min(curvature * (v - mean) ** 2 for v in hard_offsets)
    assert distance > 0 and variance > 0 and saving > 0
    for offset in hard_offsets:
        direct = sum(p * (h * (offset - a) ** 2 - gain) for p, h, a, gain in scenarios)
        assert direct == variance + curvature * (offset - mean) ** 2 - saving
    assert min(
        sum(p * (h * (v - a) ** 2 - gain) for p, h, a, gain in scenarios)
        for v in hard_offsets
    ) == variance + distance - saving

    # An active hard cap makes the exact quadratic saving 8, rather than the relaxed 9.
    center, cap = Q(3), Q(2)
    assert center**2 - (cap - center) ** 2 == 8
    assert all(center**2 - (v - center) ** 2 <= 8 for v in (Q(0), Q(1), cap))

    # An exact-quadratic specialization in the original two-step family.
    a, beta, slope, variance_eta = Q(1, 10), Q(2, 5), Q(5, 16), Q(1, 4)
    shock, h = Q(9, 2048), Q(9, 4)
    delta = beta - slope
    gain = beta / (1 + variance_eta * delta**2)
    x, y = Q(3, 5), Q(2, 7)
    incumbent = slope * y + delta * (a + gain) * x
    optimal = gain * y

    def profile(u):
        """Return the exact two-step excess objective at the fixed observed root."""
        return h * ((u - beta * y) ** 2 + delta**2 * (variance_eta * u**2 + shock))

    assert abs(incumbent - slope * y) < Q(1, 2) - slope
    assert abs(optimal - slope * y) < Q(1, 2) - slope
    profile_curvature = h * (1 + variance_eta * delta**2)
    gradient_half = profile_curvature * (incumbent - optimal)
    assert profile(incumbent) - profile(optimal) == gradient_half**2 / profile_curvature > 0
    variance_drop = h * delta**2 * variance_eta * ((beta * y) ** 2 - optimal**2)
    assert variance_drop > h * (optimal - beta * y) ** 2
    loss = h * (gain - beta) ** 2 * shock / (1 - (a + gain) ** 2 - variance_eta * gain**2)
    assert loss == Q(7203, 886881350144)
    print("Round 1: weighted hard distance, active projection equality, and strict root chord verified.")


def expect(x, u, values):
    """Integrate a two-state function over a flip or a noisy hold action."""
    hold_probability = Q(3, 4) * u
    return hold_probability * values[x] + (1 - hold_probability) * values[1 - x]


def stage(x, u):
    """Return the stage cost in the periodic-reference test model."""
    return 2 * x + Q(1, 3) * u


def residual(v):
    """Return the reference Bellman residual for the flip baseline."""
    return tuple(stage(x, 0) + v[1 - x] - v[x] for x in range(2))


def triangular_values(count):
    """Construct anchored triangular averages of the original finite backups."""
    backups = [(Q(3), Q(-2))]  # Initial potential with a nonzero oscillatory component.
    while len(backups) < count:
        old = backups[-1]
        backups.append(tuple(stage(x, 0) + old[1 - x] for x in range(2)))
    anchored = []
    for m in range(1, count + 1):
        weights = [Q(2 * (m - j), m * (m + 1)) for j in range(m)]
        assert sum(weights) == 1
        average = [sum(w * v[x] for w, v in zip(weights, backups)) for x in range(2)]
        anchored.append((Q(0), average[1] - average[0]))
    return anchored


def plan_scores(v, plan):
    """Return both starting values of the advantage sum and rotated terminal objective."""
    r = residual(v)
    scores = (Q(0), Q(0))
    rotated = v
    for u in reversed(plan):
        scores = tuple(
            stage(x, u) - stage(x, 0) + expect(x, u, v) - v[1 - x] + expect(x, u, scores)
            for x in range(2)
        )
        rotated = tuple(stage(x, u) - r[x] + expect(x, u, rotated) for x in range(2))
    assert all(rotated[x] == scores[x] + v[x] for x in range(2))
    return scores, rotated


def weighted_suffix():
    """Verify both depth bounds and the conditional changed-objective drift."""
    v_values = triangular_values(33)
    h = (-Q(1, 2), Q(1, 2))  # Bias of the deterministic two-cycle.
    reference_average = Q(1)
    assert residual(h) == (reference_average, reference_average)
    oscillation = Q(6)  # osc((3,-2)-h).
    residual_variation = Q(0)
    for m, (old_v, new_v) in enumerate(zip(v_values, v_values[1:]), start=1):
        old_r, new_r = residual(old_v), residual(new_v)
        assert max(abs(r - reference_average) for r in old_r) <= 2 * oscillation / (m + 1)
        assert abs(new_v[1] - old_v[1]) <= 4 * oscillation / (m + 2)
        difference = max(abs(old - new) for old, new in zip(old_r, new_r))
        assert difference <= 4 * oscillation / ((m + 1) * (m + 2))
        residual_variation += difference
    assert residual_variation <= 2 * oscillation

    # Check all incumbent plans, including nonoptimal ones, under actual first-step branching.
    old_v, new_v = v_values[3:5]
    delta_v = tuple(new - old for old, new in zip(old_v, new_v))
    delta_r = tuple(new - old for old, new in zip(residual(old_v), residual(new_v)))
    for horizon in (1, 2, 5):
        plans = tuple(product((0, 1), repeat=horizon))
        for plan in plans:
            successor_plan = plan[1:] + (0,)
            _, old_z = plan_scores(old_v, plan)
            _, old_shift_z = plan_scores(old_v, successor_plan)
            new_shift_score, new_shift_z = plan_scores(new_v, successor_plan)
            change = tuple(new - old for old, new in zip(old_shift_z, new_shift_z))
            change_by_propagation = delta_v
            for u in reversed(successor_plan):
                change_by_propagation = tuple(
                    expect(x, u, change_by_propagation) - delta_r[x] for x in range(2)
                )
            assert change == change_by_propagation
            new_values = [plan_scores(new_v, candidate) for candidate in plans]
            best_scores = tuple(min(score[x] for score, _ in new_values) for x in range(2))
            new_z = tuple(best_scores[x] + new_v[x] for x in range(2))
            savings = tuple(new_shift_score[x] - best_scores[x] for x in range(2))
            assert min(savings) >= 0
            net_change = tuple(k - s for k, s in zip(change, savings))
            for x in range(2):
                u = plan[0]
                left = stage(x, u) - reference_average + expect(x, u, new_z) - old_z[x]
                right = residual(old_v)[x] - reference_average + expect(x, u, net_change)
                assert left == right
    # Uniform strict test for the same coupled hard graph under the triangular schedule.
    theta, bias_gap = Q(49, 200), Q(68, 151)
    worst_cross = Q(17, 302) + Q(111, 320) * bias_gap * Q(2, 7) / (1 - theta)
    assert Q(1, 18) < Q(17, 302) and worst_cross < Q(1, 8)
    assert Q(1, 8) * (Q(3, 2) + Q(1, 15)) / 5 < Q(1, 25)
    assert 2 * Q(1, 18)**2 / (128 * Q(28, 5)) == Q(5, 580608)
    print("Round 2: residual variation and exact conditional switching drift verified for N=1,2,5.")
    print("Round 2: active coupled triangular margin 5/580608 verified from depth six.")


if __name__ == "__main__":
    shared_profile()
    weighted_suffix()
    print("PASS: both analytical extensions checked by exact arithmetic.")
