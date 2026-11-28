"""Verify the baseline-suffix closure, finite-value drift, and exact examples."""

from fractions import Fraction as F
from itertools import product

from verify_terminal_mismatch import (
    BASELINE_GAIN, BASELINE_WEIGHT, MULTIPLIER, NOISE_VARIANCE,
    ORIGINAL_SCENARIOS, STAGE_WEIGHT, TERMINAL_RADIUS, TERMINAL_WEIGHT, action, stage,
)


OFFSET_LIMIT = F(1, 10)  # Allowed shared correction in the strict-improvement example.
MEAN_SLOPE = 2 - BASELINE_GAIN  # True conditional mean slope under any fixed offset.
BIAS_COST = BASELINE_WEIGHT * NOISE_VARIANCE  # Reference cost with sustained excitation.


def shift(plan, baseline=None):
    """Delete the executed symbol and append the baseline symbol."""
    return plan[1:] + (baseline,)


def check_symbolic_closure():
    """Enumerate the shift closure and witness the fixed-slot failure."""
    for horizon in range(1, 7):
        original = set(product((0, 1), repeat=horizon))
        closure = original.copy()
        shifted = original
        for _ in range(horizon):
            shifted = {shift(word) for word in shifted}
            closure.update(shifted)
        expected = {
            prefix + (None,) * (horizon - length)
            for length in range(horizon + 1)
            for prefix in product((0, 1), repeat=length)
        }
        assert closure == expected
        assert {shift(word) for word in expected} <= expected
        if horizon >= 3:
            last_slots_only = {word for word in expected if None not in word[:2]}
            assert (0, 0) + (None,) * (horizon - 2) in last_slots_only
            assert shift((0, 0) + (None,) * (horizon - 2)) not in last_slots_only
    print("The original words generate exactly the baseline-suffix language under shift.")


def check_fixed_last_slot_reversal():
    """Evaluate the three-stage fixed-last-slot counterexample in exact arithmetic."""
    a, beta, slope = F(1, 10), F(2, 5), F(9, 25)  # Plant, baseline and shared slopes.
    q, s, p0 = F(33, 25), F(37, 40), F(118301, 38032)  # Cost and original terminal data.
    eta_max, d_max = F(3, 5), F(3, 32)  # Independent disturbance radii.
    variance, sigma = F(1, 16), F(9, 2048)  # Disturbance second moments.
    eta = ((-eta_max, F(25, 288)), (F(0), F(119, 144)), (eta_max, F(25, 288)))
    additive = ((-d_max, F(1, 4)), (F(0), F(1, 2)), (d_max, F(1, 4)))
    scenarios = tuple((e, d, pe * pd) for (e, pe), (d, pd) in product(eta, additive))
    assert sum(p for _, _, p in scenarios) == 1
    assert sum(p * e for e, _, p in scenarios) == sum(p * d for _, d, p in scenarios) == 0
    assert sum(p * e**2 for e, _, p in scenarios) == variance
    assert sum(p * d**2 for _, d, p in scenarios) == sigma
    assert a + (1 + eta_max) / 2 + d_max == F(159, 160)
    assert q > s**2

    # The nominal N=3 problem produces the true average-cost minimizing slope.
    nominal_weight = p0
    nominal_gains = []
    for _ in range(3):
        nominal_gains.append((s - a * nominal_weight) / (1 + nominal_weight))
        nominal_weight = q + a**2 * nominal_weight - (s - a * nominal_weight)**2 / (1 + nominal_weight)
        if len(nominal_gains) == 1:
            assert nominal_weight == F(937, 744)
        if len(nominal_gains) == 2:
            assert nominal_weight == F(21, 20)
    assert all(0 < gain < F(1, 2) for gain in nominal_gains)
    assert nominal_gains[-1] == beta
    curvature = 2 + variance  # The exact quadratic advantage curvature at h(x)=x^2.
    assert q + a**2 - curvature * beta**2 == 1 and s - a == curvature * beta
    terminal_drop = 1 - (q + slope**2 - 2 * s * slope + (a + slope)**2)
    assert terminal_drop == F(3, 625) and p0 > 1 and a + slope < 1

    deviation = beta - slope  # Shared second-slot correction cannot vary across first-step branches.
    restricted_gain = beta / (1 + variance * deviation**2)
    assert restricted_gain == F(4000, 10001)
    assert 0 < restricted_gain - slope < F(1, 2) - slope
    assert deviation * (a + restricted_gain) < F(1, 2) - slope
    for x in (-F(1), F(0), F(3, 7), F(1)):
        candidate_actions = (slope * x, restricted_gain * x, beta * x)
        for u in candidate_actions:
            assert abs(u - slope * x) <= F(1, 2) - slope
            second_offset = deviation * (a * x + u)
            expected_second = F(0)
            for mode, shock, mass in scenarios:
                y = a * x + (1 + mode) * u + shock
                second_action = slope * y + second_offset
                assert abs(y) <= 1 and abs(second_action) <= F(1, 2)
                expected_second += mass * curvature * (second_action - beta * y)**2
            assert expected_second == curvature * deviation**2 * (variance * u**2 + sigma)
    multiplier = (a + restricted_gain)**2 + variance * restricted_gain**2
    assert a + (1 + eta_max) * beta < 1 and multiplier < 1
    gap = curvature * (beta - restricted_gain)**2 * sigma / (1 - multiplier)
    assert gap == F(9, 459366406144)
    limiting_stage = (q + restricted_gain**2 - 2 * s * restricted_gain) * sigma / (1 - multiplier)
    assert limiting_stage - sigma == gap
    print(f"Exact-terminal fixed-last-slot cost excess: {gap} ({float(gap):.12g}).")


def coefficients(depth):
    """Return the quadratic action weight, cross term, and upper-envelope penalty."""
    terminal = BASELINE_WEIGHT - (BASELINE_WEIGHT - TERMINAL_WEIGHT) * MULTIPLIER**depth
    return (1 + (1 + NOISE_VARIANCE) * terminal,
            F(7, 20) * terminal - BASELINE_GAIN,
            4 * (BASELINE_WEIGHT - terminal))


def envelope(x, offset, depth):
    """Evaluate the finite upper score or the exact advantage at depth None."""
    if offset is None:
        return F(0)
    if depth is None:
        return stage(x, action(x, offset)) - BIAS_COST + sum(
            mass * BASELINE_WEIGHT * y**2 for y, mass in successors(x, offset)
        ) - BASELINE_WEIGHT * x**2
    curvature, cross, allowance = coefficients(depth)
    return curvature * offset**2 + 2 * cross * x * offset + allowance * abs(offset)


def successors(x, offset):
    """Enumerate an exact moment-matched finite tree for the drift and score checks."""
    u = action(x, F(0) if offset is None else offset)
    assert abs(u) < 4
    for eta, additive, mass in ORIGINAL_SCENARIOS:
        y = 2 * x + (1 + eta) * u + additive
        assert abs(y) < TERMINAL_RADIUS
        yield y, mass


def plan_score(x, plan, depth):
    """Sum the finite-envelope costs over the conditional scenario tree."""
    if not plan or plan[0] is None:
        assert all(offset is None for offset in plan)
        return F(0)
    current = envelope(x, plan[0], depth)
    continuation = sum(mass * plan_score(y, plan[1:], depth) for y, mass in successors(x, plan[0]))
    return current + continuation


def check_finite_envelope_and_drift():
    """Test nestedness, biased-score bounds, and the changed-depth drift identity."""
    points = (-TERMINAL_RADIUS, -F(3, 7), F(0), F(1, 3), TERMINAL_RADIUS)
    offsets = (-OFFSET_LIMIT, -F(1, 20), F(0), F(1, 16), OFFSET_LIMIT)
    for x, offset, depth in product(points, offsets, range(11)):
        finite = envelope(x, offset, depth)
        exact = envelope(x, offset, None)
        assert exact <= envelope(x, offset, depth + 1) <= finite
        assert finite - exact <= 2 * coefficients(depth)[-1] * abs(offset)
        assert envelope(x, None, depth) == envelope(x, F(0), depth) == 0

    # Different retained prefixes and depth changes, with a feasible inexact replan.
    warm_plans = ((None,), (F(1, 20),), (None, None), (-F(1, 20), None),
                  (F(1, 30), -F(1, 20), None), (F(1, 30), -F(1, 20), F(1, 24)))
    positive_accounted_saving = False
    for x, plan, depth in product(points, warm_plans, (0, 2, 7)):
        difference = envelope(x, plan[0], depth) - envelope(x, plan[0], None)
        current_z = plan_score(x, plan, depth) + BASELINE_WEIGHT * x**2
        inherited = shift(plan)
        all_baseline = (None,) * len(plan)
        next_z, saved = F(0), F(0)
        for y, mass in successors(x, plan[0]):
            # The retained plan is a safe option at the newly chosen depth.
            new_depth = depth + (1 if y < 0 else 2)
            old_score = plan_score(y, inherited, depth)
            retained_score = plan_score(y, inherited, new_depth)
            new_score = min(retained_score, plan_score(y, all_baseline, new_depth))
            assert new_score <= retained_score <= old_score
            saved += mass * (old_score - new_score)
            next_z += mass * (new_score + BASELINE_WEIGHT * y**2)
        u = action(x, F(0) if plan[0] is None else plan[0])
        assert stage(x, u) - BIAS_COST + next_z - current_z == -difference - saved
        positive_accounted_saving |= saved > 0
    assert positive_accounted_saving
    print("Nested envelopes and conditional drift match exactly with state-dependent depth updates.")


def check_strict_root_update():
    """Verify the horizon-free constants and the feasible root coordinate minimizer."""
    curvature_max, cross_min = F(845, 152), F(1, 19)  # Bounds from the exact baseline bias.
    improvement = cross_min**2 * NOISE_VARIANCE / (4 * curvature_max)
    assert BASELINE_WEIGHT * (1 - MULTIPLIER) == STAGE_WEIGHT + BASELINE_GAIN**2
    assert improvement == F(1, 256880)
    assert 32**3 * MULTIPLIER**8 < 1
    assert F(8, 5) + F(5, 4) * OFFSET_LIMIT + F(1, 4) < TERMINAL_RADIUS
    tail_bound = OFFSET_LIMIT / (1 - MEAN_SLOPE)
    assert tail_bound == F(1, 6)
    linear_root_bound = F(1, 5) * (TERMINAL_RADIUS + tail_bound) / F(41, 8)
    assert linear_root_bound == F(52, 615) < OFFSET_LIMIT
    # The continuous additive law for the phase limit has the same variance as this tree.
    assert 2 * (F(3, 16) + F(15, 16) / 3) == 1
    assert (2 * (F(3, 16) / 3 + F(15, 16) / 5)) / 4**2 == NOISE_VARIANCE
    assert F(1, 4) * F(3, 4) * F(1, 4) == F(3, 64)

    # A shifted plan ends with a baseline parameter, represented here by zero.
    tails = ((), (F(0),), (F(1, 13), F(0)), (-F(1, 16), OFFSET_LIMIT, F(0)))
    states = (-TERMINAL_RADIUS, F(0), TERMINAL_RADIUS)
    held_offsets = (-OFFSET_LIMIT, F(0), OFFSET_LIMIT)
    for x, offset, tail, v0, depth in product(states, held_offsets, tails, held_offsets, (4, 9)):
        curvature, cross, allowance = coefficients(depth)
        assert F(41, 8) <= curvature <= curvature_max
        assert cross_min <= -cross <= F(1, 5)
        assert allowance**2 <= cross**2 * NOISE_VARIANCE
        kappa = sum(MEAN_SLOPE**i * v for i, v in enumerate(tail))
        assert abs(kappa) <= tail_bound
        threshold = allowance / (2 * curvature)
        expected_saving = F(0)
        response_mean, response_second = F(0), F(0)
        for y, probability in successors(x, offset):
            linear_root = -cross * (y + kappa) / curvature
            response = max(F(0), linear_root - threshold) + min(F(0), linear_root + threshold)
            assert abs(response) <= abs(linear_root) <= linear_root_bound
            saving = (curvature * (v0**2 - response**2) + 2 * cross * (y + kappa) * (v0 - response)
                      + allowance * (abs(v0) - abs(response)))
            assert saving >= curvature * (v0 - response)**2
            expected_saving += probability * saving
            response_mean += probability * response
            response_second += probability * response**2

            # Cross-check the root reduction on an independent scenario-tree sum.
            if x == 0 and offset == 0 and v0 == OFFSET_LIMIT and depth == 4:
                old_score = plan_score(y, (v0,) + tail, depth)
                trial = (response,) + tail
                assert old_score - plan_score(y, trial, depth) == saving
                assert old_score - plan_score(y, trial, depth + 1) >= saving
        response_variance = response_second - response_mean**2
        assert expected_saving >= curvature * response_variance
        assert curvature * response_variance >= cross**2 * NOISE_VARIANCE / (4 * curvature) >= improvement
    print(f'Uniform strict time-average margin at depths at least four: {improvement}.')
    print('The conditional root reduction and stationary minorization verified.')


def check_coupled_margin():
    """Check the operator-norm bounds for the noncommuting two-input model."""
    perturbation = F(1, 1000)  # Off-diagonal entries of two distinct multiplicative modes.
    contraction = F(1, 4)  # Common upper bound for the quadratic baseline backup.
    mass = (F(1, 4), F(1, 2), F(1, 4))
    b_before = (F(3, 4), F(1), F(5, 4))
    f_before = (F(4, 5), F(2, 5), F(0))
    db = (perturbation, F(0), perturbation)
    df = tuple(BASELINE_GAIN * change for change in db)
    b_after = tuple(b + change for b, change in zip(b_before, db))
    f_after = tuple(f + change for f, change in zip(f_before, df))
    assert sum(w * f**2 for w, f in zip(mass, f_after)) < contraction
    backup_difference = sum(w * (2 * f + change) * change
                            for w, f, change in zip(mass, f_before, df))
    bias_difference = BASELINE_WEIGHT * backup_difference / (1 - contraction)
    curvature_difference = bias_difference * sum(w * b**2 for w, b in zip(mass, b_after))
    curvature_difference += BASELINE_WEIGHT * sum(
        w * (2 * b + change) * change for w, b, change in zip(mass, b_before, db)
    )
    cross_difference = bias_difference * sum(w * b * f for w, b, f in zip(mass, b_after, f_after))
    cross_difference += BASELINE_WEIGHT * sum(
        w * (delta_b * f + b * delta_f) for w, delta_b, f, b, delta_f in zip(mass, db, f_after, b_before, df)
    )
    assert curvature_difference < F(1, 100) and cross_difference < F(1, 160)
    assert F(41, 8) - curvature_difference > 5 and F(845, 152) + curvature_difference < F(28, 5)
    assert F(1, 5) + cross_difference < F(21, 100) and F(1, 19) - cross_difference > F(9, 200)

    mean_input_bound = sum(w * b for w, b in zip(mass, b_after))
    mean_slope_bound = sum(w * f for w, f in zip(mass, f_after))
    assert mean_input_bound == 1 + F(1, 2000) and mean_slope_bound == F(2, 5) + F(1, 1250)
    root_radius = F(21, 100) * (TERMINAL_RADIUS + mean_input_bound * OFFSET_LIMIT / (1 - mean_slope_bound)) / 5
    assert root_radius < OFFSET_LIMIT
    increment_bound = F(8, 25) + TERMINAL_WEIGHT * backup_difference
    correction_bound = mean_input_bound * 2 * TERMINAL_RADIUS * increment_bound * contraction**4 / (1 - contraction)
    variation_bound = F(9, 200)**2 * NOISE_VARIANCE / F(28, 5)
    assert correction_bound**2 < 5 * variation_bound
    assert variation_bound / 4 == F(81, 28672000)

    # The positive mode retains a common ball under the uniform planar additive law.
    assert F(79, 40) + perturbation * (BASELINE_GAIN * TERMINAL_RADIUS + OFFSET_LIMIT) < TERMINAL_RADIUS
    center_radius = f_after[-1] * TERMINAL_RADIUS + b_after[-1] * OFFSET_LIMIT
    assert center_radius == F(1283, 10000)
    assert center_radius + F(1, 10) < F(1, 4)
    assert mass[-1] * (F(1, 10) / F(1, 4))**2 == F(1, 25)
    print(f'Noncommuting two-input example: uniform margin {variation_bound / 4} and minorization 1/25.')


if __name__ == "__main__":
    check_symbolic_closure()
    check_fixed_last_slot_reversal()
    check_finite_envelope_and_drift()
    check_strict_root_update()
    check_coupled_margin()
    print("Baseline suffix repair verification passed.")
