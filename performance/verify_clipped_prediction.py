"""Check exact constants and finite trees for the clipped fixed-parameter SMPC theorem."""

from fractions import Fraction as F
from itertools import product

from verify_terminal_mismatch import (
    BASELINE_GAIN, BASELINE_WEIGHT, DISTURBANCE_AXIS, INPUT_BOUND, MULTIPLIER,
    NOISE_VARIANCE, ORIGINAL_SCENARIOS, STAGE_WEIGHT, action, cost, prediction,
)


REFERENCE_WEIGHT = F(4)  # Original deterministic Riccati terminal coefficient.
INPUT_MARGIN = F(7, 10)  # Per-coordinate reference slack in the physical input box.
PROJECTION_SPLIT = F(5, 21)  # Minimizes the bound using the uniform energy ratio two.
MIN_GAIN = F(1216, 781)  # Lower bound valid throughout the noise and terminal-weight ranges.
MAX_RATIO = F(45153, 47500)  # Largest certified relative deviation from the reference greedy gain.


def riccati(horizon, terminal, variance):
    """Return the mean-optimal gains, initial cost coefficient, and covariance weights."""
    mean_weight, bias_weight = terminal, terminal
    reversed_gains, reversed_covariance = [], []
    multiplier = (4 + 64 * variance) / 25
    for _ in range(horizon):
        input_weight = 1 + variance * bias_weight
        weight_sum = input_weight + mean_weight
        reversed_gains.append(2 * mean_weight / weight_sum)
        reversed_covariance.append(bias_weight)
        mean_weight = STAGE_WEIGHT + 4 * input_weight * mean_weight / weight_sum
        bias_weight = STAGE_WEIGHT + BASELINE_GAIN ** 2 + multiplier * bias_weight
        assert REFERENCE_WEIGHT <= mean_weight <= bias_weight
    return tuple(reversed(reversed_gains)), mean_weight, sum(reversed_covariance)


def check_projection_and_constants():
    """Check the projection penalty and the uniform mean-square dominance constants."""
    sample_points = (-F(5), -F(1), -INPUT_MARGIN, -F(1, 10), F(0), F(1, 10), INPUT_MARGIN, F(1), F(5))
    for lower, upper, value, shift in product(
        (-F(2), -INPUT_MARGIN), (INPUT_MARGIN, F(3)), sample_points, sample_points,
    ):
        clipped = max(lower + shift, min(upper + shift, value))
        middle = max(-PROJECTION_SPLIT * INPUT_MARGIN, min(PROJECTION_SPLIT * INPUT_MARGIN, value))
        error = clipped ** 2 / (4 * PROJECTION_SPLIT * INPUT_MARGIN)
        error += shift ** 2 / (4 * (1 - PROJECTION_SPLIT) * INPUT_MARGIN)
        assert abs(clipped - middle) <= error
    assert F(51, 50) ** 2 > F(33, 32) and F(49, 100) ** 2 > MULTIPLIER
    assert F(51, 50) + 2 * F(49, 100) == 2
    terminal_response = F(33, 32) / (1 - MULTIPLIER)
    lower_curvature = 5 - F(4, 19) - F(8, 19) * (terminal_response - 1)
    upper_linear_loss = (1 + 2 * BASELINE_GAIN) ** 2 / 4
    assert terminal_response == F(825, 608)
    assert lower_curvature > F(23, 5) > upper_linear_loss == F(441, 100)
    assert F(23, 5) - upper_linear_loss == F(19, 100)
    assert 2 * (BASELINE_GAIN - MIN_GAIN) < F(1, 10)
    assert 2 - MIN_GAIN < F(9, 20)
    bound = F(0)
    for t in range(4):
        assert bound == F(5, 4) + F(29, 28) * F(4, 5) ** t - F(16, 7) * F(9, 20) ** t
        assert bound < F(7, 4)
        bound = F(4, 5) * bound + F(4, 5) * F(9, 20) ** t + F(1, 4)
    assert F(5, 4) + F(29, 28) * F(4, 5) ** 4 < F(7, 4)
    contraction = 2 - F(3, 4) * MIN_GAIN
    assert contraction == F(650, 781) and 2 * contraction + F(1, 4) < 2
    print("Projection geometry, response energy, and robust margins verify global clipped-plan dominance: PASS")


def check_slack_counterexample():
    """Check that an interior linear reference can lose to a saturated competitor."""
    states = ((-1, F(9, 20)), (0, F(1, 10)), (1, F(9, 20)))
    gain = F(9, 10)  # All zero-offset branch inputs are strictly interior.
    assert sum(x * probability for x, probability in states) == 0
    interior = sum(probability * (gain * x) ** 2 for x, probability in states)
    saturated = sum(probability * max(-1, min(1, gain - gain * x)) ** 2 for x, probability in states)
    assert saturated == F(531, 1000) < interior == F(729, 1000)
    assert 1 + gain ** 2 < 2  # The original no-disturbance terminal decrease holds.
    print("An interior unclipped optimum can be beaten by a feasible saturated plan without the certificate: PASS")


def check_feasible_saturated_competitor():
    """Check the exact quadratic expansion against a genuinely saturated feasible plan."""
    x = F(2)
    gains, _, _ = riccati(2, REFERENCE_WEIGHT, NOISE_VARIANCE)
    mean_x1 = (2 - gains[0]) * x
    optimal = ((BASELINE_GAIN - gains[0]) * x, (BASELINE_GAIN - gains[1]) * mean_x1)
    competing = (F(0), -F(6, 5))
    linear_value, _ = prediction(x, optimal, REFERENCE_WEIGHT)
    clipped_value, _ = prediction(x, competing, REFERENCE_WEIGHT)
    ref_u0, alt_u0 = action(x, optimal[0]), action(x, competing[0])
    control_energy = (alt_u0 - ref_u0) ** 2
    quadratic, linear = control_energy, F(0)
    saw_saturation = False
    for eta, additive, probability in ORIGINAL_SCENARIOS:
        ref_x1 = 2 * x + (1 + eta) * ref_u0 + additive
        alt_x1 = 2 * x + (1 + eta) * alt_u0 + additive
        ref_u1, alt_u1 = action(ref_x1, optimal[1]), action(alt_x1, competing[1])
        saw_saturation |= abs(alt_u1) == INPUT_BOUND
        assert abs(ref_u1) < INPUT_BOUND
        delta_x, delta_u = alt_x1 - ref_x1, alt_u1 - ref_u1
        delta_correction = delta_u + BASELINE_GAIN * delta_x
        control_energy += probability * delta_correction ** 2
        quadratic += probability * (STAGE_WEIGHT * delta_x ** 2 + delta_u ** 2)
        linear += probability * 2 * (-F(1, 5)) * (ref_x1 - mean_x1) * delta_correction
        for next_eta, _, next_probability in ORIGINAL_SCENARIOS:
            next_difference = 2 * delta_x + (1 + next_eta) * delta_u
            quadratic += probability * next_probability * REFERENCE_WEIGHT * next_difference ** 2
    assert saw_saturation
    assert clipped_value - linear_value == quadratic + linear
    assert clipped_value - linear_value >= F(19, 100) * control_energy > 0
    print("A feasible saturated competitor loses by the predicted quadratic margin in an exact scenario tree: PASS")


def check_horizon_ranking():
    """Check exact moment recursions and the strict horizon boundary across sample amplitudes."""
    assert F(173, 152) * F(522, 125) / 5 == MAX_RATIO < 1
    assert 16 * F(6, 25) + F(42, 125) == F(522, 125)
    for amplitude in (F(1, 1024), F(1, 8), F(1, 4)):
        variance = amplitude ** 2 / 2
        multiplier = (4 + 64 * variance) / 25
        p_base = F(84) / (21 - 64 * variance)
        assert REFERENCE_WEIGHT < p_base <= BASELINE_WEIGHT
        cross = 32 * variance / (21 - 64 * variance)
        p_crit = (2 * p_base - cross) / (2 + (1 + variance) * cross)
        assert REFERENCE_WEIGHT < p_crit < REFERENCE_WEIGHT + F(256, 25) * variance
        if amplitude == F(1, 4):
            assert p_crit == F(5344, 1249)
        greedy = 2 * p_base / (1 + (1 + variance) * p_base)
        deviation = BASELINE_GAIN - greedy
        for horizon, depth in product((1, 2, 3, 7, 12), (0, 1, 3)):
            terminal = p_base - (p_base - REFERENCE_WEIGHT) * multiplier ** depth
            gains, _, _ = riccati(horizon, terminal, variance)
            assert all(MIN_GAIN <= k <= greedy for k in gains)
            ratio = (greedy - gains[0]) / deviation
            if horizon == 1 and depth == 0:
                assert ratio > 1
            else:
                assert 0 <= ratio <= MAX_RATIO
    raw_two_step, _, _ = riccati(2, REFERENCE_WEIGHT, NOISE_VARIANCE)
    assert raw_two_step[0] == F(70720, 44667)
    assert cost(raw_two_step[0]) - cost(BASELINE_GAIN) == -F(4861937, 567100103340)
    print("Exact Riccati checks verify the threshold and sampled uncorrected and corrected horizons: PASS")


def rotate(vector):
    """Apply a genuinely non-diagonal rational orthogonal map."""
    first, second = vector
    return (3 * first - 4 * second) / 5, (4 * first + 3 * second) / 5


def squared_norm(vector):
    """Evaluate the squared Euclidean norm without a floating-point square root."""
    return sum(value ** 2 for value in vector)


def check_rotated_full_rank_case():
    """Compare the exact mean-covariance reduction with a coupled two-stage tree."""
    e = F(1, 4)
    additive = (((0, 0), F(1, 2)), ((e, 0), F(1, 8)), ((-e, 0), F(1, 8)),
                ((0, e), F(1, 8)), ((0, -e), F(1, 8)))
    noise_trace = sum(probability * squared_norm(d) for d, probability in additive)
    assert noise_trace == NOISE_VARIANCE and F(1, 4) * e ** 2 > 0  # Both coordinate variances are positive.
    initial = (F(6, 5), F(8, 5))
    assert squared_norm(initial) == 4 and rotate((F(1), F(0))) == (F(3, 5), F(4, 5))
    gains, mean_weight, covariance_weights = riccati(2, REFERENCE_WEIGHT, NOISE_VARIANCE)
    mean = initial
    states = [(initial, F(1))]
    stage_cost = F(0)
    for k in gains:
        offset = tuple((BASELINE_GAIN - k) * component for component in mean)
        following = []
        for x, mass in states:
            u = tuple(-BASELINE_GAIN * state + correction for state, correction in zip(x, offset))
            assert max(map(abs, u)) < INPUT_BOUND
            stage_cost += mass * (STAGE_WEIGHT * squared_norm(x) + squared_norm(u))
            for (eta, weight), (d, d_weight) in product(DISTURBANCE_AXIS, additive):
                drift = rotate(tuple(2 * xi + (1 + eta) * ui for xi, ui in zip(x, u)))
                nxt = tuple(ai + di for ai, di in zip(drift, d))
                assert squared_norm(nxt) <= 4
                following.append((nxt, mass * weight * d_weight))
        mean = rotate(tuple((2 - k) * component for component in mean))
        states = following
    exact = stage_cost + sum(mass * REFERENCE_WEIGHT * squared_norm(x) for x, mass in states)
    assert exact == mean_weight * squared_norm(initial) + noise_trace * covariance_weights
    print("Non-diagonal orthogonal dynamics with full-rank additive noise match the exact mean Riccati cost: PASS")


if __name__ == "__main__":
    check_projection_and_constants()
    check_slack_counterexample()
    check_feasible_saturated_competitor()
    check_horizon_ranking()
    check_rotated_full_rank_case()
