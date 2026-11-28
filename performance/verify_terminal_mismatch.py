"""Verify the original MPC ranking, fixed-parameter shift, and finite correction constants."""

from fractions import Fraction as F
from itertools import product

from verify_comparison import (
    A, INPUT_LIMIT, Q, RADIUS, SCENARIOS, verify_constrained_mpc,
)


BASELINE_GAIN = F(8, 5)  # Deterministic terminal feedback on the original terminal set.
TERMINAL_RADIUS = F(2)  # Radius of the original terminal set.
INPUT_BOUND = F(4)  # Symmetric hard actuator limit in the original example.
STAGE_WEIGHT = F(4, 5)  # State coefficient in the original stage cost.
TERMINAL_WEIGHT = F(4)  # Shared terminal weight in the counterexample.
NOISE_VARIANCE = F(1, 32)  # Common variance of the two original disturbance coordinates.
BASELINE_WEIGHT = F(84, 19)  # Exact quadratic coefficient of the baseline Poisson bias.
MULTIPLIER = F(6, 25)  # Baseline second-moment propagation coefficient.
DISTURBANCE_AXIS = ((-F(1, 4), F(1, 4)), (F(0), F(1, 2)), (F(1, 4), F(1, 4)))
ORIGINAL_SCENARIOS = tuple(
    (eta, additive, p * q) for (eta, p), (additive, q) in product(DISTURBANCE_AXIS, repeat=2)
)  # The joint disturbance law has an atom at every allowed pair.


def action(x, parameter):
    """Evaluate the paper's clipped current-state policy for a fixed parameter."""
    return max(-INPUT_BOUND, min(INPUT_BOUND, -BASELINE_GAIN * x + parameter))


def stage(x, u):
    """Evaluate the original quadratic stage cost."""
    return STAGE_WEIGHT * x * x + u * u


def second_multiplier(gain):
    """Return the actual second-moment multiplier of a linear feedback."""
    return (2 - gain) ** 2 + NOISE_VARIANCE * gain ** 2


def cost(gain):
    """Compute the expected limiting stage cost of a stable linear feedback."""
    return NOISE_VARIANCE * (STAGE_WEIGHT + gain ** 2) / (1 - second_multiplier(gain))


def stochastic_gain(terminal_weight):
    """Compute the unconstrained one-step stochastic gain for a quadratic terminal weight."""
    return 2 * terminal_weight / (1 + (1 + NOISE_VARIANCE) * terminal_weight)


def check_signed_decomposition():
    """Verify both parts of the original cost gap and the one-evaluation repair."""
    assert second_multiplier(BASELINE_GAIN) == MULTIPLIER
    assert (1 - MULTIPLIER) * BASELINE_WEIGHT == STAGE_WEIGHT + BASELINE_GAIN ** 2
    corrected_weight = STAGE_WEIGHT + BASELINE_GAIN ** 2 + MULTIPLIER * TERMINAL_WEIGHT
    assert corrected_weight == F(108, 25)
    greedy_bias_gain = stochastic_gain(BASELINE_WEIGHT)
    threshold_gain = 2 * greedy_bias_gain - BASELINE_GAIN
    assert threshold_gain == F(1336, 845) == stochastic_gain(F(5344, 1249))
    assert BASELINE_GAIN == stochastic_gain(F(32, 7))
    for terminal_weight, expected_gap in (
        (TERMINAL_WEIGHT, F(87, 467020)), (corrected_weight, -F(187, 17817060)),
    ):
        gain = stochastic_gain(terminal_weight)
        forecast = (1 + (1 + NOISE_VARIANCE) * terminal_weight) * (BASELINE_GAIN - gain) ** 2
        mismatch = (BASELINE_WEIGHT - terminal_weight) * (second_multiplier(gain) - MULTIPLIER)
        stationary_second = NOISE_VARIANCE / (1 - second_multiplier(gain))
        assert forecast > 0 and mismatch > 0
        assert stationary_second * (mismatch - forecast) == cost(gain) - cost(BASELINE_GAIN) == expected_gap
        if terminal_weight == TERMINAL_WEIGHT:
            assert (gain, stationary_second) == (F(64, 41), F(1681, 39328))
            assert (forecast, mismatch) == (F(8, 1025), F(9712, 798475))
            assert (stationary_second * forecast, stationary_second * mismatch) == (
                F(41, 122900), F(607, 1167550),
            )
        else:
            assert gain == F(1728, 1091) and threshold_gain < gain < BASELINE_GAIN
        assert all(abs((2 - (1 + eta) * gain) * x + additive) < TERMINAL_RADIUS
                   for eta, additive, _ in ORIGINAL_SCENARIOS for x in (-TERMINAL_RADIUS, TERMINAL_RADIUS))
    print("Original cost reversal splits into the exact predicted saving and terminal mismatch: PASS")
    print("One baseline evaluation reverses the ranking without changing the hard constraints: PASS")


def check_sharp_residual():
    """Check the sharp residual coefficient in the original admissible deterministic subclass."""
    multiplier, state_radius, stage_lip = F(1, 2), F(2), F(1)
    terminal_lip, action_cost = F(3), F(4)
    bias_lip = stage_lip / (1 - multiplier)
    residual_lip = (1 - multiplier) * terminal_lip - stage_lip
    assert action_cost > terminal_lip > bias_lip
    assert stage_lip + multiplier * terminal_lip < terminal_lip
    state, deviation = F(3, 2), F(1, 2)
    assert 0 <= multiplier * state < multiplier * state + deviation <= state_radius
    assert deviation <= (1 - multiplier) * state_radius
    corrected_lip = terminal_lip
    for depth in range(10):
        error = abs((bias_lip - corrected_lip) * deviation)
        assert error == residual_lip * multiplier ** depth * deviation / (1 - multiplier)
        corrected_lip = stage_lip + multiplier * corrected_lip
    print("An admissible deterministic plant attains the action-scaled residual certificate at every depth: PASS")


def check_small_disturbance_family():
    """Check the threshold formula and rank reversal at exact points throughout the noise family."""
    for amplitude in (F(1, 256), F(1, 16), F(1, 8), F(1, 4)):
        variance = amplitude ** 2 / 2
        multiplier = (4 + 64 * variance) / 25
        bias = F(84) / (21 - 64 * variance)
        assert BASELINE_WEIGHT >= bias > TERMINAL_WEIGHT
        motion_cross = 2 - (1 + variance) * BASELINE_GAIN
        bias_cross = BASELINE_GAIN - motion_cross * bias
        assert bias_cross == 32 * variance / (21 - 64 * variance)
        for depth in (0, 1, 3):
            weight = bias - (bias - TERMINAL_WEIGHT) * multiplier ** depth
            h = 1 + (1 + variance) * weight
            assert 2 * (bias - weight) / bias_cross == 16 * multiplier ** depth
            assert (16 * multiplier ** depth < h) == (depth > 0)
    assert 16 * MULTIPLIER <= F(96, 25) < 5
    print("Exact amplitude checks and uniform constants verify the one-evaluation criterion: PASS")


def prediction(x, plan, terminal_weight):
    """Evaluate the cost and weighted endpoint states of one common fixed-parameter plan."""
    states = [(x, F(1))]
    value = F(0)
    for parameter in plan:
        following = []
        for state, mass in states:
            u = action(state, parameter)
            value += mass * stage(state, u)
            following.extend(
                (2 * state + (1 + eta) * u + additive, mass * probability)
                for eta, additive, probability in ORIGINAL_SCENARIOS
            )
        states = following
    assert all(abs(state) <= TERMINAL_RADIUS for state, _ in states)
    return value + sum(mass * terminal_weight * state ** 2 for state, mass in states), states


def check_shift_identity():
    """Check the exact drift identity on a fixed-parameter grid with genuine reoptimization."""
    parameters = (-F(1, 16), -F(1, 64), F(0), F(1, 64), F(1, 16))
    plans = tuple(product(parameters, repeat=2))  # A shift-closed validation class inside the hard domain.
    initial = F(3, 2)
    values = {plan: prediction(initial, plan, TERMINAL_WEIGHT) for plan in plans}
    best_plan = min(plans, key=lambda plan: values[plan][0])
    best_value, endpoints = values[best_plan]
    u = action(initial, best_plan[0])
    future_optimum, saving = F(0), F(0)
    for eta, additive, probability in ORIGINAL_SCENARIOS:
        observed = 2 * initial + (1 + eta) * u + additive
        optimum = min(prediction(observed, plan, TERMINAL_WEIGHT)[0] for plan in plans)
        shifted_value = prediction(observed, (best_plan[1], F(0)), TERMINAL_WEIGHT)[0]
        future_optimum += probability * optimum
        saving += probability * (shifted_value - optimum)
    residual = sum(
        mass * (prediction(state, (F(0),), TERMINAL_WEIGHT)[0] - TERMINAL_WEIGHT * state ** 2)
        for state, mass in endpoints
    )
    assert saving > 0 and stage(initial, u) + future_optimum - best_value == residual - saving
    print("Two-step shared-parameter shift retains the exact nonnegative reoptimization saving: PASS")


def check_general_horizon_constants():
    """Check the terminal reserve and a geometric certificate for every fixed horizon."""
    allowed_radius = F(1, 10)
    reserve = max(abs(2 * x + (1 + eta) * action(x, v) + additive)
                  for eta, additive, _ in ORIGINAL_SCENARIOS
                  for x, v in product((-TERMINAL_RADIUS, TERMINAL_RADIUS), (-allowed_radius, allowed_radius)))
    assert BASELINE_GAIN * TERMINAL_RADIUS + allowed_radius < INPUT_BOUND
    assert reserve == F(77, 40) < TERMINAL_RADIUS
    h_min = 1 + (1 + NOISE_VARIANCE) * TERMINAL_WEIGHT
    h_max = 1 + (1 + NOISE_VARIANCE) * BASELINE_WEIGHT
    average_slope = sum(probability * (2 - (1 + eta) * BASELINE_GAIN)
                        for eta, _, probability in ORIGINAL_SCENARIOS)
    cross_min = BASELINE_GAIN - F(7, 20) * BASELINE_WEIGHT
    cross_max = BASELINE_GAIN - F(7, 20) * TERMINAL_WEIGHT
    assert average_slope == F(2, 5) and (cross_min, cross_max) == (F(1, 19), F(1, 5))
    assert cross_max * TERMINAL_RADIUS / h_min == F(16, 205) < allowed_radius
    assert cross_min ** 2 * NOISE_VARIANCE / h_max == F(1, 64220)
    residual_at_zero_depth = (BASELINE_WEIGHT - TERMINAL_WEIGHT) * (
        (1 - MULTIPLIER) * TERMINAL_RADIUS ** 2 - NOISE_VARIANCE
    )
    assert residual_at_zero_depth == F(32, 25) - F(1, 76)
    assert residual_at_zero_depth * MULTIPLIER ** 8 < F(1, 64220)
    assert MULTIPLIER ** 2 < average_slope ** 2
    states = (-F(7, 2), -F(2), F(0), F(2), F(7, 2))
    for eta, _, _ in ORIGINAL_SCENARIOS:
        for parameter in (-10, 0, 10):
            for low, high in zip(states, states[1:]):
                difference = 2 * (high - low) + (1 + eta) * (action(high, parameter) - action(low, parameter))
                assert difference >= (2 - (1 + eta) * BASELINE_GAIN) * (high - low) >= 0
    print("Original terminal reserve and fixed-parameter lower slope certify finite depth for every fixed horizon: PASS")


def check_saturated_certificate_depth():
    """Bind the finite-depth error to independent rational saturated cost intervals."""
    rho = F(22, 25)  # Verified common contraction factor of the saturated feedbacks.
    max_gain = F(1, 8)
    stage_lip = 2 * Q * RADIUS + 2 * INPUT_LIMIT * max_gain
    initial_lip = 2 * RADIUS
    assert stage_lip + (1 + rho) * initial_lip < 11
    assert 2 * stage_lip + 2 * rho * (initial_lip + 11 / (1 - rho)) < 180
    assert sum(b * mass for _, b, _, mass in SCENARIOS) == 1
    error = 2 * 11 * rho ** 128 * (2 * INPUT_LIMIT) / (1 - rho)
    error += 2 * RADIUS * rho ** 160 * 180
    assert error < F(2, 10 ** 6)
    assert A ** 4 * RADIUS < F(1, 20) and F(3, 10) * max_gain < INPUT_LIMIT
    gaps = verify_constrained_mpc(3600)
    assert gaps["stochastic"][0] > error and gaps["adapted"][1] < -error
    print("Finite residual and occupation depths certify both signs with genuinely active hard constraints: PASS")


def check_singular_cost_contrast():
    """Check the scalar loss left after an irrelevant normal slope fails to converge."""
    radius = F(1, 2)  # Uniform noise radius in the codimension-one example.
    shift_bound = F(1, 8)
    quadratic = F(5, 16)  # Linear term in the derivative of the reduced continuation cost.
    cubic = F(1, 32)
    assert quadratic * radius + cubic * radius ** 3 == F(41, 256)
    min_curvature = 1 + quadratic
    max_curvature = min_curvature + 3 * cubic * (radius + shift_bound) ** 2
    assert min_curvature == F(21, 16) and max_curvature == F(2763, 2048)
    assert shift_bound + quadratic * (shift_bound - radius) + cubic * (shift_bound - radius) ** 3 == F(101, 16384)
    moment_two = radius ** 2 / 3
    assert (min_curvature + 3 * cubic * moment_two) / 2 == F(169, 256)
    assert cubic / 4 == F(1, 128)
    variance = (quadratic ** 2 * moment_two + 2 * quadratic * cubic * radius ** 4 / 5
                + cubic ** 2 * radius ** 6 / 7)
    assert variance > 0
    print("Codimension-one counterexample has a nonvanishing slope error and an order-one-over-n actual cost: PASS")


if __name__ == "__main__":
    check_signed_decomposition()
    check_sharp_residual()
    check_small_disturbance_family()
    check_shift_identity()
    check_general_horizon_constants()
    check_saturated_certificate_depth()
    check_singular_cost_contrast()
