"""Verify terminal append accounting and a persistent ranking reversal in a shared MPC plan."""

from fractions import Fraction as F
from itertools import product


A = F(1, 10)  # Deterministic open-loop slope.
Q = F(27, 20)  # State weight for the quadratic stage cost.
CROSS = F(1)  # The term -2*CROSS*x*u couples state and input.
U = F(1, 2)  # Input box half-width on the invariant interval [-1, 1].
ETA_MAX = F(3, 5)  # Support radius for the multiplicative disturbance.
D_MAX = F(3, 32)  # Support radius for the independent additive disturbance.
T = F(1, 4)  # Variance of the multiplicative disturbance.
SIGMA = F(9, 2048)  # Variance of the additive disturbance and baseline cost.
P_ORIGINAL = F(85, 36)  # Common nominal and random terminal coefficient before calibration.
P_BIAS = F(1)  # Exact stationary Poisson bias coefficient for the nominal controller.
BASE_GAIN = F(2, 5)  # Actual two-step nominal feedback slope.
FIXED_SLOPES = (F(5, 16), F(13, 40))  # Range of state-feedback slopes in the shared plan.
ETA = ((-ETA_MAX, F(25, 72)), (F(0), F(11, 36)), (ETA_MAX, F(25, 72)))
ADD = ((-D_MAX, F(1, 4)), (F(0), F(1, 2)), (D_MAX, F(1, 4)))
SCENARIOS = tuple((eta, add, p * q) for (eta, p), (add, q) in product(ETA, ADD))


def stage(x, u):
    """Return the model's nonnegative quadratic stage cost."""
    return Q * x**2 + u**2 - 2 * CROSS * x * u


def transition(x, u, eta, additive):
    """Evaluate the true state transition for a specified disturbance pair."""
    return A * x + (1 + eta) * u + additive


def action_weight(p):
    """Return the curvature coefficient of the single-step random action objective."""
    return 1 + (1 + T) * p


def greedy_gain(p):
    """Return the one-step state-feedback gain for a quadratic terminal."""
    return (CROSS - A * p) / action_weight(p)


def backup_weight(p):
    """Return the quadratic coefficient of the full one-step Bellman backup."""
    return Q + A**2 * p - (CROSS - A * p)**2 / action_weight(p)


def fixed_slope_weight(p, slope):
    """Return the expected state coefficient when the terminal fallback slope is applied."""
    return Q + slope**2 - 2 * CROSS * slope + p * ((A + slope)**2 + T * slope**2)


def shared_gain(p, slope):
    """Return the exact first-action gain from the two-step shared plan."""
    tail = backup_weight(p)
    return (CROSS - A * tail) / (1 + tail + T * fixed_slope_weight(p, slope))


def optimal_plan(p, slope, x):
    """Return both globally optimal deterministic correction parameters."""
    root = shared_gain(p, slope) * x
    return root - slope * x, (greedy_gain(p) - slope) * (A * x + root)


def plan_cost(p, slope, x, plan):
    """Compute the exact original two-stage cost on the finite scenario tree."""
    u0 = slope * x + plan[0]
    result = stage(x, u0)
    assert abs(u0) <= U
    for eta, add, probability in SCENARIOS:
        y = transition(x, u0, eta, add)
        u1 = slope * y + plan[1]
        assert abs(y) < 1 and abs(u1) <= U
        for eta_next, add_next, probability_next in SCENARIOS:
            z = transition(y, u1, eta_next, add_next)
            assert abs(z) < 1
            result += probability * probability_next * (stage(y, u1) + p * z**2)
    return result


def verify_model_and_sign():
    """Check the original constraints and the exact signs for the entire interval of terminal weights."""
    assert sum(p for _, _, p in SCENARIOS) == 1
    assert sum(p * eta for eta, _, p in SCENARIOS) == sum(p * add for _, add, p in SCENARIOS) == 0
    assert sum(p * eta**2 for eta, _, p in SCENARIOS) == T
    assert sum(p * add**2 for _, add, p in SCENARIOS) == SIGMA
    assert A + (1 + ETA_MAX) * U + D_MAX == F(159, 160)
    assert Q - CROSS**2 == F(7, 20)
    nominal_tail = Q + A**2 * P_ORIGINAL - (CROSS - A * P_ORIGINAL)**2 / (1 + P_ORIGINAL)
    assert nominal_tail == F(6, 5)
    assert (CROSS - A * nominal_tail) / (1 + nominal_tail) == BASE_GAIN
    assert (CROSS - A * P_ORIGINAL) / (1 + P_ORIGINAL) == F(5, 22)
    assert BASE_GAIN == greedy_gain(P_BIAS)
    assert backup_weight(P_BIAS) == P_BIAS
    assert (A + BASE_GAIN)**2 + T * BASE_GAIN**2 == F(29, 100)
    assert A + (1 + ETA_MAX) * BASE_GAIN == F(37, 50)
    drop = tuple(fixed_slope_weight(P_BIAS, b) - T * b**2 - P_BIAS for b in FIXED_SLOPES)
    assert drop == (-F(23, 3200), -F(11, 800))
    assert (A + FIXED_SLOPES[-1])**2 < 1
    assert greedy_gain(P_ORIGINAL) == F(110, 569)
    assert P_BIAS <= backup_weight(P_ORIGINAL) < F(5, 4)
    assert all(fixed_slope_weight(P_ORIGINAL, b) < F(3, 2) for b in FIXED_SLOPES)
    assert (CROSS - A * F(5, 4)) / (1 + F(5, 4) + T * F(3, 2)) == F(1, 3) > FIXED_SLOPES[-1]
    farthest_slope_error = max(BASE_GAIN - FIXED_SLOPES[0], FIXED_SLOPES[-1] - greedy_gain(P_ORIGINAL))
    assert farthest_slope_error * (A + BASE_GAIN) < F(7, 100) < U - FIXED_SLOPES[-1]
    closest = shared_gain(P_BIAS, FIXED_SLOPES[-1])
    assert closest == BASE_GAIN / (1 + T * (BASE_GAIN - FIXED_SLOPES[-1])**2) == F(2560, 6409)
    lower_gap = action_weight(P_BIAS) * (BASE_GAIN - closest)**2 * SIGMA
    assert lower_gap == F(6561, 2103054387200)
    print(f"Persistent reversal lower bound over both slopes and every calibration depth: {float(lower_gap):.12g}")


def verify_append_identity():
    """Verify the true conditional append and full reoptimization accounting on the exact tree."""
    terminals = (P_BIAS, P_BIAS + (P_ORIGINAL - P_BIAS) * F(29, 100), P_ORIGINAL)
    for x, slope, p, inexact in product((-F(1), F(0), F(3, 7), F(1)), FIXED_SLOPES, terminals, (False, True)):
        plan = optimal_plan(p, slope, x)
        original_value = plan_cost(p, slope, x, plan)
        if inexact:
            plan = (plan[0] / 2, plan[1])
        current_error = plan_cost(p, slope, x, plan) - original_value
        assert current_error >= 0
        root = slope * x + plan[0]
        lhs = stage(x, root) - original_value - SIGMA
        rhs = current_error
        for eta, additive, probability in SCENARIOS:
            y = transition(x, root, eta, additive)
            inherited_action = slope * y + plan[1]
            mean = A * y + inherited_action
            append = (greedy_gain(p) - slope) * mean
            assert abs(append) < U - slope
            next_optimum = plan_cost(p, slope, y, optimal_plan(p, slope, y))
            saving = plan_cost(p, slope, y, (plan[1], append)) - next_optimum
            assert saving >= 0
            append_drift = F(0)
            for mode, shock, mass in SCENARIOS:
                z = transition(y, inherited_action, mode, shock)
                action = slope * z + append
                continuation = sum(w * p * transition(z, action, mode2, shock2)**2
                                   for mode2, shock2, w in SCENARIOS)
                append_drift += mass * (stage(z, action) + continuation - p * z**2 - SIGMA)
            if p == P_BIAS:
                assert append_drift == action_weight(p) * (BASE_GAIN - slope)**2 * (T * inherited_action**2 + SIGMA)
            lhs += probability * next_optimum
            rhs += probability * (append_drift - saving)
        assert lhs == rhs
    print("Conditional append identity verified for exact and inexact original plans.")


def verify_stationary_split():
    """Verify the two stationary components and the nonzero exact-terminal difference."""
    slope = FIXED_SLOPES[0]
    gain = shared_gain(P_BIAS, slope)
    assert gain == F(10240, 25649)
    difference = BASE_GAIN - slope
    mean_variance = SIGMA / (1 - (A + gain)**2 - T * gain**2)
    conditional_variance = T * gain**2 * mean_variance + SIGMA
    inherited_input_square = BASE_GAIN**2 * (A + gain)**2 * mean_variance + slope**2 * conditional_variance
    residual = action_weight(P_BIAS) * difference**2 * (T * inherited_input_square + SIGMA)
    root_projection_weight = action_weight(P_BIAS) * (1 + T * difference**2)
    saving = root_projection_weight * (
        (BASE_GAIN - gain)**2 * (A + gain)**2 * mean_variance + (slope - gain)**2 * conditional_variance)
    gap = action_weight(P_BIAS) * (BASE_GAIN - gain)**2 * mean_variance
    assert residual == F(183007502231322153, 2324906246521487360000)
    assert saving == F(182988619999002153, 2324906246521487360000)
    assert residual - saving == gap == F(7203, 886881350144)
    print(f"Exact-terminal append disadvantage: {float(residual):.12g}")
    print(f"Exact-terminal reoptimization saving: {float(saving):.12g}")
    print(f"Exact-terminal stationary difference: {gap} ({float(gap):.12g})")


if __name__ == "__main__":
    verify_model_and_sign()
    verify_append_identity()
    verify_stationary_split()
    print("Shared terminal compatibility verification passed.")
