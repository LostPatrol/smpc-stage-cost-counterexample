"""Check hard-state binding and all-horizon ordering for the original shared SMPC plan."""

from fractions import Fraction as F
from itertools import product

from verify_clipped_prediction import riccati
from verify_terminal_mismatch import (
    BASELINE_GAIN as K, BASELINE_WEIGHT as PB, MULTIPLIER as BASELINE_MOMENT,
    NOISE_VARIANCE as VARIANCE, ORIGINAL_SCENARIOS, STAGE_WEIGHT, stage, stochastic_gain,
)


RADIUS = F(133, 100)  # Common hard state and terminal radius.
SHOCK = F(1, 4)  # Absolute bound on both disturbances.
MIN_ACTUATION = 1 - SHOCK  # Input multiplier on the upper worst path.
WORST_BASELINE = 2 - MIN_ACTUATION * K  # Baseline state coefficient on that path.
MEAN_BASELINE = 2 - K  # Mean state coefficient relative to the baseline input.
FIRST_GAIN = F(64, 41)  # Uncorrected unconstrained one-step gain.
GREEDY_BIAS_GAIN = F(1344, 845)  # Exact baseline-bias greedy gain.
MIN_LONG_GAIN = F(268736, 169833)  # Uniform lower bound for N>=2 or positive correction depth.
H00, H01, H11 = F(1091, 200), -F(1, 5), F(41, 8)  # Exact two-step quadratic.
C0, C1 = -F(11, 125), -F(2, 25)  # Exact initial-state cross coefficients.
TAIL_SWITCH, ROOT_SWITCH = F(163779, 123250), F(29977, 22550)  # Exact two-step breakpoints.


def invert_hessian(vector):
    """Apply the inverse of the positive definite quadratic coefficient."""
    determinant = H00 * H11 - H01**2
    return ((H11 * vector[0] - H01 * vector[1]) / determinant,
            (H00 * vector[1] - H01 * vector[0]) / determinant)


def hard_rows(x):
    """Return the two affine upper-state bounds in prediction parameter coordinates."""
    root = (RADIUS - SHOCK - WORST_BASELINE * x) / MIN_ACTUATION
    tail = (RADIUS - (1 + WORST_BASELINE) * SHOCK - WORST_BASELINE**2 * x) / MIN_ACTUATION
    return root, tail


def two_step_piece(x, index):
    """Evaluate one affine branch of the exact uncorrected two-step plan."""
    slope = invert_hessian((-C0, -C1))
    if index == 0:
        return slope[0] * x, slope[1] * x
    root, tail = hard_rows(x)
    if index == 2:
        return root, tail - WORST_BASELINE * root
    inverse_normal = invert_hessian((WORST_BASELINE, F(1)))
    correction = ((WORST_BASELINE * slope[0] + slope[1]) * x - tail) / (
        WORST_BASELINE * inverse_normal[0] + inverse_normal[1])
    return tuple(gain * x - correction * direction for gain, direction in zip(slope, inverse_normal))


def true_values(x, v0, v1):
    """Return exact expected cost and largest state magnitudes on the original nine-point tree."""
    total_cost = F(0)
    peak_first = peak_terminal = F(0)
    u0 = -K * x + v0
    for eta, shock, p in ORIGINAL_SCENARIOS:
        first = 2 * x + (1 + eta) * u0 + shock
        peak_first = max(peak_first, abs(first))
        u1 = -K * first + v1
        assert abs(u0) < 4 and abs(u1) < 4
        for eta_next, shock_next, q in ORIGINAL_SCENARIOS:
            terminal = 2 * first + (1 + eta_next) * u1 + shock_next
            peak_terminal = max(peak_terminal, abs(terminal))
            total_cost += p * q * (stage(x, u0) + stage(first, u1) + 4 * terminal**2)
    return total_cost, peak_first, peak_terminal


def verify_two_step_kkt():
    """Check exact KKT endpoint signs, global feasibility, and the physical root slopes."""
    assert H00 > 0 and H00 * H11 > H01**2
    assert F(0) < TAIL_SWITCH < ROOT_SWITCH < RADIUS
    slope = invert_hessian((-C0, -C1))
    assert slope == (F(3736, 223335), F(3632, 223335))
    assert two_step_piece(TAIL_SWITCH, 0) == two_step_piece(TAIL_SWITCH, 1)
    assert two_step_piece(ROOT_SWITCH, 1) == two_step_piece(ROOT_SWITCH, 2)
    runs = ((F(0), TAIL_SWITCH), (TAIL_SWITCH, ROOT_SWITCH), (ROOT_SWITCH, RADIUS))
    slopes = []
    for index, (left, right) in enumerate(runs):
        v_slope = (two_step_piece(right, index)[0] - two_step_piece(left, index)[0]) / (right - left)
        slopes.append(K - v_slope)
        if index:
            assert two_step_piece(left, index)[0] - v_slope * left > 0
        for x in (left, (left + right) / 2, right):
            v0, v1 = two_step_piece(x, index)
            root, tail = hard_rows(x)
            assert v0 <= root and WORST_BASELINE * v0 + v1 <= tail
            assert 0 <= v0 <= slope[0] * x and 0 <= v1 < F(1, 40)
            lambda_tail = -(H01 * v0 + H11 * v1 + C1 * x)
            lambda_root = -(H00 * v0 + H01 * v1 + C0 * x) - WORST_BASELINE * lambda_tail
            assert lambda_tail >= 0 and lambda_root >= 0
            assert lambda_root * (v0 - root) == 0
            assert lambda_tail * (WORST_BASELINE * v0 + v1 - tail) == 0
            if index > 0 and left < x < right:
                assert lambda_tail > 0
                assert (lambda_root > 0) == (index == 2)
            if x == RADIUS:
                assert (lambda_root, lambda_tail) == (F(29, 7500), F(1, 750))
            cost, peak_first, peak_terminal = true_values(x, v0, v1)
            base_cost = true_values(x, F(0), F(0))[0]
            assert cost - base_cost == H00 * v0**2 + 2 * H01 * v0 * v1 + H11 * v1**2 + 2 * x * (
                C0 * v0 + C1 * v1)
            assert peak_first <= RADIUS and peak_terminal <= RADIUS
            if index > 0:
                assert peak_terminal == RADIUS
            if index == 2:
                assert peak_first == RADIUS
    assert slopes[0] == F(70720, 44667) and 2 < slopes[1] < F(201, 100) and slopes[2] == F(8, 3)
    assert K - two_step_piece(RADIUS, 2)[0] / RADIUS == F(632, 399)
    print(f"Two-step hard-row switches: tail={TAIL_SWITCH}, root={ROOT_SWITCH}")
    print(f"Two-step feedback gain slopes: {', '.join(f'{float(gain):.9f}' for gain in slopes)}")


def correction_weight(depth):
    """Return the true terminal coefficient after a finite baseline evaluation."""
    return PB - (PB - 4) * BASELINE_MOMENT**depth


def root_only_plan(x, gains):
    """Build the projected root and its unconstrained but robustly feasible tail."""
    mean = x
    result = []
    for i, gain in enumerate(gains):
        correction = (K - gain) * mean
        if i == 0:
            correction = min(correction, hard_rows(x)[0])
        result.append(correction)
        mean = MEAN_BASELINE * mean + correction
    return result


def verify_uniform_prediction():
    """Verify uniform Riccati and feasibility inequalities and several exact path envelopes."""
    assert 3 * RADIUS - SHOCK < (1 + SHOCK) * 4
    assert WORST_BASELINE * RADIUS + SHOCK < RADIUS and hard_rows(RADIUS)[0] > 0
    min_weight = 4 + 256 * VARIANCE / (25 + 20 * VARIANCE)
    assert 2 * min_weight / (1 + VARIANCE * PB + min_weight) == MIN_LONG_GAIN
    assert stochastic_gain(F(4)) == FIRST_GAIN
    assert correction_weight(1) == F(108, 25) > min_weight
    assert stochastic_gain(correction_weight(1)) == F(1728, 1091)
    assert stochastic_gain(PB) == GREEDY_BIAS_GAIN
    first_mean_bound = (2 - MIN_LONG_GAIN) * RADIUS
    assert (K - MIN_LONG_GAIN) * first_mean_bound < F(1, 100)
    assert (K - FIRST_GAIN) * (2 - FIRST_GAIN) * first_mean_bound < F(1, 100)
    assert WORST_BASELINE * RADIUS + MIN_ACTUATION / 100 + SHOCK < RADIUS
    for horizon, depth, x in product(range(1, 9), range(4), (F(0), RADIUS / 2, RADIUS)):
        if (horizon, depth) == (2, 0):
            continue
        gains = riccati(horizon, correction_weight(depth), VARIANCE)[0]
        assert all(FIRST_GAIN <= gain <= GREEDY_BIAS_GAIN for gain in gains)
        if horizon > 1 or depth > 0:
            assert gains[0] >= MIN_LONG_GAIN
        lower = upper = x
        for correction in root_only_plan(x, gains):
            lower = min((2 - (1 + eta) * K) * lower + (1 + eta) * correction + shock
                        for eta, shock, _ in ORIGINAL_SCENARIOS)
            upper = max((2 - (1 + eta) * K) * upper + (1 + eta) * correction + shock
                        for eta, shock, _ in ORIGINAL_SCENARIOS)
            assert -RADIUS <= lower <= upper <= RADIUS


def verify_stationary_order_and_activity():
    """Verify uniform sign bounds, exact average contraction, and reachable binding states."""
    optimality_threshold = 2 * GREEDY_BIAS_GAIN - K  # Second zero of the reference advantage.
    post_cap = (RADIUS + SHOCK) / (MIN_ACTUATION * RADIUS)
    assert FIRST_GAIN < optimality_threshold < MIN_LONG_GAIN < F(70720, 44667)
    assert MIN_LONG_GAIN < post_cap < GREEDY_BIAS_GAIN < K
    assert (2 - F(8, 3))**2 + VARIANCE * F(8, 3)**2 == F(2, 3)
    a2 = (2 - FIRST_GAIN)**2 + VARIANCE * FIRST_GAIN**2
    assert a2 < F(2, 3)
    max_coeff = 2 - MIN_ACTUATION * FIRST_GAIN
    gate = (RADIUS - SHOCK) / max_coeff
    assert gate == F(1107, 850) < RADIUS
    m2 = VARIANCE / (1 - a2)
    m4 = (6 * a2 * VARIANCE * m2 + SHOCK**2 * VARIANCE) / (1 - max_coeff**2 * a2)
    metric = 1 + (1 + VARIANCE) * PB  # Curvature of the baseline Poisson advantage.
    favorable = metric * (K - FIRST_GAIN) * (optimality_threshold - FIRST_GAIN)
    unfavorable = metric * (K - GREEDY_BIAS_GAIN)**2
    reversal = favorable * VARIANCE - (favorable + unfavorable) * m4 / gate**2
    improvement = metric * (K - GREEDY_BIAS_GAIN) * (MIN_LONG_GAIN - optimality_threshold) * VARIANCE
    assert reversal == F(27125856708179227, 222770827026067570380)
    assert improvement == F(23129, 10906675260)
    print(f"Uncorrected one-step stationary reversal lower bound: {float(reversal):.12g}")
    print(f"Uniform improvement margin for N>=2 or m>=1: {float(improvement):.12g}")

    corrected_gain = stochastic_gain(correction_weight(1))
    assert RADIUS < SHOCK / (MIN_ACTUATION * corrected_gain - 1) == F(1091, 820)
    assert SHOCK / (MIN_ACTUATION * FIRST_GAIN - 1) == F(41, 28)
    assert SHOCK / (MIN_ACTUATION * GREEDY_BIAS_GAIN - 1) == F(845, 652)
    smallest_nominal_radius = SHOCK / (1 - WORST_BASELINE)
    assert smallest_nominal_radius == F(5, 4) and F(4) / K == F(5, 2)
    common_gate = (smallest_nominal_radius - SHOCK) / max_coeff
    assert common_gate == F(41, 34)
    common_tail = m4 / common_gate**2
    wide_reversal = favorable * VARIANCE - (favorable + unfavorable) * common_tail
    wide_improvement = metric * (K - GREEDY_BIAS_GAIN) * (corrected_gain - optimality_threshold) * (
        VARIANCE - common_tail)
    assert wide_reversal == F(36475856066323, 305584124864290220)
    assert wide_improvement == F(171138248923, 41753627881516720)
    assert (1 - WORST_BASELINE - MIN_ACTUATION * (K - FIRST_GAIN) * (2 - MIN_LONG_GAIN)) * F(4, 3) > SHOCK
    assert (F(4, 3) + SHOCK) / (MIN_ACTUATION * F(4, 3)) == F(19, 12) < GREEDY_BIAS_GAIN
    assert (4 * (1 + SHOCK) + SHOCK) / 3 == F(7, 4)
    print(f"All nominally feasible radii, one-step reversal margin: {float(wide_reversal):.12g}")
    print(f"All nominally feasible radii, one-step corrected improvement margin: {float(wide_improvement):.12g}")
    hit_counts = []
    for mode in ("one", "two", "corrected"):
        state = -RADIUS
        for steps in range(1, 201):
            x = abs(state)
            if mode == "two":
                piece = 0 if x <= TAIL_SWITCH else 1 if x <= ROOT_SWITCH else 2
                offset = two_step_piece(x, piece)[0]
            else:
                gain = corrected_gain if mode == "corrected" else FIRST_GAIN
                offset = min((K - gain) * x, hard_rows(x)[0])
            if state < 0:
                offset = -offset
            after = WORST_BASELINE * state + MIN_ACTUATION * offset + SHOCK
            assert state < after <= RADIUS
            state = after
            if state == RADIUS:
                hit_counts.append(steps)
                break
        assert state == RADIUS
    assert F(3, 8) + F(15, 8) / 3 == 1
    assert SHOCK**2 * (F(3, 8) / 3 + F(15, 8) / 5) == VARIANCE
    print(f"Upper worst paths reach the hard boundary after {hit_counts} steps.")


if __name__ == "__main__":
    verify_two_step_kkt()
    verify_uniform_prediction()
    verify_stationary_order_and_activity()
    print("Robust-state ordering verification passed.")
