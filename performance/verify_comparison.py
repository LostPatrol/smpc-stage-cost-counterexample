"""Verify signed stage-cost bounds and an actuator-constrained MPC example.

Floating-point iteration proposes a potential. The certificate uses rational
arithmetic for the whole continuous state interval, not a simulated average.
"""

from argparse import ArgumentParser
from bisect import bisect_right
from fractions import Fraction as F
from itertools import product


# Plant, cost, input and invariant-region data for the constrained benchmark.
A, A_NOISE, B_NOISE = F(1, 4), -F(63, 100), F(3, 25)
Q, INPUT_LIMIT = F(15, 16), F(1, 25)
NOISE_AMPLITUDE = F(1, 4)
RADIUS = F(9, 5)
TERMINAL_RADIUS = F(25, 12)

# Both independent noise coordinates have relative weights (1, 2, 1).
NOISE_WEIGHTS = ((-1, F(1, 4)), (0, F(1, 2)), (1, F(1, 4)))
SCENARIOS = tuple(
    (A + A_NOISE * eta, 1 + B_NOISE * eta, NOISE_AMPLITUDE * d, p * q)
    for (eta, p), (d, q) in product(NOISE_WEIGHTS, repeat=2)
)

# Exact rational resolution used to freeze the proposed potential values.
POTENTIAL_DENOMINATOR = 10**13
# A few backward images of the saturation kink improve the trial mesh.
KINK_DEPTH = 3
# The trial potential iteration terminates at this tolerance or iteration cap.
PROPOSAL_TOLERANCE, PROPOSAL_ITERATIONS = 1e-13, 100


def expectation(row, values):
    """Evaluate a finite kernel row or a signed row against a vector."""
    return sum(probability * value for probability, value in zip(row, values))


def verify_signed_bounds():
    """Check nesting, action bounds and finite-time comparison on exact kernels."""
    baseline = ((F(3, 4), F(1, 4)), (F(1, 4), F(3, 4)))
    candidate = ((F(1, 2), F(1, 2)), (F(1, 8), F(7, 8)))
    cost_b, cost_c = (F(1), F(3)), (F(9, 8), F(11, 4))
    mu_b, mu_c = (F(1, 2), F(1, 2)), (F(1, 5), F(4, 5))
    j_b, j_c = expectation(mu_b, cost_b), expectation(mu_c, cost_c)
    h_b = (F(-2), F(2))
    alpha_b = F(1, 2)
    distance = tuple(abs(candidate[i][0] - baseline[i][0]) for i in range(2))
    potential = (F(3, 2), F(-1, 2))
    residual = tuple(cost_b[i] + expectation(baseline[i], potential) - potential[i] for i in range(2))
    residual_lip = abs(residual[1] - residual[0])

    def advantage(values):
        """Compare one action held for one step, followed by the given potential."""
        return tuple(
            cost_c[i] - cost_b[i]
            + expectation(candidate[i], values) - expectation(baseline[i], values)
            for i in range(2)
        )

    exact = advantage(h_b)
    assert expectation(mu_c, exact) == j_c - j_b
    previous_lower, previous_upper = None, None
    for m in range(8):
        radius = residual_lip * alpha_b**m / (1 - alpha_b)
        score = advantage(potential)
        lower = tuple(score[i] - radius * distance[i] for i in range(2))
        upper = tuple(score[i] + radius * distance[i] for i in range(2))
        assert all(lower[i] <= exact[i] <= upper[i] for i in range(2))
        if previous_lower is not None:
            assert all(previous_lower[i] <= lower[i] <= upper[i] <= previous_upper[i] for i in range(2))
        previous_lower, previous_upper = lower, upper
        for _ in range(8):
            new_lower = tuple(expectation(row, lower) for row in candidate)
            new_upper = tuple(expectation(row, upper) for row in candidate)
            assert min(lower) <= min(new_lower) <= j_c - j_b <= max(new_upper) <= max(upper)
            lower, upper = new_lower, new_upper
        potential = tuple(cost_b[i] + expectation(baseline[i], potential) for i in range(2))
    assert min(lower) > 0

    # Use an open-loop sequence of different policies to verify the finite-time formula.
    proposed, reference = (F(1), F(0)), (F(1), F(0))
    gap = F(0)
    advantages = F(0)
    distances = []
    for is_candidate in (True, False, True, True, False):
        kernel, cost = (candidate, cost_c) if is_candidate else (baseline, cost_b)
        gap += expectation(proposed, cost) - expectation(reference, cost_b)
        if is_candidate:
            advantages += expectation(proposed, exact)
        distances.append(expectation(proposed, distance) if is_candidate else F(0))
        proposed = tuple(expectation(proposed, column) for column in zip(*kernel))
        reference = tuple(expectation(reference, column) for column in zip(*baseline))
    boundary = expectation(reference, h_b) - expectation(proposed, h_b)
    bound = abs(h_b[1] - h_b[0]) * sum(
        alpha_b**lag * value for lag, value in enumerate(reversed(distances))
    )
    assert gap == advantages + boundary and abs(boundary) <= bound
    print("Exact signed interval nesting and finite-time comparison: PASS", flush=True)


def verify_quadratic_special_cases():
    """Recover the released reversal and the sharp quadratic error law."""
    # The original multiplicative example admits a closed-form policy comparison.
    state_cost, plant, seed, variance = F(4, 5), F(2), F(4), F(1, 32)
    baseline = F(8, 5)

    def gain(weight):
        """Return the stochastic greedy gain for a scalar terminal weight."""
        return plant * weight / (1 + (1 + variance) * weight)

    def moment(gain_value):
        """Return the true squared closed-loop multiplier in expectation."""
        return (plant - gain_value)**2 + variance * gain_value**2

    def cost(gain_value):
        """Return the limit of the expected stage cost on the actual plant."""
        return variance * (state_cost + gain_value**2) / (1 - moment(gain_value))

    stochastic = gain(seed)
    value_of_baseline = (state_cost + baseline**2) / (1 - moment(baseline))
    assert value_of_baseline == F(84, 19) and gain(value_of_baseline) == F(1344, 845)
    assert 2 * (baseline - gain(value_of_baseline)) / (baseline - stochastic) == F(82, 169)
    assert cost(stochastic) - cost(baseline) == F(87, 467020)
    after_one = state_cost + baseline**2 + moment(baseline) * seed
    assert after_one == F(108, 25)
    for candidate in ((3 * baseline + stochastic) / 4, gain(after_one)):
        assert cost(candidate) < cost(baseline)
        assert max(abs(plant - (1 + eta) * candidate) for eta in (-F(1, 4), F(1, 4))) * 2 + F(1, 4) < 2

    # Additive uniform noise and a linear terminal perturbation attain the order.
    q, baseline, multiplier = F(23, 32), F(3, 8), F(3, 8)
    amplitude, linear_seed = F(1, 4), F(1, 4)
    stationary_variance = (amplitude**2 / 3) / (1 - multiplier**2)
    assert (q + baseline**2) * stationary_variance == amplitude**2 / 3
    for m, n in product(range(6), range(1, 7)):
        perturbation = linear_seed * multiplier**(m + n - 1)
        offset = -perturbation / 4
        mean = offset / (1 - multiplier)
        expected_cost = (q + baseline**2) * stationary_variance + q * mean**2 + (offset - baseline * mean)**2
        assert expected_cost - amplitude**2 / 3 == linear_seed**2 * multiplier**(2 * (m + n - 1)) / 8
        assert baseline + abs(offset) < F(1, 2)
        assert multiplier + abs(offset) + amplitude < 1
    print("Original reversal, certified corrections and sharp quadratic rate: PASS", flush=True)


class SaturatedLoop:
    """Represent the even-cost closed loop on the nonnegative half interval."""

    def __init__(self, gain):
        """Build affine pieces before taking the absolute value of the next state."""
        self.gain = gain
        self.kink = INPUT_LIMIT / gain
        assert 0 < self.kink < RADIUS
        self.pieces = (
            (F(0), self.kink, tuple((a - b * gain, d, p) for a, b, d, p in SCENARIOS)),
            (self.kink, RADIUS, tuple((a, d - b * INPUT_LIMIT, p) for a, b, d, p in SCENARIOS)),
        )

    def cost(self, x):
        """Evaluate the common quadratic stage cost under the clipped feedback."""
        magnitude = min(self.gain * x, INPUT_LIMIT)
        return Q * x * x + magnitude * magnitude

    def maps_at(self, x):
        """Return affine next-state maps on the piece containing x."""
        return self.pieces[int(x > self.kink)][2]

    def preimages(self, targets):
        """Find the interior preimages of absolute-state interpolation knots."""
        points = set()
        for lower, upper, maps in self.pieces:
            for slope, offset, _ in maps:
                if not slope:
                    continue
                for target in targets:
                    for signed in (-target, target):
                        x = (signed - offset) / slope
                        if lower < x < upper:
                            points.add(x)
        return points

    def verify_domain(self):
        """Verify invariance, contraction and recurrent active input bounds."""
        assert all(
            abs(slope * x + offset) <= RADIUS and abs(slope) <= F(22, 25)
            for left, right, maps in self.pieces
            for slope, offset, _ in maps for x in (left, right)
        )
        # The repeated event eta=-1,d=+1/4 drives every initial state to saturation.
        a, b = A - A_NOISE, 1 - B_NOISE
        fixed_point = (NOISE_AMPLITUDE - b * INPUT_LIMIT) / (1 - a)
        repeat_count = 10
        assert self.kink < fixed_point <= RADIUS
        assert fixed_point - (F(22, 25)**repeat_count) * (fixed_point + RADIUS) > self.kink
        return F(1, 16)**repeat_count


def propose_potential(loop, intervals):
    """Use interpolation and relative iteration to propose a scalar potential."""
    mesh = {RADIUS * i / intervals for i in range(intervals + 1)} | {loop.kink}
    front = {loop.kink}
    for _ in range(KINK_DEPTH):
        front = loop.preimages(front) - mesh
        mesh.update(front)
    exact_grid = sorted(mesh)
    grid = list(map(float, exact_grid))
    transitions = []
    for x in exact_grid:
        row = []
        for slope, offset, probability in loop.maps_at(x):
            y = float(abs(slope * x + offset))
            left = min(bisect_right(grid, y) - 1, len(grid) - 2)
            right_share = (y - grid[left]) / (grid[left + 1] - grid[left])
            row.append((left, float(probability) * (1 - right_share), float(probability) * right_share))
        transitions.append(row)
    stage = [float(loop.cost(x)) for x in exact_grid]
    h = [x * x for x in grid]
    for _ in range(PROPOSAL_ITERATIONS):
        new = [cost + sum(a * h[i] + b * h[i + 1] for i, a, b in row) for cost, row in zip(stage, transitions)]
        center = new[0]
        new = [value - center for value in new]
        change = max(abs(x - y) for x, y in zip(h, new))
        h = new
        if change < PROPOSAL_TOLERANCE:
            break
    frozen = [F(round(value * POTENTIAL_DENOMINATOR), POTENTIAL_DENOMINATOR) for value in h]
    return exact_grid, frozen


def verify_drift(loop, grid, h):
    """Bound the exact cost-plus-drift across all affine partition cells."""
    slopes = [(right - left) / (y - x) for x, y, left, right in zip(grid, grid[1:], h, h[1:])]

    def interpolate(x):
        """Evaluate the frozen piecewise-linear potential in exact arithmetic."""
        index = min(bisect_right(grid, x) - 1, len(grid) - 2)
        return h[index] + slopes[index] * (x - grid[index])

    # These are all breakpoints of the residual, including folds at zero.
    partition = sorted(set(grid) | {loop.kink} | loop.preimages(grid))
    previous_x, previous_value = None, None
    lower, upper = None, None
    for x in partition:
        value = loop.cost(x) + sum(
            p * interpolate(abs(slope * x + offset)) for slope, offset, p in loop.maps_at(x)
        ) - interpolate(x)
        if lower is None:
            lower = upper = value
        else:
            # For a positive quadratic, the exact graph lies below its chord
            # and at most quadratic_coefficient * cell_width**2 / 4 below it.
            quadratic = Q + (loop.gain**2 if x <= loop.kink else 0)
            edge_min = min(value, previous_value) - quadratic * (x - previous_x)**2 / 4
            lower, upper = min(lower, edge_min), max(upper, value)
        previous_x, previous_value = x, value
    return lower, upper


def outward(interval, places=12):
    """Print a decimal enclosure rounded outward from the exact fractions."""
    scale = 10**places
    low, high = interval
    low_scaled, high_scaled = low * scale, high * scale
    lo = low_scaled.numerator // low_scaled.denominator
    hi = -(-high_scaled.numerator // high_scaled.denominator)

    def decimal(integer):
        """Insert a visible sign and decimal point without using a float."""
        whole, fraction = divmod(abs(integer), scale)
        return f"{'-' if integer < 0 else '+'}{whole}.{fraction:0{places}d}"

    return f"[{decimal(lo)}, {decimal(hi)}]"


def verify_constrained_mpc(intervals):
    """Certify and return the exact cost-gap intervals of the two candidates."""
    nominal_gain = A / 2
    cross = sum(a * b * probability for a, b, _, probability in SCENARIOS)
    control_weight = 1 + sum(b * b * probability for _, b, _, probability in SCENARIOS)
    stochastic_gain = cross / control_weight
    # A quarter step along the nominal-to-SMPC policy segment is a trial gain.
    adapted_gain = (3 * nominal_gain + stochastic_gain) / 4
    assert nominal_gain == F(1, 8) and stochastic_gain == F(1061, 10036)
    # The shared terminal penalty is x², with k_f=0 and X_f its sublevel set.
    assert Q + A * A == 1
    assert max(abs(a) * TERMINAL_RADIUS + abs(d) for a, _, d, _ in SCENARIOS) == TERMINAL_RADIUS
    assert RADIUS < TERMINAL_RADIUS
    intervals_by_name = {}
    for name, gain in (
        ("nominal", nominal_gain), ("stochastic", stochastic_gain), ("adapted", adapted_gain)
    ):
        loop = SaturatedLoop(gain)
        assert loop.verify_domain() > 0
        grid, potential = propose_potential(loop, intervals)
        intervals_by_name[name] = verify_drift(loop, grid, potential)
        print(f"{name:10s} gain={gain}, mesh={len(grid)}, J in {outward(intervals_by_name[name])}", flush=True)
    baseline_lower, baseline_upper = intervals_by_name["nominal"]
    gaps_by_name = {}
    for name, expected_sign in (("stochastic", 1), ("adapted", -1)):
        lower, upper = intervals_by_name[name]
        gap = lower - baseline_upper, upper - baseline_lower
        gaps_by_name[name] = gap
        print(f"{name:10s} versus nominal: {outward(gap)}", flush=True)
        assert gap[0] > 0 if expected_sign > 0 else gap[1] < 0
    print("Actuator-saturated MPC comparison and improvement: PASS", flush=True)
    return gaps_by_name


def main():
    """Run both the exact finite-kernel and continuous-state verifiers."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", type=int, default=1800, help="Uniform part of the trial mesh.")
    args = parser.parse_args()
    verify_signed_bounds()
    verify_quadratic_special_cases()
    verify_constrained_mpc(args.intervals)


if __name__ == "__main__":
    main()
