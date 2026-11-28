"""Verify the global clipping certificate and saturated all-horizon example in exact arithmetic."""

from fractions import Fraction as F
from itertools import product


A = F(1, 10)  # Open-loop slope.
K = F(21, 400)  # Fixed feedback coefficient inside the prediction parameterization.
U = F(1, 40)  # Physical input magnitude.
X = F(6, 5)  # Terminal and robust state magnitude.
OUTER = CENTRAL = F(1, 2)  # Probabilities of the two disturbance bands.
Q_MIN, Q_MAX = F(7, 10), F(99, 100)  # Stage state weight interval.
S_MAX = A * X + U  # Maximum pre-disturbance state magnitude.
MARGIN = F(11, 1000)  # Uniform free-coordinate physical slack.
GRADIENT = F(1, 50)  # Uniform absolute free-coordinate derivative bound.
SMALL_OFFSET = F(3, 1000)  # Upper bound on each optimal tail parameter.
LINEAR_TAIL = F(1, 5000)  # Upper bound on the half-linear continuation coefficient.
PLATEAU = F(9, 10)  # Minimum half-width of the flat-density interval.
DENSITY_MIN, DENSITY_MAX = F(49, 100), F(51, 100)  # Admissible flat-density range.
ATOMS = ((-F(1), F(1, 4)), (-F(1, 20), F(1, 8)), (F(0), F(1, 4)),
         (F(1, 20), F(1, 8)), (F(1), F(1, 4)))  # True noise with unit outer shocks.


def clip(value):
    """Project a scalar onto the physical input interval."""
    return min(U, max(-U, value))


def propagation(gain):
    """Return the second-moment coefficient of the pre-disturbance state."""
    return OUTER * A**2 + CENTRAL * (A - gain)**2


def root_gain(weight):
    """Return the first-input gain for a quadratic continuation in the pre-noise state."""
    return A * weight / (1 + weight)


def mixed_step(q, mean_weight, variance_weight):
    """Advance one backward step of the optimal frozen-mode mean and variance problem."""
    mean = q + A**2 * mean_weight * (1 + OUTER * variance_weight) / (
        1 + OUTER * variance_weight + CENTRAL * mean_weight)
    variance = q + CENTRAL * K**2 + propagation(K) * variance_weight
    return mean, variance


def weights(q, horizon, terminal):
    """Return all mixed-mode continuation weights from the terminal back to the root."""
    result = [(terminal, terminal)]
    for _ in range(horizon - 1):
        result.append(mixed_step(q, *result[-1]))
    return result


def nominal_gain(q, horizon):
    """Optimize the deterministic post-root plan and return the nominal root gain."""
    weight = F(1)
    for _ in range(horizon - 1):
        weight = q + A**2 * weight / (1 + weight)
    return root_gain(weight)


def reference_plan(q, horizon, terminal, x):
    """Construct a feasible clipped root action and the optimal deterministic tail offsets."""
    continuation = weights(q, horizon, terminal)
    root = -clip(root_gain(continuation[-1][0]) * x)
    mean = A * x + root
    offsets = []
    for mean_weight, variance_weight in reversed(continuation[:-1]):
        gain = A * mean_weight / (1 + OUTER * variance_weight + CENTRAL * mean_weight)
        offsets.append((K - gain) * mean)
        mean *= A - CENTRAL * gain
    return root, offsets


def compare_on_tree(q, terminal, x, root, offsets, other_root, other_offsets):
    """Compute objective gap and coupled input energy over the actual clipped scenario tree."""
    tree = [(F(1), x, x)]
    gap = energy = F(0)
    for i in range(len(offsets) + 1):
        successors = []
        for probability, ref, other in tree:
            control = clip(offsets[i - 1] - K * ref) if i else root
            alternate = clip(other_offsets[i - 1] - K * other) if i else other_root
            gap += probability * (q * (other**2 - ref**2) + alternate**2 - control**2)
            energy += probability * (alternate - control + K * (other - ref))**2
            for noise, mass in ATOMS:
                successors.append((probability * mass, A * ref + control + noise,
                                   A * other + alternate + noise))
        tree = successors
    gap += terminal * sum(probability * (other**2 - ref**2) for probability, ref, other in tree)
    return gap, energy


def verify_coefficients():
    """Check the horizon-independent inequalities used for feasibility and optimality."""
    high_min = F(9, 10) - S_MAX  # Minimum outer-band state magnitude.
    low_max = F(1, 20) + S_MAX  # Maximum central-band state magnitude.
    assert S_MAX == F(29, 200) and S_MAX + 1 < X
    assert U + K * X < 1 and K < A
    assert Q_MAX + CENTRAL * K**2 + propagation(K) < 1 and Q_MAX + A**2 == 1
    assert F(7, 200) <= A * Q_MIN / 2 and A / (1 + Q_MIN) < F(3, 50)
    assert max(K - F(7, 200), F(3, 50) - K) * S_MAX < SMALL_OFFSET
    assert U - K * low_max - SMALL_OFFSET > MARGIN
    assert K * high_min - SMALL_OFFSET > U
    assert root_gain(Q_MIN) * high_min > U and root_gain(F(1)) * low_max < U
    assert CENTRAL * (K + abs(A - K)) * SMALL_OFFSET / (1 - A) < LINEAR_TAIL
    assert -U + Q_MIN * (A * high_min - U) - LINEAR_TAIL > 0
    assert 2 * (2 * SMALL_OFFSET + (K - Q_MIN * (A - K)) * low_max + LINEAR_TAIL) < GRADIENT
    energy_gain = 1 / (1 - (A - K))  # Horizon-independent state-to-correction norm bound.
    assert 1 / (1 + K**2 / Q_MIN) > F(99, 100)
    assert GRADIENT * (1 + K * energy_gain)**2 / (4 * MARGIN) < F(3, 5)
    assert Q_MAX + CENTRAL * root_gain(F(1))**2 + propagation(F(1, 25)) < 1
    for q, terminal, x in product((Q_MIN, Q_MAX), (Q_MIN, F(1)), (-X, F(0), F(3, 10), X)):
        if terminal < q:
            continue
        root, (offset,) = reference_plan(q, 2, terminal, x)
        tail_derivative = root_derivative = F(0)
        for noise, probability in ATOMS:
            state = A * x + root + noise
            free = abs(noise) <= F(1, 20)
            control = clip(offset - K * state)
            tail_gradient = 2 * (control + terminal * (A * state + control))
            tail_derivative += probability * free * tail_gradient
            root_derivative += probability * (2 * q * state + 2 * A * terminal * (
                A * state + control) - K * free * tail_gradient)
            if free:
                assert abs(control) <= U - MARGIN and abs(tail_gradient) <= GRADIENT
            else:
                assert abs(control) == U and control * tail_gradient < 0
        root_derivative += 2 * root
        assert tail_derivative == 0
        assert all(root_derivative * (alternate - root) >= 0 for alternate in (-U, U))

    # Compare fixed references with competitors that can change their active branches.
    for horizon, q, x in product((2, 3), (Q_MIN, Q_MAX), (-X, F(3, 10), X)):
        root, offsets = reference_plan(q, horizon, F(1), x)
        for other_root in (-U, root, U):
            for other in product((-F(1), -F(1, 60), F(0), F(1, 60), F(1)), repeat=horizon - 1):
                gap, energy = compare_on_tree(q, F(1), x, root, offsets, other_root, other)
                assert gap >= F(39, 100) * energy


def stationary(q, gain, moments):
    """Return stationary squared pre-noise state and the limiting expected stage cost."""
    central_variance, outer_variance, outer_after_input_variance = moments
    variance = ((A - gain)**2 * central_variance + outer_after_input_variance) / (
        1 - propagation(gain))
    cost = ((q + CENTRAL * gain**2) * variance + q * (central_variance + outer_variance)
            + gain**2 * central_variance + OUTER * U**2)
    return variance, cost


def performance_gap(q, horizon, depth, moments):
    """Compare the exact stochastic and nominal root feedbacks via both stationary identities."""
    base = nominal_gain(q, horizon)
    bias = (q + CENTRAL * base**2) / (1 - propagation(base))
    terminal = bias + (1 - bias) * propagation(base)**depth
    candidate = root_gain(weights(q, horizon, terminal)[-1][0])
    candidate_variance, candidate_cost = stationary(q, candidate, moments)
    _, base_cost = stationary(q, base, moments)
    gap = candidate_cost - base_cost
    assert gap == ((1 + bias) * (candidate - base) * (candidate + base - 2 * root_gain(bias))
                   * (CENTRAL * candidate_variance + moments[0]))
    return gap


def verify_ordering():
    """Verify the invariant intervals, exact orderings, and two-step sign threshold."""
    atom_moments = F(1, 1600), F(1, 2), OUTER * (A - U)**2
    lower_h = F(9, 10)  # Inner endpoint of each outer uniform interval.
    outer_mean = (1 + lower_h) / 2
    outer_square = (1 + lower_h + lower_h**2) / 3
    continuous_moments = (F(1, 2400), OUTER * outer_square,
                          OUTER * (A**2 * outer_square - 2 * A * U * outer_mean + U**2))
    lower, upper = F(7055, 10000), F(7057, 10000)  # Common mixed mean/baseline bias bounds.
    box_top = F(708, 1000)  # Upper endpoint of the invariant mixed-weight interval.
    base_lower, base_upper = F(41, 1000), F(42, 1000)
    assert base_lower < root_gain(Q_MIN) < root_gain(F(705, 1000)) < base_upper
    assert (Q_MIN + CENTRAL * base_lower**2) / (1 - propagation(base_upper)) > lower
    assert (Q_MIN + CENTRAL * base_upper**2) / (1 - propagation(base_lower)) < upper
    assert Q_MIN + A**2 * F(705, 1000) / (1 + F(705, 1000)) < F(7042, 10000)
    assert max(mixed_step(Q_MIN, F(1), F(1))) < box_top
    assert lower < mixed_step(Q_MIN, Q_MIN, Q_MIN)[0]
    assert mixed_step(Q_MIN, box_top, box_top)[0] < upper
    assert mixed_step(Q_MIN, box_top, box_top)[1] < box_top
    for gain in (base_lower, F(1, 20)):
        assert Q_MIN + CENTRAL * gain**2 + propagation(gain) < box_top

    for moments in (atom_moments, continuous_moments):
        assert performance_gap(Q_MIN, 1, 0, moments) == 0
        assert performance_gap(Q_MIN, 2, 0, moments) > 0
        for horizon in range(3, 11):
            assert performance_gap(Q_MIN, horizon, 0, moments) < 0
        for horizon, depth in product(range(1, 11), (1, 2, 5)):
            assert performance_gap(Q_MIN, horizon, depth, moments) < 0
        assert performance_gap(Q_MAX, 2, 0, moments) < 0

    threshold_lo, threshold_hi = F("0.79786579689"), F("0.79786579691")
    assert performance_gap(threshold_lo, 2, 0, atom_moments) > 0
    assert performance_gap(threshold_hi, 2, 0, atom_moments) < 0
    reversal = performance_gap(Q_MIN, 2, 0, atom_moments)
    assert reversal == F(3828451, 285426637029841200)
    print("Strict global optimality coefficient > 39/100")
    print(f"Uncorrected two-step excess (atomic law): {reversal} ({float(reversal):.12g})")
    print(f"Uncorrected two-step excess (continuous law): {float(performance_gap(Q_MIN, 2, 0, continuous_moments)):.12g}")
    print(f"One-evaluation two-step gap (atomic law): {performance_gap(Q_MIN, 2, 1, atom_moments)}")
    print(f"Uncorrected two-step gap at q=99/100: {performance_gap(Q_MAX, 2, 0, atom_moments)}")
    print(f"Unique crossing bracket: ({float(threshold_lo):.11f}, {float(threshold_hi):.11f})")


def flat_cost(q, p, post_state, offset, gain, density, plateau):
    """Integrate the clipped quadratic on a density plateau with symmetric outer atoms."""
    low, high = post_state - plateau, post_state + plateau
    cuts = [low]
    cuts.extend(cut for cut in ((offset - U) / gain, (offset + U) / gain) if low < cut < high)
    cuts.append(high)
    integral = F(0)
    for left, right in zip(cuts, cuts[1:]):
        raw_action = offset - gain * (left + right) / 2
        if abs(raw_action) < U:
            slope, intercept = -gain, offset
        else:
            slope, intercept = F(0), clip(raw_action)
        quadratic = q + slope**2 + p * (A + slope)**2
        linear = 2 * intercept * (slope + p * (A + slope))
        constant = (1 + p) * intercept**2
        integral += (quadratic * (right**3 - left**3) / 3
                     + linear * (right**2 - left**2) / 2 + constant * (right - left))
    outer_mass = (1 - 2 * plateau * density) / 2
    atom_cost = F(0)
    for state in (post_state - 1, post_state + 1):
        control = clip(offset - gain * state)
        atom_cost += q * state**2 + control**2 + p * (A * state + control)**2
    return density * integral + outer_mass * atom_cost


def flat_performance_gap(q, horizon, depth, density, plateau):
    """Compare all-horizon exact gains under a law with continuous switching density."""
    theta = A**2 - 2 * A * U * density
    optimal_p = q / (1 - theta)
    optimal_gain = root_gain(optimal_p)
    base = nominal_gain(q, horizon)
    candidate_p = optimal_p + (1 - optimal_p) * theta**(horizon + depth - 1)
    candidate = root_gain(candidate_p)
    prefactor = 2 * density * (1 + optimal_p) * U**3 / (3 * optimal_gain)
    advantage = flat_cost(q, optimal_p, F(0), F(0), candidate, density, plateau) - flat_cost(
        q, optimal_p, F(0), F(0), base, density, plateau)
    assert advantage == prefactor * ((optimal_gain / candidate - 1)**2 - (optimal_gain / base - 1)**2)
    candidate_loss = flat_cost(q, optimal_p, F(0), F(0), candidate, density, plateau) - flat_cost(
        q, optimal_p, F(0), F(0), optimal_gain, density, plateau)
    assert candidate_loss == prefactor * (optimal_gain / candidate - 1)**2
    return advantage


def verify_flat_density():
    """Check exact clipped integrals, global tail solution, and signs without support gaps."""
    offset_cutoff = K * (PLATEAU - S_MAX) - U
    assert max(abs(K - root_gain(p)) for p in (Q_MIN, F(1))) * (1 + S_MAX) < offset_cutoff
    assert U / min(K, root_gain(Q_MIN)) + S_MAX < PLATEAU
    laws = ((F(1, 2), F(1)), (DENSITY_MIN, PLATEAU), (DENSITY_MAX, PLATEAU))
    for density, plateau in laws:
        theta = A**2 - 2 * A * U * density
        optimal_p = Q_MIN / (1 - theta)
        assert 0 < theta < 1 and Q_MAX + theta < 1
        assert F(7052, 10000) < optimal_p < F(7054, 10000)
        assert (1 - optimal_p) * theta**2 < F(2, 100000)
        for q, post_state in product((Q_MIN, Q_MAX), (-S_MAX, F(1, 30), S_MAX)):
            for p in (q, F(1)):
                reference = flat_cost(q, p, post_state, F(0), K, density, plateau)
                for offset in (-F(1), -F(1, 50), -offset_cutoff, -F(1, 1000),
                               F(1, 1000), offset_cutoff, F(1, 50), F(1)):
                    assert flat_cost(q, p, post_state, offset, K, density, plateau) > reference
                for gain in (K, root_gain(q), root_gain(F(1))):
                    zero_state = flat_cost(q, p, F(0), F(0), gain, density, plateau)
                    actual = flat_cost(q, p, post_state, F(0), gain, density, plateau)
                    assert actual - zero_state == (q + theta * p) * post_state**2
        assert flat_performance_gap(Q_MIN, 1, 0, density, plateau) == 0
        assert flat_performance_gap(Q_MIN, 2, 0, density, plateau) > 0
        assert flat_performance_gap(Q_MAX, 2, 0, density, plateau) < 0
        for horizon in range(3, 11):
            assert flat_performance_gap(Q_MIN, horizon, 0, density, plateau) < 0
        for horizon, depth in product(range(1, 11), (1, 2, 5)):
            assert flat_performance_gap(Q_MIN, horizon, depth, density, plateau) < 0

    density, plateau = laws[0]
    reversal = flat_performance_gap(Q_MIN, 2, 0, density, plateau)
    corrected = flat_performance_gap(Q_MIN, 2, 1, density, plateau)
    assert reversal == F(21491, 30341904737904)
    assert corrected == -F(59952823, 4824645401777777136)
    threshold_lo, threshold_hi = F("0.82683513440"), F("0.82683513442")
    assert flat_performance_gap(threshold_lo, 2, 0, density, plateau) > 0
    assert flat_performance_gap(threshold_hi, 2, 0, density, plateau) < 0
    print(f"Uniform-noise two-step excess: {reversal} ({float(reversal):.12g})")
    print(f"Uniform-noise one-evaluation two-step gap: {corrected}")
    print(f"Uniform-noise crossing bracket: ({float(threshold_lo):.11f}, {float(threshold_hi):.11f})")


if __name__ == "__main__":
    verify_coefficients()
    verify_ordering()
    verify_flat_density()
    print("Active clipping verification passed.")
