"""Check the horizon-uniform non-flat density certificate in exact arithmetic."""

from fractions import Fraction as F
from itertools import product

from verify_active_clipping import A, K, Q_MAX, Q_MIN, S_MAX, U, clip, root_gain


MIN_GAIN = root_gain(Q_MIN)  # Minimum smoothing gain for either prediction or evaluation.
OFFSET_BOX = F(1, 100)  # Local box containing all global optimum tail parameters.
MAX_CDF_ERROR = F(1, 100)  # CDF distance allowed for global uniqueness and phase limits.
MAX_DENSITY_ERROR = F(1, 10)  # Essential density error allowed by the certificate.
SIGN_CDF_ERROR = F(1, 100000)  # More restrictive distance for the all-horizon sign classification.
MAX_STATE = 1 + S_MAX  # Maximum state magnitude in the post-root prediction.
THETA = A**2 - A * U  # Uniform-law quadratic Bellman propagation coefficient.
MIN_TAIL_WEIGHT = A * Q_MIN * U / K**2  # Uniform quadratic tail curvature.


def verify_uniform_constants():
    """Check the bounds on state variation, conditional derivatives, and strong convexity."""
    gap_in_gain = K - MIN_GAIN
    assert gap_in_gain >= F(1, 20) - MIN_GAIN
    assert all(abs(p * A - (1 + p) * gain) < F(1, 50)
               for p, gain in product((Q_MIN, F(1)), (MIN_GAIN, K)))
    assert 2 * (U + S_MAX) == F(17, 50)
    assert 4 * A**2 + K * F(19, 25) < F(2, 25)
    assert 2 * (1 + K**2) + 2 * (1 + A**2) < F(21, 5)
    switch_gradient = 4 * OFFSET_BOX + (U + OFFSET_BOX) / (25 * MIN_GAIN)
    assert switch_gradient == F(37, 500)
    assert 2 * switch_gradient * (1 + K**2) / MIN_GAIN < F(15, 4)
    plateau = K * (1 - S_MAX) - U  # Offset margin giving two switches inside any uniform translate.
    assert OFFSET_BOX < plateau and Q_MAX + THETA < 1
    future = F(4, 45) * MAX_CDF_ERROR
    tail_error_scale = F(19, 25) + F(4, 45)
    assert tail_error_scale * MAX_CDF_ERROR < 2 * MIN_TAIL_WEIGHT * OFFSET_BOX
    assert tail_error_scale / (2 * MIN_TAIL_WEIGHT) < F(7, 10)
    assert 2 * (1 + Q_MIN) * (plateau - gap_in_gain * MAX_STATE) > future
    assert A * MAX_STATE + U < S_MAX and K * F(4, 5) - OFFSET_BOX > U
    assert (F(2, 5) * (1 - F(4, 5) - S_MAX)) == F(11, 500)
    path_gain = 1 / (1 - A)  # Norm of the common-noise state sensitivity across the whole horizon.
    grad_lip = F(42, 5) * MAX_CDF_ERROR + F(15, 4) * MAX_DENSITY_ERROR
    remainder = grad_lip * (1 + path_gain**2) / 2
    remainder += F(2, 25) * MAX_CDF_ERROR * F(3, 5) / MIN_GAIN * path_gain * (1 + K * path_gain)**2
    assert remainder < F("0.528")
    assert min(Q_MIN, MIN_TAIL_WEIGHT) - remainder > F(1, 10)
    assert F(4, 45) / (2 * (1 + Q_MIN)) < F(2, 75)
    max_action_shift = F(2, 75) * MAX_CDF_ERROR
    assert (U + max_action_shift) / MIN_GAIN < F(5, 8)
    assert F(4, 5) * MIN_GAIN > U + max_action_shift
    print(f"All-depth quadratic remainder margin: > 0.1 ({float(MIN_TAIL_WEIGHT - remainder):.9f})")


def tail_value_gradient(q, p, state, offset, tilt):
    """Integrate a clipped tail and its gradients under density 1/2 + tilt*(w^2-1/3)."""
    cuts = [-F(1)]
    cuts.extend(cut for cut in ((offset - U) / K - state, (offset + U) / K - state)
                if -1 < cut < 1)
    cuts.append(F(1))
    value = grad_state = grad_offset = F(0)
    for low, high in zip(cuts, cuts[1:]):
        free = abs(offset - K * (state + (low + high) / 2)) < U
        input_intercept = offset - K * state if free else clip(offset - K * (state + (low + high) / 2))
        input_slope = -K if free else F(0)
        post_intercept, post_slope = A * state + input_intercept, A + input_slope
        mass, mean, second = (
            ((F(1, 2) - tilt / 3) * (high**(j + 1) - low**(j + 1)) / (j + 1)
             + tilt * (high**(j + 3) - low**(j + 3)) / (j + 3))
            for j in range(3)
        )
        value += (q * (state**2 * mass + 2 * state * mean + second)
                  + input_intercept**2 * mass + 2 * input_intercept * input_slope * mean + input_slope**2 * second
                  + p * (post_intercept**2 * mass + 2 * post_intercept * post_slope * mean + post_slope**2 * second))
        input_mean = input_intercept * mass + input_slope * mean
        post_mean = post_intercept * mass + post_slope * mean
        action_gradient = 2 * (input_mean + p * post_mean) * free
        grad_state += 2 * q * (state * mass + mean) + 2 * p * A * post_mean - K * action_gradient
        grad_offset += action_gradient
    return value, grad_state, grad_offset


def root_gradient_bounds(x, u, tilt):
    """Bracket the two-step root gradient using certified bisection for the tail optimizer."""
    state = A * x + u
    lo, hi = -OFFSET_BOX, OFFSET_BOX
    assert tail_value_gradient(Q_MIN, F(1), state, lo, tilt)[2] < 0
    assert tail_value_gradient(Q_MIN, F(1), state, hi, tilt)[2] > 0
    for _ in range(44):
        mid = (lo + hi) / 2
        derivative = tail_value_gradient(Q_MIN, F(1), state, mid, tilt)[2]
        if derivative < 0:
            lo = mid
        else:
            hi = mid
    _, derivative, _ = tail_value_gradient(Q_MIN, F(1), state, (lo + hi) / 2, tilt)
    # The cross-derivative bound from the perturbation remainder is strictly below one.
    error = (hi - lo) / 2
    return 2 * u + derivative - error, 2 * u + derivative + error


def verify_polynomial_density():
    """Independently check exact clipped integrals and a genuine first-order optimizer change."""
    points = tuple(product((-S_MAX, F(1, 30), S_MAX), (-OFFSET_BOX, F(0), OFFSET_BOX)))
    for q, tilt in product((Q_MIN, Q_MAX), (-F(7, 100), F(7, 100))):
        cdf_bound = abs(tilt) / 7  # 2/(9*sqrt(3)) is below 1/7.
        assert cdf_bound <= MAX_CDF_ERROR and 2 * abs(tilt) / 3 <= MAX_DENSITY_ERROR
        q_values = {}
        for state, offset in points:
            actual = tail_value_gradient(q, F(1), state, offset, tilt)
            uniform = tail_value_gradient(q, F(1), state, offset, F(0))
            assert abs(actual[1] - uniform[1]) <= F(2, 25) * cdf_bound
            assert abs(actual[2] - uniform[2]) <= F(19, 25) * cdf_bound
            assert uniform[1] == 2 * (q + THETA) * state
            assert uniform[2] == 2 * A * U / K**2 * offset
            q_values[state, offset] = actual
        for (s, v), (t, w) in product(points, repeat=2):
            base, ds, dv = q_values[s, v]
            assert q_values[t, w][0] - base - ds * (t - s) - dv * (w - v) >= F(1, 10) * (
                (t - s)**2 + (w - v)**2)

    x = F(3, 10)  # Interior root state used for verifying sharpness.
    p = Q_MIN + THETA
    flat_input = -root_gain(p) * x
    state = A * x + flat_input
    threshold = U / K
    tail_curvature_shift = K**2 + (A - K)**2 - A**2
    tilt_derivative = (-F(8, 3) * tail_curvature_shift * state * threshold**3
                       - 4 * A * U * state * (threshold**2 - F(1, 3) + state**2 / 3))
    assert tilt_derivative > 0
    integrated_shift = (tail_value_gradient(Q_MIN, F(1), state, F(0), F(1, 10))[1]
                        - tail_value_gradient(Q_MIN, F(1), state, F(0), F(0))[1]) * 10
    assert integrated_shift == tilt_derivative
    root_shift_rate = -tilt_derivative / (2 * (1 + p))
    tilt = F(1, 100)  # Finite polynomial perturbation with certified root bracket.
    predicted_shift = tilt * root_shift_rate
    lower = flat_input + F(21, 20) * predicted_shift
    upper = flat_input + F(19, 20) * predicted_shift
    assert -U < lower < upper < flat_input
    assert root_gradient_bounds(x, lower, tilt)[1] < 0
    assert root_gradient_bounds(x, upper, tilt)[0] > 0
    print(f"Nonzero exact first-action derivative: {float(root_shift_rate):.12g}")
    print(f"Polynomial-law root shift at tilt=0.01: ({float(lower-flat_input):.12g}, {float(upper-flat_input):.12g})")


def verify_all_depth_signs():
    """Check analytic inequalities that imply signs for every prediction and correction depth."""
    optimal_p = Q_MIN / (1 - THETA)
    optimal_gain = root_gain(optimal_p)
    loss_factor = (1 + optimal_p) * U**3 / (3 * optimal_gain)
    closest_base_p = F("0.705")  # Highest (closest to optimal) nominal coefficient for N>=2.
    largest_p_after_two = optimal_p + (1 - optimal_p) * THETA**2

    def effective_loss(weight):
        """Return the uniform-law loss above the exact average-cost optimum."""
        return loss_factor * (optimal_gain / root_gain(weight) - 1)**2

    # The loss is monotone for p below p_star, and after two effective steps the
    # candidate lies on the other side with less than 1/14 of the reciprocal distance.
    assert optimal_p - closest_base_p > F("0.00028")
    assert largest_p_after_two - optimal_p < F("0.00002")
    assert (largest_p_after_two - optimal_p) / (optimal_p - closest_base_p) < F(1, 14)
    assert root_gain(largest_p_after_two) - optimal_gain < F(7, 10**7)
    assert Q_MIN + A**2 * Q_MIN / (1 + Q_MIN) > F("0.7041")
    assert optimal_gain - root_gain(F("0.7041")) < F(50, 10**6)
    min_base_loss = effective_loss(closest_base_p)
    uncorrected_candidate_weight = Q_MIN + THETA  # Two-step stochastic predictor with no correction.
    uncorrected_candidate_loss = effective_loss(uncorrected_candidate_weight)
    one_step_base_loss = effective_loss(F(1))
    candidate_offset = F(2, 75) * SIGN_CDF_ERROR

    def rank_error(delta_opt, delta_base):
        """Return the certificate error at specified differences in reference gains."""
        return (candidate_offset * delta_opt + 5 * candidate_offset**2
                + SIGN_CDF_ERROR / 90 * (candidate_offset + F(5, 8) * delta_base))

    improve = ((F(4, 5) - F(6, 5 * 196)) * min_base_loss
               - rank_error(F(7, 10**7), F(51, 10**6)))
    assert improve > F("0.0000000000057")
    assert root_gain(uncorrected_candidate_weight) - optimal_gain < F("0.00008")
    assert root_gain(uncorrected_candidate_weight) - root_gain(closest_base_p) < F("0.00009")
    reversal = (F(4, 5) * uncorrected_candidate_loss - F(6, 5) * min_base_loss
                - rank_error(F("0.00008"), F("0.00009")))
    assert reversal > F("0.00000000053")
    assert root_gain(F(1)) - optimal_gain < F(1, 100)
    one_step_repair = (F(4, 5) * one_step_base_loss - F(6, 5) * uncorrected_candidate_loss
                       - rank_error(F("0.00008"), F(1, 100)))
    assert one_step_repair > F("0.000005")
    cells = 5000  # The paired non-flat density cells on the positive half-axis.
    assert MAX_DENSITY_ERROR / (2 * cells) == SIGN_CDF_ERROR
    print(f"Two-step uncorrected reversal, uniform lower margin: {float(reversal):.12g}")
    print(f"N>=2 and effective depth>=2 improvement, uniform margin: {float(improve):.12g}")
    print(f"One-step corrected improvement, uniform margin: {float(one_step_repair):.12g}")


def verify_vector_certificate():
    """Verify signed projection crossing and the geometry of the coupled example."""
    states = (-2 * U, -U / 2, F(0), U / 2, 2 * U)
    shifts = (-5 * U, -U, F(0), U, 5 * U)

    def hinge(z, delta, threshold):
        """Return the exact remainder of one positive-part function."""
        return max(0, z + delta - threshold) - max(0, z - threshold) - (z > threshold) * delta

    for z, step, gradient in product(states, shifts, (-F(1), F(0), F(1))):
        projection_error = clip(z + step) - clip(z) - (abs(z) < U) * step
        adverse = (max(0, -gradient) * (z < U) * hinge(z, step, -U)
                   + max(0, gradient) * (z > -U) * hinge(z, step, U))
        assert max(0, -gradient * projection_error) <= adverse
        assert -4 * (clip(z) - z) * projection_error <= 0

    plant = ((F(2, 25), F(1, 50)), (F(1, 100), F(17, 200)))  # Coupled transition matrix.
    rows = tuple(sum(row) for row in plant)
    cols = tuple(sum(col) for col in zip(*plant))
    assert max(rows) * max(cols) < F(11, 100)**2
    assert F(11, 100) * F(6, 5) + U + 1 < F(6, 5)
    assert Q_MIN + F(11, 100)**2 < 1
    assert 2 * F(6, 5)**2 < F(17, 10)**2
    common_shift = max(rows) * F(17, 10) + U  # Bound on the center of every one-step noise box.
    assert max(rows) / 2 * (common_shift + F(1, 4)) < U - F(1, 400)
    assert min(rows) / 2 * (F(9, 10) - common_shift) > U
    print("Coupled-box free margins and both saturation faces verified.")


if __name__ == "__main__":
    verify_uniform_constants()
    verify_polynomial_density()
    verify_all_depth_signs()
    verify_vector_certificate()
    print("Non-flat clipping verification passed.")
