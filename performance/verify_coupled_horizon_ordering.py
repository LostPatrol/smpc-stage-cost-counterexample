"""Check exact inequalities for uniform-horizon ordering in coupled clipped SMPC."""

from fractions import Fraction as F
from itertools import product

from verify_active_clipping import A, K, Q_MIN, U, root_gain
from verify_nonflat_clipping import MAX_DENSITY_ERROR, OFFSET_BOX, SIGN_CDF_ERROR, THETA


POST_BOX = F(3, 20)  # Maximum post-decision state component in the coupled neighborhood.
STATE_BOX = F(6, 5)  # Common invariant state's component bound.
LOCAL_COEFFICIENT_RADIUS = F(1, 10**4)  # Structural radius for feasibility and norm bounds.
ORDER_COEFFICIENT_RADIUS = F(1, 10**13)  # Smaller radius certifying every strict rank sign.
RHO_TRANSLATION = F(1)  # Total-variation translation bound in the explicit two-state family.


def verify_riccati_and_geometry():
    """Check invariant domains, uniform nominal Riccati constants, and active input geometry."""
    delta = LOCAL_COEFFICIENT_RADIUS
    a_hi, b_hi, p_hi, r_lo = F(12, 100), F(11, 10), F(101, 100), F(9, 10)
    trial_gain = F(15, 100)  # Upper bound for every unconstrained gain in spectral norm.
    assert b_hi * p_hi * a_hi / r_lo < trial_gain
    assert a_hi + b_hi * trial_gain < F(3, 10)
    assert F(3, 4) + p_hi * a_hi**2 < p_hi
    riccati_change = 1 + trial_gain**2 + p_hi * (a_hi + b_hi * trial_gain + A + trial_gain) * (1 + trial_gain)
    assert riccati_change < 2
    assert 2 / (1 - F(9, 100)) < 3
    assert 2 * 3**2 < 5**2
    assert 1 + 5 * b_hi**2 + (2 + delta) < 10
    assert b_hi * 5 * a_hi + a_hi + 1 < 2
    assert 1 + Q_MIN - 10 * delta > 1
    assert 2 + 10 * root_gain(F(1)) < 3
    assert 3 * STATE_BOX + 20 * U < 5
    gain_bound = root_gain(F(1)) + 3 * delta
    assert gain_bound < F(6, 100) and gain_bound * POST_BOX < U
    nominal_lip = gain_bound / (1 - 20 * delta)
    assert (A + delta) + (1 + delta) * nominal_lip < F(1, 5)
    assert (A + delta) + (1 + delta) * (K + delta) < F(1, 5)
    assert (A + delta) * STATE_BOX + (1 + delta) * U < POST_BOX
    assert (1 + delta) * (1 + POST_BOX)**2 < STATE_BOX**2
    assert (1 + delta) * ((A + delta) * STATE_BOX / (1 - delta) + (1 + delta) * U + 1)**2 < STATE_BOX**2
    assert Q_MIN + delta + (1 + delta) * ((K + delta)**2
            + (A + delta + (1 + delta) * (K + delta))**2) < 1 - delta
    assert U + (K + delta) * STATE_BOX < 1
    assert (K * F(4, 5) - delta * STATE_BOX) - OFFSET_BOX > U
    assert F(2, 5) * (1 - F(4, 5) - POST_BOX) == F(1, 50)


def verify_uniform_replacement():
    """Verify fixed-tail error scales, the parameter replacement gate, and root saturation."""
    delta = LOCAL_COEFFICIENT_RADIUS
    gain_min = root_gain(Q_MIN)
    assert all(abs(p * A - (1 + p) * k) < F(1, 50)
               for p, k in product((Q_MIN, F(1)), (gain_min, K)))
    h_top = 2 * (U + A * (1 + POST_BOX) + U)  # Largest action derivative in the scalar comparison.
    assert h_top == F(33, 100)
    assert 4 * A**2 + K * (2 * h_top + F(2, 25)) < F(2, 25)
    assert 2 * h_top + F(2, 25) < F(19, 25)
    assert (U + OFFSET_BOX) / K + POST_BOX < 1
    assert U / gain_min + POST_BOX < 1
    vc = K * (1 - POST_BOX) - U  # Range where both free interval endpoints stay in the support.
    assert vc > (K - gain_min) * (1 + POST_BOX) and vc > OFFSET_BOX
    replacement_margin = A * Q_MIN * U / K**2 * OFFSET_BOX**2 - F(87, 100) * SIGN_CDF_ERROR
    assert replacement_margin > F("0.000054")
    assert replacement_margin - 49 * ORDER_COEFFICIENT_RADIUS > 0

    integrand_scale = 2 * STATE_BOX**2 + 2 * U**2 + 4 * U * 5 + 4 * POST_BOX * 7
    assert STATE_BOX + U + 5 < 7 and integrand_scale < 10
    nominal_tail_error = 2 * 10 * RHO_TRANSLATION / (1 - F(1, 5)) + 2 * POST_BOX
    assert nominal_tail_error < 26
    assert 2 * 10 + 26 * F(11, 10) < 49
    quadratic_root_change = 2 * (U + F(21, 10) * U + F(12, 10) * STATE_BOX)
    assert quadratic_root_change < F(31, 10)
    root_change = F(31, 10) + 26 * (1 + delta) + SIGN_CDF_ERROR / 10
    assert root_change / (2 * (1 + Q_MIN)) < 9
    assert F(1, 10) / (2 * (1 + Q_MIN)) < F(3, 100)
    eta_hi = F(3, 100) * SIGN_CDF_ERROR + 9 * delta  # Worst offset on the structural radius.
    eta_at_order_radius = F(3, 100) * SIGN_CDF_ERROR + 9 * ORDER_COEFFICIENT_RADIUS
    assert F(4, 5) * gain_min > U + eta_hi
    assert (U + eta_at_order_radius) / gain_min < F(5, 8)
    assert F(1, 100) + 10 * eta_hi + SIGN_CDF_ERROR / 90 < F(1, 50)
    assert 10 + 2 + 8 * SIGN_CDF_ERROR / 90 + F(9, 50) < 20
    print(f"Uniform tail-parameter replacement margin at zero model change: {float(replacement_margin):.12g}")


def verify_rank_margins():
    """Verify inequalities covering all horizons and correction depths."""
    bias = Q_MIN / (1 - THETA)
    optimal_gain = root_gain(bias)
    prefactor = (1 + bias) * U**3 / (3 * optimal_gain)
    nominal_two = F("0.705")  # Largest nominal tail weight of any N>=2 controller.
    stochastic_two = Q_MIN + THETA  # N=2 uncorrected stochastic weight.
    after_two = bias + (1 - bias) * THETA**2
    assert Q_MIN + A**2 * Q_MIN / (1 + Q_MIN) > F("0.7041")
    assert 0 < (after_two - bias) / (bias - nominal_two) < F(1, 14)
    assert root_gain(after_two) - optimal_gain < F(7, 10**7)
    assert root_gain(after_two) - root_gain(F("0.7041")) < F(51, 10**6)
    assert root_gain(stochastic_two) - optimal_gain < F("0.00008")
    assert root_gain(stochastic_two) - root_gain(nominal_two) < F("0.00009")
    assert root_gain(F(1)) - optimal_gain < F(1, 100)

    def scalar_loss(weight):
        """Return the exact uniform-law loss above the best average-cost policy."""
        return prefactor * (optimal_gain / root_gain(weight) - 1)**2

    def uncertainty(gap_to_optimum, gap_to_nominal):
        """Return the noise and first-action error at zero matrix perturbation."""
        shift = F(3, 100) * SIGN_CDF_ERROR
        return (shift * gap_to_optimum + 5 * shift**2
                + SIGN_CDF_ERROR / 90 * (shift + F(5, 8) * gap_to_nominal))

    lower_density = 1 - 2 * MAX_DENSITY_ERROR
    upper_density = 1 + 2 * MAX_DENSITY_ERROR
    reversal = (lower_density * scalar_loss(stochastic_two) - upper_density * scalar_loss(nominal_two)
                - uncertainty(F("0.00008"), F("0.00009")))
    improvement = ((lower_density - upper_density / 196) * scalar_loss(nominal_two)
                   - uncertainty(F(7, 10**7), F(51, 10**6)))
    one_step = (lower_density * scalar_loss(F(1)) - upper_density * scalar_loss(stochastic_two)
                - uncertainty(F("0.00008"), F(1, 100)))
    assert reversal > F("0.000000000530")
    assert improvement > F("0.00000000000566")
    assert one_step > F("0.00000512")
    perturbation_budget = 20 * ORDER_COEFFICIENT_RADIUS  # Worst additional cost error per coordinate.
    assert all(margin > 2 * perturbation_budget for margin in (reversal, improvement, one_step))
    print(f"Two-step reversal per-coordinate margin on the explicit radius: {float(reversal-perturbation_budget):.12g}")
    print(f"All N>=2 with effective depth>=2 improvement margin: {float(improvement-perturbation_budget):.12g}")
    print(f"One-step corrected improvement margin: {float(one_step-perturbation_budget):.12g}")


def verify_correlated_law_and_example():
    """Verify marginals, correlation, translation bound, and the nonzero coupled perturbation."""
    correlation_term = F(9, 10)  # Coefficient of the sign product in the joint density.
    masses = {(i, j): (1 + correlation_term * i * j) / 4
              for i, j in product((-1, 1), repeat=2)}
    assert sum(masses.values()) == 1 and min(masses.values()) == F(1, 40)
    assert all(sum(masses[i, j] for j in (-1, 1)) == F(1, 2) for i in (-1, 1))
    assert all(sum(masses[i, j] for i in (-1, 1)) == F(1, 2) for j in (-1, 1))
    covariance = sum(mass * i * j / 4 for (i, j), mass in masses.items())
    assert 3 * covariance == F(27, 40)
    assert sum(abs(mass - F(1, 4)) for mass in masses.values()) / 2 == F(9, 20)
    assert (1 + correlation_term) / 2 < RHO_TRANSLATION
    assert min(masses.values()) * (2 * (1 - POST_BOX))**2 > 0
    delta = ORDER_COEFFICIENT_RADIUS  # A gains this diagonal and R gains half of it off-diagonal.
    assert 0 < delta / 2 < delta < A
    assert 1 - delta / 2 > 0
    print(f"Correlated two-state example: correlation={float(3*covariance):g}, coupled radius={float(delta):g}")


if __name__ == "__main__":
    verify_riccati_and_geometry()
    verify_uniform_replacement()
    verify_rank_margins()
    verify_correlated_law_and_example()
    print("Coupled uniform-horizon ordering verification passed.")
