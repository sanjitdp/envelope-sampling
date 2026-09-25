import unittest

import numpy as np
from scipy.integrate import quad

from envelope_sampling.math import (
    envelope,
    log_envelope_weights,
    log_tilt,
    membership,
    regret,
    rejection_sample,
    weighted_variance,
)


class EnvelopeMathTests(unittest.TestCase):
    def test_probability_extremes_and_no_pool_normalization(self):
        lp = np.array([-1e-15, -50.0, -1000.0, -1000000.0])
        lw, _, _ = log_envelope_weights(lp, 2, 5.5, 11)
        self.assertTrue(np.isfinite(lw).all())
        self.assertAlmostEqual(lw[-1], 22.0)
        self.assertTrue(np.all((lw >= 0) & (lw <= 22 + 1e-10)))
        np.testing.assert_array_equal(lw[1:], log_envelope_weights(lp[1:], 2, 5.5, 11)[0])
        point = envelope(np.array([0.0, -np.inf]), 2, 1, 2)
        np.testing.assert_array_equal(np.exp(point.log_rho), [1.0, 0.0])

    def test_closed_form_supremum_bump_and_random_feasible_rewards(self):
        rng = np.random.default_rng(11)
        for _ in range(20):
            q = rng.dirichlet(np.ones(5))
            beta, M, S = (1.7, 0.18, 1.2)
            env = envelope(np.log(q), beta, M, S)
            for i in range(len(q)):
                bump = np.zeros(len(q))
                bump[i] = env.sigma[i]
                self.assertTrue(membership(q, bump, M, S))
                self.assertAlmostEqual(log_tilt(q, bump, beta)[i], env.log_bar[i], places=12)
            u = rng.normal(size=(1000, len(q)))
            scale = np.minimum(M / np.sqrt(weighted_variance(q, u)), S / np.ptp(u, axis=1))
            u *= np.minimum(scale, 1)[:, None]
            self.assertTrue(np.all(log_tilt(q, u, beta) <= env.log_bar + 1e-12))

    def test_minimax_coverage_and_bonus_identity(self):
        q = np.array([0.05, 0.15, 0.8])
        env = envelope(np.log(q), 1.5, 0.2, 2)
        np.testing.assert_allclose(env.log_bar - env.log_rho, env.log_z, atol=1e-12)
        np.testing.assert_allclose(log_tilt(q, env.log_weight / 1.5, 1.5), env.log_rho)
        rng = np.random.default_rng(7)
        for rho in rng.dirichlet(np.ones(3), 100):
            self.assertGreaterEqual(np.max(np.exp(env.log_bar) / rho) + 1e-12, np.exp(env.log_z))

    def test_regret_identity_integral_and_valid_bound(self):
        p = np.array([0.1, 0.2, 0.3, 0.4])
        j = np.array([0.5, -0.2, 0.1, 0.6])
        h = np.array([-0.3, 0.4, 0.2, 0.8])
        r = np.array([0.1, -0.1, 0.5, -0.3])
        beta, M, S = (2.0, 1.0, 2.0)
        q = np.exp(log_tilt(p, j, beta))
        env = envelope(np.log(q), beta, M, S)
        lp, lh = (log_tilt(p, r, beta), log_tilt(p, h, beta))
        actual = regret(lp, lh, beta)

        def objective(logmu):
            mu = np.exp(logmu)
            return mu @ h - mu @ (logmu - np.log(p)) / beta

        self.assertAlmostEqual(actual, objective(lh) - objective(lp), places=12)
        integral = (
            beta
            * quad(
                lambda t: (
                    (1 - t) * weighted_variance(np.exp(log_tilt(p, r + t * (h - r), beta)), h - r)
                ),
                0,
                1,
            )[0]
        )
        self.assertAlmostEqual(actual, integral, places=11)
        self.assertTrue(membership(q, h - j, M, S) and membership(q, r - j, M, S))
        bound = beta / 2 * np.exp(env.log_z) * weighted_variance(np.exp(env.log_rho), h - r)
        self.assertLessEqual(actual, bound + 1e-12)

    def test_local_repair_can_exit_variance_ball(self):
        q = np.array([0.001, 0.998, 0.001])
        self.assertTrue(membership(q, -np.ones(3), 0.01, 1))
        self.assertFalse(membership(q, np.array([0.0, -1.0, 0.0]), 0.01, 1))

    def test_rejection_empirical_distribution_and_cost(self):
        q = np.array([0.8, 0.15, 0.05])
        env = envelope(np.log(q), 1.0, 0.6, 1.2)
        draws, proposals = rejection_sample(env, 1.0, 1.2, 30000, np.random.default_rng(99))
        frequencies = np.bincount(draws, minlength=3) / len(draws)
        np.testing.assert_allclose(frequencies, np.exp(env.log_rho), atol=0.009)
        self.assertLess(abs(len(draws) / proposals - np.exp(env.log_acceptance)), 0.009)


if __name__ == "__main__":
    unittest.main()
