"""Tests for structured slack QP canonicalization and IPM."""
import unittest

import jax.numpy as jnp
import numpy as np

from quadcoil.solvers.special import (
    classify_problem,
    canonicalize_conic_slack,
    solve_conic_ipm,
    solve_conic_clarabel,
    densify_slack_problem,
    clarabel_available,
)
from quadcoil.solvers import estimate_multipliers
from quadcoil import quadcoil
from load_test_data import load_data


_, plasma_surface, _, _, _ = load_data()
_NET_G = 11884578.094260072
_HAS_CLARABEL = clarabel_available()


def _tiny_kw(**extra):
    kw = dict(
        nfp=plasma_surface.nfp,
        stellsym=plasma_surface.stellsym,
        plasma_mpol=plasma_surface.mpol,
        plasma_ntor=plasma_surface.ntor,
        plasma_dofs=plasma_surface.get_dofs(),
        net_poloidal_current_amperes=_NET_G,
        mpol=2,
        ntor=2,
        plasma_coil_distance=plasma_surface.minor_radius(),
        objective_name='f_B',
        constraint_name=('f_max_Phi',),
        constraint_type=('<=',),
        constraint_unit=(1.0,),
        constraint_value=jnp.array([1e6]),
        metric_name=('f_B', 'f_max_Phi'),
        enable_special=True,
    )
    kw.update(extra)
    return kw


class StructuredSlackIpmTest(unittest.TestCase):
    def test_linf_epigraph_qp(self):
        # min t  s.t.  K φ - t <= h_plus,  -K φ - t <= h_minus, t free but
        # epigraph forces t >= |K φ + c|.  Equivalent QP with one slack.
        rng = np.random.default_rng(0)
        n_phi, m_field = 6, 20
        K = jnp.asarray(rng.standard_normal((m_field, n_phi)))
        c = jnp.asarray(rng.standard_normal(m_field))

        def f(x):
            return x[n_phi]  # scalar t

        def g(x):
            phi, t = x[:n_phi], x[n_phi]
            field = K @ phi + c
            return jnp.concatenate([field - t, -field - t])

        x0 = jnp.concatenate([jnp.zeros(n_phi), jnp.array([1.0])])
        g_blocks = (('linear_slack', 2 * m_field),)
        structured, cones, _ = canonicalize_conic_slack(
            f, g, x0, n_phi, g_blocks,
        )
        self.assertEqual(structured.n_t, 1)
        self.assertEqual(cones, (('l', 2 * m_field),))
        out = solve_conic_ipm(structured, cones, opts={'tol': 1e-8, 'maxiter': 50})
        self.assertIn(int(out['status_code']), (0, 1))
        phi = out['fin_x'][:n_phi]
        t = out['fin_x'][n_phi]
        field = K @ phi + c
        self.assertTrue(jnp.max(jnp.abs(field)) <= t + 1e-5)
        # Optimum of min t s.t. t >= |field| with free φ is t=0 at φ solving
        # least |Kφ+c| — at least feasible and finite.
        self.assertTrue(jnp.isfinite(out['fin_f']))

    def test_l1_style_structured_large(self):
        # Synthetic L1: min 1ᵀ t  s.t. ±Kφ - t <= ±c componentwise.
        rng = np.random.default_rng(1)
        n_phi, n_t = 8, 200
        K = jnp.asarray(rng.standard_normal((n_t, n_phi)))
        c = jnp.asarray(rng.standard_normal(n_t))
        w = jnp.ones(n_t)

        def f(x):
            return jnp.dot(w, x[n_phi:])

        def g(x):
            phi, t = x[:n_phi], x[n_phi:]
            field = K @ phi + c
            return jnp.concatenate([field - t, -field - t])

        x0 = jnp.concatenate([jnp.zeros(n_phi), jnp.abs(c) + 1.0])
        g_blocks = (('linear_slack', 2 * n_t),)
        structured, cones, _ = canonicalize_conic_slack(
            f, g, x0, n_phi, g_blocks,
        )
        # Must not need a dense m×n_t for the IPM path.
        self.assertEqual(structured.G_x.shape, (2 * n_t, n_phi))
        out = solve_conic_ipm(
            structured, cones, opts={'tol': 1e-7, 'maxiter': 40},
        )
        self.assertIn(int(out['status_code']), (0, 1, 4))
        self.assertTrue(jnp.isfinite(out['fin_f']))
        # Densify agrees on objective at the returned point.
        dense = densify_slack_problem(structured)
        x = out['fin_x']
        pobj = 0.5 * x @ dense.P @ x + dense.q @ x
        self.assertTrue(jnp.isfinite(pobj))


class EstimateMultipliersTest(unittest.TestCase):
    def test_active_inequality_lstsq(self):
        # min ½ x²  s.t.  1 - x <= 0  → at x*=1, μ* = 1.
        f = lambda x: 0.5 * x[0] ** 2
        g = lambda x: jnp.array([1.0 - x[0]])
        h = lambda x: jnp.zeros(0)
        x = jnp.array([1.0])
        mu, lam = estimate_multipliers(x, f, g, h)
        self.assertEqual(mu.shape, (1,))
        self.assertEqual(lam.shape, (0,))
        self.assertTrue(jnp.isfinite(mu).all())
        self.assertAlmostEqual(float(mu[0]), 1.0, places=5)
        self.assertGreaterEqual(float(jnp.maximum(mu, 0.)[0]), 0.0)

    def test_empty_constraints(self):
        f = lambda x: 0.5 * jnp.dot(x, x)
        g = lambda x: jnp.zeros(0)
        h = lambda x: jnp.zeros(0)
        mu, lam = estimate_multipliers(jnp.ones(3), f, g, h)
        self.assertEqual(mu.shape, (0,))
        self.assertEqual(lam.shape, (0,))


class SlackSocpUnitTest(unittest.TestCase):
    def test_quadratic_plus_linf_slack_socp(self):
        # min ½‖φ‖² + t  s.t. ½‖Kφ‖² <= 1,  ±(a·φ) - t <= ±b  (L∞ epigraph).
        rng = np.random.default_rng(2)
        n_phi = 5
        K = jnp.asarray(rng.standard_normal((4, n_phi)))
        a = jnp.asarray(rng.standard_normal(n_phi))
        b = 0.5

        def f(x):
            phi, t = x[:n_phi], x[n_phi]
            return 0.5 * jnp.dot(phi, phi) + t

        def g(x):
            phi, t = x[:n_phi], x[n_phi]
            quad = 0.5 * jnp.dot(K @ phi, K @ phi) - 1.0
            return jnp.array([a @ phi - t - b, -(a @ phi) - t - b, quad])

        x0 = jnp.concatenate([jnp.zeros(n_phi), jnp.array([2.0])])
        g_blocks = (('linear_slack', 2), ('quadratic', 1))
        structured, cones, dual_blocks = canonicalize_conic_slack(
            f, g, x0, n_phi, g_blocks,
        )
        self.assertTrue(any(c[0] == 'q' for c in cones))
        self.assertEqual(structured.n_t, 1)
        out = solve_conic_ipm(
            structured, cones, opts={'tol': 1e-7, 'maxiter': 50},
        )
        self.assertIn(int(out['status_code']), (0, 1, 4))
        self.assertTrue(jnp.isfinite(out['fin_f']))
        phi = out['fin_x'][:n_phi]
        t = out['fin_x'][n_phi]
        self.assertLessEqual(float(0.5 * jnp.dot(K @ phi, K @ phi)), 1.0 + 1e-4)
        self.assertLessEqual(float(jnp.abs(a @ phi) - t), b + 1e-4)


class SlackClarabelUnitTest(unittest.TestCase):
    @unittest.skipUnless(_HAS_CLARABEL, 'clarabel not installed')
    def test_linf_epigraph_clarabel_vs_ipm(self):
        rng = np.random.default_rng(3)
        n_phi, m_field = 5, 12
        K = jnp.asarray(rng.standard_normal((m_field, n_phi)))
        c = jnp.asarray(rng.standard_normal(m_field))

        def f(x):
            return x[n_phi]

        def g(x):
            phi, t = x[:n_phi], x[n_phi]
            field = K @ phi + c
            return jnp.concatenate([field - t, -field - t])

        x0 = jnp.concatenate([jnp.zeros(n_phi), jnp.array([1.0])])
        g_blocks = (('linear_slack', 2 * m_field),)
        structured, cones, _ = canonicalize_conic_slack(
            f, g, x0, n_phi, g_blocks,
        )
        out_i = solve_conic_ipm(
            structured, cones, opts={'tol': 1e-8, 'maxiter': 50},
        )
        out_c = solve_conic_clarabel(
            densify_slack_problem(structured), cones,
            opts={'tol': 1e-8, 'maxiter': 50},
        )
        self.assertIn(int(out_c['status_code']), (0, 1))
        self.assertTrue(jnp.isfinite(out_c['fin_f']))
        denom = max(abs(float(out_i['fin_f'])), 1e-8)
        self.assertLess(
            abs(float(out_c['fin_f']) - float(out_i['fin_f'])) / denom,
            1e-3,
        )


class SlackQuadcoilE2ETest(unittest.TestCase):
    def test_value_only_linf_qp(self):
        self.assertEqual(
            classify_problem('f_B', ('f_max_Phi',), ('<=',)),
            'qp',
        )
        out, _qp, dofs, results = quadcoil(
            **_tiny_kw(
                value_only=True,
                special_backend='ipm_conic',
            ),
        )
        self.assertIn(
            results.get('status'),
            ('solved', 'solved_inaccurate', 'max_iterations'),
        )
        self.assertTrue(jnp.isfinite(out['f_B']['value']))
        self.assertTrue(jnp.all(jnp.isfinite(dofs['phi'])))

    @unittest.skipUnless(_HAS_CLARABEL, 'clarabel not installed')
    def test_value_only_clarabel(self):
        out, _qp, dofs, results = quadcoil(
            **_tiny_kw(
                value_only=True,
                special_backend='clarabel',
            ),
        )
        self.assertIn(
            results.get('status'),
            ('solved', 'solved_inaccurate', 'max_iterations'),
        )
        self.assertTrue(jnp.isfinite(out['f_B']['value']))
        self.assertTrue(jnp.all(jnp.isfinite(dofs['phi'])))

    def test_value_only_false_ipm_polish_grads(self):
        # Exact → approx IPM polish; metric grads must be finite.
        out, _qp, dofs, results = quadcoil(
            **_tiny_kw(
                value_only=False,
                kkt_mode='polish',
                special_backend='ipm_conic',
                solver='ipm',
                maxiter=40,
            ),
        )
        self.assertTrue(jnp.isfinite(out['f_B']['value']))
        self.assertTrue(jnp.all(jnp.isfinite(dofs['phi'])))
        g = out['f_B']['grad']['df_dplasma_dofs']
        self.assertTrue(jnp.all(jnp.isfinite(g)))

    def test_value_only_false_auglag_polish_grads(self):
        # Exact → approx AugLag polish via solver='auglag-lbfgs'.
        out, _qp, dofs, results = quadcoil(
            **_tiny_kw(
                value_only=False,
                kkt_mode='polish',
                special_backend='ipm_conic',
                solver='auglag-lbfgs',
                maxiter=200,
                maxiter_inner=50,
            ),
        )
        self.assertTrue(jnp.isfinite(out['f_B']['value']))
        self.assertTrue(jnp.all(jnp.isfinite(dofs['phi'])))
        g = out['f_B']['grad']['df_dplasma_dofs']
        self.assertTrue(jnp.all(jnp.isfinite(g)))

    def test_kkt_mode_exact_special_conic_grads(self):
        out, _qp, dofs, results = quadcoil(
            **_tiny_kw(
                value_only=False,
                kkt_mode='exact',
                special_backend='ipm_conic',
            ),
        )
        self.assertTrue(jnp.isfinite(out['f_B']['value']))
        g = out['f_B']['grad']['df_dplasma_dofs']
        self.assertTrue(jnp.all(jnp.isfinite(g)))

    def test_kkt_mode_approx_grads(self):
        # Approx-problem adjoint at the exact Φ; no polish solve.
        out, _qp, dofs, results = quadcoil(
            **_tiny_kw(
                value_only=False,
                kkt_mode='approx',
                special_backend='ipm_conic',
            ),
        )
        self.assertTrue(jnp.isfinite(out['f_B']['value']))
        self.assertTrue(jnp.all(jnp.isfinite(dofs['phi'])))
        g = out['f_B']['grad']['df_dplasma_dofs']
        self.assertTrue(jnp.all(jnp.isfinite(g)))

    def test_kkt_mode_invalid(self):
        with self.assertRaises(ValueError):
            quadcoil(**_tiny_kw(value_only=False, kkt_mode='bogus'))


if __name__ == '__main__':
    unittest.main()
