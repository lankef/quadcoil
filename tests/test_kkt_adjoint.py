import unittest

import jax
import jax.numpy as jnp
from jax import jacrev, vjp, vmap, flatten_util

from quadcoil.solvers import stationarity_kkt, adjoint_kkt

jax.config.update('jax_enable_x64', True)

N = 4
Q = jnp.diag(jnp.arange(1., N + 1.))
Y_DICT = {'a': jnp.array([1.0, -0.5, 2.0, 0.3]), 'b': jnp.array(0.7)}
Y_FLAT, UNRAVEL_Y = flatten_util.ravel_pytree(Y_DICT)
IDENTITY = lambda x: x


def _metrics(x, y_flat):
    # Depends on y directly too, so dm/dy has a partial term.
    y = UNRAVEL_Y(y_flat)
    return jnp.array([x[0] + y['b'] * x[1], jnp.sum(x ** 2) + jnp.sum(y['a'] * x)])


def _reference_dfdy(sd, V, resid_y, x_opt):
    # Reference formula: J_y - VJP(R, V).
    J_y = jacrev(_metrics, argnums=1)(x_opt, Y_FLAT)
    _, vjp_fn = vjp(resid_y, Y_FLAT)
    return J_y - vmap(lambda v: vjp_fn(v)[0])(V)


class UnconstrainedTest(unittest.TestCase):
    # min 0.5 x^T Q x - a.x  →  x* = Q^{-1} a
    @staticmethod
    def fgh(y_dict):
        f = lambda x: 0.5 * x @ Q @ x - y_dict['a'] @ x
        g = lambda x: jnp.zeros(0)
        h = lambda x: jnp.zeros(0)
        return f, g, h, 0, 0, {}

    @staticmethod
    def x_star(y_flat):
        return jnp.linalg.solve(Q, UNRAVEL_Y(y_flat)['a'])

    def _run(self, jac_chunk_size):
        x_opt = self.x_star(Y_FLAT)
        sd = stationarity_kkt(
            constrained=False, x_opt=x_opt, z_opt=jnp.zeros(0), y_flat=Y_FLAT,
            f_g_ineq_h_eq_from_y=self.fgh, unravel_y=UNRAVEL_Y,
            flat_x_to_dofs=IDENTITY, verbose=0,
        )
        values, dfdy, _ = adjoint_kkt(
            _metrics, sd, Y_FLAT, 0, jac_chunk_size=jac_chunk_size,
        )
        truth = jacrev(lambda y: _metrics(self.x_star(y), y))(Y_FLAT)
        self.assertTrue(jnp.allclose(values, _metrics(x_opt, Y_FLAT)))
        self.assertTrue(jnp.allclose(dfdy, truth, atol=1e-10))

        J_x = jacrev(_metrics, argnums=0)(x_opt, Y_FLAT)
        V = jnp.linalg.lstsq(sd['H_mat'], J_x.T)[0].T
        ref = _reference_dfdy(sd, V, sd['grad_y_stationarity'], x_opt)
        self.assertTrue(jnp.allclose(dfdy, ref, atol=1e-10))

    def test_unchunked(self):
        self._run(None)

    def test_chunked(self):
        self._run(1)


class ConstrainedTest(unittest.TestCase):
    # min 0.5|x|^2 - a.x  s.t.  sum(x) - b <= 0  (active)
    # →  x* = a - z 1,  z = (sum(a) - b) / N > 0
    @staticmethod
    def fgh(y_dict):
        f = lambda x: 0.5 * x @ x - y_dict['a'] @ x
        g = lambda x: jnp.atleast_1d(jnp.sum(x) - y_dict['b'])
        h = lambda x: jnp.zeros(0)
        return f, g, h, 1, 0, {}

    @staticmethod
    def xz_star(y_flat):
        y = UNRAVEL_Y(y_flat)
        z = (jnp.sum(y['a']) - y['b']) / N
        return y['a'] - z, jnp.atleast_1d(z)

    def _run(self, jac_chunk_size):
        x_opt, z_opt = self.xz_star(Y_FLAT)
        self.assertGreater(float(z_opt[0]), 0.)
        sd = stationarity_kkt(
            constrained=True, x_opt=x_opt, z_opt=z_opt, y_flat=Y_FLAT,
            f_g_ineq_h_eq_from_y=self.fgh, unravel_y=UNRAVEL_Y,
            flat_x_to_dofs=IDENTITY, verbose=0,
        )
        values, dfdy, _ = adjoint_kkt(
            _metrics, sd, Y_FLAT, 0, jac_chunk_size=jac_chunk_size,
        )
        truth = jacrev(lambda y: _metrics(self.xz_star(y)[0], y))(Y_FLAT)
        self.assertTrue(jnp.allclose(values, _metrics(x_opt, Y_FLAT)))
        self.assertTrue(jnp.allclose(dfdy, truth, atol=1e-10))

        J_x = jacrev(_metrics, argnums=0)(x_opt, Y_FLAT)
        rhs = jnp.concatenate([J_x, jnp.zeros((J_x.shape[0], 1))], axis=1).T
        V = jnp.linalg.lstsq(sd['J_KKT_mat'].T, rhs)[0].T
        ref = _reference_dfdy(sd, V, sd['R_y'], x_opt)
        self.assertTrue(jnp.allclose(dfdy, ref, atol=1e-10))

    def test_unchunked(self):
        self._run(None)

    def test_chunked(self):
        self._run(1)


if __name__ == '__main__':
    unittest.main()
