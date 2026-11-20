"""Canonical QP / SOCP forms with epigraph slack variables.

Structured representation
-------------------------
Decision variables are split as ``x = (φ, t)`` with ``n_phi + n_t = n``.
The quadratic objective is block-diagonal in this split (``P_{φt} = 0``,
``P_{tt}`` diagonal).  Each orthant row of ``G`` depends on ``φ`` through
an affine field and on at most one slack coordinate with coefficient
typically ``-1``.  The IPM never materialises the dense ``m × n_t`` block;
it stores ``G_x``, ``slack_idx``, and ``slack_coef`` instead.
"""
from typing import NamedTuple

import jax.numpy as jnp
from jax import grad, hessian, jacfwd

from .socp_no_slack import ConicProblem


class StructuredSlackProblem(NamedTuple):
    r'''
    Conic QP with structured epigraph slacks

    .. math::

        \min_{\phi,t}
            \tfrac12 \phi^\top P_{xx}\phi + q_x^\top\phi
            + \tfrac12 t^\top \mathrm{diag}(P_t)\, t + q_t^\top t

        \text{s.t.}\quad
            G_x \phi + \mathrm{diag\_action}(t) + s = h,\quad s\in K.

    ``slack_idx[i]`` is the slack coordinate touched by orthant/SOC row
    ``i``, or ``-1`` if the row does not depend on ``t``.
    ``slack_coef[i]`` is the corresponding coefficient (usually ``-1``).
    '''
    P_xx: jnp.ndarray       # (n_phi, n_phi)
    q_x: jnp.ndarray        # (n_phi,)
    P_t: jnp.ndarray        # (n_t,) diagonal of P_tt
    q_t: jnp.ndarray        # (n_t,)
    G_x: jnp.ndarray        # (m, n_phi)
    slack_idx: jnp.ndarray  # (m,) int32
    slack_coef: jnp.ndarray # (m,)
    h: jnp.ndarray          # (m,)
    A_x: jnp.ndarray        # (p, n_phi)
    A_t: jnp.ndarray        # (p, n_t)
    b: jnp.ndarray          # (p,)
    n_phi: int
    n_t: int


def _compress_slack_columns(G_t, tol=1e-10):
    """Turn a dense ``m × n_t`` block into ``(slack_idx, slack_coef)``."""
    m, n_t = G_t.shape
    if n_t == 0:
        return (
            jnp.full((m,), -1, dtype=jnp.int32),
            jnp.zeros((m,), dtype=G_t.dtype),
        )
    abs_gt = jnp.abs(G_t)
    idx = jnp.argmax(abs_gt, axis=1).astype(jnp.int32)
    coef = G_t[jnp.arange(m), idx]
    row_max = abs_gt.max(axis=1)
    idx = jnp.where(row_max > tol, idx, jnp.int32(-1))
    coef = jnp.where(row_max > tol, coef, jnp.zeros_like(coef))
    return idx, coef


def densify_slack_problem(prob: StructuredSlackProblem):
    """Build a dense :class:`ConicProblem` (tests / Clarabel)."""
    n_phi, n_t = int(prob.n_phi), int(prob.n_t)
    n = n_phi + n_t
    m = prob.G_x.shape[0]
    P = jnp.zeros((n, n), dtype=prob.P_xx.dtype)
    P = P.at[:n_phi, :n_phi].set(prob.P_xx)
    if n_t > 0:
        P = P.at[n_phi:, n_phi:].set(jnp.diag(prob.P_t))
    q = jnp.concatenate([prob.q_x, prob.q_t])
    G_t = jnp.zeros((m, n_t), dtype=prob.G_x.dtype)
    if n_t > 0 and m > 0:
        rows = jnp.arange(m)
        valid = prob.slack_idx >= 0
        G_t = G_t.at[rows, jnp.clip(prob.slack_idx, 0, n_t - 1)].set(
            jnp.where(valid, prob.slack_coef, 0.0)
        )
    G = jnp.concatenate([prob.G_x, G_t], axis=1)
    A = jnp.concatenate([prob.A_x, prob.A_t], axis=1)
    return ConicProblem(P=P, q=q, G=G, h=prob.h, A=A, b=prob.b)


def canonicalize_conic_slack(f, g, x0, n_phi, g_blocks, h_eq=None):
    r'''
    Materialise a QP/SOCP with epigraph slacks about ``x0``.

    ``x0`` is the flat preconditioned vector ``(φ, t)`` with ``φ`` occupying
    the leading ``n_phi`` entries (ravel order of ``phi_precond`` then aux).

    ``g_blocks`` lists every block of the concatenated inequality ``g`` in
    order, each ``(convexity_type, n_rows)``.  Types ``linear`` /
    ``linear_slack`` become orthant rows; ``quadratic`` /
    ``quadratic_slack`` become one rotated SOC of size ``n_phi+2`` (slacks
    that appear only linearly in those rows are folded into the orthant
    part when the Hessian on ``t`` vanishes — the common case).

    Returns
    -------
    structured : StructuredSlackProblem
    cones : tuple
    dual_blocks : tuple
    '''
    x0 = jnp.asarray(x0, dtype=jnp.float64)
    n_phi = int(n_phi)
    n = int(x0.shape[0])
    n_t = n - n_phi
    phi0 = x0[:n_phi]
    t0 = x0[n_phi:]

    # ── Objective: block-diagonal in (φ, t) ─────────────────────────────
    # L1 epigraph objectives are linear in t≥0; the code may still wrap
    # abs(t), but at a positive initialisation grad_t ≈ area weights and
    # P_tt ≈ 0.  We force P_tt diagonal (take diag of the t-block).
    P = hessian(f)(x0)
    P = 0.5 * (P + P.T)
    q = grad(f)(x0) - P @ x0
    P_xx = P[:n_phi, :n_phi]
    P_xx = 0.5 * (P_xx + P_xx.T)
    P_t = jnp.diag(P[n_phi:, n_phi:]) if n_t > 0 else jnp.zeros(0, dtype=x0.dtype)
    q_x = q[:n_phi]
    q_t = q[n_phi:]

    # ── Jacobian of g: φ columns via AD, t columns compressed ───────────
    def g_of_phi(phi):
        return jnp.atleast_1d(g(jnp.concatenate([phi, t0]))).ravel()

    def g_of_t(t):
        return jnp.atleast_1d(g(jnp.concatenate([phi0, t]))).ravel()

    g0_full = jnp.atleast_1d(g(x0)).ravel()
    m_g = int(g0_full.shape[0])
    G_x_full = jacfwd(g_of_phi)(phi0)
    if G_x_full.ndim == 1:
        G_x_full = G_x_full.reshape(1, -1)
    if n_t > 0:
        G_t_full = jacfwd(g_of_t)(t0)
        if G_t_full.ndim == 1:
            G_t_full = G_t_full.reshape(1, -1)
    else:
        G_t_full = jnp.zeros((m_g, 0), dtype=x0.dtype)

    # ── Locate quadratic scalar rows from g_blocks ───────────────────────
    # When block sizes sum to m_g, use the declared offsets.  Otherwise
    # (shape drift from stellsym / unit scaling) treat every row as
    # orthant — the caller should pass a single linear_slack block of
    # size m_g for pure QP, or corrected blocks for SOCP.
    quad_offsets = []
    g_offset = 0
    for ctype, n_rows in g_blocks:
        n_rows = int(n_rows)
        if ctype in ('quadratic', 'quadratic_slack'):
            if n_rows != 1:
                raise ValueError(
                    'canonicalize_conic_slack only supports scalar quadratic '
                    f'blocks; got n_rows={n_rows} for type {ctype!r}'
                )
            quad_offsets.append(g_offset)
        elif ctype not in ('linear', 'linear_slack'):
            raise ValueError(f'Unsupported g_blocks type {ctype!r}')
        g_offset += n_rows
    if g_offset != m_g:
        # Fall back: one orthant of the true residual length.
        quad_offsets = []
        g_blocks = (('linear_slack', m_g),)

    quad_set = set(quad_offsets)
    lin_indices = [i for i in range(m_g) if i not in quad_set]
    m_l = len(lin_indices)
    n_quad = len(quad_offsets)
    soc_dim = n_phi + 2

    # ── Orthant rows (may be empty) ─────────────────────────────────────
    dual_blocks = []
    if m_l > 0:
        lin_idx = jnp.asarray(lin_indices, dtype=jnp.int32)
        Gx = G_x_full[lin_idx]
        Gt = G_t_full[lin_idx]
        g0 = g0_full[lin_idx]
        h_l_all = Gx @ phi0 + (Gt @ t0 if n_t > 0 else 0.0) - g0
        idx_l_all, coef_l_all = _compress_slack_columns(Gt)
        G_x_l = Gx
        dual_blocks.append(('l', 0, m_l))
    else:
        G_x_l = jnp.zeros((0, n_phi), dtype=x0.dtype)
        h_l_all = jnp.zeros(0, dtype=x0.dtype)
        idx_l_all = jnp.zeros(0, dtype=jnp.int32)
        coef_l_all = jnp.zeros(0, dtype=x0.dtype)

    # ── Quadratic → rotated SOC on φ ────────────────────────────────────
    G_q_x, h_q, idx_q, coef_q = [], [], [], []
    soc_cursor = m_l
    for lo in quad_offsets:
        def g_i(x, lo=lo):
            return g(x)[lo]

        H = hessian(g_i)(x0)
        H = 0.5 * (H + H.T)
        H_xx = 0.5 * (H[:n_phi, :n_phi] + H[:n_phi, :n_phi].T)
        grad_i = grad(g_i)(x0)
        a_x = grad_i[:n_phi] - H_xx @ phi0
        a_t = grad_i[n_phi:] if n_t > 0 else jnp.zeros(0, dtype=x0.dtype)
        g0_i = g0_full[lo]
        c = (
            g0_i
            - 0.5 * jnp.dot(phi0, H_xx @ phi0)
            - jnp.dot(a_x, phi0)
            - (jnp.dot(a_t, t0) if n_t > 0 else 0.0)
        )
        evals, evecs = jnp.linalg.eigh(H_xx)
        evals = jnp.maximum(evals, 0.0)
        R = jnp.sqrt(evals)[:, None] * evecs.T
        c_eff = c + (jnp.dot(a_t, t0) if n_t > 0 else 0.0)
        G_q = jnp.concatenate([a_x[None, :], -R, a_x[None, :]], axis=0)
        h_qi = jnp.concatenate(
            [
                jnp.array([0.5 - c_eff]),
                jnp.zeros(n_phi, dtype=x0.dtype),
                jnp.array([-c_eff - 0.5]),
            ]
        )
        G_q_x.append(G_q)
        h_q.append(h_qi)
        idx_q.append(jnp.full((soc_dim,), -1, dtype=jnp.int32))
        coef_q.append(jnp.zeros((soc_dim,), dtype=x0.dtype))
        dual_blocks.append(('q', soc_cursor, soc_dim))
        soc_cursor += soc_dim

    if n_quad > 0:
        G_x_q = jnp.concatenate(G_q_x, axis=0)
        h_q_all = jnp.concatenate(h_q, axis=0)
        idx_q_all = jnp.concatenate(idx_q, axis=0)
        coef_q_all = jnp.concatenate(coef_q, axis=0)
    else:
        G_x_q = jnp.zeros((0, n_phi), dtype=x0.dtype)
        h_q_all = jnp.zeros(0, dtype=x0.dtype)
        idx_q_all = jnp.zeros(0, dtype=jnp.int32)
        coef_q_all = jnp.zeros(0, dtype=x0.dtype)

    G_x = jnp.concatenate([G_x_l, G_x_q], axis=0)
    h = jnp.concatenate([h_l_all, h_q_all], axis=0)
    slack_idx = jnp.concatenate([idx_l_all, idx_q_all], axis=0)
    slack_coef = jnp.concatenate([coef_l_all, coef_q_all], axis=0)

    if h_eq is None:
        A_x = jnp.zeros((0, n_phi), dtype=x0.dtype)
        A_t = jnp.zeros((0, n_t), dtype=x0.dtype)
        b = jnp.zeros(0, dtype=x0.dtype)
    else:
        A = jacfwd(h_eq)(x0)
        h0 = jnp.atleast_1d(h_eq(x0)).ravel()
        if A.ndim == 1:
            A = A.reshape(1, -1)
        A_x, A_t = A[:, :n_phi], A[:, n_phi:]
        b = A @ x0 - h0

    cones = []
    if m_l > 0:
        cones.append(('l', m_l))
    if n_quad > 0:
        cones.append(('q', soc_dim, n_quad))
    cones = tuple(cones)

    structured = StructuredSlackProblem(
        P_xx=P_xx, q_x=q_x, P_t=P_t, q_t=q_t,
        G_x=G_x, slack_idx=slack_idx, slack_coef=slack_coef, h=h,
        A_x=A_x, A_t=A_t, b=b,
        n_phi=n_phi, n_t=n_t,
    )
    return structured, cones, tuple(dual_blocks)
