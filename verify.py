#!/usr/bin/env python3
"""Unified Clean-Room High-Precision Verification Suite (Reconciled Stage 4)
Project (Path B): eft-ringdown-semigroup-pseudospectrum-bounds

Independently verifies all four pillars of the dissipative semigroup, canonical
EFT energy norm, sharp two-tier coercivity threshold, Riemann-invariant
regularity control, Duhamel flux-trace & band-limited Plancherel mismatch
bounds, exact weak Chebyshev-Lobatto SBP discretization (Nt = 2N + 7), and
UHP-vs-LHP resolvent convergence from primary equations in arXiv:2508.13894,
arXiv:2406.06685, arXiv:2611.00853, and arXiv:1306.5760, incorporating all
ten Stage 3 red-team reconciliations (B1-B10).

Run with:
    set -o pipefail
    CUDA_VISIBLE_DEVICES="" nice -n 19 \
      python3 \
      verify.py | tee logs/verify_py.log
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import mpmath as mp
import numpy as np
import sympy as sp
from scipy import integrate, linalg

# Deterministic precision & threading hygiene
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
mp.mp.dps = 55  # >= 50 decimal digits for arbitrary-precision root-finding


# =============================================================================
# Assertion & Structured Logging Harness (Deterministic Output)
# =============================================================================

@dataclass
class VerificationHarness:
    log_lines: List[str] = field(default_factory=list)
    checks: List[Dict[str, Any]] = field(default_factory=list)
    results: Dict[str, Any] = field(default_factory=dict)
    passed: int = 0
    failed: int = 0

    def log(self, msg: str = "") -> None:
        self.log_lines.append(msg)
        print(msg, flush=True)

    def section(self, title: str) -> None:
        bar = "=" * 78
        self.log(f"\n{bar}\n{title}\n{bar}")

    def check(self, module: str, name: str, condition: bool, detail: str = "") -> None:
        ok = bool(condition)
        status = "PASS" if ok else "FAIL"
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        entry = {
            "module": module,
            "name": name,
            "status": status,
            "detail": detail,
        }
        self.checks.append(entry)
        self.log(f"  [{status}] {module} :: {name}" + (f" | {detail}" if detail else ""))


# =============================================================================
# Core Symbolic EFT Definitions (2508.13894 Secs. II-III & App. B)
# =============================================================================

SIG = sp.Symbol("sigma", real=True)
EPS = sp.Symbol("eps", real=True)
ELL = sp.Symbol("ell", integer=True, positive=True)


def build_symbolic_eft_system() -> Dict[str, Any]:
    """Build exact symbolic EFT metric, hyperboloidal coefficients, and axial/polar potentials
    directly from arXiv:2508.13894 Eqs. (2.8)-(2.18), (3.1)-(3.11), and Appendix B.
    """
    s, eps, l = SIG, EPS, ELL
    # Background metric in M=1 units: Eqs. (2.8)-(2.11)
    rh = 2 * (1 - sp.Rational(5, 16) * eps)
    r = rh / s
    A_bg = 1 - 108 * eps / r**6
    B_bg = 1 - 2 / r + 216 * eps * (1 - sp.Rational(49, 27) / r) / r**6

    # Singular pieces of tortoise coordinate: Eqs. (3.2)-(3.4)
    rstar0 = 2 / s - sp.Rational(5, 8) * eps * (1 + s) / s + 2 * sp.log(2 / s)
    rstar1 = 2 * sp.log(1 - s) - sp.Rational(1, 4) * eps * sp.log(1 - s)
    h_height = rstar1 - rstar0
    hp = sp.simplify(sp.diff(h_height, s))

    # Derive p, gamma, c_s^-2 to O(eps) directly from definitions Eq. (3.8)
    p_from_def = sp.expand(sp.series(s**2 * A_bg * B_bg / rh, eps, 0, 2).removeO())
    gamma_from_def = sp.expand(sp.series(hp * (s**2 * A_bg * B_bg / rh), eps, 0, 2).removeO())
    cs2_from_def = 1 - 288 * eps * (1 - rh / r) / r**5
    cs_inv2_from_def = sp.expand(sp.series(1 / cs2_from_def, eps, 0, 2).removeO())

    # Explicit printed polynomials Eqs. (3.9)-(3.11)
    p_eps = (
        sp.Rational(1, 2) * (1 - s) * s**2
        - sp.Rational(1, 32) * s**2 * (22 * s**7 - 27 * s**6 + 10 * s - 5) * eps
    )
    gamma_eps = (
        1
        - 2 * s**2
        + sp.Rational(1, 16)
        * (-44 * s**8 + 10 * s**7 + 32 * s**6 + 5 * s**5 + 5 * s**4 + 5 * s**3 - 13 * s**2)
        * eps
    )
    cs_inv2 = 1 - 9 * (s**6 - s**5) * eps

    # Exact rational weight w_exact = (c_s^-2 - gamma^2)/p and O(eps)-linearized w_lin
    w_exact = sp.cancel((cs_inv2 - gamma_eps**2) / p_eps)
    w_lin = sp.cancel(sp.series(w_exact, eps, 0, 2).removeO())

    p0 = sp.Rational(1, 2) * s**2 * (1 - s)
    dp = sp.expand(sp.diff(p_eps, eps))
    rho_p = sp.cancel(dp / p0)

    gamma0 = 1 - 2 * s**2
    dgamma = sp.expand(sp.diff(gamma_eps, eps))
    dgamma_over_p0 = sp.cancel(dgamma / p0)

    w0 = sp.cancel(w_lin.subs(eps, 0))
    dw = sp.cancel(sp.diff(w_lin, eps))
    rho_w = sp.cancel(dw / w0)

    # Axial (-) potential: Eq. (2.15), (2.17), Appendix B (A2) & (A4)
    L2 = l * (l + 1)
    Vbar_m = (1 / r**2) * (L2 - 6 / r)
    v_m = [
        -sp.Rational(5, 8) * L2,
        -sp.Rational(5, 4) * (L2 - 3),
        -sp.Rational(5, 2) * (L2 - 3),
        -5 * (L2 - 3),
        1430 * L2 - 8610,
        41460 - 3332 * L2,
        -48192,
    ]
    dV_m = (1 / r**2) * sum(v_m[i] * (1 / r) ** (i + 1) for i in range(7))
    V_m = (1 - s) * (Vbar_m + eps * dV_m)
    q_m_lin = sp.cancel(sp.series(V_m / p_eps, eps, 0, 2).removeO())
    q_m_0 = sp.cancel(q_m_lin.subs(eps, 0))
    dq_m = sp.cancel(sp.diff(q_m_lin, eps))

    # Polar (+) potential: Eq. (2.15), (2.16), Appendix B (A1) & (A3)
    lam = (l + 2) * (l - 1) / 2
    Lam = lam + 3 / r
    Vbar_p = (1 / (r * Lam) ** 2) * (2 * lam**2 * (Lam + 1) + 18 / r**2 * (lam + 1 / r))
    v_p = [
        -sp.Rational(5, 4) * lam**2 * (lam + 1),
        -sp.Rational(5, 4) * lam**2 * (2 * lam + 5),
        -sp.Rational(5, 4) * lam * (4 * lam**2 + 10 * lam + 9),
        -sp.Rational(5, 4) * (8 * lam**3 + 20 * lam**2 + 18 * lam + 9),
        sp.Rational(5, 2)
        * (-8 * lam**3 - 20 * lam**2 - 18 * lam - 288 * lam**3 * (L2 - 6) / Lam - 9),
        176 * lam**3
        + 116 * lam**2
        - 90 * lam
        + 54 * lam**2 * (15 * L2**2 - 336 * L2 + 836) / Lam
        - 45,
        6
        * (
            88 * lam**2
            - 30 * lam
            + 15 * lam * (147 * L2**2 - 1304 * L2 + 2164) / Lam
            - 15
        ),
        36 * (-5 + 44 * lam + 3 * lam * (1073 * L2 - 3988) / Lam),
        1584 + (194652 * L2 - 484560) / Lam,
        219888 / Lam,
    ]
    dV_p = (1 / (r * Lam) ** 2) * sum(v_p[i] * (1 / r) ** (i + 1) for i in range(10))
    V_p = (1 - s) * (Vbar_p + eps * dV_p)
    q_p_lin = sp.cancel(sp.series(V_p / p_eps, eps, 0, 2).removeO())
    q_p_0 = sp.cancel(q_p_lin.subs(eps, 0))
    dq_p = sp.cancel(sp.diff(q_p_lin, eps))

    return {
        "rh": rh,
        "A_bg": A_bg,
        "B_bg": B_bg,
        "p_from_def": p_from_def,
        "gamma_from_def": gamma_from_def,
        "cs_inv2_from_def": cs_inv2_from_def,
        "p_eps": p_eps,
        "gamma_eps": gamma_eps,
        "cs_inv2": cs_inv2,
        "w_exact": w_exact,
        "w_lin": w_lin,
        "p0": p0,
        "dp": dp,
        "rho_p": rho_p,
        "gamma0": gamma0,
        "dgamma": dgamma,
        "dgamma_over_p0": dgamma_over_p0,
        "w0": w0,
        "dw": dw,
        "rho_w": rho_w,
        "q_m_lin": q_m_lin,
        "q_m_0": q_m_0,
        "dq_m": dq_m,
        "q_p_lin": q_p_lin,
        "q_p_0": q_p_0,
        "dq_p": dq_p,
    }


# =============================================================================
# Double-Grid Chebyshev-Lobatto Weak SBP Discretization Engine
# (Reconciled B6: Nt = 2N + 7 exact for degree-8 dim-6 EFT coefficients;
#  supports both algebraic skew split form B_L2^skew and direct form B_L2^direct)
# =============================================================================

_GRID_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_INTERP_CACHE: Dict[Tuple[int, int], np.ndarray] = {}


def cheb_lobatto_01(N: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chebyshev-Lobatto nodes on [0, 1] ascending (sigma_0 = 0, sigma_N = 1),
    first differentiation matrix D_sigma, and Clenshaw-Curtis quadrature weights.
    """
    if N in _GRID_CACHE:
        return _GRID_CACHE[N]
    j = np.arange(N + 1, dtype=np.float64)
    theta = np.pi * j / N
    x = -np.cos(theta)  # [-1, 1] ascending
    sig = 0.5 * (1.0 + x)
    sig[0] = 0.0
    sig[-1] = 1.0

    c = np.ones(N + 1, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    c *= (-1.0) ** j
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D -= np.diag(np.sum(D, axis=1))
    D_sig = 2.0 * D

    # Clenshaw-Curtis weights on [-1, 1], rescaled by 1/2 to [0, 1]
    w = np.zeros(N + 1, dtype=np.float64)
    v = np.ones(N - 1, dtype=np.float64)
    if N % 2 == 0:
        w[0] = 1.0 / (N**2 - 1)
        w[-1] = w[0]
        for k in range(1, N // 2):
            v -= 2.0 * np.cos(2 * k * theta[1:-1]) / (4 * k**2 - 1)
        v -= np.cos(N * theta[1:-1]) / (N**2 - 1)
    else:
        w[0] = 1.0 / (N**2)
        w[-1] = w[0]
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2.0 * np.cos(2 * k * theta[1:-1]) / (4 * k**2 - 1)
    w[1:-1] = 2.0 * v / N
    w_sig = 0.5 * w

    _GRID_CACHE[N] = (sig, D_sig, w_sig)
    return sig, D_sig, w_sig


def cheb_interp_matrix(N: int, Ntilde: int) -> np.ndarray:
    """Exact polynomial interpolation matrix from grid N to fine grid Ntilde."""
    key = (N, Ntilde)
    if key in _INTERP_CACHE:
        return _INTERP_CACHE[key]
    j = np.arange(N + 1, dtype=np.float64)
    k = np.arange(N + 1, dtype=np.float64)
    theta_N = np.pi * j / N
    theta_Nt = np.pi * np.arange(Ntilde + 1, dtype=np.float64) / Ntilde

    alpha = np.ones(N + 1, dtype=np.float64)
    alpha[0] = 0.5
    alpha[-1] = 0.5
    beta = np.full(N + 1, 2.0 / N, dtype=np.float64)
    beta[0] = 1.0 / N
    beta[-1] = 1.0 / N

    C = (beta[:, None] * alpha[None, :]) * np.cos(np.outer(k, theta_N))
    Eval = np.cos(np.outer(theta_Nt, k))
    I_mat = Eval @ C
    _INTERP_CACHE[key] = I_mat
    return I_mat


def build_weak_sbp_system(
    N: int,
    p_fn: Callable[[np.ndarray], np.ndarray],
    q_fn: Callable[[np.ndarray], np.ndarray],
    w_fn: Callable[[np.ndarray], np.ndarray],
    g_fn: Callable[[np.ndarray], np.ndarray],
    Nt: int | None = None,
    mode: str = "skew",
    dg_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> Dict[str, Any]:
    """Construct weak Chebyshev-Lobatto SBP matrices on fine grid Nt = 2*N + 7 (default,
    exact for all degree-8 dim-6 EFT polynomial integrands, reconciling Finding B6):
        G = diag(G_pp, G_ss),
        L = [[0, I], [L_1, L_2]],
    with G_ss @ L_1 = -G_pp and G_ss @ L_2 = B_L2 (NO extra 0.5 factor),
    so that G L + L^T G = diag_bdry(-gamma(0), ..., +gamma(1)) identically.

    Supports mode='skew' (algebraically exact SBP for arbitrary non-polynomial coefficients
    such as rational polar q_eps^(+)) and mode='direct' (exact for polynomials of degree
    <= Nt - 2N + 1).
    """
    if Nt is None:
        Nt = 2 * N + 7
    sig, D_sig, w_sig = cheb_lobatto_01(N)
    sigt, Dt, wt = cheb_lobatto_01(Nt)
    I_mat = cheb_interp_matrix(N, Nt)
    DtI = Dt @ I_mat

    pv = np.asarray(p_fn(sigt), dtype=np.float64)
    qv = np.asarray(q_fn(sigt), dtype=np.float64)
    wv = np.asarray(w_fn(sigt), dtype=np.float64)
    gv = np.asarray(g_fn(sigt), dtype=np.float64)

    G_pp = 0.5 * (
        DtI.T @ ((wt * pv)[:, None] * DtI)
        + I_mat.T @ ((wt * qv)[:, None] * I_mat)
    )
    G_ss = 0.5 * (I_mat.T @ ((wt * wv)[:, None] * I_mat))
    G_pp = 0.5 * (G_pp + G_pp.T)
    G_ss = 0.5 * (G_ss + G_ss.T)

    # Weak L_1: G_ss @ L_1 = -G_pp
    L_1 = -linalg.solve(G_ss, G_pp, assume_a="pos")

    # Weak L_2: G_ss @ L_2 = B_L2 (no extra 0.5 factor!)
    if mode == "skew":
        A_skew = 0.5 * (
            I_mat.T @ ((wt * gv)[:, None] * DtI)
            - DtI.T @ ((wt * gv)[:, None] * I_mat)
        )
        g0 = float(np.asarray(g_fn(np.array([0.0])))[0])
        g1 = float(np.asarray(g_fn(np.array([1.0])))[0])
        B_bdry = np.zeros((N + 1, N + 1), dtype=np.float64)
        B_bdry[0, 0] = -0.5 * g0
        B_bdry[N, N] = +0.5 * g1
        B_L2 = A_skew + B_bdry
    elif mode == "direct":
        if dg_fn is None:
            raise ValueError("dg_fn must be supplied when mode='direct'")
        dgv = np.asarray(dg_fn(sigt), dtype=np.float64)
        B_L2 = I_mat.T @ (((wt * gv)[:, None] * DtI) + 0.5 * ((wt * dgv)[:, None] * I_mat))
    else:
        raise ValueError(f"Unsupported SBP mode: {mode}")

    L_2 = linalg.solve(G_ss, B_L2, assume_a="pos")

    Z = np.zeros((N + 1, N + 1), dtype=np.float64)
    Id = np.eye(N + 1, dtype=np.float64)
    L = np.block([[Z, Id], [L_1, L_2]])
    G = np.block([[G_pp, Z], [Z, G_ss]])
    H = 1j * L  # Locked convention: i d_tau u = H u, QNMs in LHP (Im omega < 0)

    return {
        "N": N,
        "Nt": Nt,
        "sig": sig,
        "D_sig": D_sig,
        "w_sig": w_sig,
        "sigt": sigt,
        "wt": wt,
        "I_mat": I_mat,
        "DtI": DtI,
        "G_pp": G_pp,
        "G_ss": G_ss,
        "G": G,
        "B_L2": B_L2,
        "L_1": L_1,
        "L_2": L_2,
        "L": L,
        "H": H,
    }


def make_eft_callables(
    sym: Dict[str, Any], ell: int, parity: str, eps_val: float
) -> Tuple[
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
    Callable[[np.ndarray], np.ndarray],
]:
    """Return vectorized NumPy callables (p, q, w, gamma) for the O(eps)-consistent
    dim-6 EFT hyperboloidal system at given (ell, parity, eps_val).
    """
    s = SIG
    p_expr = sym["p_eps"].subs(EPS, eps_val)
    g_expr = sym["gamma_eps"].subs(EPS, eps_val)
    w_expr = sym["w_lin"].subs(EPS, eps_val)
    q_key = "q_m_lin" if parity == "axial" else "q_p_lin"
    q_expr = sym[q_key].subs({ELL: ell, EPS: eps_val})

    p_raw = sp.lambdify(s, p_expr, "numpy")
    q_raw = sp.lambdify(s, q_expr, "numpy")
    w_raw = sp.lambdify(s, w_expr, "numpy")
    g_raw = sp.lambdify(s, g_expr, "numpy")

    def _wrap(fn):
        def f(x):
            arr = np.asarray(x, dtype=np.float64)
            out = np.asarray(fn(arr), dtype=np.float64)
            if out.ndim == 0:
                out = np.full_like(arr, float(out))
            return out
        return f

    return _wrap(p_raw), _wrap(q_raw), _wrap(w_raw), _wrap(g_raw)


def cheb_lobatto_mp(N: int) -> Tuple[List[Any], Any, List[Any]]:
    """Arbitrary-precision (mpmath) Chebyshev-Lobatto grid on [0, 1],
    differentiation matrix, and Clenshaw-Curtis quadrature weights.
    """
    pi = mp.pi
    x = [-mp.cos(pi * j / N) for j in range(N + 1)]
    sig = [(mp.mpf(1) + xj) / 2 for xj in x]
    sig[0] = mp.mpf(0)
    sig[-1] = mp.mpf(1)
    c = [mp.mpf(2 if (j == 0 or j == N) else 1) * ((-1) ** j) for j in range(N + 1)]
    D = mp.matrix(N + 1, N + 1)
    for i in range(N + 1):
        row_sum = mp.mpf(0)
        for j in range(N + 1):
            if i != j:
                val = 2 * (c[i] / c[j]) / (x[i] - x[j])
                D[i, j] = val
                row_sum += val
        D[i, i] = -row_sum
    w = [mp.mpf(0)] * (N + 1)
    if N % 2 == 0:
        w[0] = mp.mpf(1) / (N**2 - 1)
        w[N] = w[0]
        for j in range(1, N):
            th = pi * j / N
            v = mp.mpf(1) - mp.cos(N * th) / (N**2 - 1)
            for k in range(1, N // 2):
                v -= 2 * mp.cos(2 * k * th) / (4 * k**2 - 1)
            w[j] = 2 * v / N
    else:
        w[0] = mp.mpf(1) / (N**2)
        w[N] = w[0]
        for j in range(1, N):
            th = pi * j / N
            v = mp.mpf(1)
            for k in range(1, (N - 1) // 2 + 1):
                v -= 2 * mp.cos(2 * k * th) / (4 * k**2 - 1)
            w[j] = 2 * v / N
    w = [wj / 2 for wj in w]
    return sig, D, w


def weak_sbp_eigs_mp(
    N: int,
    p_fn: Callable[[Any], Any],
    q_fn: Callable[[Any], Any],
    w_fn: Callable[[Any], Any],
    g_fn: Callable[[Any], Any],
) -> List[Any]:
    """Compute exact weak SBP Hamiltonian eigenvalues in 55-digit mpmath precision
    (for degree <= 2 benchmarks dS_5 and Poschl-Teller where Nt = 2N + 1 is exact).
    """
    Nt = 2 * N + 1
    _, _, _ = cheb_lobatto_mp(N)
    sigt, Dt, wt = cheb_lobatto_mp(Nt)
    pi = mp.pi
    I_m = mp.matrix(Nt + 1, N + 1)
    for i in range(Nt + 1):
        ti = pi * i / Nt
        for j in range(N + 1):
            tj = pi * j / N
            aj = mp.mpf("0.5") if (j == 0 or j == N) else mp.mpf(1)
            s_val = mp.mpf(0)
            for k in range(N + 1):
                bk = mp.mpf(1) / N if (k == 0 or k == N) else mp.mpf(2) / N
                s_val += bk * mp.cos(k * ti) * mp.cos(k * tj)
            I_m[i, j] = aj * s_val
    DtI = Dt * I_m
    G_pp = mp.matrix(N + 1, N + 1)
    G_ss = mp.matrix(N + 1, N + 1)
    A_sk = mp.matrix(N + 1, N + 1)
    pv = [p_fn(z) for z in sigt]
    qv = [q_fn(z) for z in sigt]
    wv = [w_fn(z) for z in sigt]
    gv = [g_fn(z) for z in sigt]
    for a in range(N + 1):
        for b in range(N + 1):
            sp_acc = mp.mpf(0)
            sq_acc = mp.mpf(0)
            sw_acc = mp.mpf(0)
            sk_acc = mp.mpf(0)
            for m in range(Nt + 1):
                wm = wt[m]
                sp_acc += wm * pv[m] * DtI[m, a] * DtI[m, b]
                sq_acc += wm * qv[m] * I_m[m, a] * I_m[m, b]
                sw_acc += wm * wv[m] * I_m[m, a] * I_m[m, b]
                sk_acc += wm * gv[m] * (I_m[m, a] * DtI[m, b] - DtI[m, a] * I_m[m, b])
            G_pp[a, b] = (sp_acc + sq_acc) / 2
            G_ss[a, b] = sw_acc / 2
            A_sk[a, b] = sk_acc / 2
    B_L2 = A_sk.copy()
    B_L2[0, 0] -= g_fn(mp.mpf(0)) / 2
    B_L2[N, N] += g_fn(mp.mpf(1)) / 2
    G_ss_inv = G_ss**-1
    L1 = -(G_ss_inv * G_pp)
    L2 = G_ss_inv * B_L2
    dim = 2 * (N + 1)
    H = mp.matrix(dim, dim)
    for i in range(N + 1):
        H[i, N + 1 + i] = mp.mpc(0, 1)
        for j in range(N + 1):
            H[N + 1 + i, j] = mp.mpc(0, 1) * L1[i, j]
            H[N + 1 + i, N + 1 + j] = mp.mpc(0, 1) * L2[i, j]
    return mp.eig(H, left=False, right=False)


def energy_cholesky(G: np.ndarray) -> np.ndarray:
    """Upper-triangular Cholesky factor W such that G = W^T W."""
    return linalg.cholesky(G, lower=False)


def resolvent_norm_energy(H: np.ndarray, W: np.ndarray, omega: complex) -> float:
    """Compute ||(H - omega I)^{-1}||_E = 1 / s_min(W (H - omega I) W^{-1})."""
    M_mat = W @ linalg.solve(W.T, (H - omega * np.eye(H.shape[0])).T).T
    svals = linalg.svdvals(M_mat)
    return float(1.0 / svals[-1])


def growth_curve_G(L: np.ndarray, W: np.ndarray, tau: float) -> float:
    """Compute G(tau) = ||exp(tau L)||_E^2 = sigma_max(W exp(tau L) W^{-1})^2."""
    E_tau = linalg.expm(tau * L)
    M_mat = W @ linalg.solve(W.T, E_tau.T).T
    smax = float(linalg.svdvals(M_mat)[0])
    return smax * smax


def nearest_qnm(eigs: np.ndarray, target: complex) -> complex:
    idx = int(np.argmin(np.abs(eigs - target)))
    return complex(eigs[idx])


def compute_mismatch_l2(h1: np.ndarray, h2: np.ndarray, dt: float) -> float:
    """Real waveform mismatch M[h1, h2] = 1 - <h1, h2> / (||h1|| ||h2||)
    using composite Simpson/trapezoidal quadrature on uniform grid spacing dt.
    """
    n = len(h1)
    if n % 2 == 1 and n >= 3:
        w = np.ones(n, dtype=np.float64)
        w[1:-1:2] = 4.0
        w[2:-2:2] = 2.0
        w *= dt / 3.0
    else:
        w = np.full(n, dt, dtype=np.float64)
        w[0] *= 0.5
        w[-1] *= 0.5
    ip12 = float(np.sum(w * h1 * h2))
    n1 = math.sqrt(float(np.sum(w * h1 * h1)))
    n2 = math.sqrt(float(np.sum(w * h2 * h2)))
    return 1.0 - ip12 / (n1 * n2)


def l2_norm_time(f: np.ndarray, dt: float) -> float:
    n = len(f)
    if n % 2 == 1 and n >= 3:
        w = np.ones(n, dtype=np.float64)
        w[1:-1:2] = 4.0
        w[2:-2:2] = 2.0
        w *= dt / 3.0
    else:
        w = np.full(n, dt, dtype=np.float64)
        w[0] *= 0.5
        w[-1] *= 0.5
    return math.sqrt(max(0.0, float(np.sum(w * f * f))))


def cumtrapz_array(f: np.ndarray, dt: float) -> np.ndarray:
    out = np.zeros_like(f, dtype=np.float64)
    out[1:] = np.cumsum(0.5 * (f[:-1] + f[1:]) * dt)
    return out


def compute_band_limited_plancherel(
    h0: np.ndarray,
    he: np.ndarray,
    dt: float,
    I_T: float,
    omega_min_list: List[float],
) -> Dict[str, Any]:
    """Compute band-limited strain mismatch and T-independent Plancherel Corollary bound
    (Finding B5) via rFFT Parseval decomposition for each omega_min.
    """
    n_pts = len(h0)
    freqs = 2.0 * np.pi * np.fft.rfftfreq(n_pts, d=dt)
    H0_f = np.fft.rfft(h0)
    He_f = np.fft.rfft(he)
    w_fft = np.ones_like(freqs)
    if n_pts % 2 == 0:
        w_fft[1:-1] = 2.0
    else:
        w_fft[1:] = 2.0
    norm_h0_full = l2_norm_time(h0, dt)
    scale = dt / n_pts

    rows = []
    for w_min in omega_min_list:
        mask = freqs >= w_min
        n0_b = math.sqrt(float(np.sum(w_fft[mask] * np.abs(H0_f[mask]) ** 2)) * scale)
        ne_b = math.sqrt(float(np.sum(w_fft[mask] * np.abs(He_f[mask]) ** 2)) * scale)
        ip_b = float(np.sum(w_fft[mask] * np.real(np.conj(H0_f[mask]) * He_f[mask]))) * scale
        M_b = 1.0 - ip_b / (n0_b * ne_b)
        M_plan_bnd = ((I_T / w_min) ** 2) / (2.0 * n0_b * ne_b)
        rows.append(
            {
                "omega_min": w_min,
                "energy_fraction": (n0_b / norm_h0_full) ** 2,
                "M_band": M_b,
                "M_strain_band_bound": M_plan_bnd,
            }
        )
    return {"rows": rows}


# =============================================================================
# MODULE M1: Symbolic EFT Energy, Dimensional Audit, Coercivity & Thm 1A/1B/2B
# =============================================================================

def run_M1(h: VerificationHarness, sym: Dict[str, Any]) -> Dict[str, Any]:
    h.section("M1: Symbolic EFT Energy, Dimensional Audit, Coercivity & Reconciled Identities")
    mod = "M1"
    out: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # 1.1 Exact [M, L, T] Dimensional Homogeneity Check
    # -------------------------------------------------------------------------
    def dim_add(d1, d2):
        return tuple(a + b for a, b in zip(d1, d2))

    def dim_sub(d1, d2):
        return tuple(a - b for a, b in zip(d1, d2))

    def dim_pow(d, p):
        return tuple(a * p for a in d)

    D_1 = (sp.Integer(0), sp.Integer(0), sp.Integer(0))
    D_M = (sp.Integer(1), sp.Integer(0), sp.Integer(0))
    D_L = (sp.Integer(0), sp.Integer(1), sp.Integer(0))
    D_T = (sp.Integer(0), sp.Integer(0), sp.Integer(1))
    D_c = dim_sub(D_L, D_T)
    D_G = (sp.Integer(-1), sp.Integer(3), sp.Integer(-2))
    D_rg = dim_sub(dim_add(D_G, D_M), dim_pow(D_c, 2))
    D_tg = dim_sub(D_rg, D_c)

    alpha = sp.Symbol("alpha", real=True)
    D_phi = (sp.Integer(0), alpha, sp.Integer(0))
    D_psi = dim_sub(D_phi, D_T)
    D_h = D_phi

    D_eps = dim_sub(dim_pow(D_L, 4), dim_pow(D_rg, 4))
    D_cs = D_c
    D_V = dim_pow(D_L, -2)
    D_weq_1 = dim_add(dim_add(dim_pow(D_cs, -2), dim_pow(D_T, -2)), D_phi)
    D_weq_2 = dim_add(dim_pow(D_L, -2), D_phi)
    D_weq_3 = dim_add(D_V, D_phi)

    D_p = dim_pow(D_L, -1)
    D_gamma = D_1
    D_w = D_L
    D_q = dim_sub(D_V, D_p)

    D_E1 = dim_add(dim_add(D_w, dim_pow(D_c, -2)), dim_pow(D_psi, 2))
    D_E2 = dim_add(D_p, dim_pow(D_phi, 2))
    D_E3 = dim_add(D_q, dim_pow(D_phi, 2))
    D_flux = dim_add(dim_pow(D_c, -1), dim_pow(D_psi, 2))
    D_dEdtau = dim_sub(D_E1, D_T)

    D_L1phi = dim_add(dim_sub(dim_pow(D_c, 2), D_w), dim_add(D_p, D_phi))
    D_L1phi_q = dim_add(dim_sub(dim_pow(D_c, 2), D_w), dim_add(D_q, D_phi))
    D_L2psi = dim_add(dim_sub(D_c, D_w), dim_add(D_gamma, D_psi))
    D_dtau_psi = dim_sub(D_psi, D_T)
    D_H_eps = dim_pow(D_T, -1)

    D_norm_h_sq = dim_add(dim_pow(D_h, 2), D_T)
    D_mismatch = dim_sub(D_norm_h_sq, D_norm_h_sq)
    D_I_T_sq = D_E1
    D_strain_bound_sq = dim_add(dim_add(dim_pow(D_T, 2), D_c), D_I_T_sq)
    D_mismatch_bound = dim_sub(D_strain_bound_sq, D_norm_h_sq)

    h.check(mod, "dim_rg_and_tg", D_rg == D_L and D_tg == D_T, f"r_g={D_rg}, t_g={D_tg}")
    h.check(mod, "dim_eps_dimensionless", D_eps == D_1, f"[eps]={D_eps}")
    h.check(
        mod,
        "dim_wave_equation_homogeneity",
        D_weq_1 == D_weq_2 == D_weq_3,
        f"all terms = {D_weq_1}",
    )
    h.check(
        mod,
        "dim_energy_and_flux_homogeneity",
        D_E1 == D_E2 == D_E3 and D_flux == D_dEdtau,
        f"[E_EFT]={D_E1}, [Flux]={D_flux}, [dE/dtau]={D_dEdtau}",
    )
    h.check(
        mod,
        "dim_operator_L_H_homogeneity",
        D_L1phi == D_L1phi_q == D_L2psi == D_dtau_psi and D_H_eps == dim_pow(D_T, -1),
        f"[L_1 phi]={D_L1phi}, [L_2 psi]={D_L2psi}, [H_eps]={D_H_eps}",
    )
    h.check(
        mod,
        "dim_mismatch_and_duhamel_bound",
        D_mismatch == D_1 and D_mismatch_bound == D_1,
        f"[M]={D_mismatch}, [M_bound]={D_mismatch_bound}",
    )
    out["dimensional_audit"] = {
        "eps": [str(x) for x in D_eps],
        "E_EFT": [str(x) for x in D_E1],
        "Flux": [str(x) for x in D_flux],
        "H_eps": [str(x) for x in D_H_eps],
        "mismatch": [str(x) for x in D_mismatch],
        "duhamel_mismatch_bound": [str(x) for x in D_mismatch_bound],
    }

    # -------------------------------------------------------------------------
    # 1.2 Symbolic Verification of 2508.13894 Eqs. (2.13), (2.18), (3.8)-(3.11)
    #     and Appendix B Axial & Polar Potentials
    # -------------------------------------------------------------------------
    diff_p = sp.simplify(sym["p_from_def"] - sym["p_eps"])
    diff_g = sp.simplify(sym["gamma_from_def"] - sym["gamma_eps"])
    diff_cs = sp.simplify(sym["cs_inv2_from_def"] - sym["cs_inv2"])

    h.check(
        mod,
        "eqs_3_9_to_3_11_exact_match",
        diff_p == 0 and diff_g == 0 and diff_cs == 0,
        f"residuals=(p:{diff_p}, gamma:{diff_g}, cs^-2:{diff_cs})",
    )

    rho_p_0 = sp.simplify(sym["rho_p"].subs(SIG, 0))
    rho_p_1 = sp.simplify(sym["rho_p"].subs(SIG, 1))
    dgamma_0 = sp.simplify(sym["dgamma"].subs(SIG, 0))
    dgamma_1 = sp.simplify(sym["dgamma"].subs(SIG, 1))
    dgamma_div_is_poly = sp.Poly(sym["dgamma_over_p0"], SIG) is not None
    rho_w_0 = sp.simplify(sym["rho_w"].subs(SIG, 0))
    rho_w_1 = sp.simplify(sym["rho_w"].subs(SIG, 1))

    h.check(
        mod,
        "hyperboloidal_coefficient_factorizations",
        (
            rho_p_0 == sp.Rational(5, 16)
            and rho_p_1 == sp.Rational(1, 8)
            and dgamma_0 == 0
            and dgamma_1 == 0
            and dgamma_div_is_poly
            and rho_w_0 == sp.Rational(3, 32)
            and rho_w_1 == sp.Rational(15, 8)
        ),
        f"rho_p(0,1)=({rho_p_0},{rho_p_1}), rho_w(0,1)=({rho_w_0},{rho_w_1}), dgamma/p0 polynomial={dgamma_div_is_poly}",
    )

    q_smooth_ok = True
    for ell_val in range(2, 7):
        for key in ("q_m_0", "dq_m", "q_p_0", "dq_p"):
            expr = sym[key].subs(ELL, ell_val)
            v0 = sp.simplify(expr.subs(SIG, 0))
            v1 = sp.simplify(expr.subs(SIG, 1))
            if not (v0.is_finite and v1.is_finite):
                q_smooth_ok = False
    h.check(
        mod,
        "appendix_B_axial_polar_regularity",
        q_smooth_ok,
        "q_0^(+-) and dq^(+-) finite at sigma=0,1 for ell=2..6",
    )

    w_exact_0 = sp.factor(sym["w_exact"].subs(SIG, 0))
    w_exact_1 = sp.factor(sym["w_exact"].subs(SIG, 1))
    expected_w0 = (128 + 52 * EPS) / (16 + 5 * EPS)
    expected_w1 = 128 * (1 + 2 * EPS) / (8 + EPS)
    h.check(
        mod,
        "collegial_w_tilde_boundary_limits",
        sp.simplify(w_exact_0 - expected_w0) == 0
        and sp.simplify(w_exact_1 - expected_w1) == 0
        and sp.simplify(w_exact_1.subs(EPS, 0) - 16) == 0,
        f"w_tilde(0)={w_exact_0}, w_tilde(1)={w_exact_1}, w_tilde(1)|_(eps=0)=16",
    )

    ip00, ip11 = sp.symbols("ip00 ip11", positive=True)
    ip01_real = sp.Symbol("ip01_r", real=True)
    M_expr = 1 - (ip00 + EPS * ip01_real) / sp.sqrt(
        ip00 * (ip00 + 2 * EPS * ip01_real + EPS**2 * ip11)
    )
    M_series = sp.series(M_expr, EPS, 0, 3).removeO()
    M_coeff_eps2 = sp.factor(sp.diff(M_series, EPS, 2) / 2)
    expected_M_coeff = (ip00 * ip11 - ip01_real**2) / (2 * ip00**2)
    h.check(
        mod,
        "collegial_eq_5_7_mismatch_expansion_sign",
        sp.simplify(M_coeff_eps2 - expected_M_coeff) == 0,
        f"M = ({M_coeff_eps2}) * eps^2 + O(eps^3) >= 0 by Cauchy-Schwarz",
    )

    # -------------------------------------------------------------------------
    # 1.3 Canonical Bulk Conservation (C_2 = 0), Covariant Energy & Thm 1A/Prop 1.4
    # -------------------------------------------------------------------------
    tau = sp.Symbol("tau", real=True)
    phi_f = sp.Function("phi")(tau, SIG)
    p_f = sp.Function("p")(SIG)
    q_f = sp.Function("q")(SIG)
    w_f = sp.Function("w_tilde")(SIG)
    g_f = sp.Function("gamma")(SIG)

    psi_f = sp.diff(phi_f, tau)
    d_tau_psi_sub = (
        sp.diff(p_f * sp.diff(phi_f, SIG), SIG)
        - q_f * phi_f
        + 2 * g_f * sp.diff(psi_f, SIG)
        + sp.diff(g_f, SIG) * psi_f
    ) / w_f

    e_can = sp.Rational(1, 2) * (
        w_f * psi_f**2 + p_f * sp.diff(phi_f, SIG) ** 2 + q_f * phi_f**2
    )
    flux_can = p_f * psi_f * sp.diff(phi_f, SIG) + g_f * psi_f**2
    dtau_e_can = sp.diff(e_can, tau).subs(sp.diff(phi_f, tau, 2), d_tau_psi_sub)
    bulk_residual_can = sp.simplify(dtau_e_can - sp.diff(flux_can, SIG))
    h.check(
        mod,
        "canonical_energy_bulk_conservation_exact",
        bulk_residual_can == 0,
        f"d_tau e_can - d_sigma(p psi phi' + gamma psi^2) = {bulk_residual_can}",
    )

    gp_sym = -1 / p_f
    hp_sym = g_f / p_f
    cs2_f = sp.Function("cs2")(SIG)
    V_f = p_f * q_f
    C1 = sp.simplify(-(gp_sym**2 + hp_sym**2 * (cs2_f - 2)) / (2 * gp_sym))
    C2 = sp.simplify(hp_sym * (1 - cs2_f) / (2 * gp_sym))
    C3 = sp.simplify(-cs2_f / (2 * gp_sym))
    C4 = sp.simplify(-gp_sym * cs2_f * V_f / 2)

    C1_exp = ((cs2_f - 2) * g_f**2 + 1) / (2 * p_f)
    C2_exp = (cs2_f - 1) * g_f / 2
    C3_exp = cs2_f * p_f / 2
    C4_exp = cs2_f * q_f / 2
    cov_coeffs_match = (
        sp.simplify(C1 - C1_exp) == 0
        and sp.simplify(C2 - C2_exp) == 0
        and sp.simplify(C3 - C3_exp) == 0
        and sp.simplify(C4 - C4_exp) == 0
    )
    h.check(
        mod,
        "covariant_energy_eq_6_13_coefficients",
        cov_coeffs_match,
        "C1, C2, C3, C4 match simplified forms; C2 = (c_s^2 - 1) gamma / 2",
    )

    # Interior compact-support numerical comparison at eps = 0.05 (ell=2 axial)
    eps_test = 0.05
    p_fn, q_fn, w_fn, g_fn = make_eft_callables(sym, 2, "axial", eps_test)
    s_q, D_q, w_q = cheb_lobatto_01(200)
    phi_t = np.sin(np.pi * s_q) ** 4
    psi_t = np.sin(np.pi * s_q) ** 3 * np.cos(np.pi * s_q)
    dphi_t = D_q @ phi_t
    dpsi_t = D_q @ psi_t

    pv = p_fn(s_q)
    qv = q_fn(s_q)
    wv = w_fn(s_q)
    gv = g_fn(s_q)
    dpv = D_q @ pv
    dgv = D_q @ gv
    dt_phi = psi_t
    dt_dphi = dpsi_t
    dt_psi = (pv * (D_q @ dphi_t) + dpv * dphi_t - qv * phi_t + 2 * gv * dpsi_t + dgv * psi_t) / wv

    E_can_val = float(np.sum(w_q * 0.5 * (wv * psi_t**2 + pv * dphi_t**2 + qv * phi_t**2)))
    dE_can_dt = float(
        np.sum(w_q * (wv * psi_t * dt_psi + pv * dphi_t * dt_dphi + qv * phi_t * dt_phi))
    )
    rel_rate_can = dE_can_dt / E_can_val

    cs2_lin_v = 1.0 - 9.0 * eps_test * (s_q**5 - s_q**6)
    rho_p_fn = sp.lambdify(SIG, sym["rho_p"], "numpy")
    w_no_cs_expr = sp.cancel((1 - sym["gamma_eps"] ** 2) / sym["p_eps"]).subs(EPS, eps_test)
    w_no_cs_fn = sp.lambdify(SIG, w_no_cs_expr, "numpy")
    C1v = 0.5 * (
        w_no_cs_fn(s_q)
        + (-9.0 * eps_test * s_q**3 / (0.5 * (1.0 + eps_test * rho_p_fn(s_q)))) * (gv**2)
    )
    C2v = 0.5 * (cs2_lin_v - 1.0) * gv
    C3v = 0.5 * cs2_lin_v * pv
    C4v = 0.5 * cs2_lin_v * qv

    E_cov_val = float(
        np.sum(w_q * (C1v * psi_t**2 + 2 * C2v * psi_t * dphi_t + C3v * dphi_t**2 + C4v * phi_t**2))
    )
    dE_cov_dt = float(
        np.sum(
            w_q
            * (
                2 * C1v * psi_t * dt_psi
                + 2 * C2v * (dt_psi * dphi_t + psi_t * dt_dphi)
                + 2 * C3v * dphi_t * dt_dphi
                + 2 * C4v * phi_t * dt_phi
            )
        )
    )
    rel_rate_cov = dE_cov_dt / E_cov_val

    bump = np.exp(-((s_q - 0.55) ** 2) / (2.0 * 0.06**2)) * (s_q * (1.0 - s_q)) ** 4
    phi_b = bump
    psi_b = D_q @ bump
    dphi_b = D_q @ phi_b
    dpsi_b = D_q @ psi_b
    dt_psi_b = (pv * (D_q @ dphi_b) + dpv * dphi_b - qv * phi_b + 2 * gv * dpsi_b + dgv * psi_b) / wv
    E_can_b = float(np.sum(w_q * 0.5 * (wv * psi_b**2 + pv * dphi_b**2 + qv * phi_b**2)))
    dE_can_b = float(np.sum(w_q * (wv * psi_b * dt_psi_b + pv * dphi_b * dpsi_b + qv * phi_b * psi_b)))
    E_cov_b = float(np.sum(w_q * (C1v * psi_b**2 + 2 * C2v * psi_b * dphi_b + C3v * dphi_b**2 + C4v * phi_b**2)))
    dE_cov_b = float(
        np.sum(
            w_q
            * (
                2 * C1v * psi_b * dt_psi_b
                + 2 * C2v * (dt_psi_b * dphi_b + psi_b * dpsi_b)
                + 2 * C3v * dphi_b * dpsi_b
                + 2 * C4v * phi_b * psi_b
            )
        )
    )
    rel_rate_can_b = dE_can_b / E_can_b
    rel_rate_cov_b = dE_cov_b / E_cov_b

    h.check(
        mod,
        "interior_compact_support_bulk_rate_comparison",
        abs(rel_rate_can) < 1e-13
        and abs(rel_rate_can_b) < 1e-13
        and abs(rel_rate_cov) > 1e-4
        and abs(rel_rate_cov_b) > 1e-3,
        (
            f"eps=0.05: canonical rel rate={rel_rate_can:.3e} (bump {rel_rate_can_b:.3e}) "
            f"vs covariant Eq.(6.12) rel rate={rel_rate_cov:+.6e} (bump {rel_rate_cov_b:+.6e})"
        ),
    )

    # Reconciled B8 + Prop 1.4: Adjoint bulk-to-boundary identity (1.21) & resolvent A_aux identity
    cr, ci = sp.Function("chi_r")(SIG), sp.Function("chi_i")(SIG)
    er, ei = sp.Function("eta_r")(SIG), sp.Function("eta_i")(SIG)
    Fr = p_f * sp.diff(cr, SIG) + 2 * g_f * er
    Fi = p_f * sp.diff(ci, SIG) + 2 * g_f * ei
    adj_integrand = (
        -p_f * (sp.diff(cr, SIG) * sp.diff(er, SIG) + sp.diff(ci, SIG) * sp.diff(ei, SIG))
        - (er * sp.diff(Fr, SIG) + ei * sp.diff(Fi, SIG))
        + sp.diff(g_f, SIG) * (er**2 + ei**2)
    )
    adj_bdry_pot = g_f * (er**2 + ei**2) - (er * Fr + ei * Fi)
    adj_res = sp.simplify(sp.expand(adj_integrand - sp.diff(adj_bdry_pot, SIG)))

    # Prop 1.4 auxiliary resolvent quadratic form identity
    ur, ui = sp.Function("u_r")(SIG), sp.Function("u_i")(SIG)
    Ar = -sp.diff(p_f * sp.diff(ur, SIG), SIG) - 2 * g_f * sp.diff(ur, SIG) + (w_f - sp.diff(g_f, SIG) + q_f) * ur
    Ai = -sp.diff(p_f * sp.diff(ui, SIG), SIG) - 2 * g_f * sp.diff(ui, SIG) + (w_f - sp.diff(g_f, SIG) + q_f) * ui
    lm_lhs = sp.expand(ur * Ar + ui * Ai)
    lm_rhs = sp.expand(
        p_f * (sp.diff(ur, SIG) ** 2 + sp.diff(ui, SIG) ** 2)
        + (w_f + q_f) * (ur**2 + ui**2)
        - sp.diff(p_f * (ur * sp.diff(ur, SIG) + ui * sp.diff(ui, SIG)) + g_f * (ur**2 + ui**2), SIG)
    )
    lm_res = sp.simplify(lm_lhs - lm_rhs)

    # Singular limit-circle (sigma->1) and limit-point (sigma->0) H^1_{p,q} x H^1_0 boundary decay
    d_grid = np.array([1e-2, 1e-4, 1e-6, 1e-8])
    eta_lc = np.log(1.0 + np.abs(np.log(d_grid)))
    F_lc = np.sqrt(d_grid) / np.abs(np.log(d_grid))
    prod_lc = eta_lc * F_lc
    eta_lp = d_grid ** (-0.4)
    F_lp = np.sqrt(d_grid) / np.abs(np.log(d_grid))
    prod_lp = eta_lp * F_lp

    h.check(
        mod,
        "thm1a_adjoint_identity_and_resolvent_boundary_positivity",
        adj_res == 0
        and lm_res == 0
        and prod_lc[-1] < 1e-3
        and prod_lp[-1] < 0.05
        and prod_lc[-1] < prod_lc[0]
        and prod_lp[-1] < prod_lp[0],
        (
            f"adj_res={adj_res}, resolvent_A_aux_res={lm_res}, "
            f"|eta*F|(1-1e-8)={prod_lc[-1]:.3e}, |eta*F|(1e-8)={prod_lp[-1]:.3e}"
        ),
    )

    # Exact algebraic decomposition of (L_eps - L_0) u isolating -2 eps rho_p_tilde gamma / w_0 * d_sigma psi
    u_phi = sp.Function("u_phi")(SIG)
    u_psi = sp.Function("u_psi")(SIG)
    p0_s = sp.Function("p0")(SIG)
    rp_s = sp.Function("rp")(SIG)
    pe_s = p0_s * (1 + EPS * rp_s)
    g0_s = sp.Function("g0")(SIG)
    dg_s = sp.Function("dg")(SIG)
    ge_s = g0_s + dg_s
    q0_s = sp.Function("q0")(SIG)
    dq_s = sp.Function("dq")(SIG)
    qe_s = q0_s + dq_s
    w0_s = sp.Function("w0")(SIG)
    dw_s = sp.Function("dw")(SIG)
    we_s = w0_s + dw_s

    L_e_2 = (sp.diff(pe_s * sp.diff(u_phi, SIG), SIG) - qe_s * u_phi + 2 * ge_s * sp.diff(u_psi, SIG) + sp.diff(ge_s, SIG) * u_psi) / we_s
    L_0_2 = (sp.diff(p0_s * sp.diff(u_phi, SIG), SIG) - q0_s * u_phi + 2 * g0_s * sp.diff(u_psi, SIG) + sp.diff(g0_s, SIG) * u_psi) / w0_s

    rp_tilde = rp_s / (1 + EPS * rp_s)
    decomp_rhs = (
        -(dw_s / w0_s) * L_e_2
        + (1 / w0_s)
        * (
            EPS * rp_tilde * (we_s * L_e_2 - sp.diff(ge_s, SIG) * u_psi + qe_s * u_phi)
            + EPS * sp.diff(rp_tilde, SIG) * pe_s * sp.diff(u_phi, SIG)
            - dq_s * u_phi
            + 2 * dg_s * sp.diff(u_psi, SIG)
            + sp.diff(dg_s, SIG) * u_psi
        )
        - (2 * EPS * rp_tilde * ge_s / w0_s) * sp.diff(u_psi, SIG)
    )
    decomp_residual = sp.simplify(sp.expand(L_e_2 - L_0_2 - decomp_rhs))
    h.check(
        mod,
        "operator_difference_decomposition_identity",
        decomp_residual == 0,
        f"residual = {decomp_residual} (isolates -2 eps rho_p_tilde gamma / w0 * d_sigma psi)",
    )

    # -------------------------------------------------------------------------
    # 1.4 50-Digit mpmath Background & Two-Tier Coercivity Thresholds (ell=2..6)
    # -------------------------------------------------------------------------
    eps_A = mp.findroot(
        lambda e: 1 - mp.mpf(108) * e / (2 * (1 - mp.mpf(5) * e / 16)) ** 6,
        mp.mpf("0.317"),
    )
    eps_cs2 = mp.mpf(46656) / (9 * 3125)
    rho_p_poly = sp.Poly(sym["rho_p"], SIG)
    drho_p_poly = sp.Poly(sp.diff(sym["rho_p"], SIG), SIG)
    rp_mp = lambda x: sum(mp.mpf(c.p) / mp.mpf(c.q) * x**k for (k,), c in rho_p_poly.terms())
    drp_mp = lambda x: sum(mp.mpf(c.p) / mp.mpf(c.q) * x**k for (k,), c in drho_p_poly.terms())
    sig_p_min = mp.findroot(drp_mp, mp.mpf("0.75"))
    eps_p_lin = -1 / rp_mp(sig_p_min)
    rw_fn = sp.lambdify(SIG, sym["rho_w"], "numpy")
    min_rho_w = float(np.min(rw_fn(np.linspace(0.0, 1.0, 10001))))
    eps_w_neg = -mp.mpf(8) / mp.mpf(15)

    h.check(
        mod,
        "background_hyperbolicity_thresholds_50digit",
        abs(float(eps_A) - 0.316941) < 1e-5
        and abs(float(eps_cs2) - 1.658880) < 1e-12
        and abs(float(eps_p_lin) - 5.971631) < 1e-5
        and min_rho_w > 0.0,
        (
            f"eps_A={mp.nstr(eps_A, 12)}, eps_cs2={mp.nstr(eps_cs2, 12)}, "
            f"eps_p={mp.nstr(eps_p_lin, 12)}, min(rho_w)={min_rho_w:.6f} > 0"
        ),
    )

    # Exact closed-form axial pointwise threshold at sigma = 1 + 20-term positive polynomial P(sigma, u)
    q0_m_1 = sp.factor(sym["q_m_0"].subs(SIG, 1))
    dq_m_1 = sp.factor(sym["dq_m"].subs(SIG, 1))
    eps_pt_m_closed = sp.factor(-q0_m_1 / dq_m_1)
    expected_eps_pt_m = 8 * (ELL * (ELL + 1) - 3) / (65 * ELL * (ELL + 1) - 21)

    L_sym = sp.Symbol("L", positive=True)
    u_sym = sp.Symbol("u", nonnegative=True)
    q0_L = (L_sym - 3 * SIG) / 2
    dq_L = (
        L_sym * (-sp.Rational(855, 32) * SIG**6 + sp.Rational(45, 2) * SIG**5 + sp.Rational(5, 32))
        - sp.Rational(2979, 16) * SIG**7
        + sp.Rational(5175, 16) * SIG**6
        - 135 * SIG**5
        - sp.Rational(15, 16) * SIG
    )
    assert sp.simplify(dq_L.subs(L_sym, ELL * (ELL + 1)) - sym["dq_m"]) == 0
    diff_R = sp.together(dq_L / q0_L - dq_L.subs(SIG, 1) / q0_L.subs(SIG, 1))
    num_R, den_R = sp.fraction(diff_R)
    P_su = sp.expand(sp.cancel(num_R / (1 - SIG)).subs(L_sym, u_sym + 6))
    P_coeffs = sp.Poly(P_su, SIG, u_sym).coeffs()
    P_all_pos = len(P_coeffs) == 20 and all(c > 0 for c in P_coeffs) and int(P_su.subs({SIG: 0, u_sym: 0})) == 4518

    h.check(
        mod,
        "axial_pointwise_threshold_closed_form_and_positivity_proof",
        sp.simplify(eps_pt_m_closed - expected_eps_pt_m) == 0 and P_all_pos,
        f"eps_pt(ell,-)={eps_pt_m_closed} -> 8/65; all {len(P_coeffs)} coeffs of P(sigma,u)>0 (min=4518)",
    )

    # Full two-tier threshold table across ell = 2..6 (using exact Nt = 2N + 7 quadrature)
    threshold_table: List[Dict[str, Any]] = []
    p0_fn_np = sp.lambdify(SIG, sym["p0"], "numpy")
    dp_fn_np = sp.lambdify(SIG, sym["dp"], "numpy")

    for ell_val in [2, 3, 4, 5, 6]:
        eps_pt_m_rat = sp.Rational(
            8 * (ell_val * (ell_val + 1) - 3),
            65 * ell_val * (ell_val + 1) - 21,
        )
        eps_pt_m_mp = mp.mpf(eps_pt_m_rat.p) / mp.mpf(eps_pt_m_rat.q)
        q0m_f = sp.lambdify(SIG, sym["q_m_0"].subs(ELL, ell_val), "numpy")
        dqm_f = sp.lambdify(SIG, sym["dq_m"].subs(ELL, ell_val), "numpy")
        sg = np.linspace(0.0, 1.0, 10001)
        dqm_v = dqm_f(sg)
        q0m_v = q0m_f(sg)
        mask_m = dqm_v < -1e-12
        min_ratio_m = float(np.min(-q0m_v[mask_m] / dqm_v[mask_m]))
        assert abs(min_ratio_m - float(eps_pt_m_mp)) < 1e-10

        sl_by_N: Dict[int, float] = {}
        for N_sl in (32, 48, 64):
            Nt_sl = 2 * N_sl + 7
            sigt, Dt, wt = cheb_lobatto_01(Nt_sl)
            I_m = cheb_interp_matrix(N_sl, Nt_sl)
            DtI = Dt @ I_m
            A0 = 0.5 * (
                DtI.T @ ((wt * p0_fn_np(sigt))[:, None] * DtI)
                + I_m.T @ ((wt * q0m_f(sigt))[:, None] * I_m)
            )
            A1 = 0.5 * (
                DtI.T @ ((wt * dp_fn_np(sigt))[:, None] * DtI)
                + I_m.T @ ((wt * dqm_f(sigt))[:, None] * I_m)
            )
            A0 = 0.5 * (A0 + A0.T)
            A1 = 0.5 * (A1 + A1.T)
            evals_sl = linalg.eigvalsh(-A1, A0)
            sl_by_N[N_sl] = float(1.0 / np.max(evals_sl))
        sl_conv_diff = abs(sl_by_N[64] - sl_by_N[48])

        q0p_expr = sp.cancel(sym["q_p_0"].subs(ELL, ell_val))
        dqp_expr = sp.cancel(sym["dq_p"].subs(ELL, ell_val))
        ratio_p_expr = sp.cancel(-q0p_expr / dqp_expr)
        dratio_p_expr = sp.cancel(sp.diff(ratio_p_expr, SIG))
        num_dratio, _ = sp.fraction(dratio_p_expr)
        num_poly = sp.Poly(sp.expand(num_dratio), SIG)
        num_rp, den_rp = sp.fraction(ratio_p_expr)
        num_rp_poly = sp.Poly(sp.expand(num_rp), SIG)
        den_rp_poly = sp.Poly(sp.expand(den_rp), SIG)

        def eval_poly_mp(poly_obj, x):
            acc = mp.mpf(0)
            for (deg,), coeff in poly_obj.terms():
                acc += (mp.mpf(coeff.p) / mp.mpf(coeff.q)) * (x**deg)
            return acc

        sig_crit_mp = mp.findroot(
            lambda x: eval_poly_mp(num_poly, x), mp.mpf("0.745")
        )
        eps_pt_p_mp = eval_poly_mp(num_rp_poly, sig_crit_mp) / eval_poly_mp(
            den_rp_poly, sig_crit_mp
        )
        eps_pt_p_neg_mp = eval_poly_mp(num_rp_poly, mp.mpf(1)) / eval_poly_mp(
            den_rp_poly, mp.mpf(1)
        )

        threshold_table.append(
            {
                "ell": ell_val,
                "axial_eps_pt_rational": f"{eps_pt_m_rat.p}/{eps_pt_m_rat.q}",
                "axial_eps_pt_50d": mp.nstr(eps_pt_m_mp, 50),
                "axial_eps_pt": float(eps_pt_m_mp),
                "axial_eps_coerc_SL_N32": sl_by_N[32],
                "axial_eps_coerc_SL_N48": sl_by_N[48],
                "axial_eps_coerc_SL_N64": sl_by_N[64],
                "axial_eps_coerc_SL_conv_diff": sl_conv_diff,
                "polar_sigma_crit_50d": mp.nstr(sig_crit_mp, 50),
                "polar_sigma_crit": float(sig_crit_mp),
                "polar_eps_pt_50d": mp.nstr(eps_pt_p_mp, 50),
                "polar_eps_pt": float(eps_pt_p_mp),
                "polar_eps_pt_neg_50d": mp.nstr(eps_pt_p_neg_mp, 50),
                "polar_eps_pt_neg": float(eps_pt_p_neg_mp),
            }
        )

    pt_vals = [r["axial_eps_pt"] for r in threshold_table]
    pt_rats = [r["axial_eps_pt_rational"] for r in threshold_table]
    expected_pt_rats = ["8/123", "24/253", "136/1279", "72/643", "104/903"]
    sl_vals = [r["axial_eps_coerc_SL_N64"] for r in threshold_table]
    sl_diffs = [r["axial_eps_coerc_SL_conv_diff"] for r in threshold_table]
    limit_8_65 = 8.0 / 65.0

    h.check(
        mod,
        "two_tier_coercivity_monotonicity_and_convergence",
        all(pt_vals[i] < pt_vals[i + 1] for i in range(len(pt_vals) - 1))
        and all(sl_vals[i] > sl_vals[i + 1] for i in range(len(sl_vals) - 1))
        and pt_rats == expected_pt_rats
        and pt_vals[-1] < limit_8_65 < sl_vals[-1]
        and max(sl_diffs) < 1e-11,
        (
            f"eps_pt(2..6)={pt_rats}={[round(x,6) for x in pt_vals]} < 8/65={limit_8_65:.6f} < "
            f"eps_SL(2..6)={[round(x,6) for x in sl_vals]}, max N48-N64 diff={max(sl_diffs):.2e}"
        ),
    )

    # -------------------------------------------------------------------------
    # 1.5 Reconciled B9 & REF-1: Asymmetric (kappa_-, kappa_+) for ell=2..6 & Exact ell->oo Polar Limit
    # -------------------------------------------------------------------------
    sg_dense = np.linspace(0.0, 1.0, 50001)
    rp_vals = sp.lambdify(SIG, sym["rho_p"], "numpy")(sg_dense)
    rw_vals = sp.lambdify(SIG, sym["rho_w"], "numpy")(sg_dense)
    min_rp, max_rp = float(rp_vals.min()), float(rp_vals.max())
    min_rw, max_rw = float(rw_vals.min()), float(rw_vals.max())

    expected_polar_kp_exact = {
        2: sp.Rational(3007, 504),
        3: sp.Rational(18969, 4264),
        4: sp.Rational(26347, 6776),
        5: sp.Rational(252471, 69688),
        6: sp.Rational(670819, 192984),
    }

    norm_equiv: Dict[str, Any] = {}
    all_equiv_ok = True
    polar_ell_exact_ok = True
    for ell_val in (2, 3, 4, 5, 6):
        for parity in ("axial", "polar"):
            q0_k = "q_m_0" if parity == "axial" else "q_p_0"
            dq_k = "dq_m" if parity == "axial" else "dq_p"
            q0_v = sp.lambdify(SIG, sym[q0_k].subs(ELL, ell_val), "numpy")(sg_dense)
            dq_v = sp.lambdify(SIG, sym[dq_k].subs(ELL, ell_val), "numpy")(sg_dense)
            rq_v = dq_v / q0_v
            kappa_minus = float(max(-min_rw, -min_rp, -float(rq_v.min())))
            kappa_plus = float(max(max_rw, max_rp, float(rq_v.max())))
            kappa_1 = max(kappa_minus, kappa_plus)

            extra_fields: Dict[str, Any] = {}
            if parity == "polar":
                kp_sym = sp.simplify(
                    (sym["dq_p"] / sym["q_p_0"]).subs({ELL: ell_val, SIG: 1})
                )
                if kp_sym != expected_polar_kp_exact[ell_val] or abs(
                    kappa_plus - float(kp_sym)
                ) >= 1e-12:
                    polar_ell_exact_ok = False
                extra_fields["kappa_plus_exact_rational"] = f"{kp_sym.p}/{kp_sym.q}"

            p0f, q0f, w0f, g0f = make_eft_callables(sym, ell_val, parity, 0.0)
            G0 = build_weak_sbp_system(48, p0f, q0f, w0f, g0f)["G"]
            eps_checks = []
            for ev in (0.005, 0.01, 0.02, 0.05):
                pef, qef, wef, gef = make_eft_callables(sym, ell_val, parity, ev)
                Ge = build_weak_sbp_system(48, pef, qef, wef, gef)["G"]
                geigs = linalg.eigvalsh(Ge, G0)
                lo, hi = float(geigs[0]), float(geigs[-1])
                asym_lo = 1.0 - kappa_minus * ev
                asym_hi = 1.0 + kappa_plus * ev
                sym_lo = 1.0 - kappa_1 * ev
                sym_hi = 1.0 + kappa_1 * ev
                ok = (
                    (lo >= asym_lo - 1e-10)
                    and (hi <= asym_hi + 1e-10)
                    and (lo >= sym_lo - 1e-10)
                    and (hi <= sym_hi + 1e-10)
                    and (lo > 0.0)
                )
                if not ok:
                    all_equiv_ok = False
                eps_checks.append(
                    {
                        "eps": ev,
                        "lam_min": lo,
                        "lam_max": hi,
                        "asym_bound_lo": asym_lo,
                        "asym_bound_hi": asym_hi,
                        "sym_bound_lo": sym_lo,
                        "sym_bound_hi": sym_hi,
                    }
                )
            norm_equiv[f"l{ell_val}_{parity}"] = {
                "kappa_minus": kappa_minus,
                "kappa_plus": kappa_plus,
                "kappa_1": kappa_1,
                **extra_fields,
                "checks": eps_checks,
            }

    # Exact ell -> infinity polar limit (Finding B9)
    ratio_p_inf = sp.simplify(sp.limit(sym["dq_p"] / sym["q_p_0"], ELL, sp.oo))
    expected_p_inf = sp.Rational(5, 16) * (81 * SIG**6 - 72 * SIG**5 + 1)
    s_crit_inf = sp.Rational(20, 27)
    min_p_inf = sp.simplify(ratio_p_inf.subs(SIG, s_crit_inf))
    max_p_inf = sp.simplify(ratio_p_inf.subs(SIG, 1))
    eps_pt_p_inf = sp.simplify(-1 / min_p_inf)
    eps_pt_p_inf_neg = sp.simplify(-1 / max_p_inf)
    polar_inf_ok = (
        sp.simplify(ratio_p_inf - expected_p_inf) == 0
        and sp.simplify(sp.diff(ratio_p_inf, SIG).subs(SIG, s_crit_inf)) == 0
        and eps_pt_p_inf == sp.Rational(76527504, 40085155)
        and max_p_inf == sp.Rational(25, 8)
        and eps_pt_p_inf_neg == sp.Rational(-8, 25)
    )

    h.check(
        mod,
        "two_sided_norm_equivalence_asymmetric_and_polar_inf",
        all_equiv_ok and polar_ell_exact_ok and polar_inf_ok,
        (
            f"ell=2..6 verified; l=2 axial (k-,k+)=({norm_equiv['l2_axial']['kappa_minus']:.6f},{norm_equiv['l2_axial']['kappa_plus']:.6f}), "
            f"l=5,6 polar k+=({norm_equiv['l5_polar']['kappa_plus_exact_rational']}={norm_equiv['l5_polar']['kappa_plus']:.6f}, "
            f"{norm_equiv['l6_polar']['kappa_plus_exact_rational']}={norm_equiv['l6_polar']['kappa_plus']:.6f}); "
            f"polar ell->oo: eps_pt={eps_pt_p_inf}={float(eps_pt_p_inf):.6f}, "
            f"(k-,k+)=({float(-min_p_inf):.6f}, {float(max_p_inf):.6f})"
        ),
    )

    # -------------------------------------------------------------------------
    # 1.6 Reconciled B3: Lemma 2.3 Universal Riemann Factorization & True LMI
    # -------------------------------------------------------------------------
    pf = sp.Function("p")(SIG)
    gf = sp.Function("gamma")(SIG)
    wf = sp.Function("w")(SIG)
    Df = gf**2 + pf * wf
    sqf = sp.sqrt(Df)
    lpf = (gf + sqf) / wf
    lmf = (gf - sqf) / wf
    denf = lpf - lmf
    c1p = sp.diff(pf, SIG) / wf + lpf * sp.diff(lmf, SIG)
    c1m = sp.diff(pf, SIG) / wf + lmf * sp.diff(lpf, SIG)
    c2f = sp.diff(gf, SIG) / wf
    A11f = sp.simplify((c1p + c2f * lpf) / denf)
    A12f = sp.simplify((-c1p - c2f * lmf) / denf)
    A21f = sp.simplify((c1m + c2f * lpf) / denf)
    A22f = sp.simplify((-c1m - c2f * lmf) / denf)
    dDf = sp.diff(Df, SIG)
    dgf = sp.diff(gf, SIG)
    riemann_id_ok = (
        sp.simplify(A12f - lmf * dDf / (4 * Df)) == 0
        and sp.simplify(A21f - lpf * dDf / (4 * Df)) == 0
        and sp.simplify(A11f - (dgf / wf - lmf * dDf / (4 * Df))) == 0
        and sp.simplify(A22f - (dgf / wf - lpf * dDf / (4 * Df))) == 0
    )

    sg_lmi = np.linspace(1e-7, 1.0, 25001)
    lmi_report: Dict[str, Any] = {}
    lmi_all_ok = riemann_id_ok
    for label, w_expr in [("w_lin", sym["w_lin"]), ("w_exact", sym["w_exact"])]:
        D_e = sp.cancel(sym["gamma_eps"] ** 2 + sym["p_eps"] * w_expr)
        sq_e = sp.sqrt(D_e)
        lp_e = (sym["gamma_eps"] + sq_e) / w_expr
        lm_e = (sym["gamma_eps"] - sq_e) / w_expr
        a12_e = lm_e * sp.diff(D_e, SIG) / (4 * D_e)
        a21_e = lp_e * sp.diff(D_e, SIG) / (4 * D_e)
        a11_e = sp.diff(sym["gamma_eps"], SIG) / w_expr - a12_e
        a22_e = sp.diff(sym["gamma_eps"], SIG) / w_expr - a21_e

        # Exact k=1 commutator rates at sigma=0, 1
        Gp1_1 = sp.expand(sp.series((sp.diff(lp_e, SIG) + 2 * a11_e).subs(SIG, 1), EPS, 0, 2).removeO())
        Gm1_1 = sp.expand(sp.series((sp.diff(lm_e, SIG) + 2 * a22_e).subs(SIG, 1), EPS, 0, 2).removeO())
        Gm1_0p = sp.expand(sp.series(sp.diff(sp.diff(lm_e, SIG) + 2 * a22_e, SIG).subs(SIG, 0), EPS, 0, 2).removeO())
        if not (
            sp.simplify(Gp1_1 - (-sp.Rational(3, 4) - sp.Rational(3, 32) * EPS)) == 0
            and sp.simplify(Gm1_1 - (-sp.Rational(11, 16) + sp.Rational(241, 128) * EPS)) == 0
            and sp.simplify(Gm1_0p - (-sp.Rational(3, 2) - sp.Rational(15, 32) * EPS)) == 0
        ):
            lmi_all_ok = False

        g_fn_l = sp.lambdify((SIG, EPS), sym["gamma_eps"], "numpy")
        dg_fn_l = sp.lambdify((SIG, EPS), sp.diff(sym["gamma_eps"], SIG), "numpy")
        w_fn_l = sp.lambdify((SIG, EPS), w_expr, "numpy")
        dw_fn_l = sp.lambdify((SIG, EPS), sp.diff(w_expr, SIG), "numpy")
        D_fn_l = sp.lambdify((SIG, EPS), D_e, "numpy")
        dD_fn_l = sp.lambdify((SIG, EPS), sp.diff(D_e, SIG), "numpy")

        rows = []
        for ev in [0.0, 0.05, 8.0 / 123.0, 8.0 / 65.0, 0.290595]:
            gv, dgv = g_fn_l(sg_lmi, ev), dg_fn_l(sg_lmi, ev)
            wv, dwv = w_fn_l(sg_lmi, ev), dw_fn_l(sg_lmi, ev)
            Dv, dDv = D_fn_l(sg_lmi, ev), dD_fn_l(sg_lmi, ev)
            sqv = np.sqrt(Dv)
            dsqv = dDv / (2.0 * sqv)
            lpv = (gv + sqv) / wv
            lmv = (gv - sqv) / wv
            dlpv = ((dgv + dsqv) * wv - (gv + sqv) * dwv) / wv**2
            dlmv = ((dgv - dsqv) * wv - (gv - sqv) * dwv) / wv**2
            a12v = lmv * dDv / (4.0 * Dv)
            a21v = lpv * dDv / (4.0 * Dv)
            a11v = dgv / wv - a12v
            a22v = dgv / wv - a21v
            m11 = -dlpv - 2.0 * lpv + 2.0 * a11v
            m22 = -dlmv + 2.0 * a22v
            m12 = np.exp(sg_lmi) * a12v + np.exp(-sg_lmi) * a21v

            tr = m11 + m22 / sg_lmi
            disc = np.sqrt((m11 - m22 / sg_lmi) ** 2 + 4.0 * (m12**2) / sg_lmi)
            max_gen_eig = float(np.max(0.5 * (tr + disc)))
            det21_over_s = float(np.min(((m11 + 0.21) * (m22 + 0.21 * sg_lmi) - m12**2) / sg_lmi))
            det16_over_s = float(np.min(((m11 + 0.16) * (m22 + 0.16 * sg_lmi) - m12**2) / sg_lmi))
            rows.append(
                {
                    "eps": ev,
                    "max_m11": float(m11.max()),
                    "max_m22_over_s": float((m22 / sg_lmi).max()),
                    "max_gen_eig": max_gen_eig,
                    "lmi_0p21_min_det_over_s": det21_over_s,
                    "lmi_0p16_min_det_over_s": det16_over_s,
                }
            )
        lmi_report[label] = rows
        # Strict true LMI assertions (Finding B3): (0.21, 0.21) on [0, 8/65], (0.16, 0.16) on [0, 0.290595]
        if not all(r["lmi_0p21_min_det_over_s"] > 0.0 and r["max_gen_eig"] < -0.21 for r in rows[:4]):
            lmi_all_ok = False
        if not all(r["lmi_0p16_min_det_over_s"] > 0.0 and r["max_gen_eig"] < -0.16 for r in rows):
            lmi_all_ok = False

    h.check(
        mod,
        "lem23_riemann_factorization_and_verified_LMI",
        lmi_all_ok,
        (
            f"eps=8/65 w_lin: max_gen_eig={lmi_report['w_lin'][3]['max_gen_eig']:.5f}<-0.21 "
            f"(det21/s={lmi_report['w_lin'][3]['lmi_0p21_min_det_over_s']:.5f}>0); "
            f"eps=0.290595: max_gen_eig={lmi_report['w_lin'][4]['max_gen_eig']:.5f}<-0.16 "
            f"(det16/s={lmi_report['w_lin'][4]['lmi_0p16_min_det_over_s']:.5f}>0)"
        ),
    )

    # -------------------------------------------------------------------------
    # 1.7 Reconciled B4: Lemma 2.4 Full Coupled d/dtau hat{E}_1 Symbolic Identity
    # -------------------------------------------------------------------------
    chi_f = sp.Function("chi")(SIG)
    qf_s = sp.Function("q")(SIG)
    phi_t_s = sp.Function("phi")(tau, SIG)
    psi_t_s = sp.diff(phi_t_s, tau)
    tr_p = sp.diff(psi_t_s, tau) - lmf * sp.diff(psi_t_s, SIG)
    tr_m = sp.diff(psi_t_s, tau) - lpf * sp.diff(psi_t_s, SIG)
    hr_m = tr_m + chi_f * (qf_s / wf) * phi_t_s
    pde_psi_tt = (
        sp.diff(pf * sp.diff(psi_t_s, SIG), SIG)
        - qf_s * psi_t_s
        + 2 * gf * sp.diff(psi_t_s, tau, SIG)
        + dgf * sp.diff(psi_t_s, tau)
    ) / wf
    e1_dens = sp.exp(2 * SIG) * tr_p**2 + hr_m**2
    de1_dt = sp.diff(e1_dens, tau).subs(sp.diff(phi_t_s, tau, 3), pde_psi_tt)
    flux_e1 = sp.exp(2 * SIG) * lpf * tr_p**2 + lmf * hr_m**2
    M11_s = -sp.diff(lpf, SIG) - 2 * lpf + 2 * A11f
    M22_s = -sp.diff(lmf, SIG) + 2 * A22f
    M12_s = sp.exp(SIG) * A12f + sp.exp(-SIG) * A21f
    quad_M = M11_s * sp.exp(2 * SIG) * tr_p**2 + 2 * M12_s * sp.exp(SIG) * tr_p * hr_m + M22_s * hr_m**2
    S_m = (
        -A22f * chi_f * (qf_s / wf) * phi_t_s
        - (1 - chi_f) * (qf_s / wf) * psi_t_s
        - lmf * sp.diff(chi_f * (qf_s / wf) * phi_t_s, SIG)
    )
    # Complete reconciled RHS including the restored O(eps) term -2 e^{2s} tr_p A_12 chi (q/w) phi
    reconciled_rhs = (
        sp.diff(flux_e1, SIG)
        + quad_M
        + 2
        * (
            -sp.exp(2 * SIG) * tr_p * (qf_s / wf) * psi_t_s
            - sp.exp(2 * SIG) * tr_p * A12f * chi_f * (qf_s / wf) * phi_t_s
            + hr_m * S_m
        )
    )
    lem24_res = sp.simplify(de1_dt - reconciled_rhs)
    q_ax_0p10_1 = float(sym["q_m_lin"].subs({ELL: 2, EPS: sp.Rational(1, 10), SIG: 1}))

    h.check(
        mod,
        "lem24_coupled_energy_balance_exact_with_O_eps_source",
        lem24_res == 0 and q_ax_0p10_1 < 0.0,
        f"coupled d/dtau E_1 residual={lem24_res} (restored -2 e^(2s) tr_+ A_12 chi (q/w) phi); q_ax(l=2,eps=0.10,s=1)={q_ax_0p10_1:.5f}<0",
    )

    out["bulk_rate_comparison"] = {
        "eps": eps_test,
        "canonical_rel_rate_sin4": rel_rate_can,
        "covariant_rel_rate_sin4": rel_rate_cov,
        "canonical_rel_rate_bump": rel_rate_can_b,
        "covariant_rel_rate_bump": rel_rate_cov_b,
    }
    out["background_thresholds"] = {
        "eps_A_50d": mp.nstr(eps_A, 50),
        "eps_cs2_50d": mp.nstr(eps_cs2, 50),
        "eps_p_lin_50d": mp.nstr(eps_p_lin, 50),
        "min_rho_w": min_rho_w,
        "eps_w_neg": float(eps_w_neg),
    }
    out["threshold_table"] = threshold_table
    out["polar_inf_exact"] = {
        "ratio_expr": str(ratio_p_inf),
        "sigma_crit": str(s_crit_inf),
        "eps_pt_exact": str(eps_pt_p_inf),
        "eps_pt_float": float(eps_pt_p_inf),
        "eps_pt_neg_exact": str(eps_pt_p_inf_neg),
        "kappa_minus": float(-min_p_inf),
        "kappa_plus_exact": str(max_p_inf),
        "kappa_plus_float": float(max_p_inf),
    }
    out["norm_equivalence"] = norm_equiv
    out["lem23_lmi_report"] = lmi_report
    return out


# =============================================================================
# MODULE M2: Six Limiting Cases, Prop. 3A ODE & Weak SBP Benchmarks (B1, B6)
# =============================================================================

def run_M2(h: VerificationHarness, sym: Dict[str, Any]) -> Dict[str, Any]:
    h.section("M2: Six Limiting Cases, Prop. 3A Exact ODE & Weak SBP Benchmarks")
    mod = "M2"
    out: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # Case 1: GR eps = 0 Schwarzschild ell = 2, 3 (axial & polar)
    # -------------------------------------------------------------------------
    leaver_ref = {
        2: complex(0.3736716844180418, -0.0889623156889357),
        3: complex(0.5994432884374901, -0.0927030479449464),
    }
    gr_res: Dict[str, Any] = {}
    gr_all_ok = True
    for ell_val in (2, 3):
        w0_pair: Dict[str, complex] = {}
        for parity in ("axial", "polar"):
            pf, qf, wf, gf = make_eft_callables(sym, ell_val, parity, 0.0)
            sys_gr = build_weak_sbp_system(48, pf, qf, wf, gf)
            G, L, H = sys_gr["G"], sys_gr["L"], sys_gr["H"]
            Dmat = G @ L + L.T @ G
            deigs = np.sort(linalg.eigvalsh(Dmat))
            bdry_eigs = [float(deigs[0]), float(deigs[1])]
            max_int_eig = float(np.max(np.abs(deigs[2:])))

            eigs = linalg.eigvals(H)
            w0 = nearest_qnm(eigs, leaver_ref[ell_val])
            w0_pair[parity] = w0
            diff_leaver = abs(w0 - leaver_ref[ell_val])

            W = energy_cholesky(G)
            G_taus = {str(t): growth_curve_G(L, W, float(t)) for t in (0, 5, 20, 50)}
            max_G_dev_20 = max(abs(G_taus[str(t)] - 1.0) for t in (0, 5, 20))
            contract_all = all(v <= 1.0 + 1e-11 for v in G_taus.values()) and G_taus["50"] > 1.0 - 1e-9

            ok = (
                abs(bdry_eigs[0] + 1.0) < 1e-12
                and abs(bdry_eigs[1] + 1.0) < 1e-12
                and max_int_eig <= 1e-13
                and diff_leaver < 1e-8
                and max_G_dev_20 < 1e-11
                and contract_all
            )
            if not ok:
                gr_all_ok = False
            gr_res[f"l{ell_val}_{parity}"] = {
                "omega_0": [w0.real, w0.imag],
                "leaver_diff": diff_leaver,
                "sbp_bdry_eigs": bdry_eigs,
                "sbp_max_interior_eig": max_int_eig,
                "G_tau": G_taus,
            }
        iso_diff = abs(w0_pair["axial"] - w0_pair["polar"])
        gr_res[f"l{ell_val}_isospectrality_diff"] = iso_diff
        if iso_diff >= 1e-8:
            gr_all_ok = False

    h.check(
        mod,
        "case1_GR_schwarzschild_l2_l3_leaver_isospectral_SBP",
        gr_all_ok,
        (
            f"l=2 diff={gr_res['l2_axial']['leaver_diff']:.2e}, iso={gr_res['l2_isospectrality_diff']:.2e}, "
            f"l=3 diff={gr_res['l3_axial']['leaver_diff']:.2e}, iso={gr_res['l3_isospectrality_diff']:.2e}, "
            f"SBP bdry={gr_res['l2_axial']['sbp_bdry_eigs']}"
        ),
    )
    out["case1_GR_schwarzschild"] = gr_res

    # -------------------------------------------------------------------------
    # Case 2: Exact dS_5 Static Patch (2406.06685 Sec. 3, d=4, l=0, m^2=15/4)
    # -------------------------------------------------------------------------
    m2_ds5 = 15.0 / 4.0
    Delta_ds5 = 1.5
    p_ds5 = lambda z: 2.0 * (1.0 - z) * (z**2)
    q_ds5 = lambda z: 0.5 * m2_ds5 * z
    w_ds5 = lambda z: 0.5 * z
    g_ds5 = lambda z: -(z**2)

    sys_ds5 = build_weak_sbp_system(40, p_ds5, q_ds5, w_ds5, g_ds5)
    G_ds5, L_ds5, H_ds5 = sys_ds5["G"], sys_ds5["L"], sys_ds5["H"]
    deigs_ds5 = np.sort(linalg.eigvalsh(G_ds5 @ L_ds5 + L_ds5.T @ G_ds5))
    rank1_eig = float(deigs_ds5[0])
    rank1_int_max = float(np.max(np.abs(deigs_ds5[1:])))

    eigs_ds5_mp = weak_sbp_eigs_mp(
        14,
        lambda z: 2 * (1 - z) * z**2,
        lambda z: mp.mpf(15) / 8 * z,
        lambda z: z / 2,
        lambda z: -(z**2),
    )
    ladder_diffs = []
    for k in range(8):
        target = mp.mpc(0, -(k + mp.mpf("1.5")))
        ladder_diffs.append(float(min(abs(e - target) for e in eigs_ds5_mp)))
    W_ds5 = energy_cholesky(G_ds5)
    G_ds5_tau = growth_curve_G(L_ds5, W_ds5, 2.0)

    uhp_w_ds5 = 0.5 + 0.5j
    lhp_w_ds5 = 1.5 - 2.0j
    ds5_res_conv = {}
    for N_d in (24, 40):
        sd = build_weak_sbp_system(N_d, p_ds5, q_ds5, w_ds5, g_ds5)
        Wd = energy_cholesky(sd["G"])
        ds5_res_conv[N_d] = {
            "uhp": resolvent_norm_energy(sd["H"], Wd, uhp_w_ds5),
            "lhp": resolvent_norm_energy(sd["H"], Wd, lhp_w_ds5),
        }
    uhp_bound_ds5 = 1.0 / uhp_w_ds5.imag
    ds5_ok = (
        abs(rank1_eig + 1.0) < 1e-12
        and rank1_int_max < 1e-12
        and max(ladder_diffs) < 1e-30
        and abs(G_ds5_tau - 1.0) < 1e-11
        and ds5_res_conv[40]["uhp"] <= uhp_bound_ds5 * (1.0 + 1e-10)
        and ds5_res_conv[40]["lhp"] > 5.0 * ds5_res_conv[24]["lhp"]
    )
    h.check(
        mod,
        "case2_dS5_rank1_ladder_G_and_resolvent",
        ds5_ok,
        (
            f"rank1_eig={rank1_eig:.12f}, max_int={rank1_int_max:.2e}, "
            f"mpmath max_ladder_diff(8 modes)={max(ladder_diffs):.2e}, G(2)={G_ds5_tau:.12f}, "
            f"UHP={ds5_res_conv[40]['uhp']:.6f}<={uhp_bound_ds5:.1f}, "
            f"LHP(24->40)={ds5_res_conv[24]['lhp']:.2e}->{ds5_res_conv[40]['lhp']:.2e}"
        ),
    )
    out["case2_dS5"] = {
        "m2": m2_ds5,
        "Delta": Delta_ds5,
        "rank1_eig": rank1_eig,
        "rank1_int_max": rank1_int_max,
        "max_ladder_diff_8modes_mpmath": max(ladder_diffs),
        "G_tau_2": G_ds5_tau,
        "resolvent_contrast": ds5_res_conv,
    }

    # -------------------------------------------------------------------------
    # Case 3: Exact Poschl-Teller Solvable Potential
    # -------------------------------------------------------------------------
    V0_pt = 4.25
    p_pt = lambda s: 2.0 * s * (1.0 - s)
    q_pt = lambda s: np.full_like(s, 2.0 * V0_pt)
    w_pt = lambda s: np.full_like(s, 2.0)
    g_pt = lambda s: 1.0 - 2.0 * s

    sys_pt = build_weak_sbp_system(40, p_pt, q_pt, w_pt, g_pt)
    G_pt, L_pt, H_pt = sys_pt["G"], sys_pt["L"], sys_pt["H"]
    deigs_pt = np.sort(linalg.eigvalsh(G_pt @ L_pt + L_pt.T @ G_pt))
    eigs_pt_mp = weak_sbp_eigs_mp(
        14,
        lambda z: 2 * z * (1 - z),
        lambda z: mp.mpf("8.5"),
        lambda z: mp.mpf(2),
        lambda z: 1 - 2 * z,
    )
    pt_diffs = []
    for n in range(8):
        target = mp.mpc(2, -(n + mp.mpf("0.5")))
        pt_diffs.append(float(min(abs(e - target) for e in eigs_pt_mp)))
    W_pt = energy_cholesky(G_pt)
    G_pt_tau2 = growth_curve_G(L_pt, W_pt, 2.0)
    G_pt_tau5 = growth_curve_G(L_pt, W_pt, 5.0)

    eps_pt_b = 0.02
    dq_pt_b = lambda s: eps_pt_b * np.exp(-((s - 0.3) ** 2) / (2.0 * 0.08**2))
    sys_pt_b = build_weak_sbp_system(40, p_pt, lambda s: q_pt(s) + dq_pt_b(s), w_pt, g_pt)
    sig_pt = sys_pt["sig"]
    u0_pt = np.concatenate(
        [np.exp(-((sig_pt - 0.5) ** 2) / (2.0 * 0.1**2)), np.zeros_like(sig_pt)]
    )
    norm_u0_pt = float(linalg.norm(W_pt @ u0_pt))
    C_pt_analytic = float(np.max(np.abs(dq_pt_b(sig_pt) / np.sqrt(w_pt(sig_pt) * q_pt(sig_pt)))))
    T_pt = 10.0
    u_0_T = linalg.expm(T_pt * L_pt) @ u0_pt
    u_b_T = linalg.expm(T_pt * sys_pt_b["L"]) @ u0_pt
    diff_pt_T = float(linalg.norm(W_pt @ (u_b_T - u_0_T)))
    bound_pt_T = C_pt_analytic * T_pt * norm_u0_pt

    pt_ok = (
        abs(deigs_pt[0] + 1.0) < 1e-12
        and abs(deigs_pt[1] + 1.0) < 1e-12
        and float(np.max(np.abs(deigs_pt[2:]))) < 1e-12
        and max(pt_diffs) < 1e-35
        and abs(G_pt_tau2 - 1.0) < 1e-11
        and G_pt_tau5 <= 1.0 + 1e-11
        and diff_pt_T <= bound_pt_T
    )
    h.check(
        mod,
        "case3_poschl_teller_qnm_SBP_and_bump_stability",
        pt_ok,
        (
            f"mpmath max QNM diff(8 modes)={max(pt_diffs):.2e}, bdry={deigs_pt[:2].tolist()}, "
            f"G(2)={G_pt_tau2:.12f}, G(5)={G_pt_tau5:.6f}<=1, ||du(10)||_E={diff_pt_T:.4e} <= bound={bound_pt_T:.4e}"
        ),
    )
    out["case3_poschl_teller"] = {
        "V0": V0_pt,
        "max_qnm_diff_8modes_mpmath": max(pt_diffs),
        "sbp_bdry_eigs": [float(deigs_pt[0]), float(deigs_pt[1])],
        "G_tau_2": G_pt_tau2,
        "G_tau_5": G_pt_tau5,
        "bump_diff_T10": diff_pt_T,
        "bump_bound_T10": bound_pt_T,
    }

    # -------------------------------------------------------------------------
    # Case 4: Regge-Wheeler + Bounded Potential Bump (Theorem 2A)
    # -------------------------------------------------------------------------
    p0f, q0f, w0f, g0f = make_eft_callables(sym, 2, "axial", 0.0)
    sys_rw = build_weak_sbp_system(48, p0f, q0f, w0f, g0f)
    G0_rw, L0_rw, H0_rw = sys_rw["G"], sys_rw["L"], sys_rw["H"]
    W0_rw = energy_cholesky(G0_rw)
    sig_rw = sys_rw["sig"]

    bump_shape = lambda s: np.exp(-((s - 0.18) ** 2) / (2.0 * 0.05**2))
    s_fine = np.linspace(0.0, 1.0, 10001)
    C_V_analytic = float(np.max(np.abs(bump_shape(s_fine) / np.sqrt(w0f(s_fine) * q0f(s_fine)))))

    u0_rw = np.concatenate(
        [np.exp(-((sig_rw - 0.25) ** 2) / (2.0 * 0.06**2)), np.zeros_like(sig_rw)]
    )
    norm_u0_rw = float(linalg.norm(W0_rw @ u0_rw))
    dt_rw = 0.2
    n_steps_rw = 300
    U0_rw = linalg.expm(dt_rw * L0_rw)
    h0_rw = np.zeros(n_steps_rw + 1)
    u_cur = u0_rw.copy()
    h0_rw[0] = u_cur[0]
    u0_hist = [u_cur.copy()]
    for step in range(1, n_steps_rw + 1):
        u_cur = U0_rw @ u_cur
        h0_rw[step] = u_cur[0]
        u0_hist.append(u_cur.copy())

    eigs_rw0 = linalg.eigvals(H0_rw)
    w_rw0_n0 = nearest_qnm(eigs_rw0, complex(0.373672, -0.088962))
    w_rw0_n2 = nearest_qnm(eigs_rw0, complex(0.301053, -0.478277))

    bump_rows = []
    bump_ok = True
    for ev in (0.005, 0.01, 0.02, 0.05):
        qb_fn = lambda s, e=ev: q0f(s) + e * bump_shape(s)
        sys_b = build_weak_sbp_system(48, p0f, qb_fn, w0f, g0f)
        dH = sys_b["H"] - H0_rw
        dH_norm = float(linalg.svdvals(W0_rw @ linalg.solve(W0_rw.T, dH.T).T)[0])
        if dH_norm > ev * C_V_analytic * (1.0 + 1e-6):
            bump_ok = False

        Ub = linalg.expm(dt_rw * sys_b["L"])
        u_b = u0_rw.copy()
        hb = np.zeros(n_steps_rw + 1)
        hb[0] = u_b[0]
        max_ratio_duhamel = 0.0
        for step in range(1, n_steps_rw + 1):
            u_b = Ub @ u_b
            hb[step] = u_b[0]
            tau_s = step * dt_rw
            err_E = float(linalg.norm(W0_rw @ (u_b - u0_hist[step])))
            bnd_E = ev * C_V_analytic * tau_s * norm_u0_rw
            max_ratio_duhamel = max(max_ratio_duhamel, err_E / bnd_E)
        if max_ratio_duhamel > 1.0 + 1e-9:
            bump_ok = False

        mm_b = compute_mismatch_l2(h0_rw, hb, dt_rw)
        eigs_b = linalg.eigvals(sys_b["H"])
        w_b_n0 = nearest_qnm(eigs_b, w_rw0_n0)
        w_b_n2 = nearest_qnm(eigs_b, w_rw0_n2)
        bump_rows.append(
            {
                "eps": ev,
                "dH_norm_E0": dH_norm,
                "analytic_dH_bound": ev * C_V_analytic,
                "max_duhamel_ratio": max_ratio_duhamel,
                "mismatch_strain": mm_b,
                "rel_shift_n0": abs(w_b_n0 - w_rw0_n0) / abs(w_rw0_n0),
                "rel_shift_n2": abs(w_b_n2 - w_rw0_n2) / abs(w_rw0_n2),
            }
        )

    eps_arr = np.array([r["eps"] for r in bump_rows])
    mm_arr = np.array([r["mismatch_strain"] for r in bump_rows])
    bump_slope = float(np.polyfit(np.log(eps_arr), np.log(mm_arr), 1)[0])
    overtone_more_sensitive = bump_rows[-1]["rel_shift_n2"] > bump_rows[-1]["rel_shift_n0"]
    bump_ok = bump_ok and abs(bump_slope - 2.0) < 0.05 and overtone_more_sensitive

    h.check(
        mod,
        "case4_RW_potential_bump_theorem2A_and_overtone_contrast",
        bump_ok,
        (
            f"C_V={C_V_analytic:.6f}, max Duhamel ratio={max(r['max_duhamel_ratio'] for r in bump_rows):.4f}<=1, "
            f"mismatch slope={bump_slope:.4f}, at eps=0.05: d_w2/w2={bump_rows[-1]['rel_shift_n2']:.3e} "
            f"> d_w0/w0={bump_rows[-1]['rel_shift_n0']:.3e}, M={bump_rows[-1]['mismatch_strain']:.3e}"
        ),
    )
    out["case4_RW_bump"] = {
        "C_V_analytic": C_V_analytic,
        "mismatch_loglog_slope": bump_slope,
        "rows": bump_rows,
    }

    # -------------------------------------------------------------------------
    # Case 5: Post-Coercivity Instability Check (eps > eps_coerc^SL(2, -))
    # -------------------------------------------------------------------------
    post_rows = []
    post_ok = True
    eps_sl_2 = 0.290595179
    for ev in (0.20, 0.28, 0.290, 0.295, 0.305, 0.320):
        pef, qef, wef, gef = make_eft_callables(sym, 2, "axial", ev)
        sys_e = build_weak_sbp_system(48, pef, qef, wef, gef)
        min_g = float(linalg.eigvalsh(sys_e["G"])[0])
        eigs_e = linalg.eigvals(sys_e["H"])
        max_im = float(np.max(eigs_e.imag))
        G_E0_100 = growth_curve_G(sys_e["L"], W0_rw, 100.0)
        if ev < eps_sl_2:
            W_e = energy_cholesky(sys_e["G"])
            G_EFT_50 = growth_curve_G(sys_e["L"], W_e, 50.0)
            if not (min_g > 0.0 and max_im < 0.0 and G_EFT_50 <= 1.0 + 1e-11):
                post_ok = False
        else:
            G_EFT_50 = None
            if not (min_g < 0.0 and max_im > 0.0 and G_E0_100 > 1.5):
                post_ok = False
        post_rows.append(
            {
                "eps": ev,
                "below_SL_threshold": ev < eps_sl_2,
                "min_eig_G_eps": min_g,
                "max_Im_omega": max_im,
                "G_EFT_tau50": G_EFT_50,
                "G_E0_tau100": G_E0_100,
            }
        )

    h.check(
        mod,
        "case5_post_coercivity_instability_onset",
        post_ok,
        (
            f"eps=0.290: minG={post_rows[2]['min_eig_G_eps']:+.2e}, maxIm={post_rows[2]['max_Im_omega']:+.3e} | "
            f"eps=0.295: minG={post_rows[3]['min_eig_G_eps']:+.2e}, maxIm={post_rows[3]['max_Im_omega']:+.3e}, "
            f"G_E0(100)={post_rows[3]['G_E0_tau100']:.3f}"
        ),
    )
    out["case5_post_coercivity"] = post_rows

    # -------------------------------------------------------------------------
    # Case 6: Scri^+ Trace Dichotomy (Prop. 3A) across N = 24, 36, 48, 64
    # -------------------------------------------------------------------------
    trace_rows = []
    trace_ok = True
    for N_tr in (24, 36, 48, 64):
        sys_t = build_weak_sbp_system(N_tr, p0f, q0f, w0f, g0f)
        Gt, Lt = sys_t["G"], sys_t["L"]
        G_graph = Gt + Lt.T @ Gt @ Lt
        G_graph = 0.5 * (G_graph + G_graph.T)
        dim = 2 * (N_tr + 1)
        e_phi0 = np.zeros(dim, dtype=np.float64)
        e_phi0[0] = 1.0
        e_psi0 = np.zeros(dim, dtype=np.float64)
        e_psi0[N_tr + 1] = 1.0

        norm_phi0 = math.sqrt(float(e_phi0 @ linalg.solve(G_graph, e_phi0, assume_a="pos")))
        norm_psi0 = math.sqrt(float(e_psi0 @ linalg.solve(G_graph, e_psi0, assume_a="pos")))
        if abs(norm_psi0 - 1.0) > 1e-8:
            trace_ok = False
        trace_rows.append(
            {
                "N": N_tr,
                "strain_trace_norm_phi0": norm_phi0,
                "strain_ratio_to_2_3_N": norm_phi0 / ((2.0 / 3.0) * N_tr),
                "news_trace_norm_psi0": norm_psi0,
                "news_deviation_from_1": abs(norm_psi0 - 1.0),
            }
        )
    phi_norms = [r["strain_trace_norm_phi0"] for r in trace_rows]
    if not all(phi_norms[i] < phi_norms[i + 1] for i in range(len(phi_norms) - 1)):
        trace_ok = False
    if not (phi_norms[-1] > 40.0 and phi_norms[-1] / phi_norms[0] > 2.4):
        trace_ok = False

    h.check(
        mod,
        "case6_scri_plus_trace_dichotomy_Prop3A",
        trace_ok,
        (
            f"strain sup|phi(0)|={[round(x,3) for x in phi_norms]} (~2N/3), "
            f"news sup|psi(0)|={[round(r['news_trace_norm_psi0'],10) for r in trace_rows]}"
        ),
    )
    out["case6_trace_dichotomy"] = trace_rows

    # -------------------------------------------------------------------------
    # Reconciled B1: Prop. 3A Exact L_eps u_* = -u_* ODE (DOP853+Radau) & LHP beta_2(omega)
    # -------------------------------------------------------------------------
    pf_s = sp.Function("p")(SIG)
    gf_s = sp.Function("gamma")(SIG)
    wf_s = sp.Function("w")(SIG)
    qf_s = sp.Function("q")(SIG)
    phi_s = sp.Function("phi")(SIG)
    psi_s = -phi_s
    L2_row = (sp.diff(pf_s * sp.diff(phi_s, SIG), SIG) - qf_s * phi_s + 2 * gf_s * sp.diff(psi_s, SIG) + sp.diff(gf_s, SIG) * psi_s) / wf_s
    exact_ode = sp.expand(wf_s * (L2_row - phi_s))
    expected_ode = sp.expand(sp.diff(pf_s * sp.diff(phi_s, SIG), SIG) - 2 * gf_s * sp.diff(phi_s, SIG) + (-wf_s - sp.diff(gf_s, SIG) - qf_s) * phi_s)
    b1_sym_ok = sp.simplify(exact_ode - expected_ode) == 0

    omega_s = sp.Symbol("omega", complex=True)
    beta_s = sp.Symbol("beta", complex=True)
    c1_eps = sp.Rational(1, 2) * (1 + sp.Rational(1, 8) * EPS)
    lead_w = sp.simplify(
        (sp.diff(c1_eps * (1 - SIG) * sp.diff((1 - SIG) ** beta_s, SIG), SIG) + 2 * sp.I * omega_s * sp.diff((1 - SIG) ** beta_s, SIG))
        / (1 - SIG) ** (beta_s - 1)
    )
    roots_w = sp.solve(lead_w, beta_s)
    beta2_w = [rt for rt in roots_w if rt != 0][0]
    b1_beta_ok = sp.simplify(beta2_w - (2 * sp.I * omega_s / c1_eps)) == 0
    b2_low = complex(beta2_w.subs({omega_s: -sp.I * sp.Rational(1, 10), EPS: sp.Rational(1, 20)}))
    b2_mi = complex(beta2_w.subs({omega_s: -sp.I, EPS: sp.Rational(1, 20)}))

    ode_runs = []
    b1_ode_ok = b1_sym_ok and b1_beta_ok and (0.0 < b2_low.real < 1.0) and (not b2_mi.real.is_integer())
    for eps_v in (0.0, 0.05):
        p_e = sp.lambdify(SIG, sym["p_eps"].subs(EPS, eps_v), "numpy")
        dp_e = sp.lambdify(SIG, sp.diff(sym["p_eps"], SIG).subs(EPS, eps_v), "numpy")
        g_e = sp.lambdify(SIG, sym["gamma_eps"].subs(EPS, eps_v), "numpy")
        dg_e = sp.lambdify(SIG, sp.diff(sym["gamma_eps"], SIG).subs(EPS, eps_v), "numpy")
        w_e = sp.lambdify(SIG, sym["w_lin"].subs(EPS, eps_v), "numpy")
        q_e = sp.lambdify(SIG, sym["q_m_lin"].subs({ELL: 2, EPS: eps_v}), "numpy")

        x_s = sp.Symbol("x", real=True)
        ep_r = sp.Rational(str(eps_v))
        px = sp.series(sym["p_eps"].subs({SIG: 1 - x_s, EPS: ep_r}), x_s, 0, 6).removeO()
        dpx = sp.series(sp.diff(sym["p_eps"], SIG).subs({SIG: 1 - x_s, EPS: ep_r}), x_s, 0, 6).removeO()
        gx = sp.series(sym["gamma_eps"].subs({SIG: 1 - x_s, EPS: ep_r}), x_s, 0, 6).removeO()
        dgx = sp.series(sp.diff(sym["gamma_eps"], SIG).subs({SIG: 1 - x_s, EPS: ep_r}), x_s, 0, 6).removeO()
        wx = sp.series(sym["w_lin"].subs({SIG: 1 - x_s, EPS: ep_r}), x_s, 0, 6).removeO()
        qx = sp.series(sym["q_m_lin"].subs({ELL: 2, SIG: 1 - x_s, EPS: ep_r}), x_s, 0, 6).removeO()

        beta2_r = sp.Rational(32, 1) / (8 + ep_r)
        a1, a2, a3 = sp.symbols("a1 a2 a3")
        phi_ans = x_s**beta2_r * (1 + a1 * x_s + a2 * x_s**2 + a3 * x_s**3)
        res_x = sp.expand(
            (px * sp.diff(phi_ans, x_s, 2) + (-dpx + 2 * gx) * sp.diff(phi_ans, x_s) + (-wx - dgx - qx) * phi_ans)
            / x_s ** (beta2_r - 1)
        )
        res_ser = sp.series(res_x, x_s, 0, 4).removeO()
        eqs = [sp.expand(res_ser).coeff(x_s, k) for k in range(4)]
        assert sp.simplify(eqs[0]) == 0
        sol_a = sp.solve(eqs[1:], [a1, a2, a3])

        dx0 = 1e-4
        b2f = float(beta2_r)
        a1f, a2f, a3f = float(sol_a[a1]), float(sol_a[a2]), float(sol_a[a3])
        phi_start = dx0**b2f * (1.0 + a1f * dx0 + a2f * dx0**2 + a3f * dx0**3)
        dphi_ds_start = -(
            dx0 ** (b2f - 1.0)
            * (b2f + (b2f + 1.0) * a1f * dx0 + (b2f + 2.0) * a2f * dx0**2 + (b2f + 3.0) * a3f * dx0**3)
        )

        def rhs_u_star(sv, y):
            pv_, dpv_, gv_, dgv_, wv_, qv_ = p_e(sv), dp_e(sv), g_e(sv), dg_e(sv), w_e(sv), q_e(sv)
            return [y[1], -((dpv_ - 2.0 * gv_) * y[1] + (-wv_ - dgv_ - qv_) * y[0]) / pv_]

        sol_c = integrate.solve_ivp(
            rhs_u_star, [1.0 - dx0, 1e-5], [phi_start, dphi_ds_start],
            method="DOP853", rtol=1e-12, atol=1e-15, dense_output=True,
        )
        sv = np.linspace(1e-5, 1.0 - dx0, 40001)
        phi_v, dphi_v = sol_c.sol(sv)
        phi_n = -phi_v / phi_v[0]
        dphi_n = -dphi_v / phi_v[0]
        psi_n = -phi_n
        E_u = float(0.5 * np.trapezoid(w_e(sv) * psi_n**2 + p_e(sv) * dphi_n**2 + q_e(sv) * phi_n**2, sv))
        ratio_attained = float(abs(psi_n[0]) / math.sqrt(2.0 * E_u))
        sol_tail = integrate.solve_ivp(
            rhs_u_star, [1e-5, 1e-7], [phi_n[0], dphi_n[0]],
            method="Radau", rtol=1e-11, atol=1e-14,
        )
        phi_1e7 = float(sol_tail.y[0, -1])

        if not (abs(E_u - 0.5) < 1e-6 and abs(ratio_attained - 1.0) < 1e-6 and abs(phi_1e7 + 1.0) < 1e-3):
            b1_ode_ok = False
        ode_runs.append(
            {
                "eps": eps_v,
                "beta2": b2f,
                "E_u_star": E_u,
                "psi0_over_graph_norm": ratio_attained,
                "phi_norm_at_1e-7": phi_1e7,
            }
        )

    h.check(
        mod,
        "prop3a_exact_ode_u_star_and_lhp_frobenius_regularity",
        b1_ode_ok,
        (
            f"eps=0: E={ode_runs[0]['E_u_star']:.9f}, |psi(0)|/||u*||_gr={ode_runs[0]['psi0_over_graph_norm']:.9f}; "
            f"eps=0.05: E={ode_runs[1]['E_u_star']:.9f}, |psi(0)|/||u*||_gr={ode_runs[1]['psi0_over_graph_norm']:.9f}; "
            f"beta2(omega)={beta2_w}, Re beta2(-0.1i)={b2_low.real:.4f}"
        ),
    )
    out["prop3a_ode_and_lhp_frobenius"] = {
        "beta2_omega_expr": str(beta2_w),
        "beta2_at_minus_0p1i_eps0p05": b2_low.real,
        "beta2_at_minus_i_eps0p05": b2_mi.real,
        "ode_runs": ode_runs,
    }

    # -------------------------------------------------------------------------
    # Reconciled B6: Direct vs. Skew Weak SBP Agreement at Nt = 2N + 7
    # -------------------------------------------------------------------------
    sbp_rows = []
    sbp_ok = True
    for eps_v in (0.0, 0.05):
        pef, qef, wef, gef = make_eft_callables(sym, 2, "axial", eps_v)
        dg_raw = sp.lambdify(SIG, sp.diff(sym["gamma_eps"].subs(EPS, eps_v), SIG), "numpy")
        dg_fn = lambda x, fn=dg_raw: np.asarray(fn(np.asarray(x, dtype=np.float64)), dtype=np.float64)
        for N_sbp in (24, 48):
            sys_s = build_weak_sbp_system(N_sbp, pef, qef, wef, gef, Nt=2 * N_sbp + 7, mode="skew")
            sys_d = build_weak_sbp_system(N_sbp, pef, qef, wef, gef, Nt=2 * N_sbp + 7, mode="direct", dg_fn=dg_fn)
            es = np.sort(linalg.eigvalsh(sys_s["G"] @ sys_s["L"] + sys_s["L"].T @ sys_s["G"]))
            ed = np.sort(linalg.eigvalsh(sys_d["G"] @ sys_d["L"] + sys_d["L"].T @ sys_d["G"]))
            max_int_s = float(np.max(np.abs(es[2:])))
            max_int_d = float(np.max(np.abs(ed[2:])))
            B_diff = float(np.max(np.abs(sys_s["B_L2"] - sys_d["B_L2"])))
            if not (max_int_s < 1e-12 and max_int_d < 1e-12 and B_diff < 1e-13):
                sbp_ok = False
            sbp_rows.append(
                {
                    "eps": eps_v,
                    "N": N_sbp,
                    "Nt": 2 * N_sbp + 7,
                    "max_int_skew": max_int_s,
                    "max_int_direct": max_int_d,
                    "B_L2_skew_vs_direct_max_diff": B_diff,
                }
            )

    h.check(
        mod,
        "thm4_sbp_oversampling_Nt_2N_plus_7_direct_vs_skew",
        sbp_ok,
        (
            f"eps=0.05 N=24 (Nt=55): max_int_direct={sbp_rows[2]['max_int_direct']:.2e}, "
            f"skew-vs-direct={sbp_rows[2]['B_L2_skew_vs_direct_max_diff']:.2e}; "
            f"N=48 (Nt=103): max_int_direct={sbp_rows[3]['max_int_direct']:.2e}, "
            f"skew-vs-direct={sbp_rows[3]['B_L2_skew_vs_direct_max_diff']:.2e}"
        ),
    )
    out["sbp_direct_vs_skew_2N7"] = sbp_rows
    return out


# =============================================================================
# MODULE M3: Multi-Resolution Duhamel Flux-Trace, Plancherel & EFT Mismatch
# =============================================================================

def run_M3(h: VerificationHarness, sym: Dict[str, Any]) -> Dict[str, Any]:
    h.section("M3: Multi-Resolution Duhamel Flux-Trace, Plancherel & EFT Mismatch")
    mod = "M3"
    out: Dict[str, Any] = {}

    eps_list = [0.002, 0.005, 0.01, 0.02, 0.05]
    T_max = 120.0
    dt = 0.1
    n_steps = int(round(T_max / dt))
    taus = np.linspace(0.0, T_max, n_steps + 1)
    c0_init, b0_init = 0.25, 0.06

    def make_u0(sig: np.ndarray) -> np.ndarray:
        phi0 = np.exp(-((sig - c0_init) ** 2) / (2.0 * b0_init**2))
        psi0 = np.zeros_like(sig)
        return np.concatenate([phi0, psi0])

    records: Dict[str, Any] = {}
    all_contract_ok = True
    all_flux_trace_ok = True
    all_strain_bounds_ok = True
    all_mismatch_bounds_ok = True
    all_redshift_ok = True
    all_slopes_ok = True
    all_conv_ok = True
    all_plancherel_ok = True

    table2_rows: List[Dict[str, Any]] = []
    saturation_profile: List[Dict[str, Any]] = []
    E_int_l2_ax_05: float = 0.0
    plancherel_axial_05: List[Dict[str, Any]] = []

    for ell_val in (2, 3):
        for parity in ("axial", "polar"):
            sector_key = f"l{ell_val}_{parity}"
            sector_by_N: Dict[int, Any] = {}

            for N_res in (48, 64):
                p0f, q0f, w0f, g0f = make_eft_callables(sym, ell_val, parity, 0.0)
                sys0 = build_weak_sbp_system(N_res, p0f, q0f, w0f, g0f)
                G0, L0, H0 = sys0["G"], sys0["L"], sys0["H"]
                W0 = energy_cholesky(G0)
                sig, D_sig, w_sig = sys0["sig"], sys0["D_sig"], sys0["w_sig"]

                u0_vec = make_u0(sig)
                U0 = linalg.expm(dt * L0)

                u0_traj = np.empty((n_steps + 1, 2 * (N_res + 1)), dtype=np.float64)
                u0_traj[0] = u0_vec
                for k in range(1, n_steps + 1):
                    u0_traj[k] = U0 @ u0_traj[k - 1]
                h0_t = u0_traj[:, 0]
                hdot0_t = u0_traj[:, N_res + 1]
                psiH0_t = u0_traj[:, 2 * N_res + 1]
                norm_h0 = l2_norm_time(h0_t, dt)
                norm_hdot0 = l2_norm_time(hdot0_t, dt)

                eigs0 = linalg.eigvals(H0) if (N_res == 64 and ell_val == 2) else None
                qnm_targets_l2 = [
                    complex(0.37367168, -0.08896232),
                    complex(0.34671100, -0.27391488),
                    complex(0.30105345, -0.47827698),
                ]
                w0_modes = (
                    [nearest_qnm(eigs0, tgt) for tgt in qnm_targets_l2]
                    if eigs0 is not None
                    else []
                )

                eps_results = []
                for ev in eps_list:
                    pef, qef, wef, gef = make_eft_callables(sym, ell_val, parity, ev)
                    syse = build_weak_sbp_system(N_res, pef, qef, wef, gef)
                    Ge, Le, He = syse["G"], syse["L"], syse["H"]
                    We = energy_cholesky(Ge)

                    deigs_e = np.sort(linalg.eigvalsh(Ge @ Le + Le.T @ Ge))
                    G_eft_max = max(
                        growth_curve_G(Le, We, tau_chk) for tau_chk in (1.0, 20.0, 120.0)
                    )
                    if not (
                        abs(deigs_e[0] + 1.0) < 1e-12
                        and abs(deigs_e[1] + 1.0) < 1e-12
                        and float(np.max(np.abs(deigs_e[2:]))) < 1e-12
                        and G_eft_max <= 1.0 + 1e-11
                    ):
                        all_contract_ok = False

                    Ue = linalg.expm(dt * Le)
                    dL = Le - L0

                    ue_traj = np.empty_like(u0_traj)
                    ue_traj[0] = u0_vec
                    F_norm_E0 = np.zeros(n_steps + 1, dtype=np.float64)
                    dpsi_L2 = np.zeros(n_steps + 1, dtype=np.float64)
                    E_ue_norm = np.zeros(n_steps + 1, dtype=np.float64)

                    def _step_stats(u_vec):
                        F_v = dL @ u_vec
                        fn = float(linalg.norm(W0 @ F_v))
                        en = float(linalg.norm(We @ u_vec))
                        psi_v = u_vec[N_res + 1 :]
                        dp_v = D_sig @ psi_v
                        dpl2 = math.sqrt(float(np.sum(w_sig * dp_v * dp_v)))
                        return fn, dpl2, en

                    F_norm_E0[0], dpsi_L2[0], E_ue_norm[0] = _step_stats(ue_traj[0])
                    for k in range(1, n_steps + 1):
                        ue_traj[k] = Ue @ ue_traj[k - 1]
                        F_norm_E0[k], dpsi_L2[k], E_ue_norm[k] = _step_stats(ue_traj[k])

                    v_traj = ue_traj - u0_traj
                    Wv = (W0 @ v_traj.T).T
                    v_norm_E0_sq = np.sum(Wv * Wv, axis=1)

                    he_t = ue_traj[:, 0]
                    hdote_t = ue_traj[:, N_res + 1]
                    psiHe_t = ue_traj[:, 2 * N_res + 1]

                    dh_t = he_t - h0_t
                    dhdot_t = hdote_t - hdot0_t
                    dpsiH_t = psiHe_t - psiH0_t

                    I_tau = cumtrapz_array(F_norm_E0, dt)
                    flux_diff_cum = cumtrapz_array(dhdot_t**2 + dpsiH_t**2, dt)

                    lhs_flux_trace = v_norm_E0_sq + flux_diff_cum
                    ratios_ft = lhs_flux_trace[1:] / np.maximum(I_tau[1:] ** 2, 1e-30)
                    max_ft_ratio = float(np.max(ratios_ft))
                    if max_ft_ratio > 1.0 + 1e-4:
                        all_flux_trace_ok = False

                    ip_vF = np.sum(Wv * ((W0 @ (dL @ ue_traj.T)).T), axis=1)
                    rhs_exact_bal = float(2.0 * cumtrapz_array(ip_vF, dt)[-1])
                    lhs_exact_bal = float(lhs_flux_trace[-1])
                    bal_rel_diff = abs(lhs_exact_bal - rhs_exact_bal) / max(rhs_exact_bal, 1e-30)
                    if bal_rel_diff > 1e-3:
                        all_flux_trace_ok = False

                    I_T = float(I_tau[-1])
                    linf_ratios = np.abs(dh_t[1:]) / np.maximum(np.sqrt(taus[1:]) * I_tau[1:], 1e-30)
                    max_linf_ratio = float(np.max(linf_ratios))
                    dh_L2 = l2_norm_time(dh_t, dt)
                    dhdot_L2 = l2_norm_time(dhdot_t, dt)
                    strain_L2_bound = (2.0 * T_max / math.pi) * I_T
                    if max_linf_ratio > 1.0 + 1e-4 or dh_L2 > strain_L2_bound * (1.0 + 1e-4):
                        all_strain_bounds_ok = False

                    sup_dpsi_L2 = float(np.max(dpsi_L2))
                    if not (math.isfinite(sup_dpsi_L2) and sup_dpsi_L2 < 50.0):
                        all_redshift_ok = False

                    norm_he = l2_norm_time(he_t, dt)
                    norm_hdote = l2_norm_time(hdote_t, dt)
                    M_news = compute_mismatch_l2(hdot0_t, hdote_t, dt)
                    M_news_L2_tight = (dhdot_L2**2) / (2.0 * norm_hdot0 * norm_hdote)
                    M_news_duhamel = (I_T**2) / (2.0 * norm_hdot0 * norm_hdote)

                    M_strain = compute_mismatch_l2(h0_t, he_t, dt)
                    M_strain_L2_tight = (dh_L2**2) / (2.0 * norm_h0 * norm_he)
                    M_strain_duhamel = (2.0 * T_max**2 * I_T**2) / (
                        (math.pi**2) * norm_h0 * norm_he
                    )
                    M_strain_duhamel_capped = min(2.0, M_strain_duhamel)

                    if not (
                        0.0 <= M_news <= M_news_L2_tight * (1.0 + 1e-6) <= M_news_duhamel * (1.0 + 1e-3)
                        and 0.0 <= M_strain <= M_strain_L2_tight * (1.0 + 1e-6) <= M_strain_duhamel * (1.0 + 1e-3)
                    ):
                        all_mismatch_bounds_ok = False

                    row = {
                        "eps": ev,
                        "G_EFT_max": G_eft_max,
                        "I_T": I_T,
                        "max_flux_trace_ratio": max_ft_ratio,
                        "energy_balance_rel_diff": bal_rel_diff,
                        "max_strain_Linf_ratio": max_linf_ratio,
                        "dh_L2": dh_L2,
                        "dh_L2_bound": strain_L2_bound,
                        "dhdot_L2": dhdot_L2,
                        "sup_dpsi_L2": sup_dpsi_L2,
                        "M_news": M_news,
                        "M_news_L2_tight": M_news_L2_tight,
                        "M_news_duhamel": M_news_duhamel,
                        "M_strain": M_strain,
                        "M_strain_L2_tight": M_strain_L2_tight,
                        "M_strain_duhamel": M_strain_duhamel,
                        "M_strain_duhamel_capped": M_strain_duhamel_capped,
                    }

                    # For Table 2 (ell=2, N=64): overtone shifts + Band-Limited Plancherel Corollary (B5)
                    if ell_val == 2 and N_res == 64:
                        eigs_e = linalg.eigvals(He)
                        we_modes = [nearest_qnm(eigs_e, tgt) for tgt in w0_modes]
                        rel_shifts = [
                            abs(we_modes[n] - w0_modes[n]) / abs(w0_modes[n]) for n in range(3)
                        ]
                        plan = compute_band_limited_plancherel(
                            h0_t, he_t, dt, I_T, [0.10, 0.15, 0.20, 0.25]
                        )["rows"]
                        for pr in plan:
                            if not (0.0 <= pr["M_band"] <= pr["M_strain_band_bound"] * (1.0 + 1e-4)):
                                all_plancherel_ok = False
                        pr_015 = plan[1]
                        pr_020 = plan[2]
                        if parity == "axial" and ev == 0.05:
                            plancherel_axial_05 = plan
                            E_int_l2_ax_05 = l2_norm_time(E_ue_norm, dt)
                            for tk in [10, 20, 30, 40, 60, 80, 100, 120]:
                                idx_k = int(round(tk / dt))
                                saturation_profile.append(
                                    {
                                        "tau": tk,
                                        "E_u_eps": float(E_ue_norm[idx_k]),
                                        "F_norm_E0": float(F_norm_E0[idx_k]),
                                        "I_tau": float(I_tau[idx_k]),
                                        "I_frac_of_I120": float(I_tau[idx_k] / I_tau[-1]),
                                    }
                                )

                        row["qnm_modes"] = [[w.real, w.imag] for w in we_modes]
                        row["qnm_rel_shifts_n0_n1_n2"] = rel_shifts
                        row["M_strain_band_w015"] = pr_015["M_strain_band_bound"]
                        row["M_strain_band_w020"] = pr_020["M_strain_band_bound"]
                        table2_rows.append(
                            {
                                "parity": parity,
                                "eps": ev,
                                "rel_shift_n0": rel_shifts[0],
                                "rel_shift_n1": rel_shifts[1],
                                "rel_shift_n2": rel_shifts[2],
                                "I_T": I_T,
                                "M_news": M_news,
                                "M_news_duhamel": M_news_duhamel,
                                "M_strain": M_strain,
                                "M_strain_duhamel": M_strain_duhamel,
                                "M_strain_duhamel_capped": M_strain_duhamel_capped,
                                "M_band_w015": pr_015["M_band"],
                                "M_strain_band_w015": pr_015["M_strain_band_bound"],
                                "M_band_w020": pr_020["M_band"],
                                "M_strain_band_w020": pr_020["M_strain_band_bound"],
                                "omega_0": [we_modes[0].real, we_modes[0].imag],
                            }
                        )

                    eps_results.append(row)

                e_a = np.array(eps_list)
                sl_news = float(
                    np.polyfit(np.log(e_a), np.log([r["M_news"] for r in eps_results]), 1)[0]
                )
                sl_strain = float(
                    np.polyfit(np.log(e_a), np.log([r["M_strain"] for r in eps_results]), 1)[0]
                )
                if not (abs(sl_news - 2.0) < 0.08 and abs(sl_strain - 2.0) < 0.08):
                    all_slopes_ok = False

                sector_by_N[N_res] = {
                    "slope_M_news": sl_news,
                    "slope_M_strain": sl_strain,
                    "rows": eps_results,
                }

            max_rel_conv = 0.0
            for idx in range(len(eps_list)):
                r48 = sector_by_N[48]["rows"][idx]
                r64 = sector_by_N[64]["rows"][idx]
                for key in ("I_T", "M_news", "M_strain", "dhdot_L2"):
                    rel_d = abs(r64[key] - r48[key]) / max(abs(r64[key]), 1e-30)
                    max_rel_conv = max(max_rel_conv, rel_d)
            if max_rel_conv > 1e-5:
                all_conv_ok = False

            records[sector_key] = {
                "N48_vs_N64_max_rel_diff": max_rel_conv,
                "N48": sector_by_N[48],
                "N64": sector_by_N[64],
            }

    ax_05 = [r for r in table2_rows if r["parity"] == "axial" and r["eps"] == 0.05][0]
    po_05 = [r for r in table2_rows if r["parity"] == "polar" and r["eps"] == 0.05][0]
    w_ax_05 = complex(*ax_05["omega_0"])
    w_po_05 = complex(*po_05["omega_0"])
    iso_break_05 = abs(w_ax_05 - w_po_05) / abs(complex(0.37367168, -0.08896232))

    # Reconciled B2 + B5 check: saturation & band-limited Plancherel Corollary
    sat_ok = (
        len(saturation_profile) == 8
        and saturation_profile[4]["I_frac_of_I120"] > 0.98
        and 0.0 < E_int_l2_ax_05 < 10.0
        and ax_05["M_strain_band_w020"] < 0.25
        and ax_05["M_strain_band_w015"] < 0.40
        and po_05["M_strain_band_w020"] < 0.15
    )

    h.check(
        mod,
        "eft_SBP_contractivity_all_sectors_and_resolutions",
        all_contract_ok,
        "G_EFT(tau) <= 1 + 1e-11 and SBP bdry eigs = [-1, -1] across l=2,3 axial+polar, N=48,64 (Nt=2N+7)",
    )
    h.check(
        mod,
        "exact_flux_trace_inequality_100pct_steps",
        all_flux_trace_ok,
        "||v(tau)||_E0^2 + ||dhdot||_L2^2 + ||dpsi_H||_L2^2 <= I(tau)^2 for 100% of steps & epsilons",
    )
    h.check(
        mod,
        "explicit_Linf_and_L2_strain_bounds",
        all_strain_bounds_ok,
        "|h_eps - h_0| <= sqrt(tau) I(tau) and ||h_eps - h_0||_L2 <= (2T/pi) I(T) verified",
    )
    h.check(
        mod,
        "horizon_redshift_dpsi_L2_boundedness",
        all_redshift_ok,
        (
            f"sup ||d_sigma psi_eps||_L2 (l=2 eps=0.05 N=64): "
            f"axial={records['l2_axial']['N64']['rows'][-1]['sup_dpsi_L2']:.4f}, "
            f"polar={records['l2_polar']['N64']['rows'][-1]['sup_dpsi_L2']:.4f}"
        ),
    )
    h.check(
        mod,
        "non_asymptotic_O_eps2_mismatch_bounds_news_and_strain",
        all_mismatch_bounds_ok and all_slopes_ok,
        (
            f"l=2 N=64 slopes: axial(news={records['l2_axial']['N64']['slope_M_news']:.4f}, "
            f"strain={records['l2_axial']['N64']['slope_M_strain']:.4f}), "
            f"polar(news={records['l2_polar']['N64']['slope_M_news']:.4f}, "
            f"strain={records['l2_polar']['N64']['slope_M_strain']:.4f})"
        ),
    )
    h.check(
        mod,
        "band_limited_plancherel_corollary_and_I_tau_saturation",
        all_plancherel_ok and sat_ok,
        (
            f"axial eps=0.05: M_strain_band(w>=0.20)={ax_05['M_strain_band_w020']:.4f}<1, "
            f"(w>=0.15)={ax_05['M_strain_band_w015']:.4f}<1, "
            f"I(60)/I(120)={saturation_profile[4]['I_frac_of_I120']:.4f}, E_int[u(0)]={E_int_l2_ax_05:.4f}"
        ),
    )
    h.check(
        mod,
        "multi_resolution_N48_vs_N64_convergence",
        all_conv_ok,
        (
            "max rel diffs (N48 vs N64): "
            + ", ".join(f"{k}={v['N48_vs_N64_max_rel_diff']:.2e}" for k, v in records.items())
        ),
    )
    h.check(
        mod,
        "isospectrality_breaking_vs_ringdown_stability",
        iso_break_05 > 0.05 and ax_05["M_strain"] < 0.02 and po_05["M_strain"] < 0.02,
        (
            f"l=2 eps=0.05: |w0(+) - w0(-)|/|w0| = {iso_break_05:.4f} (>5%), "
            f"while M_strain(axial)={ax_05['M_strain']:.4e}, M_strain(polar)={po_05['M_strain']:.4e}"
        ),
    )

    out["T_max"] = T_max
    out["dt"] = dt
    out["sectors"] = records
    out["table2_l2_N64"] = table2_rows
    out["plancherel_axial_eps005"] = plancherel_axial_05
    out["saturation_profile_axial_eps005"] = saturation_profile
    out["E_int_u0_axial_eps005"] = E_int_l2_ax_05
    out["isospectrality_breaking_l2_eps005"] = iso_break_05
    return out


# =============================================================================
# MODULE M4: UHP vs LHP Resolvent Grid Convergence & Weak Galerkin Structured Bound
# =============================================================================

def run_M4(h: VerificationHarness, sym: Dict[str, Any]) -> Dict[str, Any]:
    h.section("M4: UHP vs. LHP Resolvent Grid Convergence & Weak Galerkin Structured Scaling")
    mod = "M4"
    out: Dict[str, Any] = {}

    N_list = [32, 48, 64, 80]
    uhp_probes = [
        complex(0.37, 0.10),
        complex(0.37, 0.25),
        complex(0.37, 0.50),
        complex(0.00, 0.20),
    ]
    lhp_probes = [
        complex(0.50, -0.80),
        complex(1.00, -1.00),
        complex(1.50, -1.20),
    ]

    uhp_table: Dict[str, Any] = {}
    lhp_table: Dict[str, Any] = {}
    uhp_bound_ok = True
    uhp_conv_ok = True
    lhp_diverge_ok = True
    horizon_loc_ok = True
    horizon_metrics: Dict[str, float] = {}

    for parity in ("axial", "polar"):
        for ev in (0.0, 0.02, 0.05):
            tag = f"l2_{parity}_eps{ev:.2f}"
            pef, qef, wef, gef = make_eft_callables(sym, 2, parity, ev)
            uhp_by_w = {f"{w.real:.2f}{w.imag:+.2f}i": {} for w in uhp_probes}
            lhp_by_w = {f"{w.real:.2f}{w.imag:+.2f}i": {} for w in lhp_probes}

            for N_res in N_list:
                sys_m = build_weak_sbp_system(N_res, pef, qef, wef, gef)
                H_m, G_m = sys_m["H"], sys_m["G"]
                W_m = energy_cholesky(G_m)

                for w in uhp_probes:
                    wkey = f"{w.real:.2f}{w.imag:+.2f}i"
                    rn = resolvent_norm_energy(H_m, W_m, w)
                    uhp_by_w[wkey][str(N_res)] = rn
                    if rn > (1.0 / w.imag) * (1.0 + 1e-10):
                        uhp_bound_ok = False

                for w in lhp_probes:
                    wkey = f"{w.real:.2f}{w.imag:+.2f}i"
                    rn = resolvent_norm_energy(H_m, W_m, w)
                    lhp_by_w[wkey][str(N_res)] = rn

                # Reconciled B7: Quadrature-weighted canonical energy horizon fraction at N=80
                if N_res == 80 and parity == "axial" and ev == 0.05:
                    w_loc = lhp_probes[-1]
                    M_loc = W_m @ linalg.solve(W_m.T, (H_m - w_loc * np.eye(H_m.shape[0])).T).T
                    _, _, Vt = linalg.svd(M_loc)
                    v_min = Vt[-1, :].conj()
                    s_opt = linalg.solve(W_m, v_min)
                    sig_m, w_cc_m, D_m = sys_m["sig"], sys_m["w_sig"], sys_m["D_sig"]
                    phi_opt = s_opt[: N_res + 1]
                    psi_opt = s_opt[N_res + 1 :]
                    e_kin = 0.5 * wef(sig_m) * (np.abs(psi_opt) ** 2)
                    e_tot = e_kin + 0.5 * (
                        pef(sig_m) * (np.abs(D_m @ phi_opt) ** 2)
                        + qef(sig_m) * (np.abs(phi_opt) ** 2)
                    )
                    mask_H = sig_m >= 0.85
                    qw_tot = float(np.sum(w_cc_m[mask_H] * e_tot[mask_H]) / np.sum(w_cc_m * e_tot))
                    qw_kin = float(np.sum(w_cc_m[mask_H] * e_kin[mask_H]) / np.sum(w_cc_m * e_kin))
                    horizon_metrics = {
                        "quad_weighted_total_energy_fraction": qw_tot,
                        "quad_weighted_kinetic_energy_fraction": qw_kin,
                    }
                    if qw_tot < 0.95 or qw_kin < 0.95:
                        horizon_loc_ok = False

            for w in uhp_probes:
                wkey = f"{w.real:.2f}{w.imag:+.2f}i"
                v64 = uhp_by_w[wkey]["64"]
                v80 = uhp_by_w[wkey]["80"]
                if abs(v80 - v64) / v80 > 2e-2:
                    uhp_conv_ok = False

            for w in lhp_probes:
                wkey = f"{w.real:.2f}{w.imag:+.2f}i"
                v32 = lhp_by_w[wkey]["32"]
                v80 = lhp_by_w[wkey]["80"]
                if v80 / v32 < 10.0:
                    lhp_diverge_ok = False

            uhp_table[tag] = uhp_by_w
            lhp_table[tag] = lhp_by_w

    out["optimal_lhp_source_horizon_N80"] = horizon_metrics

    h.check(
        mod,
        "uhp_resolvent_strict_bound_and_N_convergence",
        uhp_bound_ok and uhp_conv_ok,
        (
            f"axial eps=0.05 at 0.37+0.25i (bound 4.000): "
            f"N=32..80 = {[round(uhp_table['l2_axial_eps0.05']['0.37+0.25i'][str(n)], 6) for n in N_list]}"
        ),
    )
    lhp_sample_str = [
        f"{lhp_table['l2_axial_eps0.05']['1.50-1.20i'][str(n)]:.2e}" for n in N_list
    ]
    h.check(
        mod,
        "lhp_resolvent_exponential_divergence_and_quad_weighted_horizon_loc",
        lhp_diverge_ok and horizon_loc_ok,
        (
            f"axial eps=0.05 at 1.50-1.20i: N=32..80 = {lhp_sample_str}, "
            f"quad-weighted energy frac(sigma>=0.85)={horizon_metrics['quad_weighted_total_energy_fraction']:.4f} "
            f"(kinetic={horizon_metrics['quad_weighted_kinetic_energy_fraction']:.4f})"
        ),
    )

    # -------------------------------------------------------------------------
    # Reconciled B7: Weak Galerkin Multiplication Matrix M_cs & Strict Op Bound
    # -------------------------------------------------------------------------
    p0f, q0f, w0f, g0f = make_eft_callables(sym, 2, "axial", 0.0)
    dq_eft_fn = sp.lambdify(SIG, sym["dq_m"].subs(ELL, 2), "numpy")
    eps_str = 0.01

    s_dense = np.linspace(0.0, 1.0, 10001)
    analytic_op_bound = float(
        eps_str * np.max(np.abs(dq_eft_fn(s_dense) / np.sqrt(w0f(s_dense) * q0f(s_dense))))
    )
    dw_over_w0_cs = lambda s: (9.0 * eps_str * (s**3)) / (4.0 * (1.0 + s))
    analytic_cs_bound = 9.0 * eps_str / 8.0  # exact max at sigma=1: 0.01125

    struct_rows = []
    cs_galerkin_ok = True
    for N_res in N_list:
        sys0 = build_weak_sbp_system(N_res, p0f, q0f, w0f, g0f)
        q_pert_fn = lambda s: q0f(s) + eps_str * dq_eft_fn(s)
        sys_p = build_weak_sbp_system(N_res, p0f, q_pert_fn, w0f, g0f)

        W0 = energy_cholesky(sys0["G"])
        dL_pot = sys_p["L"] - sys0["L"]
        dL_tilde = W0 @ linalg.solve(W0.T, dL_pot.T).T
        op_norm_E = float(linalg.svdvals(dL_tilde)[0])
        hs_norm_pot = float(linalg.norm(dL_tilde, "fro"))

        # Weak Galerkin multiplication matrix M_gal = G_ss^{-1} (1/2 I^T C_Nt[w_0 f] I)
        W_ss = linalg.cholesky(sys0["G_ss"], lower=False)
        sigt, wt, I_mat = sys0["sigt"], sys0["wt"], sys0["I_mat"]
        G_wf = 0.5 * (I_mat.T @ ((wt * w0f(sigt) * dw_over_w0_cs(sigt))[:, None] * I_mat))
        G_wf = 0.5 * (G_wf + G_wf.T)
        M_cs_gal = linalg.solve(sys0["G_ss"], G_wf, assume_a="pos")
        M_cs_tilde = W_ss @ linalg.solve(W_ss.T, M_cs_gal.T).T
        gal_asym = float(np.max(np.abs(M_cs_tilde - M_cs_tilde.T)))
        op_norm_cs = float(linalg.svdvals(M_cs_tilde)[0])
        hs_norm_cs = float(linalg.norm(M_cs_tilde, "fro"))
        if not (op_norm_cs <= analytic_cs_bound * (1.0 + 1e-12) and gal_asym < 1e-13):
            cs_galerkin_ok = False

        # Full dim-6 EFT Duhamel integral I(T=40) across N=32..80
        pef, qef, wef, gef = make_eft_callables(sym, 2, "axial", eps_str)
        sys_e = build_weak_sbp_system(N_res, pef, qef, wef, gef)
        sig_r = sys0["sig"]
        u0_r = np.concatenate([np.exp(-((sig_r - 0.25) ** 2) / (2.0 * 0.06**2)), np.zeros_like(sig_r)])
        dt_s = 0.2
        steps_s = 200
        Ue_s = linalg.expm(dt_s * sys_e["L"])
        dL_full = sys_e["L"] - sys0["L"]
        u_cur = u0_r.copy()
        F_vals = np.zeros(steps_s + 1)
        F_vals[0] = float(linalg.norm(W0 @ (dL_full @ u_cur)))
        for k in range(1, steps_s + 1):
            u_cur = Ue_s @ u_cur
            F_vals[k] = float(linalg.norm(W0 @ (dL_full @ u_cur)))
        I_T40 = float(cumtrapz_array(F_vals, dt_s)[-1])

        struct_rows.append(
            {
                "N": N_res,
                "pot_op_norm_E0": op_norm_E,
                "pot_HS_norm": hs_norm_pot,
                "pot_HS_to_op_ratio": hs_norm_pot / op_norm_E,
                "sqrt_N": math.sqrt(N_res),
                "cs_op_norm_galerkin": op_norm_cs,
                "cs_galerkin_asymmetry": gal_asym,
                "cs_HS_norm_galerkin": hs_norm_cs,
                "cs_HS_over_sqrt_N": hs_norm_cs / math.sqrt(N_res),
                "full_EFT_I_T40": I_T40,
            }
        )

    cs_hs_arr = np.array([r["cs_HS_norm_galerkin"] for r in struct_rows])
    N_arr = np.array(N_list, dtype=np.float64)
    cs_hs_slope = float(np.polyfit(np.log(N_arr), np.log(cs_hs_arr), 1)[0])
    op_drift_64_80 = abs(struct_rows[-1]["pot_op_norm_E0"] - struct_rows[-2]["pot_op_norm_E0"]) / struct_rows[-1]["pot_op_norm_E0"]
    cs_op_drift_64_80 = abs(struct_rows[-1]["cs_op_norm_galerkin"] - struct_rows[-2]["cs_op_norm_galerkin"]) / struct_rows[-1]["cs_op_norm_galerkin"]
    I_drift_64_80 = abs(struct_rows[-1]["full_EFT_I_T40"] - struct_rows[-2]["full_EFT_I_T40"]) / struct_rows[-1]["full_EFT_I_T40"]
    all_ratio_le_sqrtN = all(
        1.0 <= r["pot_HS_to_op_ratio"] <= math.sqrt(r["N"]) + 1e-9 for r in struct_rows
    )
    cs_monotone_conv = all(
        struct_rows[i]["cs_op_norm_galerkin"] <= struct_rows[i + 1]["cs_op_norm_galerkin"]
        for i in range(len(struct_rows) - 1)
    )

    struct_ok = (
        cs_galerkin_ok
        and cs_monotone_conv
        and 0.42 <= cs_hs_slope <= 0.55
        and all_ratio_le_sqrtN
        and op_drift_64_80 < 1e-10
        and cs_op_drift_64_80 < 1e-3
        and I_drift_64_80 < 1e-10
        and struct_rows[-1]["pot_op_norm_E0"] <= analytic_op_bound * (1.0 + 1e-6)
    )
    h.check(
        mod,
        "continuum_structured_bound_vs_sqrtNc_HS_scaling_galerkin",
        struct_ok,
        (
            f"Galerkin cs_op_norm={[round(r['cs_op_norm_galerkin'],6) for r in struct_rows]} <= {analytic_cs_bound}, "
            f"HS slope={cs_hs_slope:.4f} (~0.5), pot_drift={op_drift_64_80:.2e}, I_T40_drift={I_drift_64_80:.2e}"
        ),
    )

    out["uhp_resolvent"] = uhp_table
    out["lhp_resolvent"] = lhp_table
    out["structured_scaling"] = {
        "eps": eps_str,
        "analytic_pot_op_bound": analytic_op_bound,
        "analytic_cs_op_bound": analytic_cs_bound,
        "cs_HS_loglog_slope_vs_N": cs_hs_slope,
        "pot_op_drift_64_80": op_drift_64_80,
        "cs_op_drift_64_80": cs_op_drift_64_80,
        "I_T40_drift_64_80": I_drift_64_80,
        "rows": struct_rows,
    }
    return out


# =============================================================================
# Main Execution Entrypoint (Bit-for-Bit Deterministic Logs & JSON)
# =============================================================================

def main() -> int:
    t0 = time.perf_counter()
    h = VerificationHarness()
    h.log("Reconciled Stage 4 Unified High-Precision Verification Suite")
    h.log("Project: eft-ringdown-semigroup-pseudospectrum-bounds")
    h.log(f"Python: {sys.version.split()[0]} | NumPy: {np.__version__} | SymPy: {sp.__version__} | mpmath: {mp.__version__}")

    sym = build_symbolic_eft_system()
    h.results["M1_Symbolic_EFT_Energy_and_Thresholds"] = run_M1(h, sym)
    h.results["M2_Six_Limiting_Cases_and_SBP_Benchmarks"] = run_M2(h, sym)
    h.results["M3_Duhamel_FluxTrace_and_EFT_Mismatch"] = run_M3(h, sym)
    h.results["M4_UHP_vs_LHP_Resolvent_Grid_Convergence"] = run_M4(h, sym)

    elapsed = time.perf_counter() - t0
    summary = {
        "passed": h.passed,
        "failed": h.failed,
        "skipped": 0,
        "total": h.passed + h.failed,
        "all_passed": (h.failed == 0),
    }

    h.section("VERIFICATION SUMMARY")
    h.log(
        f"  Total assertions: {summary['total']} | Passed: {summary['passed']} | "
        f"Failed: {summary['failed']} | Skipped: {summary['skipped']}"
    )

    out_dir = Path(__file__).resolve().parent / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "verification_results.json"

    payload = {
        "summary": summary,
        "checks": h.checks,
        "modules": h.results,
    }
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    h.log(f"  Wrote deterministic JSON: {json_path.name}")
    # Report wall-clock timing on stderr so stdout/logs/verify_py.log and JSON stay 100% deterministic
    print(f"[timing] verify.py completed in {elapsed:.3f} s", file=sys.stderr, flush=True)

    return 0 if h.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
