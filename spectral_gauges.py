"""Spectral mass, direction-reuse transition function, and symmetric-gauge projections."""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, Tuple

import numpy as np


def spectral_mass_lp(p: float, k: int) -> float:
    """Visible spectral mass a_Phi(k) for the Schatten-p gauge."""
    if k <= 0:
        return 0.0
    return 1.0 if p <= 2.0 else float(k) ** (0.5 - 1.0 / p)


def spectral_mass_kyfan(k_fan: int, k: int) -> float:
    """Visible spectral mass a_Phi(k) for the Ky Fan K-norm."""
    if k <= 0:
        return 0.0
    return max(1.0, math.sqrt(float(k)) / float(k_fan))


def spectral_mass_marcinkiewicz(k: int) -> float:
    """Visible spectral mass a_Phi(k) for the Marcinkiewicz weak-l2 gauge."""
    if k <= 0:
        return 0.0
    idx = np.arange(1, k + 1, dtype=float)
    g = idx ** -0.5
    phi = float(np.max(np.cumsum(g) / np.sqrt(idx)))
    return float(math.sqrt(float(np.sum(g * g))) / phi)


def gauge_mass_fn(gauge: Dict[str, float]) -> Callable[[int], float]:
    """Return k -> a_Phi(k) for a gauge specification dict."""
    family = gauge["family"]
    if family == "lp":
        p = float(gauge["p"])
        return lambda k: spectral_mass_lp(p, k)
    if family == "kyfan":
        kf = int(gauge["k"])
        return lambda k: spectral_mass_kyfan(kf, k)
    if family == "marc":
        return spectral_mass_marcinkiewicz
    raise ValueError(f"Unknown gauge family {family!r}")


def chi(z: float) -> float:
    """Closed-form direction-reuse transition function inf_{alpha>0}[alpha + log(1 + z/alpha)]."""
    z = float(z)
    if z <= 0.0:
        return 0.0
    alpha = 0.5 * (math.sqrt(z * z + 4.0 * z) - z)
    return alpha + math.log1p(z / alpha)


def dimension_complete_envelope(
    mass_fn: Callable[[int], float], horizon: int, input_dim: int, output_dim: int
) -> Tuple[float, int]:
    """Dimension-complete reuse complexity max_{1<=s<=min(n,T)} s * chi(T a_Phi(min(s,m))^2 / s^2)."""
    cap = min(int(input_dim), int(horizon))
    best_val, best_s = 0.0, 1
    for s in range(1, cap + 1):
        a = mass_fn(min(s, int(output_dim)))
        val = s * chi(horizon * a * a / (s * s))
        if val > best_val:
            best_val, best_s = val, s
    return best_val, best_s


def rho_schatten(eigs: Iterable[float], p: float, output_dim: int) -> float:
    """Weighted spectral penalty rho_{S_p, m}(H) from eigenvalues of H >= 0."""
    lam = np.sort(np.maximum(np.asarray(list(eigs), dtype=float), 0.0))[::-1]
    if lam.size == 0:
        return 0.0
    top = lam[: min(int(output_dim), lam.size)]
    if p <= 2.0:
        return float(top[0])
    if math.isinf(p):
        return float(top.sum())
    return float(np.linalg.norm(top, ord=p / (p - 2.0)))


def _lp_norm(v: np.ndarray, p: float) -> float:
    if np.isinf(p):
        return float(v.max()) if v.size else 0.0
    return float(np.sum(v ** p) ** (1.0 / p))


def proj_lp_ball(v: np.ndarray, c: float, p: float) -> np.ndarray:
    """Euclidean projection of v >= 0 onto the Schatten/ell_p ball {||tau||_p <= c}."""
    v = np.maximum(np.asarray(v, dtype=float), 0.0)
    if v.size == 0 or _lp_norm(v, p) <= c:
        return v.copy()
    if p == 2.0:
        return v * (c / float(np.linalg.norm(v)))
    if np.isinf(p):
        return np.minimum(v, c)
    if p == 1.0:
        lo, hi = 0.0, float(v.max())
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if float(np.sum(np.maximum(v - mid, 0.0))) > c:
                lo = mid
            else:
                hi = mid
        return np.maximum(v - hi, 0.0)

    def tau_of_mu(mu: float) -> np.ndarray:
        t = v.copy()
        for _ in range(80):
            f = t + mu * p * np.power(t, p - 1.0) - v
            fp = 1.0 + mu * p * (p - 1.0) * np.power(np.maximum(t, 1e-14), p - 2.0)
            t = np.clip(t - f / fp, 1e-14, v)
        return t

    hi = 1.0
    while _lp_norm(tau_of_mu(hi), p) > c:
        hi *= 2.0
    lo = 0.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _lp_norm(tau_of_mu(mid), p) > c:
            lo = mid
        else:
            hi = mid
    return tau_of_mu(hi)


def proj_kyfan_ball(v: np.ndarray, c: float, k: int) -> np.ndarray:
    """Euclidean projection of v >= 0 onto the Ky Fan K-ball."""
    v = np.maximum(np.asarray(v, dtype=float), 0.0)
    order = np.argsort(-v)
    vs = v[order]
    if float(vs[:k].sum()) <= c:
        return v.copy()
    lo, hi = 0.0, float(vs[0])
    for _ in range(120):
        th = 0.5 * (lo + hi)
        t = np.maximum(vs - th, 0.0)
        if float(np.sort(t)[::-1][:k].sum()) > c:
            lo = th
        else:
            hi = th
    out = np.empty_like(v)
    out[order] = np.maximum(vs - hi, 0.0)
    return out


def project_singular_values(gamma: np.ndarray, c: float, gauge: Dict[str, float]) -> np.ndarray:
    """Project nonnegative singular values onto {Phi(tau) <= c}."""
    family = gauge["family"]
    if family == "lp":
        return proj_lp_ball(gamma, c, float(gauge["p"]))
    if family == "kyfan":
        return proj_kyfan_ball(gamma, c, int(gauge["k"]))
    raise ValueError(f"Unsupported projection gauge {family!r}")
