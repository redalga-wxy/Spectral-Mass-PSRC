"""Constructed minimax witnesses for fresh blocks, repeated directions, and order separation."""

from __future__ import annotations

import itertools
from typing import Dict, Tuple

import numpy as np

from spectral_gauges import project_singular_values


def block_sizes_from_profile(profile: np.ndarray, horizon: int) -> np.ndarray:
    """Water-filling integer block allocation n_j ~ T * s_j^2 / ||s||_2^2."""
    s = np.asarray(profile, dtype=float)
    if s.size == 1:
        return np.array([int(horizon)], dtype=int)
    lam = horizon * (s * s) / float(np.sum(s * s))
    n = np.floor(lam)
    rem = int(round(horizon - float(n.sum())))
    if rem > 0:
        add = np.argsort(-(lam - n))[:rem]
        n[add] += 1.0
    return n.astype(int)


def fresh_block_witness(
    profile: np.ndarray, horizon: int, gauge: Dict[str, float], c: float = 1.0
) -> Tuple[np.ndarray, float, float]:
    """Fresh-direction block witness returning (block_sizes, comparator_loss, zero_regret)."""
    n = block_sizes_from_profile(profile, horizon)
    v = c * np.sqrt(n.astype(float))
    tau = project_singular_values(v, c, gauge)
    comp_loss = float(np.sum((tau - v) ** 2))
    return n, comp_loss, c * c * horizon - comp_loss


def exact_fresh_minimax_value(spectral_mass: float, horizon: int, c: float = 1.0) -> float:
    """Exact orthogonal-design minimax value c^2 (2 sqrt(T) a_Phi - a_Phi^2)."""
    return float(c * c * (2.0 * np.sqrt(float(horizon)) * spectral_mass - spectral_mass ** 2))


def repeated_orthogonal_stream(
    num_dirs: int,
    repeats: int,
    output_dim: int,
    c: float = 1.0,
    mode: str = "global",
    theta_scale: float = 1.0,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct s orthogonal directions each repeated N times under global-sign or local-Bayes labels."""
    rng = np.random.default_rng(seed)
    basis = np.zeros((num_dirs, output_dim), dtype=float)
    for i in range(num_dirs):
        basis[i, i % output_dim] = 1.0
    idx = np.repeat(np.arange(num_dirs), repeats)
    rng.shuffle(idx)
    Y = np.zeros((idx.size, output_dim), dtype=float)
    thetas = rng.uniform(-0.5 * theta_scale * c, 0.5 * theta_scale * c, size=num_dirs)
    for t, i in enumerate(idx):
        if mode == "global":
            sign = float(rng.choice((-1.0, 1.0)))
        elif mode == "local":
            prob = 0.5 * (1.0 + thetas[i] / c)
            sign = 1.0 if rng.random() < prob else -1.0
        else:
            raise ValueError(f"Unknown label mode {mode!r}")
        Y[t] = c * sign * basis[i]
    return idx, Y


def comparator_loss_orthogonal(
    idx: np.ndarray, Y: np.ndarray, num_dirs: int, gauge: Dict[str, float], c: float = 1.0
) -> float:
    """Exact hindsight comparator loss inf_{Phi(F)<=c} sum_t ||F e_{idx_t} - y_t||_2^2."""
    Y = np.asarray(Y, dtype=float)
    means = np.zeros((num_dirs, Y.shape[1]), dtype=float)
    counts = np.zeros(num_dirs, dtype=float)
    within_var = 0.0
    for i in range(num_dirs):
        rows = Y[idx == i]
        counts[i] = float(rows.shape[0])
        if rows.shape[0] > 0:
            mu = rows.mean(axis=0)
            means[i] = mu
            within_var += float(np.sum((rows - mu) ** 2))
    if np.allclose(counts, counts[0]) and counts[0] > 0.0:
        gamma = np.sort(np.linalg.svd(means, compute_uv=False))[::-1]
        tau = project_singular_values(gamma, c, gauge)
        return within_var + float(counts[0] * np.sum((gamma - tau) ** 2))
    raise ValueError("Exact singular-value decoupling requires equal block counts")


def exact_sequence_minimax_binary(X: np.ndarray, c: float = 1.0, grid_size: int = 81) -> float:
    """Backward-induction minimax value on a fixed scalar-output input sequence X in R^{T x d}."""
    X = np.asarray(X, dtype=float)
    horizon, d = X.shape
    preds = np.linspace(-c, c, grid_size)
    xtx = X.T @ X

    def comparator_loss(y_vec: np.ndarray) -> float:
        w, *_ = np.linalg.lstsq(X, y_vec, rcond=None)
        if float(np.linalg.norm(w)) <= c:
            r = X @ w - y_vec
            return float(r @ r)
        xty = X.T @ y_vec
        lo, hi = 0.0, 1e6
        for _ in range(80):
            lam = 0.5 * (lo + hi)
            w = np.linalg.solve(xtx + lam * np.eye(d), xty)
            if float(np.linalg.norm(w)) > c:
                lo = lam
            else:
                hi = lam
        w = np.linalg.solve(xtx + hi * np.eye(d), xty)
        r = X @ w - y_vec
        return float(r @ r)

    leaves = {
        signs: -comparator_loss(c * np.asarray(signs, dtype=float))
        for signs in itertools.product((-1.0, 1.0), repeat=horizon)
    }
    for step in range(horizon - 1, -1, -1):
        nxt = {}
        for prefix in itertools.product((-1.0, 1.0), repeat=step):
            v_neg = leaves[prefix + (-1.0,)]
            v_pos = leaves[prefix + (1.0,)]
            payoffs = np.maximum(
                (preds + c) ** 2 + v_neg,
                (preds - c) ** 2 + v_pos,
            )
            nxt[prefix] = float(np.min(payoffs))
        leaves = nxt
    return leaves[()]
