"""Prefix-Safe Rank Control (PSRC): supervised low-rank candidates and exact loss pricing."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence, Tuple

import numpy as np

from guards import clip_ball


def exact_worst_case_gap(candidate: np.ndarray, guard_pred: np.ndarray, c: float = 1.0) -> float:
    """Exact pre-outcome supremum sup_{||y||_2 <= c} [||p - y||_2^2 - ||g - y||_2^2]."""
    p = np.asarray(candidate, dtype=float)
    g = np.asarray(guard_pred, dtype=float)
    gap = float(p @ p - g @ g + 2.0 * c * np.linalg.norm(p - g))
    return max(0.0, gap)


class SupervisedCandidatePool:
    """Predictable pre-outcome ridge operator Q_t = B_{t-1} A_t^{-1} and left singular basis U_t."""

    def __init__(self, d: int, m: int, c: float = 1.0, lam: float = 1.0, refresh_every: int = 25):
        self.d, self.m, self.c, self.lam = d, m, c, float(lam)
        self.Ainv = np.eye(d, dtype=float) / self.lam
        self.B = np.zeros((m, d), dtype=float)
        self.refresh_every = max(1, int(refresh_every))
        self.updates = 0
        self._last_refresh = -1
        self.U = np.zeros((m, 0), dtype=float)

    def _current_inverse(self, x: np.ndarray) -> np.ndarray:
        ax = self.Ainv @ x
        q = float(x @ ax)
        return self.Ainv - np.outer(ax, ax) / (1.0 + q)

    def basis(self, x: np.ndarray) -> np.ndarray:
        """Refresh and return the predictable supervised subspace basis U_t."""
        if self._last_refresh < 0 or (
            self.updates % self.refresh_every == 0 and self._last_refresh != self.updates
        ):
            at_inv = self._current_inverse(x)
            gram = self.B @ at_inv @ self.B.T
            sym_gram = 0.5 * (gram + gram.T)
            if np.any(sym_gram):
                w, vecs = np.linalg.eigh(sym_gram)
                w, vecs = w[::-1], vecs[:, ::-1]
                keep = 0 if w[0] <= 1e-14 else min(min(self.d, self.m), int(np.sum(w > 1e-10 * w[0])))
                self.U = vecs[:, :keep]
            else:
                self.U = np.zeros((self.m, 0), dtype=float)
            self._last_refresh = self.updates
        return self.U

    def base_prediction(self, x: np.ndarray) -> np.ndarray:
        """Unclipped predictable ridge response Q_t x_t = B_{t-1} A_t^{-1} x_t."""
        ax = self.Ainv @ x
        q = float(x @ ax)
        return self.B @ (ax / (1.0 + q))

    def candidate_bank(
        self, x: np.ndarray, guard_pred: np.ndarray, guard_cert: int, ranks: Sequence[int]
    ) -> Tuple[np.ndarray, list[int]]:
        """Evaluate clipped low-rank projections across the declared rank grid."""
        u = self.basis(x)
        base = self.base_prediction(x)
        coef = u.T @ base
        prefix = np.cumsum(u * coef, axis=1) if u.shape[1] > 0 else np.zeros((self.m, 0), dtype=float)
        preds, certs = [], []
        for r in ranks:
            if r >= guard_cert:
                preds.append(guard_pred.copy())
                certs.append(guard_cert)
            else:
                rr = min(max(int(r), 0), u.shape[1])
                vec = clip_ball(prefix[:, rr - 1], self.c) if rr > 0 else np.zeros(self.m, dtype=float)
                preds.append(vec)
                certs.append(rr)
        return np.asarray(preds, dtype=float), certs

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        ax = self.Ainv @ x
        q = float(x @ ax)
        self.Ainv -= np.outer(ax, ax) / (1.0 + q)
        self.B += np.outer(y, x)
        self.updates += 1


@dataclass
class PSRCStep:
    prediction: np.ndarray
    guard_prediction: np.ndarray
    declared_rank: int
    guard_rank: int
    price: float
    balance_before_feedback: float


class PSRC:
    """Prefix-Safe Rank Control wrapper around an arbitrary online operator guard."""

    def __init__(
        self,
        guard,
        d: int,
        m: int,
        c: float = 1.0,
        eps: float = 0.02,
        budget_mode: str = "relative",
        kappa: float = 0.1,
        initial_credit: float = 0.0,
        lam: float = 1.0,
        refresh_every: int = 25,
        ranks: Sequence[int] = (0, 1, 2, 4, 8, 16, 32, 64),
    ):
        self.guard = guard
        self.d, self.m, self.c = d, m, float(c)
        self.eps = float(eps)
        self.budget_mode = budget_mode
        self.kappa = float(kappa)
        self.balance = float(initial_credit)
        self.pool = SupervisedCandidatePool(d, m, c=self.c, lam=lam, refresh_every=refresh_every)
        cap = min(d, m)
        self.ranks = sorted({int(r) for r in ranks if 0 <= int(r) <= cap} | {cap})
        self.round = 0
        self._last_step: PSRCStep | None = None

    def _guard_certificate(self) -> int:
        if hasattr(self.guard, "ncol"):
            return int(max(self.guard.ncol, 0))
        return int(min(self.round, self.d, self.m))

    def predict(self, x: np.ndarray) -> PSRCStep:
        """Price all candidates before y_t arrives and select the lowest-rank affordable action."""
        if self.budget_mode == "sqrt":
            self.balance += self.kappa * (math.sqrt(self.round + 1) - math.sqrt(self.round))
        g_pred = self.guard.predict(x)
        g_cert = self._guard_certificate()
        bank, certs = self.pool.candidate_bank(x, g_pred, g_cert, self.ranks)
        prices = [exact_worst_case_gap(p, g_pred, self.c) for p in bank]
        feasible = [j for j, ch in enumerate(prices) if ch <= self.balance + 1e-12]
        choice = min(feasible, key=lambda j: (certs[j], prices[j], self.ranks[j]))
        price = prices[choice]
        self.balance -= price
        step = PSRCStep(
            prediction=bank[choice],
            guard_prediction=g_pred,
            declared_rank=certs[choice],
            guard_rank=g_cert,
            price=price,
            balance_before_feedback=self.balance,
        )
        self._last_step = step
        return step

    def update(self, x: np.ndarray, y: np.ndarray, step: PSRCStep | None = None) -> float:
        """Refund unused worst-case charge, credit relative budget, and advance guard and pool."""
        st = step if step is not None else self._last_step
        if st is None:
            raise ValueError("Call predict(x) before update(x, y)")
        guard_loss = float(np.sum((st.guard_prediction - y) ** 2))
        realized_excess = float(np.sum((st.prediction - y) ** 2)) - guard_loss
        self.balance += st.price - realized_excess
        if self.budget_mode == "relative":
            self.balance += self.eps * guard_loss
        if self.balance < -1e-8:
            raise AssertionError(f"Prefix safety invariant violated: balance={self.balance}")
        self.guard.update(x, y)
        self.pool.update(x, y)
        self.round += 1
        self._last_step = None
        return self.balance
