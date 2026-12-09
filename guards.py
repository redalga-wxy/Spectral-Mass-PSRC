"""Online operator guards: Clipped OGD, VAW, Anytime VAW, Frequent Directions, and SAOL."""

from __future__ import annotations

import numpy as np


def clip_ball(y: np.ndarray, c: float) -> np.ndarray:
    """Euclidean projection onto the output ball {||y||_2 <= c}."""
    norm = float(np.linalg.norm(y))
    return y * (c / norm) if norm > c else y.copy()


class ClippedOGD:
    """Projected clipped online gradient descent on the Hilbert-Schmidt ball of radius R."""

    def __init__(self, d: int, m: int, c: float = 1.0, R: float | None = None, eta: float | None = None, T: int | None = None):
        self.d, self.m, self.c = d, m, c
        self.R = float(R) if R is not None else float(np.sqrt(min(d, m)))
        self.eta = float(eta) if eta is not None else (self.R / (4.0 * c * np.sqrt(T)) if T else 0.1)
        self.A = np.zeros((m, d), dtype=float)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return clip_ball(self.A @ x, self.c)

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        yhat = self.predict(x)
        self.A -= 2.0 * self.eta * np.outer(yhat - y, x)
        fro = float(np.linalg.norm(self.A))
        if fro > self.R:
            self.A *= self.R / fro

    def operator_for(self, x: np.ndarray) -> np.ndarray:
        return self.A


class VAW:
    """Hilbert-valued Vovk-Azoury-Warmuth spectral-ridge forecaster via Sherman-Morrison."""

    def __init__(self, d: int, m: int, c: float = 1.0, lam: float = 1.0):
        self.d, self.m, self.c, self.lam = d, m, c, float(lam)
        self.Ainv = np.eye(d, dtype=float) / self.lam
        self.B = np.zeros((m, d), dtype=float)
        self.last_q = 0.0

    def predict(self, x: np.ndarray) -> np.ndarray:
        ax = self.Ainv @ x
        q = float(x @ ax)
        self.last_q = q
        return clip_ball(self.B @ (ax / (1.0 + q)), self.c)

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        ax = self.Ainv @ x
        q = float(x @ ax)
        self.Ainv -= np.outer(ax, ax) / (1.0 + q)
        self.B += np.outer(y, x)

    def operator_for(self, x: np.ndarray) -> np.ndarray:
        ax = self.Ainv @ x
        q = float(x @ ax)
        return self.B @ (self.Ainv - np.outer(ax, ax) / (1.0 + q))


class DiscountedVAW:
    """Exponentially discounted VAW guard for nonstationary operator streams."""

    def __init__(self, d: int, m: int, c: float = 1.0, lam: float = 1.0, gamma: float = 0.995):
        self.d, self.m, self.c, self.lam, self.gamma = d, m, c, float(lam), float(gamma)
        self.Cov = np.zeros((d, d), dtype=float)
        self.B = np.zeros((m, d), dtype=float)

    def operator_for(self, x: np.ndarray) -> np.ndarray:
        mat = self.lam * np.eye(self.d, dtype=float) + self.gamma * self.Cov + np.outer(x, x)
        return np.linalg.solve(mat.T, self.gamma * self.B.T).T

    def predict(self, x: np.ndarray) -> np.ndarray:
        return clip_ball(self.operator_for(x) @ x, self.c)

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        self.Cov = self.gamma * self.Cov + np.outer(x, x)
        self.B = self.gamma * self.B + np.outer(y, x)


class AnytimeVAW:
    """Multiscale dyadic grid of VAW experts aggregated with exp-concave exponential weights."""

    def __init__(self, d: int, m: int, c: float = 1.0, T_hint: int = 1024):
        num_levels = int(np.ceil(np.log2(8 * max(T_hint, 2))))
        grid = [2.0 ** j / 4.0 for j in range(num_levels + 1)]
        self.experts = [VAW(d, m, c, lam) for lam in grid]
        self.c = c
        self.eta = 1.0 / (8.0 * c * c)
        self.weights = np.ones(len(self.experts), dtype=float) / len(self.experts)
        self._preds: list[np.ndarray] | None = None

    def predict(self, x: np.ndarray) -> np.ndarray:
        self._preds = [e.predict(x) for e in self.experts]
        return clip_ball(self.weights @ np.asarray(self._preds), self.c)

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        if self._preds is None:
            self.predict(x)
        losses = np.array([float(np.sum((p - y) ** 2)) for p in self._preds])
        self.weights *= np.exp(-self.eta * (losses - float(losses.min())))
        self.weights /= float(self.weights.sum())
        for e in self.experts:
            e.update(x, y)
        self._preds = None


class FrequentDirections:
    """Fast Frequent Directions covariance sketch with Woodbury preconditioning."""

    def __init__(self, d: int, ell: int):
        self.d, self.ell = d, min(max(int(ell), 2), d)
        self.B = np.zeros((self.ell, d), dtype=float)
        self.G = np.zeros((self.ell, self.ell), dtype=float)
        self.nonzero = 0
        self.deflation = 0.0

    def _shrink(self) -> None:
        _, s, vt = np.linalg.svd(self.B, full_matrices=False)
        half = self.ell // 2
        delta = float(s[half - 1] ** 2) if s.size >= half else 0.0
        s_new = np.sqrt(np.maximum(s * s - delta, 0.0))
        self.deflation += delta
        self.B = s_new[:, None] * vt
        self.G = np.diag(s_new * s_new)
        self.nonzero = int(np.count_nonzero(s_new > 1e-12))

    def append(self, x: np.ndarray) -> None:
        if self.nonzero >= self.ell:
            self._shrink()
        j = self.nonzero
        self.B[j] = x
        v = self.B @ x
        self.G[j, :] = v
        self.G[:, j] = v
        self.nonzero += 1

    def precondition(self, x: np.ndarray, lam: float) -> np.ndarray:
        bx = self.B @ x
        mat = self.G + lam * np.eye(self.ell, dtype=float)
        sol = np.linalg.lstsq(mat, bx, rcond=None)[0]
        return (x - self.B.T @ sol) / lam


class SAOL:
    """Spectral-Adaptive Online Learner maintaining factored operator A = P Q^T + FD sketch."""

    def __init__(
        self,
        d: int,
        m: int,
        c: float = 1.0,
        lam: float = 1.0,
        rank: int = 32,
        ell: int | None = None,
        K: int = 8,
        adaptive_rank: bool = True,
        rank_max: int = 128,
    ):
        self.d, self.m, self.c, self.lam = d, m, c, float(lam)
        self.rank, self.rank_floor, self.rank_max, self.K = rank, rank, rank_max, K
        self.adaptive_rank = adaptive_rank
        cap = (rank_max if adaptive_rank else rank) + K + 2
        self.P = np.zeros((m, cap), dtype=float)
        self.Q = np.zeros((d, cap), dtype=float)
        self.ncol = 0
        self.t = 0
        self.fd = FrequentDirections(d, ell or 4 * rank)

    def _compress(self) -> None:
        k = self.ncol
        if k <= self.rank:
            return
        qq, rq = np.linalg.qr(self.Q[:, :k])
        uc, s, wt = np.linalg.svd(self.P[:, :k] @ rq.T, full_matrices=False)
        if self.adaptive_rank:
            energy = float(np.sum(s * s)) + 1e-12
            r0 = min(self.rank, s.size)
            if float(np.sum(s[r0:] ** 2)) / energy > 0.03:
                self.rank = min(self.rank + 2, self.rank_max)
            elif r0 >= 1 and float(s[r0 - 1] ** 2) / energy < 0.005:
                self.rank = max(self.rank - 1, self.rank_floor)
        r = min(self.rank, s.size)
        self.P[:, :r] = uc[:, :r] * s[:r]
        self.Q[:, :r] = qq @ wt[:r].T
        self.P[:, r:] = 0.0
        self.Q[:, r:] = 0.0
        self.ncol = r

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        if self.ncol == 0:
            return np.zeros(self.m, dtype=float)
        return self.P[:, : self.ncol] @ (self.Q[:, : self.ncol].T @ x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return clip_ball(self.predict_raw(x), self.c)

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        self.t += 1
        resid = y - self.predict_raw(x)
        xp = self.fd.precondition(x, self.lam)
        q = max(float(x @ xp), 0.0)
        if self.ncol >= self.P.shape[1]:
            self._compress()
        self.P[:, self.ncol] = resid / (1.0 + q)
        self.Q[:, self.ncol] = xp
        self.ncol += 1
        self.fd.append(x)
        if self.t % self.K == 0 or self.ncol > self.rank + self.K:
            self._compress()

    def operator_for(self, x: np.ndarray) -> np.ndarray:
        if self.ncol == 0:
            return np.zeros((self.m, self.d), dtype=float)
        return self.P[:, : self.ncol] @ self.Q[:, : self.ncol].T
