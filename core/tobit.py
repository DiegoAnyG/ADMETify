"""L2-regularized left-censored Tobit regression and censored evaluation metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr, ndtr
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _left_mills_ratio(u: np.ndarray) -> np.ndarray:
    """Compute inverse Mills ratio phi(u) / Phi(u) with asymptotic stability for u <= -10."""
    u_arr = np.asarray(u, dtype=np.float64)
    out = np.empty_like(u_arr)
    safe = u_arr > -10.0
    if np.any(safe):
        us = u_arr[safe]
        log_phi = -0.5 * us * us - _LOG_SQRT_2PI
        log_Phi = log_ndtr(us)
        out[safe] = np.exp(log_phi - log_Phi)
    if np.any(~safe):
        ua = u_arr[~safe]
        inv_u = 1.0 / ua
        out[~safe] = -ua - inv_u + 2.0 * (inv_u * inv_u * inv_u)
    return out


class LeftCensoredTobitRegressor(BaseEstimator, RegressorMixin):
    """L2-regularized left-censored Tobit regressor via Olsen (1978) convex reparameterization.

    Models latent potency ``y* = X @ beta + intercept + eps``, ``eps ~ N(0, sigma^2)``.
    Exact observations satisfy ``y_i* = y_i`` (``is_censored[i] == False``).
    Left-censored observations (right-censored IC50 >= bound_nM mapped to pIC50 <= c_i)
    satisfy ``y_i* <= y_i`` (``is_censored[i] == True``).

    Optimization uses the strictly globally convex reparameterization:
    ``gamma = beta / sigma``, ``gamma0 = intercept / sigma``, ``h = 1 / sigma > 0``.
    After fitting, exposes linear ``coef_`` and ``intercept_`` identical in shape and
    inference semantics to ``sklearn.linear_model.Ridge``.
    """

    def __init__(
        self,
        alpha: float = 15.0,
        max_iter: int = 300,
        tol: float = 1e-6,
        h_bounds: tuple[float, float] = (0.1, 20.0),
    ) -> None:
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.h_bounds = h_bounds

    def _objective_and_grad(
        self,
        theta: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        unc_mask: np.ndarray,
        cens_mask: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        p = X.shape[1]
        n = float(X.shape[0])
        gamma = theta[:p]
        gamma0 = theta[p]
        h = theta[p + 1]

        eta = X @ gamma + gamma0
        grad_gamma = np.zeros(p, dtype=np.float64)
        grad_gamma0 = 0.0
        grad_h = 0.0
        loss = 0.0

        if np.any(unc_mask):
            Xu = X[unc_mask]
            yu = y[unc_mask]
            zu = h * yu - eta[unc_mask]
            loss += float(np.sum(0.5 * zu * zu - math.log(h)))
            grad_gamma0 += float(-np.sum(zu))
            grad_gamma += -(Xu.T @ zu)
            grad_h += float(np.sum(zu * yu - 1.0 / h))

        if np.any(cens_mask):
            Xc = X[cens_mask]
            yc = y[cens_mask]
            uc = h * yc - eta[cens_mask]
            loss -= float(np.sum(log_ndtr(uc)))
            rc = _left_mills_ratio(uc)
            grad_gamma0 += float(np.sum(rc))
            grad_gamma += Xc.T @ rc
            grad_h += float(-np.sum(rc * yc))

        inv_n = 1.0 / n
        loss = loss * inv_n + 0.5 * (self.alpha * inv_n) * float(np.dot(gamma, gamma))
        grad = np.empty_like(theta)
        grad[:p] = (grad_gamma + self.alpha * gamma) * inv_n
        grad[p] = grad_gamma0 * inv_n
        grad[p + 1] = grad_h * inv_n
        return loss, grad

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        is_censored: np.ndarray | None = None,
    ) -> LeftCensoredTobitRegressor:
        """Fit the L2-regularized left-censored Tobit model."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        n_samples, n_features = X_arr.shape

        if is_censored is None:
            cens_mask = np.zeros(n_samples, dtype=bool)
        else:
            cens_mask = np.asarray(is_censored, dtype=bool).reshape(-1)
            if cens_mask.shape[0] != n_samples:
                raise ValueError(
                    f"is_censored length ({cens_mask.shape[0]}) does not match X rows ({n_samples})."
                )
        unc_mask = ~cens_mask

        # Warm-start from Ridge on (X, y)
        ridge = Ridge(alpha=self.alpha, random_state=42)
        ridge.fit(X_arr, y_arr)
        resid = y_arr - ridge.predict(X_arr)
        sigma0 = float(max(np.std(resid), 0.25))
        h_lo, h_hi = self.h_bounds
        h0 = float(np.clip(1.0 / sigma0, h_lo, h_hi))

        if not np.any(cens_mask):
            self.coef_ = np.asarray(ridge.coef_, dtype=np.float64).reshape(-1)
            self.intercept_ = float(ridge.intercept_)
            self.sigma_ = sigma0
            self.n_iter_ = 0
            self.converged_ = True
            self.n_features_in_ = n_features
            return self

        theta0 = np.empty(n_features + 2, dtype=np.float64)
        theta0[:n_features] = ridge.coef_.reshape(-1) * h0
        theta0[n_features] = float(ridge.intercept_) * h0
        theta0[n_features + 1] = h0

        bounds: list[tuple[float | None, float | None]] = [(None, None)] * (n_features + 1)
        bounds.append((h_lo, h_hi))

        res = minimize(
            self._objective_and_grad,
            theta0,
            args=(X_arr, y_arr, unc_mask, cens_mask),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": int(self.max_iter), "ftol": float(self.tol)},
        )

        gamma = res.x[:n_features]
        gamma0 = float(res.x[n_features])
        h = float(np.clip(res.x[n_features + 1], h_lo, h_hi))

        self.coef_ = gamma / h
        self.intercept_ = gamma0 / h
        self.sigma_ = 1.0 / h
        self.n_iter_ = int(res.nit)
        self.converged_ = bool(res.success)
        self.n_features_in_ = n_features
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict latent uncensored potency (pIC50)."""
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr @ self.coef_ + self.intercept_

    def predict_censoring_prob(self, X: np.ndarray, bound: float | np.ndarray) -> np.ndarray:
        """Predict P(Y* <= bound | X) under the fitted Tobit Gaussian error model."""
        mu = self.predict(X)
        return np.asarray(ndtr((np.asarray(bound, dtype=np.float64) - mu) / self.sigma_), dtype=np.float64)

    def tobit_nll(
        self,
        X: np.ndarray,
        y: np.ndarray,
        is_censored: np.ndarray,
    ) -> float:
        """Compute mean held-out negative log-likelihood (up to additive constant 0.5*log(2*pi))."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        cens_mask = np.asarray(is_censored, dtype=bool).reshape(-1)
        unc_mask = ~cens_mask
        mu = self.predict(X_arr)
        sigma = max(float(self.sigma_), 1e-6)
        nll = 0.0
        if np.any(unc_mask):
            z = (y_arr[unc_mask] - mu[unc_mask]) / sigma
            nll += float(np.sum(0.5 * z * z + math.log(sigma) + _LOG_SQRT_2PI))
        if np.any(cens_mask):
            u = (y_arr[cens_mask] - mu[cens_mask]) / sigma
            nll -= float(np.sum(log_ndtr(u)))
        return float(nll / max(len(y_arr), 1))


def harrell_censored_c_index(
    y: np.ndarray,
    y_pred: np.ndarray,
    is_censored: np.ndarray,
) -> float:
    """Compute left-censored concordance index over all comparable pairs.

    A pair ``(i, j)`` is comparable when observation ``i`` is exact (uncensored),
    ``y[i] > y[j]``, and either ``j`` is also exact OR ``j`` is left-censored
    (since true ``y_j* <= y[j] < y[i] = y_i*`` guarantees ``i`` is strictly more potent).
    Uses a sorted sweep with ``np.searchsorted`` for fast O(N log N) scaling when
    counting ties/concordance across blocks.
    """
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    p_arr = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    c_arr = np.asarray(is_censored, dtype=bool).reshape(-1)

    unc_idx = np.where(~c_arr)[0]
    if unc_idx.size == 0 or y_arr.size < 2:
        return 0.5

    # Sort all observations ascending by y_arr so we can slice strictly smaller y[j] < y[i].
    order = np.argsort(y_arr, kind="mergesort")
    y_sorted = y_arr[order]
    p_sorted = p_arr[order]

    # Chunk exact observations to stay vectorized and memory-bounded even at n > 5,000.
    total_pairs = 0.0
    concordant = 0.0
    unc_positions = np.where(~c_arr[order])[0]

    # For large n, process in batches of 256 uncensored queries.
    batch_size = 256
    for start in range(0, len(unc_positions), batch_size):
        pos_batch = unc_positions[start : start + batch_size]
        for pos in pos_batch:
            yi = y_sorted[pos]
            # First index where y_sorted >= yi => all j < cut have y_sorted[j] < yi
            cut = int(np.searchsorted(y_sorted, yi, side="left"))
            if cut == 0:
                continue
            pj = p_sorted[:cut]
            pi = p_sorted[pos]
            total_pairs += cut
            concordant += float(np.sum(pi > pj)) + 0.5 * float(np.sum(pi == pj))

    if total_pairs <= 0.0:
        return 0.5
    return float(concordant / total_pairs)


def censoring_violation_metrics(
    y_bound: np.ndarray,
    y_pred: np.ndarray,
    is_censored: np.ndarray,
) -> dict[str, Any]:
    """Evaluate predicted latent pIC50 against upper bounds on left-censored inactives."""
    yb = np.asarray(y_bound, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    cm = np.asarray(is_censored, dtype=bool).reshape(-1)
    n_cens = int(np.sum(cm))
    if n_cens == 0:
        return {"n_censored": 0, "violation_rate": 0.0, "violation_hinge_mae": 0.0}
    excess = yp[cm] - yb[cm]
    return {
        "n_censored": n_cens,
        "violation_rate": round(float(np.mean(excess > 0.0)), 4),
        "violation_hinge_mae": round(float(np.mean(np.maximum(0.0, excess))), 4),
    }
