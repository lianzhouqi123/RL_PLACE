from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Iterable

import numpy as np
from scipy.optimize import Bounds, minimize


def _six_vector(value, *, name: str, default=None, nonnegative: bool = False) -> np.ndarray:
    if value is None:
        if default is None:
            raise ValueError(f"`{name}` is required.")
        value = default
    parsed = np.asarray(value, dtype=np.float64)
    if parsed.ndim == 0:
        parsed = np.full(6, float(parsed), dtype=np.float64)
    else:
        parsed = parsed.reshape(-1)
        if parsed.size != 6:
            raise ValueError(f"`{name}` must be a scalar or length-6 vector, got {parsed.size}.")
    if np.any(~np.isfinite(parsed)):
        raise ValueError(f"`{name}` contains NaN or Inf.")
    if nonnegative and np.any(parsed < 0.0):
        raise ValueError(f"`{name}` must be non-negative.")
    return parsed.astype(np.float64, copy=True)


def _positive_six_vector(value, *, name: str, default) -> np.ndarray:
    parsed = _six_vector(value, name=name, default=default)
    if np.any(parsed <= 0.0):
        raise ValueError(f"`{name}` must be strictly positive.")
    return parsed


@dataclass
class OnlineAdmittanceOptimizerConfig:
    """
    Configuration for online admittance residual optimization.

    The first implementation optimizes direct residuals on top of the nominal
    RL admittance parameters:

    `K_apply = clip(K_nominal + delta_K)`
    `D_apply = clip(D_nominal + delta_D)`

    This matches the paper's online residual idea while keeping the current
    real-robot controller mass matrix fixed.
    """

    horizon_sec: float = 0.2
    dt: float = 0.01
    optimize_period_sec: float = 0.2
    force_buffer_duration_sec: float | None = None
    force_buffer_max_samples: int = 5000
    objective_w: float = 0.4
    force_clip: float | Iterable[float] | None = 10.0
    optimize_k: bool = True
    optimize_d: bool = True
    delta_k_max: float | Iterable[float] = 30.0
    delta_d_max: float | Iterable[float] = 80.0
    k_min: float | Iterable[float] = 40.0
    k_max: float | Iterable[float] = 220.0
    d_min: float | Iterable[float] = 120.0
    d_max: float | Iterable[float] = 600.0
    md_min: float | Iterable[float] = 1e-3
    error_weights: float | Iterable[float] = 1.0
    velocity_error_weights: float | Iterable[float] = 1.0
    delta_regularization: float = 1e-5
    delta_rate_regularization: float = 1e-4
    maxiter: int = 40
    ftol: float = 1e-6
    finite_diff_eps: float = 1e-3
    warm_start: bool = True
    accept_failed_improvement: bool = True

    def __post_init__(self) -> None:
        self.horizon_sec = float(self.horizon_sec)
        self.dt = float(self.dt)
        self.optimize_period_sec = float(self.optimize_period_sec)
        self.force_buffer_max_samples = int(self.force_buffer_max_samples)
        self.objective_w = float(self.objective_w)
        self.delta_regularization = float(self.delta_regularization)
        self.delta_rate_regularization = float(self.delta_rate_regularization)
        self.maxiter = int(self.maxiter)
        self.ftol = float(self.ftol)
        self.finite_diff_eps = float(self.finite_diff_eps)
        if self.horizon_sec <= 0.0:
            raise ValueError("`horizon_sec` must be positive.")
        if self.dt <= 0.0:
            raise ValueError("`dt` must be positive.")
        if self.optimize_period_sec <= 0.0:
            raise ValueError("`optimize_period_sec` must be positive.")
        if self.force_buffer_duration_sec is not None:
            self.force_buffer_duration_sec = float(self.force_buffer_duration_sec)
            if self.force_buffer_duration_sec <= 0.0:
                raise ValueError("`force_buffer_duration_sec` must be positive.")
        if self.force_buffer_max_samples <= 0:
            raise ValueError("`force_buffer_max_samples` must be positive.")
        if not 0.0 <= self.objective_w <= 1.0:
            raise ValueError("`objective_w` must be within [0, 1].")
        if self.delta_regularization < 0.0:
            raise ValueError("`delta_regularization` must be non-negative.")
        if self.delta_rate_regularization < 0.0:
            raise ValueError("`delta_rate_regularization` must be non-negative.")
        if self.maxiter <= 0:
            raise ValueError("`maxiter` must be positive.")
        if self.ftol <= 0.0:
            raise ValueError("`ftol` must be positive.")
        if self.finite_diff_eps <= 0.0:
            raise ValueError("`finite_diff_eps` must be positive.")

        self.delta_k_max = _six_vector(
            self.delta_k_max,
            name="delta_k_max",
            nonnegative=True,
        )
        self.delta_d_max = _six_vector(
            self.delta_d_max,
            name="delta_d_max",
            nonnegative=True,
        )
        self.k_min = _positive_six_vector(self.k_min, name="k_min", default=40.0)
        self.k_max = _positive_six_vector(self.k_max, name="k_max", default=220.0)
        self.d_min = _positive_six_vector(self.d_min, name="d_min", default=120.0)
        self.d_max = _positive_six_vector(self.d_max, name="d_max", default=600.0)
        self.md_min = _positive_six_vector(self.md_min, name="md_min", default=1e-3)
        self.error_weights = _six_vector(
            self.error_weights,
            name="error_weights",
            default=1.0,
            nonnegative=True,
        )
        self.velocity_error_weights = _six_vector(
            self.velocity_error_weights,
            name="velocity_error_weights",
            default=1.0,
            nonnegative=True,
        )
        if np.any(self.k_min > self.k_max):
            raise ValueError("`k_min` must be <= `k_max` elementwise.")
        if np.any(self.d_min > self.d_max):
            raise ValueError("`d_min` must be <= `d_max` elementwise.")
        if self.force_clip is not None:
            self.force_clip = _six_vector(
                self.force_clip,
                name="force_clip",
                nonnegative=True,
            )

    @property
    def horizon_steps(self) -> int:
        return max(1, int(np.ceil(self.horizon_sec / self.dt)))


@dataclass
class OnlineAdmittanceOptimizationResult:
    success: bool
    status: str
    message: str
    objective: float
    baseline_objective: float
    nominal_k: np.ndarray
    nominal_d: np.ndarray
    applied_k: np.ndarray
    applied_d: np.ndarray
    delta_k: np.ndarray
    delta_d: np.ndarray
    iterations: int
    nfev: int
    horizon_steps: int
    force_samples: int

    def as_debug_dict(self) -> dict:
        return {
            "online_adm_opt_success": bool(self.success),
            "online_adm_opt_status": str(self.status),
            "online_adm_opt_message": str(self.message),
            "online_adm_opt_objective": float(self.objective),
            "online_adm_opt_baseline_objective": float(self.baseline_objective),
            "online_adm_opt_iterations": int(self.iterations),
            "online_adm_opt_nfev": int(self.nfev),
            "online_adm_opt_horizon_steps": int(self.horizon_steps),
            "online_adm_opt_force_samples": int(self.force_samples),
            "online_adm_opt_delta_k": self.delta_k.copy(),
            "online_adm_opt_delta_d": self.delta_d.copy(),
            "online_adm_opt_k_applied": self.applied_k.copy(),
            "online_adm_opt_d_applied": self.applied_d.copy(),
        }


class ForceReplayBuffer:
    """Stores recent force/torque samples and returns a fixed-length replay window."""

    def __init__(self, *, max_duration_sec: float = 1.0, max_samples: int = 5000) -> None:
        self.max_duration_sec = float(max_duration_sec)
        self.max_samples = int(max_samples)
        if self.max_duration_sec <= 0.0:
            raise ValueError("`max_duration_sec` must be positive.")
        if self.max_samples <= 0:
            raise ValueError("`max_samples` must be positive.")
        self._timestamps: list[float] = []
        self._wrenches: list[np.ndarray] = []

    def __len__(self) -> int:
        return len(self._wrenches)

    def clear(self) -> None:
        self._timestamps.clear()
        self._wrenches.clear()

    def add(self, wrench, *, timestamp: float | None = None) -> None:
        timestamp = time.perf_counter() if timestamp is None else float(timestamp)
        wrench = np.asarray(wrench, dtype=np.float64).reshape(6)
        if np.any(~np.isfinite(wrench)):
            return
        self._timestamps.append(timestamp)
        self._wrenches.append(wrench.copy())
        self._trim()

    def _trim(self) -> None:
        if not self._timestamps:
            return
        cutoff = self._timestamps[-1] - self.max_duration_sec
        first_keep = 0
        while (
            first_keep < len(self._timestamps)
            and self._timestamps[first_keep] < cutoff
        ):
            first_keep += 1
        if first_keep > 0:
            del self._timestamps[:first_keep]
            del self._wrenches[:first_keep]
        overflow = len(self._wrenches) - self.max_samples
        if overflow > 0:
            del self._timestamps[:overflow]
            del self._wrenches[:overflow]

    def as_array(self) -> np.ndarray:
        if not self._wrenches:
            return np.zeros((0, 6), dtype=np.float64)
        return np.stack(self._wrenches, axis=0)

    def replay(self, horizon_steps: int, *, force_clip=None) -> np.ndarray:
        horizon_steps = max(1, int(horizon_steps))
        if not self._wrenches:
            replay = np.zeros((horizon_steps, 6), dtype=np.float64)
        else:
            samples = self.as_array()
            if samples.shape[0] >= horizon_steps:
                replay = samples[-horizon_steps:].copy()
            else:
                pad_count = horizon_steps - samples.shape[0]
                pad = np.repeat(samples[:1], pad_count, axis=0)
                replay = np.concatenate([pad, samples], axis=0)
        if force_clip is not None:
            clip = _six_vector(force_clip, name="force_clip", nonnegative=True)
            replay = np.clip(replay, -clip.reshape(1, 6), clip.reshape(1, 6))
        return replay


def simulate_admittance_error_dynamics(
    *,
    error,
    velocity_error,
    md,
    kd,
    dd,
    force_sequence,
    dt: float,
    objective_w: float,
    error_weights=None,
    velocity_error_weights=None,
) -> tuple[float, np.ndarray, np.ndarray]:
    error = np.asarray(error, dtype=np.float64).reshape(6).copy()
    velocity_error = np.asarray(velocity_error, dtype=np.float64).reshape(6).copy()
    md = _positive_six_vector(md, name="md", default=1.0)
    kd = _positive_six_vector(kd, name="kd", default=1.0)
    dd = _positive_six_vector(dd, name="dd", default=1.0)
    force_sequence = np.asarray(force_sequence, dtype=np.float64).reshape(-1, 6)
    dt = float(dt)
    objective_w = float(objective_w)
    error_weights = _six_vector(
        error_weights,
        name="error_weights",
        default=1.0,
        nonnegative=True,
    )
    velocity_error_weights = _six_vector(
        velocity_error_weights,
        name="velocity_error_weights",
        default=1.0,
        nonnegative=True,
    )
    if dt <= 0.0:
        raise ValueError("`dt` must be positive.")
    if not 0.0 <= objective_w <= 1.0:
        raise ValueError("`objective_w` must be within [0, 1].")

    inv_md = 1.0 / md
    total_cost = 0.0
    for idx, wrench in enumerate(force_sequence):
        acceleration = inv_md * (wrench - dd * velocity_error - kd * error)
        velocity_error = velocity_error + acceleration * dt
        error = error + velocity_error * dt
        t_weight = float(idx + 1) * dt
        weighted_error_norm = float(np.linalg.norm(error_weights * error))
        weighted_velocity_norm = float(
            np.linalg.norm(velocity_error_weights * velocity_error)
        )
        total_cost += (
            t_weight
            * (
                objective_w * weighted_error_norm
                + (1.0 - objective_w) * weighted_velocity_norm
            )
            * dt
        )
    return float(total_cost), error, velocity_error


class OnlineAdmittanceResidualOptimizer:
    """
    Online residual optimizer for the paper-style admittance baseline.

    Call `solve(...)` every optimization period with the current nominal RL
    gains and admittance error state. Between calls, add measured force samples
    to `force_buffer` and replay them during optimization.
    """

    def __init__(self, config: OnlineAdmittanceOptimizerConfig | dict | None = None) -> None:
        if config is None:
            config = OnlineAdmittanceOptimizerConfig()
        elif isinstance(config, dict):
            config = OnlineAdmittanceOptimizerConfig(**config)
        self.config = config
        buffer_duration = (
            max(self.config.horizon_sec * 2.5, self.config.horizon_sec)
            if self.config.force_buffer_duration_sec is None
            else self.config.force_buffer_duration_sec
        )
        self.force_buffer = ForceReplayBuffer(
            max_duration_sec=buffer_duration,
            max_samples=self.config.force_buffer_max_samples,
        )
        self.last_delta_k = np.zeros(6, dtype=np.float64)
        self.last_delta_d = np.zeros(6, dtype=np.float64)
        self.last_result: OnlineAdmittanceOptimizationResult | None = None
        self.last_optimize_time: float | None = None

    def reset(self) -> None:
        self.force_buffer.clear()
        self.last_delta_k.fill(0.0)
        self.last_delta_d.fill(0.0)
        self.last_result = None
        self.last_optimize_time = None

    def add_force_sample(self, wrench, *, timestamp: float | None = None) -> None:
        clip = self.config.force_clip
        wrench = np.asarray(wrench, dtype=np.float64).reshape(6)
        if clip is not None:
            wrench = np.clip(wrench, -clip, clip)
        self.force_buffer.add(wrench, timestamp=timestamp)

    def should_optimize(self, *, now: float | None = None, period_sec: float | None = None) -> bool:
        now = time.perf_counter() if now is None else float(now)
        period_sec = (
            self.config.optimize_period_sec
            if period_sec is None
            else float(period_sec)
        )
        if period_sec <= 0.0:
            return True
        if self.last_optimize_time is None:
            return True
        return bool(now - self.last_optimize_time >= period_sec)

    def solve(
        self,
        *,
        nominal_k,
        nominal_d,
        md,
        error,
        velocity_error,
        force_sequence=None,
        dt: float | None = None,
        now: float | None = None,
    ) -> OnlineAdmittanceOptimizationResult:
        cfg = self.config
        dt = cfg.dt if dt is None else float(dt)
        horizon_steps = max(1, int(np.ceil(cfg.horizon_sec / dt)))
        if force_sequence is None:
            force_sequence = self.force_buffer.replay(
                horizon_steps,
                force_clip=cfg.force_clip,
            )
        else:
            force_sequence = np.asarray(force_sequence, dtype=np.float64).reshape(-1, 6)
            if cfg.force_clip is not None:
                force_sequence = np.clip(
                    force_sequence,
                    -cfg.force_clip.reshape(1, 6),
                    cfg.force_clip.reshape(1, 6),
                )
        if force_sequence.shape[0] <= 0:
            force_sequence = np.zeros((horizon_steps, 6), dtype=np.float64)

        nominal_k = _positive_six_vector(nominal_k, name="nominal_k", default=1.0)
        nominal_d = _positive_six_vector(nominal_d, name="nominal_d", default=1.0)
        md = np.maximum(
            _positive_six_vector(md, name="md", default=1.0),
            cfg.md_min,
        )
        error = np.asarray(error, dtype=np.float64).reshape(6)
        velocity_error = np.asarray(velocity_error, dtype=np.float64).reshape(6)

        lower_k = np.maximum(-cfg.delta_k_max, cfg.k_min - nominal_k)
        upper_k = np.minimum(cfg.delta_k_max, cfg.k_max - nominal_k)
        lower_d = np.maximum(-cfg.delta_d_max, cfg.d_min - nominal_d)
        upper_d = np.minimum(cfg.delta_d_max, cfg.d_max - nominal_d)
        if not cfg.optimize_k:
            lower_k = np.zeros(6, dtype=np.float64)
            upper_k = np.zeros(6, dtype=np.float64)
        if not cfg.optimize_d:
            lower_d = np.zeros(6, dtype=np.float64)
            upper_d = np.zeros(6, dtype=np.float64)
        lower = np.concatenate([lower_k, lower_d], axis=0)
        upper = np.concatenate([upper_k, upper_d], axis=0)
        lower = np.minimum(lower, upper)

        active_mask = upper > lower + 1e-12
        zero_delta = np.zeros(12, dtype=np.float64)
        baseline_objective = self._objective_from_delta(
            zero_delta,
            nominal_k=nominal_k,
            nominal_d=nominal_d,
            md=md,
            error=error,
            velocity_error=velocity_error,
            force_sequence=force_sequence,
            dt=dt,
        )

        if not np.any(active_mask):
            return self._build_result(
                success=True,
                status="no_active_variables",
                message="All residual bounds are fixed at zero.",
                objective=baseline_objective,
                baseline_objective=baseline_objective,
                delta=np.zeros(12, dtype=np.float64),
                nominal_k=nominal_k,
                nominal_d=nominal_d,
                iterations=0,
                nfev=1,
                horizon_steps=force_sequence.shape[0],
                force_samples=len(self.force_buffer),
                now=now,
            )

        if cfg.warm_start:
            x0_full = np.concatenate([self.last_delta_k, self.last_delta_d], axis=0)
            x0_full = np.clip(x0_full, lower, upper)
        else:
            x0_full = zero_delta.copy()
        x0 = x0_full[active_mask]
        bounds = Bounds(lower[active_mask], upper[active_mask])

        def packed_objective(active_delta: np.ndarray) -> float:
            full_delta = np.zeros(12, dtype=np.float64)
            full_delta[active_mask] = active_delta
            return self._objective_from_delta(
                full_delta,
                nominal_k=nominal_k,
                nominal_d=nominal_d,
                md=md,
                error=error,
                velocity_error=velocity_error,
                force_sequence=force_sequence,
                dt=dt,
            )

        scipy_result = minimize(
            packed_objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            options={
                "maxiter": cfg.maxiter,
                "ftol": cfg.ftol,
                "eps": cfg.finite_diff_eps,
                "disp": False,
            },
        )
        candidate_delta = np.zeros(12, dtype=np.float64)
        if scipy_result.x is not None:
            candidate_delta[active_mask] = np.asarray(
                scipy_result.x,
                dtype=np.float64,
            ).reshape(-1)
        candidate_delta = np.clip(candidate_delta, lower, upper)
        candidate_objective = self._objective_from_delta(
            candidate_delta,
            nominal_k=nominal_k,
            nominal_d=nominal_d,
            md=md,
            error=error,
            velocity_error=velocity_error,
            force_sequence=force_sequence,
            dt=dt,
        )

        success = bool(scipy_result.success)
        status = "optimized" if success else "optimizer_failed"
        accepted_delta = candidate_delta
        accepted_objective = candidate_objective
        if not success:
            improved = np.isfinite(candidate_objective) and (
                candidate_objective <= baseline_objective
            )
            if cfg.accept_failed_improvement and improved:
                status = "accepted_failed_improvement"
            else:
                accepted_delta = zero_delta.copy()
                accepted_objective = baseline_objective
                status = "fallback_zero_delta"

        return self._build_result(
            success=success,
            status=status,
            message=str(scipy_result.message),
            objective=accepted_objective,
            baseline_objective=baseline_objective,
            delta=accepted_delta,
            nominal_k=nominal_k,
            nominal_d=nominal_d,
            iterations=int(getattr(scipy_result, "nit", 0)),
            nfev=int(getattr(scipy_result, "nfev", 0)),
            horizon_steps=force_sequence.shape[0],
            force_samples=len(self.force_buffer),
            now=now,
        )

    def _objective_from_delta(
        self,
        delta: np.ndarray,
        *,
        nominal_k,
        nominal_d,
        md,
        error,
        velocity_error,
        force_sequence,
        dt: float,
    ) -> float:
        cfg = self.config
        delta = np.asarray(delta, dtype=np.float64).reshape(12)
        delta_k = delta[:6]
        delta_d = delta[6:]
        kd = np.clip(nominal_k + delta_k, cfg.k_min, cfg.k_max)
        dd = np.clip(nominal_d + delta_d, cfg.d_min, cfg.d_max)
        rollout_cost, _, _ = simulate_admittance_error_dynamics(
            error=error,
            velocity_error=velocity_error,
            md=md,
            kd=kd,
            dd=dd,
            force_sequence=force_sequence,
            dt=dt,
            objective_w=cfg.objective_w,
            error_weights=cfg.error_weights,
            velocity_error_weights=cfg.velocity_error_weights,
        )
        delta_cost = cfg.delta_regularization * float(np.dot(delta, delta))
        prev_delta = np.concatenate([self.last_delta_k, self.last_delta_d], axis=0)
        rate_delta = delta - prev_delta
        rate_cost = cfg.delta_rate_regularization * float(np.dot(rate_delta, rate_delta))
        return float(rollout_cost + delta_cost + rate_cost)

    def _build_result(
        self,
        *,
        success: bool,
        status: str,
        message: str,
        objective: float,
        baseline_objective: float,
        delta: np.ndarray,
        nominal_k,
        nominal_d,
        iterations: int,
        nfev: int,
        horizon_steps: int,
        force_samples: int,
        now: float | None,
    ) -> OnlineAdmittanceOptimizationResult:
        cfg = self.config
        delta = np.asarray(delta, dtype=np.float64).reshape(12)
        delta_k = delta[:6].copy()
        delta_d = delta[6:].copy()
        nominal_k = np.asarray(nominal_k, dtype=np.float64).reshape(6)
        nominal_d = np.asarray(nominal_d, dtype=np.float64).reshape(6)
        applied_k = np.clip(nominal_k + delta_k, cfg.k_min, cfg.k_max)
        applied_d = np.clip(nominal_d + delta_d, cfg.d_min, cfg.d_max)
        result = OnlineAdmittanceOptimizationResult(
            success=bool(success),
            status=str(status),
            message=str(message),
            objective=float(objective),
            baseline_objective=float(baseline_objective),
            nominal_k=nominal_k.copy(),
            nominal_d=nominal_d.copy(),
            applied_k=applied_k.copy(),
            applied_d=applied_d.copy(),
            delta_k=delta_k,
            delta_d=delta_d,
            iterations=int(iterations),
            nfev=int(nfev),
            horizon_steps=int(horizon_steps),
            force_samples=int(force_samples),
        )
        self.last_delta_k = delta_k.copy()
        self.last_delta_d = delta_d.copy()
        self.last_result = result
        self.last_optimize_time = time.perf_counter() if now is None else float(now)
        return result
