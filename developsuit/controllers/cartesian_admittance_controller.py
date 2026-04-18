from __future__ import annotations

import numpy as np


def _as_diagonal_matrix(values, *, size: int = 6, name: str) -> np.ndarray:
    """Accept either a length-`size` vector or a square matrix and return a copy."""
    array = np.asarray(values, dtype=np.float64)

    if array.shape == (size,):
        return np.diag(array)
    if array.shape == (size, size):
        return array.copy()

    raise ValueError(
        f"`{name}` must have shape {(size,)} or {(size, size)}, got {array.shape}."
    )


class CartesianAdmittanceController:
    """
    Minimal Cartesian admittance controller for the real-robot stack.

    This keeps the same high-level role as the controller inside the MuJoCo
    reference env: integrate a compliant Cartesian state `x_c` from a desired
    Cartesian target `x_d` and an external wrench `F_ext`.

    Notes for the real-robot project:
    - The controller is purely numerical. It does not send robot commands.
    - The 6D state convention is `[x, y, z, rx, ry, rz]`.
    - Rotation is intentionally left as a generic 3-vector placeholder so the
      environment can decide later whether it uses rotvec, axis-angle, or
      another representation.
    """

    def __init__(
        self,
        md=np.diag([3.0, 3.0, 3.0, 2.0, 2.0, 2.0]),
        dd=np.diag([300.0, 300.0, 300.0, 250.0, 250.0, 250.0]),
        kd=np.diag([200.0, 200.0, 200.0, 200.0, 200.0, 200.0]),
        dt: float = 0.01,
        max_translational_error_m: float = 0.015,
        max_rotational_error_rad: float = 0.15,
        max_translational_speed_mps: float = 0.05,
        max_rotational_speed_radps: float = 0.2,
    ) -> None:
        self.Md = _as_diagonal_matrix(md, name="md")
        self.Md_inv = np.linalg.inv(self.Md)
        self.Dd = _as_diagonal_matrix(dd, name="dd")
        self.Kd = _as_diagonal_matrix(kd, name="kd")
        self.dt = float(dt)

        if self.dt <= 0.0:
            raise ValueError("`dt` must be positive.")

        self.max_translational_error_m = float(max_translational_error_m)
        self.max_rotational_error_rad = float(max_rotational_error_rad)
        self.max_translational_speed_mps = float(max_translational_speed_mps)
        self.max_rotational_speed_radps = float(max_rotational_speed_radps)

        self.x_c = np.zeros(6, dtype=np.float64)
        self.x_c_dot = np.zeros(6, dtype=np.float64)

    def set_gains(self, *, md=None, dd=None, kd=None) -> None:
        """Update admittance matrices while preserving the current controller state."""
        if md is not None:
            self.Md = _as_diagonal_matrix(md, name="md")
            self.Md_inv = np.linalg.inv(self.Md)
        if dd is not None:
            self.Dd = _as_diagonal_matrix(dd, name="dd")
        if kd is not None:
            self.Kd = _as_diagonal_matrix(kd, name="kd")

    def reset(self, x_c=None, x_c_dot=None) -> None:
        """Reset the internal compliant state and velocity."""
        if x_c is None:
            self.x_c.fill(0.0)
        else:
            self.x_c = np.asarray(x_c, dtype=np.float64).reshape(6).copy()

        if x_c_dot is None:
            self.x_c_dot.fill(0.0)
        else:
            self.x_c_dot = np.asarray(x_c_dot, dtype=np.float64).reshape(6).copy()

    def forward(self, x_d, F_ext, x_d_dot=None, x_d_ddot=None):
        """
        Advance the admittance state by one control period.

        Returns `(x_c, x_d_limited)` to mirror the reference project's behavior.
        """
        x_d_limited = np.asarray(x_d, dtype=np.float64).reshape(6).copy()
        F_ext = np.asarray(F_ext, dtype=np.float64).reshape(6)
        x_d_dot = (
            np.zeros(6, dtype=np.float64)
            if x_d_dot is None
            else np.asarray(x_d_dot, dtype=np.float64).reshape(6)
        )
        x_d_ddot = (
            np.zeros(6, dtype=np.float64)
            if x_d_ddot is None
            else np.asarray(x_d_ddot, dtype=np.float64).reshape(6)
        )

        error = self.x_c - x_d_limited
        error[:3] = self._clip_vector_norm(
            error[:3],
            self.max_translational_error_m,
        )
        error[3:] = self._clip_vector_norm(
            error[3:],
            self.max_rotational_error_rad,
        )
        x_d_limited = self.x_c - error

        derror = self.x_c_dot - x_d_dot
        compliant_acceleration = x_d_ddot + self.Md_inv @ (
            F_ext - self.Dd @ derror - self.Kd @ error
        )

        self.x_c_dot += compliant_acceleration * self.dt
        self.x_c_dot[:3] = np.clip(
            self.x_c_dot[:3],
            -self.max_translational_speed_mps,
            self.max_translational_speed_mps,
        )
        self.x_c_dot[3:] = np.clip(
            self.x_c_dot[3:],
            -self.max_rotational_speed_radps,
            self.max_rotational_speed_radps,
        )
        self.x_c += self.x_c_dot * self.dt

        return self.x_c.copy(), x_d_limited

    @staticmethod
    def _clip_vector_norm(vector, limit: float) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float64).reshape(-1)
        limit = float(limit)
        if limit <= 0.0:
            return np.zeros_like(vector)

        norm = float(np.linalg.norm(vector))
        if norm <= limit or np.isclose(norm, 0.0):
            return vector
        return vector * (limit / norm)
