from __future__ import annotations

from pathlib import Path
import time
from typing import Optional, Sequence, Union

import numpy as np
import torch

import developsuit.DRL_utils.NN.nn1 as mlp_nn1_module
from developsuit.DRL_utils.NN.nn1 import ActorNetwork


ArrayLike = Union[np.ndarray, Sequence[float], torch.Tensor]


class MLPActorDeployer:
    """
    Deployment wrapper for the paper-baseline single-frame MLP actor.

    The actor consumes only the current 18D observation. If a flattened or matrix
    history is passed by mistake, this deployer takes the last frame and ignores
    older frames.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        *,
        hidden_dim: int = 256,
        action_min: Optional[ArrayLike] = None,
        action_max: Optional[ArrayLike] = None,
        action_scale: Optional[ArrayLike] = None,
        action_bias: Optional[ArrayLike] = None,
        actor_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        deterministic: bool = True,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)
        self.control_action_dim = 6
        if self.action_dim < self.control_action_dim:
            raise ValueError(
                "`action_dim` must be at least 6 so the policy output can be decoded "
                "as a 6D velocity command for `RLEnv.step(action)`."
            )
        self.k_action_dim = 6 if self.action_dim >= 12 else 0
        self.aux_action_dim = max(
            0,
            self.action_dim - self.control_action_dim - self.k_action_dim,
        )
        self.deterministic = bool(deterministic)
        self.device = self._resolve_runtime_device(device)

        resolved_scale, resolved_bias = self._resolve_action_affine(
            action_dim=self.action_dim,
            action_min=action_min,
            action_max=action_max,
            action_scale=action_scale,
            action_bias=action_bias,
        )
        self.action_scale = resolved_scale
        self.action_bias = resolved_bias
        self.action_min = (self.action_bias - self.action_scale).astype(np.float32)
        self.action_max = (self.action_bias + self.action_scale).astype(np.float32)

        mlp_nn1_module.device = self.device
        self.actor = ActorNetwork(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dim=self.hidden_dim,
            action_scale=self.action_scale,
            action_bias=self.action_bias,
        ).to(self.device)
        self.actor.eval()

        if actor_path is not None:
            self.load_actor(actor_path)

    @staticmethod
    def _resolve_runtime_device(
        device: Optional[Union[str, torch.device]],
    ) -> torch.device:
        preferred_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        if preferred_device.type != "cuda":
            return preferred_device

        try:
            _ = torch.zeros(1, device=preferred_device) + 1.0
            return preferred_device
        except Exception as exc:
            print(
                "[MLPActorDeployer] CUDA is not usable now; falling back to CPU. "
                f"Reason: {exc}"
            )
            return torch.device("cpu")

    @staticmethod
    def _to_numpy_vector(value: ArrayLike, size: int, name: str) -> np.ndarray:
        if torch.is_tensor(value):
            array = value.detach().cpu().numpy()
        else:
            array = np.asarray(value, dtype=np.float32)

        array = array.astype(np.float32).reshape(-1)
        if array.size == 1:
            array = np.full((size,), float(array.item()), dtype=np.float32)

        if array.size != size:
            raise ValueError(f"`{name}` must contain {size} elements, got {array.size}.")

        return array

    @classmethod
    def _resolve_action_affine(
        cls,
        *,
        action_dim: int,
        action_min: Optional[ArrayLike],
        action_max: Optional[ArrayLike],
        action_scale: Optional[ArrayLike],
        action_bias: Optional[ArrayLike],
    ) -> tuple[np.ndarray, np.ndarray]:
        if action_scale is not None or action_bias is not None:
            if action_scale is None or action_bias is None:
                raise ValueError("`action_scale` and `action_bias` must be provided together.")
            scale = cls._to_numpy_vector(action_scale, action_dim, "action_scale")
            bias = cls._to_numpy_vector(action_bias, action_dim, "action_bias")
            return scale, bias

        if action_min is None or action_max is None:
            raise ValueError(
                "Provide either (`action_min`, `action_max`) or (`action_scale`, `action_bias`)."
            )

        action_min_array = cls._to_numpy_vector(action_min, action_dim, "action_min")
        action_max_array = cls._to_numpy_vector(action_max, action_dim, "action_max")
        scale = (action_max_array - action_min_array) / 2.0
        bias = (action_max_array + action_min_array) / 2.0
        return scale.astype(np.float32), bias.astype(np.float32)

    @staticmethod
    def _extract_state_dict(checkpoint) -> dict:
        if not isinstance(checkpoint, dict):
            raise TypeError(
                "Actor checkpoint must be a state_dict-like mapping, "
                f"got {type(checkpoint)!r}."
            )
        for key in ("actor_state_dict", "state_dict", "model_state_dict", "actor"):
            nested = checkpoint.get(key)
            if isinstance(nested, dict):
                return nested
        return checkpoint

    @staticmethod
    def _sanitize_state_dict_keys(state_dict: dict) -> dict:
        sanitized = {}
        for key, value in state_dict.items():
            new_key = str(key)
            changed = True
            while changed:
                changed = False
                for prefix in ("_orig_mod.", "module.", "actor."):
                    if new_key.startswith(prefix):
                        new_key = new_key[len(prefix) :]
                        changed = True
            sanitized[new_key] = value
        return sanitized

    def _restore_action_affine_buffers(self) -> None:
        scale = torch.as_tensor(
            self.action_scale,
            dtype=self.actor.action_scale.dtype,
            device=self.device,
        )
        bias = torch.as_tensor(
            self.action_bias,
            dtype=self.actor.action_bias.dtype,
            device=self.device,
        )
        with torch.no_grad():
            self.actor.action_scale.copy_(scale)
            self.actor.action_bias.copy_(bias)

    def load_actor(self, actor_path: Union[str, Path], strict: bool = True) -> None:
        actor_path = Path(actor_path)
        if not actor_path.exists():
            raise FileNotFoundError(f"Actor checkpoint not found: {actor_path}")

        try:
            checkpoint = torch.load(
                actor_path,
                map_location=self.device,
                weights_only=True,
            )
        except TypeError:
            checkpoint = torch.load(actor_path, map_location=self.device)

        state_dict = self._sanitize_state_dict_keys(
            self._extract_state_dict(checkpoint)
        )
        self.actor.load_state_dict(state_dict, strict=strict)
        self._restore_action_affine_buffers()
        self.actor.eval()

    def _synchronize_device(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def build_obs_tensor(self, obs: ArrayLike) -> torch.Tensor:
        if torch.is_tensor(obs):
            obs_tensor = obs.to(device=self.device, dtype=torch.float32)
        else:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)

        if obs_tensor.dim() == 1:
            if obs_tensor.numel() == self.state_dim:
                obs_tensor = obs_tensor.view(1, self.state_dim)
            elif obs_tensor.numel() % self.state_dim == 0:
                obs_tensor = obs_tensor.view(-1, self.state_dim)[-1:].contiguous()
            else:
                raise ValueError(
                    f"Observation must have {self.state_dim} elements, or a flattened "
                    f"history with a multiple of {self.state_dim}; got {obs_tensor.numel()}."
                )
        elif obs_tensor.dim() == 2:
            if obs_tensor.size(1) == self.state_dim:
                obs_tensor = obs_tensor[-1:].contiguous()
            elif obs_tensor.size(1) % self.state_dim == 0:
                obs_tensor = obs_tensor.reshape(obs_tensor.size(0), -1, self.state_dim)[:, -1, :]
            else:
                raise ValueError(
                    f"2D observation must be [history, {self.state_dim}] or "
                    f"[batch, history * {self.state_dim}], got {tuple(obs_tensor.shape)}."
                )
        elif obs_tensor.dim() == 3:
            if obs_tensor.size(2) != self.state_dim:
                raise ValueError(
                    f"3D observation must be [batch, history, {self.state_dim}], "
                    f"got {tuple(obs_tensor.shape)}."
                )
            obs_tensor = obs_tensor[:, -1, :].contiguous()
        else:
            raise ValueError(
                "Observation must be a 1D current frame, flattened history, "
                "2D history matrix, or 3D batch history tensor."
            )

        return obs_tensor.contiguous()

    def parse_action(self, action: ArrayLike, *, clip_velocity: bool = True) -> dict:
        action_array = self._to_numpy_vector(action, self.action_dim, "action")
        raw_velocity_cmd = action_array[: self.control_action_dim].copy()
        velocity_cmd = raw_velocity_cmd.copy()
        if clip_velocity:
            velocity_cmd = np.clip(
                velocity_cmd,
                self.action_min[: self.control_action_dim],
                self.action_max[: self.control_action_dim],
            )

        if self.k_action_dim == 6:
            raw_k_target = action_array[6:12].copy()
            k_target = np.clip(
                raw_k_target,
                self.action_min[6:12],
                self.action_max[6:12],
            )
            aux_action = action_array[12:].copy()
        else:
            raw_k_target = np.zeros(6, dtype=np.float32)
            k_target = np.zeros(6, dtype=np.float32)
            aux_action = action_array[self.control_action_dim :].copy()

        return {
            "raw_action": action_array.copy(),
            "raw_velocity_cmd": raw_velocity_cmd,
            "velocity_cmd": velocity_cmd,
            "raw_k_target": raw_k_target,
            "k_target": k_target,
            "aux_action": aux_action,
        }

    @torch.no_grad()
    def act(
        self,
        obs: ArrayLike,
        *,
        deterministic: Optional[bool] = None,
        return_numpy: bool = True,
        squeeze_batch: bool = True,
        return_info: bool = False,
    ):
        timing = {}

        build_tick = time.perf_counter()
        obs_tensor = self.build_obs_tensor(obs)
        self._synchronize_device()
        timing["build_obs_tensor_sec"] = float(time.perf_counter() - build_tick)
        use_deterministic = self.deterministic if deterministic is None else bool(deterministic)

        forward_tick = time.perf_counter()
        action_tensor, _, _ = self.actor(obs_tensor, deterministic=use_deterministic)
        self._synchronize_device()
        timing["model_forward_sec"] = float(time.perf_counter() - forward_tick)

        squeeze_tick = time.perf_counter()
        if squeeze_batch and action_tensor.dim() == 2 and action_tensor.size(0) == 1:
            action_tensor = action_tensor.squeeze(0)
        self._synchronize_device()
        timing["squeeze_batch_sec"] = float(time.perf_counter() - squeeze_tick)

        if return_info:
            if action_tensor.dim() != 1:
                raise ValueError(
                    "`return_info=True` currently requires a single action sample "
                    "after optional batch squeeze."
                )

            to_numpy_tick = time.perf_counter()
            action_np = action_tensor.detach().cpu().numpy()
            self._synchronize_device()
            timing["tensor_to_numpy_sec"] = float(time.perf_counter() - to_numpy_tick)

            parse_tick = time.perf_counter()
            action_info = self.parse_action(action_np, clip_velocity=True)
            timing["parse_action_sec"] = float(time.perf_counter() - parse_tick)
            timing["act_total_sec"] = float(sum(timing.values()))
            action_info["timing"] = timing
            if return_numpy:
                return action_info
            action_info["action_tensor"] = action_tensor
            return action_info

        timing["act_total_sec"] = float(sum(timing.values()))
        if return_numpy:
            return action_tensor.detach().cpu().numpy()
        return action_tensor
