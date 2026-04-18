from __future__ import annotations

from pathlib import Path
import time
from typing import Optional, Sequence, Union

import numpy as np
import torch

import developsuit.DRL_utils.NN.TCN_nn2 as tcn_nn2_module
from developsuit.DRL_utils.NN.TCN_nn2 import ActorNetwork


ArrayLike = Union[np.ndarray, Sequence[float], torch.Tensor]


class TCNActorDeployer:
    """
    真机部署用的轻量 Actor 封装。

    这个类只负责：
    - 根据网络结构创建 ActorNetwork
    - 加载训练好的 actor 权重
    - 将扁平历史观测整理成 TCN 所需的 3D Tensor
    - 输出部署阶段可直接使用的动作

    不包含 PPO 更新、Critic、Buffer、环境耦合接口或任何训练逻辑。
    """

    def __init__(
        self,
        kin_dim: int,
        force_dim: int,
        action_dim: int,
        history_len: int,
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
        """
        初始化部署用 Actor。

        参数既可以直接给出动作的 `action_scale` / `action_bias`，
        也可以给出 `action_min` / `action_max`，类内部会自动换算。
        如果提供了 `actor_path`，初始化阶段会立即加载权重。
        """
        self.kin_dim = int(kin_dim)
        self.force_dim = int(force_dim)
        self.action_dim = int(action_dim)
        self.history_len = int(history_len)
        self.hidden_dim = int(hidden_dim)
        self.single_obs_dim = self.kin_dim + self.force_dim
        self.obs_dim = self.history_len * self.single_obs_dim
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

        # `TCN_nn2.py` 内部当前仍会在网络构造阶段读取模块级 `device`。
        # 这里先同步模块变量，确保构造函数不会意外把网络放到不可用的 CUDA 上。
        tcn_nn2_module.device = self.device

        self.actor = ActorNetwork(
            kin_dim=self.kin_dim,
            force_dim=self.force_dim,
            action_dim=self.action_dim,
            history_len=self.history_len,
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
        """
        解析部署设备。

        若未显式指定，则优先尝试 CUDA；但如果当前 PyTorch / CUDA / GPU
        组合实际上不可运行，就自动回退到 CPU，避免在第一次卷积时才崩溃。
        """
        preferred_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        if preferred_device.type != "cuda":
            return preferred_device

        try:
            test_tensor = torch.zeros(1, device=preferred_device)
            _ = test_tensor + 1.0
            return preferred_device
        except Exception as exc:
            print(
                "[TCNActorDeployer] CUDA 当前不可用，自动回退到 CPU。"
                f" 原因: {exc}"
            )
            return torch.device("cpu")

    @staticmethod
    def _to_numpy_vector(value: ArrayLike, size: int, name: str) -> np.ndarray:
        """
        将标量、列表、numpy 数组或 torch Tensor 统一转换成固定长度向量。
        """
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
        """
        解析动作仿射变换参数。

        网络输出先落在归一化动作空间，再通过
        `real_action = norm_action * action_scale + action_bias`
        映射回真实动作范围。
        """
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
    def _sanitize_state_dict_keys(state_dict: dict) -> dict:
        """
        清理 `torch.compile` 可能引入的 `_orig_mod.` 前缀。
        """
        return {key.replace("_orig_mod.", ""): value for key, value in state_dict.items()}

    def load_actor(self, actor_path: Union[str, Path], strict: bool = True) -> None:
        """
        加载训练好的 Actor 权重，并切换到 `eval` 模式。
        """
        actor_path = Path(actor_path)
        if not actor_path.exists():
            raise FileNotFoundError(f"Actor checkpoint not found: {actor_path}")

        try:
            state_dict = torch.load(
                actor_path,
                map_location=self.device,
                weights_only=True,
            )
        except TypeError:
            state_dict = torch.load(actor_path, map_location=self.device)

        state_dict = self._sanitize_state_dict_keys(state_dict)
        self.actor.load_state_dict(state_dict, strict=strict)
        self.actor.eval()

    def _synchronize_device(self) -> None:
        """
        在计时前后同步运行设备，避免 CUDA 异步执行导致统计失真。
        """
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def build_obs_tensor(self, obs: ArrayLike) -> torch.Tensor:
        """
        将观测整理成 TCN 所需的三维张量。

        支持三种输入形式：
        - 扁平历史观测 `[history_len * single_obs_dim]`
        - 单条历史矩阵 `[history_len, single_obs_dim]`
        - 批量输入 `[batch, history_len, single_obs_dim]`
        """
        if torch.is_tensor(obs):
            obs_tensor = obs.to(device=self.device, dtype=torch.float32)
        else:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)

        if obs_tensor.dim() == 1:
            # 扁平历史观测，重排成单 batch 的 TCN 输入。
            if obs_tensor.numel() != self.obs_dim:
                raise ValueError(
                    f"Flatten observation must have {self.obs_dim} elements, "
                    f"got {obs_tensor.numel()}."
                )
            obs_tensor = obs_tensor.view(1, self.history_len, self.single_obs_dim)
        elif obs_tensor.dim() == 2:
            if tuple(obs_tensor.shape) == (self.history_len, self.single_obs_dim):
                # 单条历史轨迹，补一个 batch 维度。
                obs_tensor = obs_tensor.unsqueeze(0)
            elif obs_tensor.size(1) == self.obs_dim:
                # 批量扁平观测，重排成 `[batch, history_len, single_obs_dim]`。
                obs_tensor = obs_tensor.view(obs_tensor.size(0), self.history_len, self.single_obs_dim)
            else:
                raise ValueError(
                    "2D observation must be shaped as "
                    f"[history_len, single_obs_dim] or [batch, {self.obs_dim}], "
                    f"got {tuple(obs_tensor.shape)}."
                )
        elif obs_tensor.dim() == 3:
            expected_shape = (self.history_len, self.single_obs_dim)
            if tuple(obs_tensor.shape[1:]) != expected_shape:
                raise ValueError(
                    f"3D observation must be [batch, {self.history_len}, {self.single_obs_dim}], "
                    f"got {tuple(obs_tensor.shape)}."
                )
        else:
            raise ValueError(
                "Observation must be 1D flattened history, 2D history matrix, "
                "or 3D batch tensor."
            )

        return obs_tensor.contiguous()

    def parse_action(self, action: ArrayLike, *, clip_velocity: bool = True) -> dict:
        """
        解析策略输出动作。

        约定如下：
        - 前 6 维：给环境 `step(action)` 使用的 6 维速度指令
        - 第 7~12 维：导纳刚度 `Kd` 的目标值
        - 剩余维度：保留附加动作，便于主程序自行决定是否使用
        """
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
        """
        根据观测执行一次前向推理，输出动作。
        """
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
