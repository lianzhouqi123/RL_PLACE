import os
import sys
import rclpy
import threading
import time
import numpy as np
from typing import Protocol, cast
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from developsuit.utils.transform_utils import quat2mat_wxyz


class DataSubscriberProtocol(Protocol):
    def destroy_node(self) -> None:
        """销毁订阅节点。"""
        ...

    def get_qpos(self) -> np.ndarray:
        """读取当前机械臂关节角。"""
        ...

    def get_qvel(self) -> np.ndarray:
        """读取当前 `/left/rm_driver/udp_joint_speed` 关节角速度。"""
        ...

    def get_qvel_time(self) -> np.ndarray:
        """读取当前 `/left/rm_driver/udp_joint_speed` 观测对应的时间戳。"""
        ...

    def get_tcp_pose_base(self) -> np.ndarray:
        """读取当前 base 系下的 TCP 位姿。[x,y,z,qw,qx,qy,qz]"""
        ...

    def get_tcp_pose_base_time(self) -> np.ndarray:
        """读取当前 base 系下 TCP 位姿观测对应的时间戳。"""
        ...

    def get_wrench_tcp(self) -> np.ndarray:
        """读取当前 TCP 系下的六维力。"""
        ...

    def get_wrench_tcp_time(self) -> np.ndarray:
        """读取当前 TCP 系下六维力观测对应的时间戳。"""
        ...

    def get_time(self) -> np.ndarray:
        """读取当前关节观测对应的时间戳。"""
        ...

    def get_gripper_state(self) -> np.ndarray:
        """读取当前夹爪状态。"""
        ...


class CommandPublisherProtocol(Protocol):
    def destroy_node(self) -> None:
        """销毁控制发布节点。"""
        ...

    def send_arm_joint_cmd(
        self,
        joint_positions: np.ndarray,
        speed: int = 20,
        block: bool = True,
        trajectory_connect: int = 0,
        dof: int = 7,
    ) -> None:
        """发送机械臂关节控制命令。"""
        ...

    def send_gripper_cmd(self, gripper_pos: float) -> None:
        """发送夹爪控制命令。"""
        ...

    def send_arm_joint_canfd_cmd(
        self,
        joint_positions: np.ndarray,
        follow: bool = True,
        expand: float = 0.0,
        dof: int = 7,
    ) -> None:
        """发送关节角 CANFD 透传控制命令。"""
        ...


class RosEnv:
    def __init__(
        self,
        get_data_path,
        config=None,
        tcp_to_eef_offset_z_m=0.0,
        wrench_filter_period_sec=0.005,
        wrench_filter_cutoff_hz=10.0,
        wait_for_nodes_sec=3.0,
        discovery_interval_sec=0.2,
        observation_wait_sec=3.0,
        observation_interval_sec=0.05,
        arm_joint_num=7,
        required_nodes=None,
    ):
        """初始化环境并启动 ROS 订阅、发布与后台 spin 线程。"""
        config = {} if config is None else dict(config)
        self.data_path = get_data_path
        self.node: DataSubscriberProtocol | None = None
        self._commander: CommandPublisherProtocol | None = None
        self.executor = None
        self.spin_thread = None
        self.wrench_filter_thread = None
        self._wrench_filter_stop_event = threading.Event()
        self._wrench_filter_lock = threading.Lock()
        self._filtered_wrench_tcp = np.zeros(6, dtype=float)
        self._filtered_wrench_time = np.zeros(1, dtype=float)
        self._wrench_filter_initialized = False
        self.detected_nodes = []
        self.tcp_to_eef_offset_z_m = float(
            config.get("tcp_to_eef_offset_z_m", tcp_to_eef_offset_z_m)
        )
        self.wrench_filter_period_sec = float(
            config.get("wrench_filter_period_sec", wrench_filter_period_sec)
        )
        self.wrench_filter_cutoff_hz = float(
            config.get("wrench_filter_cutoff_hz", wrench_filter_cutoff_hz)
        )
        self.arm_joint_num = int(config.get("arm_joint_num", arm_joint_num))
        self.joint_speed_unit = str(
            config.get("joint_speed_unit", "deg/s")
        ).lower()
        self.required_nodes = config.get("required_nodes", required_nodes) or [
            "/left/rm_driver",
            "/right/rm_driver",
            "/gripper_control",
        ]
        wait_for_nodes_sec = float(config.get("wait_for_nodes_sec", wait_for_nodes_sec))
        discovery_interval_sec = float(
            config.get("discovery_interval_sec", discovery_interval_sec)
        )
        observation_wait_sec = float(
            config.get("observation_wait_sec", observation_wait_sec)
        )
        observation_interval_sec = float(
            config.get("observation_interval_sec", observation_interval_sec)
        )
        self._validate_wrench_filter_config()

        print(self.data_path)
        self._init_rclpy()
        self.detected_nodes = self._wait_for_ros_nodes(
            timeout_sec=wait_for_nodes_sec,
            interval_sec=discovery_interval_sec,
        )
        Data2RL_Subscriber, RL2DATA_Publisher = self._load_ros_interfaces()

        try:
            self.node = cast(DataSubscriberProtocol, Data2RL_Subscriber())
            self.executor = SingleThreadedExecutor()
            self.executor.add_node(cast(Node, self.node))
            self.spin_thread = threading.Thread(
                target=self.executor.spin,
                daemon=True,
            )
            self.spin_thread.start()
            self._commander = cast(CommandPublisherProtocol, RL2DATA_Publisher())
            self._wait_for_valid_observation(
                timeout_sec=observation_wait_sec,
                interval_sec=observation_interval_sec,
            )
            self._start_wrench_filter_thread()
        except Exception:
            self.close()
            raise

    @property
    def commander(self) -> CommandPublisherProtocol:
        """返回机械臂控制发布器。"""
        if self._commander is None:
            raise RuntimeError("Commander is not initialized.")
        return self._commander

    def _init_rclpy(self):
        """初始化全局 rclpy 上下文，并避免重复初始化。"""
        if not rclpy.ok():
            rclpy.init()

    def _validate_wrench_filter_config(self):
        """校验后台六维力低通滤波线程配置。"""
        if self.wrench_filter_period_sec <= 0.0:
            raise ValueError("`wrench_filter_period_sec` must be positive.")
        if self.wrench_filter_cutoff_hz <= 0.0:
            raise ValueError("`wrench_filter_cutoff_hz` must be positive.")

    def _compute_wrench_filter_alpha(self):
        """按一阶 RC 低通离散化计算 EMA 系数。"""
        rc = 1.0 / (2.0 * np.pi * self.wrench_filter_cutoff_hz)
        return self.wrench_filter_period_sec / (rc + self.wrench_filter_period_sec)

    def _start_wrench_filter_thread(self):
        """启动后台六维力低通滤波线程。"""
        if self.wrench_filter_thread is not None and self.wrench_filter_thread.is_alive():
            return

        self._wrench_filter_stop_event.clear()
        self.wrench_filter_thread = threading.Thread(
            target=self._wrench_filter_loop,
            daemon=True,
        )
        self.wrench_filter_thread.start()

    def _wrench_filter_loop(self):
        """每隔固定周期读取最新 TCP 六维力并更新低通滤波结果。"""
        alpha = self._compute_wrench_filter_alpha()

        while not self._wrench_filter_stop_event.is_set():
            try:
                wrench_tcp, time1 = self.get_wrench_state()
            except RuntimeError:
                # 关闭过程中 node 可能已销毁，直接退出后台线程。
                break

            wrench_tcp = np.asarray(wrench_tcp, dtype=float).reshape(6)
            time1 = np.atleast_1d(np.asarray(time1, dtype=float))

            with self._wrench_filter_lock:
                if not self._wrench_filter_initialized:
                    self._filtered_wrench_tcp = wrench_tcp.copy()
                    self._wrench_filter_initialized = True
                else:
                    self._filtered_wrench_tcp = (
                        (1.0 - alpha) * self._filtered_wrench_tcp
                        + alpha * wrench_tcp
                    )
                self._filtered_wrench_time = time1.copy()

            self._wrench_filter_stop_event.wait(self.wrench_filter_period_sec)

    def _wait_for_ros_nodes(self, timeout_sec=3.0, interval_sec=0.2):
        """等待所有必需的外部 ROS 2 节点出现在图中。"""
        probe_node = Node(f"pibot_env_probe_{os.getpid()}")
        deadline = time.time() + timeout_sec
        visible_nodes = []

        try:
            while time.time() < deadline:
                # 短暂 spin 一次探测节点，保证它看到的 ROS 图信息是最新的。
                rclpy.spin_once(probe_node, timeout_sec=interval_sec)
                visible_nodes = self._list_visible_nodes(probe_node)
                missing_nodes = [
                    node_name
                    for node_name in self.required_nodes
                    if node_name not in visible_nodes
                ]
                if not missing_nodes:
                    print(f"Detected required ROS 2 nodes: {visible_nodes}")
                    return visible_nodes
        finally:
            probe_node.destroy_node()

        raise RuntimeError(
            "Required ROS 2 nodes were not detected within "
            f"{timeout_sec:.1f}s.\n"
            f"Expected nodes: {self.required_nodes}\n"
            "Please start them with:\n"
            "cd ~/Workspace/rm75_act\n"
            "source install/setup.bash\n"
            "ros2 launch rm_driver dual_arm_driver.launch.py\n"
            "python /home/rm/Workspace/rm75_act/src/gripper/gripper_control.py"
        )

    def _list_visible_nodes(self, probe_node):
        """将当前可见 ROS 2 节点整理为标准绝对路径列表。"""
        visible_nodes = []
        for node_name, namespace in probe_node.get_node_names_and_namespaces():
            if node_name == probe_node.get_name():
                continue
            if namespace == "/":
                visible_nodes.append(f"/{node_name}")
            else:
                visible_nodes.append(f"{namespace}/{node_name}")
        return sorted(set(visible_nodes))

    def _load_ros_interfaces(self):
        """从 `useforRL` 中加载自定义订阅器和发布器类。"""
        if not os.path.isdir(self.data_path):
            raise FileNotFoundError(
                f"ROS interface path does not exist: {self.data_path}"
            )

        if self.data_path not in sys.path:
            sys.path.insert(0, self.data_path)

        try:
            from useforRL.sub_data_rl import Data2RL_Subscriber
            from useforRL.pub_data_rl import RL2DATA_Publisher
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Failed to import ROS interface classes from "
                f"{self.data_path}. Please confirm rm75_act/useforRL is available."
            ) from exc

        return Data2RL_Subscriber, RL2DATA_Publisher

    def _wait_for_valid_observation(self, timeout_sec=3.0, interval_sec=0.05):
        """等待订阅端收到有效观测，避免启动后立刻读到全零占位值。"""
        if self.node is None:
            raise RuntimeError("Observation node is not initialized.")

        node = self.node
        deadline = time.time() + timeout_sec
        last_qpos = np.zeros(self.arm_joint_num, dtype=float)
        last_time = np.zeros(1, dtype=float)
        last_tcp_pose = np.zeros(7, dtype=float)
        last_tcp_time = np.zeros(1, dtype=float)

        while time.time() < deadline:
            last_qpos = np.asarray(self.node.get_qpos(), dtype=float)
            last_time = np.atleast_1d(np.asarray(node.get_time(), dtype=float))
            last_tcp_pose = np.asarray(self.node.get_tcp_pose_base(), dtype=float)
            last_tcp_time = np.atleast_1d(
                np.asarray(self.node.get_tcp_pose_base_time(), dtype=float)
            )

            qpos_all_zero = np.allclose(last_qpos, 0.0)
            time_all_zero = np.allclose(last_time, 0.0)
            tcp_pose_valid = self._is_pose_quaternion_valid(last_tcp_pose)
            tcp_time_all_zero = np.allclose(last_tcp_time, 0.0)
            # 除了关节观测有效，还要求 TCP 位姿四元数已经脱离零初始化值。
            if (not (qpos_all_zero and time_all_zero)) and tcp_pose_valid and (
                not tcp_time_all_zero
            ):
                print(f"Initial observation qpos: {last_qpos}")
                print(f"Initial observation time: {last_time}")
                print(f"Initial TCP pose base: {last_tcp_pose}")
                print(f"Initial TCP pose time: {last_tcp_time}")
                return

            time.sleep(interval_sec)

        raise RuntimeError(
            "ROS data import failed: initial observation is still invalid.\n"
            f"Last qpos: {last_qpos}\n"
            f"Last time: {last_time}\n"
            f"Last tcp_pose_base: {last_tcp_pose}\n"
            f"Last tcp_pose_base_time: {last_tcp_time}\n"
            "Please confirm the arm and gripper nodes are publishing data."
        )

    @staticmethod
    def _is_pose_quaternion_valid(pose) -> bool:
        pose = np.asarray(pose, dtype=float).reshape(-1)
        if pose.size != 7:
            return False
        quat = pose[3:]
        return np.all(np.isfinite(quat)) and not np.isclose(np.linalg.norm(quat), 0.0)

    def get_qpos_state(self):
        """同时读取最新关节角和该观测对应的时间戳。"""
        if self.node is None:
            raise RuntimeError("Observation node is not initialized.")

        qpos = np.asarray(self.node.get_qpos(), dtype=float)
        time1 = np.atleast_1d(np.asarray(self.node.get_time(), dtype=float))
        return qpos, time1

    def get_qpos_state_6d(self):
        """同时读取最新关节角和该观测对应的时间戳。"""
        if self.node is None:
            raise RuntimeError("Observation node is not initialized.")

        qpos = np.delete(np.asarray(self.node.get_qpos(), dtype=float), 2)
        time1 = np.atleast_1d(np.asarray(self.node.get_time(), dtype=float))
        return qpos, time1

    def get_qvel_state(self):
        """同时读取最新 `/left/rm_driver/udp_joint_speed` 和该观测对应的时间戳。"""
        if self.node is None:
            raise RuntimeError("Observation node is not initialized.")

        qvel = np.asarray(self.node.get_qvel(), dtype=float)
        if self.joint_speed_unit in {"deg/s", "deg", "degree/s", "degrees/s"}:
            qvel = np.deg2rad(qvel)
        time1 = np.atleast_1d(np.asarray(self.node.get_qvel_time(), dtype=float))
        return qvel, time1

    def get_qvel_state_6d(self):
        """同时读取最新六维关节角速度和该观测对应的时间戳。"""
        if self.node is None:
            raise RuntimeError("Observation node is not initialized.")

        qvel = np.delete(np.asarray(self.node.get_qvel(), dtype=float), 2)
        if self.joint_speed_unit in {"deg/s", "deg", "degree/s", "degrees/s"}:
            qvel = np.deg2rad(qvel)
        time1 = np.atleast_1d(np.asarray(self.node.get_qvel_time(), dtype=float))
        return qvel, time1

    def get_tcp_pose_base_state(self):
        """同时读取最新末端位置和该观测对应的时间戳。"""
        if self.node is None:
            raise RuntimeError("Observation node is not initialized.")

        pose = np.asarray(self.node.get_tcp_pose_base(), dtype=float)
        time1 = np.atleast_1d(np.asarray(self.node.get_tcp_pose_base_time(), dtype=float))
        if not self._is_pose_quaternion_valid(pose):
            raise RuntimeError(
                "TCP base pose is not valid yet: quaternion is still zero or malformed. "
                f"pose={pose}, time={time1}"
            )
        return pose, time1

    def get_eef_pose_base_state(self):
        """
        读取当前 EEF 位姿和对应时间戳。

        当前假设 EEF 与 TCP 坐标系方向一致，仅相对 TCP 沿局部 Z 轴平移
        `tcp_to_eef_offset_z_m` 米。默认使用构造函数中保存的
        `self.tcp_to_eef_offset_z_m`。若 EEF 位于 TCP 的局部 +Z 方向，则传正值；
        若位于局部 -Z 方向，则传负值。
        """
        tcp_pose, time1 = self.get_tcp_pose_base_state()

        # `quat2mat_wxyz(q_bt)` 返回 `R_base_from_tcp`。
        tcp_rotmat_base_from_tcp = quat2mat_wxyz(tcp_pose[3:])
        eef_pose = tcp_pose.copy()
        eef_pose[:3] = (
            tcp_pose[:3]
            + tcp_rotmat_base_from_tcp[:, 2] * float(self.tcp_to_eef_offset_z_m)
        )
        return eef_pose, time1

    def get_wrench_state(self):
        """同时读取最新六维力和该观测对应的时间戳。"""
        if self.node is None:
            raise RuntimeError("Observation node is not initialized.")

        wrench = np.asarray(self.node.get_wrench_tcp(), dtype=float)
        time1 = np.atleast_1d(np.asarray(self.node.get_wrench_tcp_time(), dtype=float))
        return wrench, time1

    def get_wrench_tcp_filtered_state(self):
        """
        读取后台线程维护的一阶低通滤波后的 TCP 系六维力和对应时间戳。

        后台线程默认每 `wrench_filter_period_sec` 秒读取一次最新 `wrench_tcp`，
        并按 `wrench_filter_cutoff_hz` 对应的 RC 低通参数持续更新。
        """
        with self._wrench_filter_lock:
            wrench = self._filtered_wrench_tcp.copy()
            time1 = self._filtered_wrench_time.copy()
            initialized = self._wrench_filter_initialized

        if not initialized:
            raise RuntimeError("Filtered wrench thread has not produced any sample yet.")

        return wrench, time1

    def get_wrench_base_state(self):
        """
        读取当前 base 系下描述的六维力和对应时间戳。

        当前假设 `get_wrench_state()` 返回的六维力是在 TCP 坐标系下、且作用点
        仍位于 TCP 原点。这里只做坐标轴旋转，不做参考点平移修正：
        - `force_base = R_base_from_tcp @ force_tcp`
        - `torque_base = R_base_from_tcp @ torque_tcp`
        """
        wrench_tcp, time1 = self.get_wrench_state()
        tcp_pose_b, _ = self.get_tcp_pose_base_state()
        rot_base_from_tcp = quat2mat_wxyz(tcp_pose_b[3:])

        wrench_base = np.empty(6, dtype=float)
        wrench_base[:3] = rot_base_from_tcp @ wrench_tcp[:3]
        wrench_base[3:] = rot_base_from_tcp @ wrench_tcp[3:]
        return wrench_base, time1

    def get_wrench_base_filtered_state(self):
        """
        读取后台线程维护的低通滤波后的 base 系六维力和对应时间戳。

        与 `get_wrench_base_state()` 一样，这里只做坐标轴旋转，不做参考点平移修正。
        """
        wrench_tcp, time1 = self.get_wrench_tcp_filtered_state()
        tcp_pose_b, _ = self.get_tcp_pose_base_state()
        rot_base_from_tcp = quat2mat_wxyz(tcp_pose_b[3:])

        wrench_base = np.empty(6, dtype=float)
        wrench_base[:3] = rot_base_from_tcp @ wrench_tcp[:3]
        wrench_base[3:] = rot_base_from_tcp @ wrench_tcp[3:]
        return wrench_base, time1

    def get_gripper_state(self):
        """读取最新夹爪状态。"""
        if self.node is None:
            raise RuntimeError("Observation node is not initialized.")

        gripper_state = np.atleast_1d(
            np.asarray(self.node.get_gripper_state(), dtype=float)
        )
        return gripper_state

    def _wait_for_target_feedback(
        self,
        target_joint,
        start_time,
        timeout_sec=3.0,
        interval_sec=0.05,
        position_tolerance=0.01,
        stable_reads=2,
    ):
        """等待目标反馈到位，确认机械臂已经到达指定关节角。"""
        target_joint = np.asarray(target_joint, dtype=float)
        start_time = np.atleast_1d(np.asarray(start_time, dtype=float))
        deadline = time.time() + timeout_sec
        consecutive_matches = 0
        last_qpos, last_time = self.get_qpos_state()

        while time.time() < deadline:
            last_qpos, last_time = self.get_qpos_state()
            feedback_is_new = np.any(last_time > start_time)
            target_reached = np.allclose(
                last_qpos,
                target_joint,
                atol=position_tolerance,
            )

            if feedback_is_new and target_reached:
                consecutive_matches += 1
                if consecutive_matches >= stable_reads:
                    return last_qpos, last_time
            else:
                consecutive_matches = 0

            time.sleep(interval_sec)

        raise RuntimeError(
            "Arm feedback timeout: arm did not reach the target joint in time.\n"
            f"Target joint: {target_joint}\n"
            f"Last qpos: {last_qpos}\n"
            f"Last time: {last_time}"
        )

    def move_arm_joints(
        self,
        target_joint,
        speed=20,
        block=True,
        trajectory_connect=0,
        dof=None,
        timeout_sec=10.0,
        interval_sec=0.01,
        position_tolerance=0.05,
        stable_reads=2,
    ):
        """
        发送一次目标关节角命令。

        默认会等待反馈确认到位；若 `block=False`，则只发送命令后立即返回。
        """
        if self._commander is None:
            raise RuntimeError("Commander is not initialized.")

        target_joint = np.asarray(target_joint, dtype=float)
        if target_joint.shape != (self.arm_joint_num,):
            raise ValueError(
                "Target joint shape does not match the configured arm size. "
                f"Expected {(self.arm_joint_num,)}, got {target_joint.shape}."
            )

        _, start_time = self.get_qpos_state()
        self._commander.send_arm_joint_cmd(
            target_joint,
            speed=speed,
            block=block,
            trajectory_connect=trajectory_connect,
            dof=self.arm_joint_num if dof is None else dof,
        )

        if not block:
            return target_joint.copy(), start_time.copy()

        final_position, final_time = self._wait_for_target_feedback(
            target_joint=target_joint,
            start_time=start_time,
            timeout_sec=timeout_sec,
            interval_sec=interval_sec,
            position_tolerance=position_tolerance,
            stable_reads=stable_reads,
        )
        print(f"关节角已位于：{final_position}\n")

        return final_position, final_time

    def _wait_for_gripper_feedback(
        self,
        target_gripper_pos,
        timeout_sec=3.0,
        interval_sec=0.05,
        position_tolerance=0.01,
        stable_reads=2,
    ):
        """等待夹爪反馈到位，确认夹爪已经达到指定开合位置。"""
        target_gripper_pos = float(target_gripper_pos)
        deadline = time.time() + timeout_sec
        consecutive_matches = 0
        last_gripper_state = self.get_gripper_state()

        while time.time() < deadline:
            last_gripper_state = self.get_gripper_state()
            target_reached = np.allclose(
                last_gripper_state,
                target_gripper_pos,
                atol=position_tolerance,
            )

            if target_reached:
                consecutive_matches += 1
                if consecutive_matches >= stable_reads:
                    return last_gripper_state
            else:
                consecutive_matches = 0

            time.sleep(interval_sec)

        raise RuntimeError(
            "Gripper feedback timeout: gripper did not reach the target position in time.\n"
            f"Target gripper position: {target_gripper_pos}\n"
            f"Last gripper state: {last_gripper_state}"
        )

    def move_arm_joints_6d(
        self,
        target_joint_6d,
        speed=20,
        block=True,
        trajectory_connect=0,
        dof=None,
        timeout_sec=10.0,
        interval_sec=0.01,
        position_tolerance=0.05,
        stable_reads=2,
    ):
        """按六维关节目标控制机械臂，并将第 3 个关节固定为 0。"""
        target_joint_6d = np.asarray(target_joint_6d, dtype=float)
        if target_joint_6d.shape != (self.arm_joint_num - 1,):
            raise ValueError(
                "六维目标关节角尺寸不正确。"
                f" 期望 {(self.arm_joint_num - 1,)}, 实际为 {target_joint_6d.shape}。"
            )

        target_joint_7d = np.insert(target_joint_6d, 2, 0.0)
        final_position, final_time = self.move_arm_joints(
            target_joint=target_joint_7d,
            speed=speed,
            block=block,
            trajectory_connect=trajectory_connect,
            dof=self.arm_joint_num if dof is None else dof,
            timeout_sec=timeout_sec,
            interval_sec=interval_sec,
            position_tolerance=position_tolerance,
            stable_reads=stable_reads,
        )

        return final_position, final_time

    def move_arm_joints_canfd(
        self,
        target_joint,
        *,
        follow=True,
        expand=0.0,
        dof=None,
    ):
        """
        发送一次关节角 CANFD 透传命令。

        该接口只负责下发透传目标，不等待轨迹完成反馈。
        """
        if self._commander is None:
            raise RuntimeError("Commander is not initialized.")

        target_joint = np.asarray(target_joint, dtype=float).reshape(-1)
        expected_dof = self.arm_joint_num if dof is None else int(dof)
        if target_joint.shape != (expected_dof,):
            raise ValueError(
                "CANFD target joint shape does not match the configured arm size. "
                f"Expected {(expected_dof,)}, got {target_joint.shape}."
            )

        _, start_time = self.get_qpos_state()
        self._commander.send_arm_joint_canfd_cmd(
            target_joint,
            follow=bool(follow),
            expand=float(expand),
            dof=expected_dof,
        )
        return target_joint.copy(), start_time.copy()

    def move_arm_joints_canfd_6d(
        self,
        target_joint_6d,
        *,
        follow=True,
        expand=0.0,
        dof=None,
    ):
        """
        按项目当前 6D 关节约定发送一次 CANFD 透传命令。

        当前约定与 `move_arm_joints_6d()` 一致：
        - 输入为 6 维关节目标
        - 内部会在第 3 个关节位置插入固定值 `0.0`
        - 最终下发为当前机械臂使用的 7 维关节序列
        """
        target_joint_6d = np.asarray(target_joint_6d, dtype=float)
        if target_joint_6d.shape != (self.arm_joint_num - 1,):
            raise ValueError(
                "六维 CANFD 目标关节角尺寸不正确。"
                f" 期望 {(self.arm_joint_num - 1,)}, 实际为 {target_joint_6d.shape}。"
            )

        target_joint_7d = np.insert(target_joint_6d, 2, 0.0)
        return self.move_arm_joints_canfd(
            target_joint=target_joint_7d,
            follow=follow,
            expand=expand,
            dof=self.arm_joint_num if dof is None else int(dof),
        )

    def move_gripper(
        self,
        target_gripper_pos,
        block=False,
        timeout_sec=5.0,
        interval_sec=0.05,
        position_tolerance=0.01,
        stable_reads=2,
    ):
        """
        发送一次夹爪目标位置命令。

        默认采用开环控制，只发送命令而不等待反馈；
        若需要闭环等待夹爪到位，可显式传入 `block=True`。
        """
        if self._commander is None:
            raise RuntimeError("Commander is not initialized.")

        target_gripper_pos = float(target_gripper_pos)
        self._commander.send_gripper_cmd(target_gripper_pos)

        if not block:
            return None

        final_gripper_state = self._wait_for_gripper_feedback(
            target_gripper_pos=target_gripper_pos,
            timeout_sec=timeout_sec,
            interval_sec=interval_sec,
            position_tolerance=position_tolerance,
            stable_reads=stable_reads,
        )
        print(f"夹爪已位于：{final_gripper_state}\n")
        return final_gripper_state

    def close(self):
        """关闭执行器、后台线程以及 ROS 节点资源。"""
        self._wrench_filter_stop_event.set()

        if self.wrench_filter_thread is not None and self.wrench_filter_thread.is_alive():
            self.wrench_filter_thread.join(timeout=1.0)
            self.wrench_filter_thread = None

        if self.executor is not None:
            self.executor.shutdown()
            self.executor = None

        if self.spin_thread is not None and self.spin_thread.is_alive():
            self.spin_thread.join(timeout=1.0)
            self.spin_thread = None

        if self.node is not None:
            self.node.destroy_node()
            self.node = None

        if self._commander is not None:
            self._commander.destroy_node()
            self._commander = None
