"""宇树 G1 12-DoF 强化学习双足行走控制器。

复现自 unitreerobotics/unitree_rl_gym/deploy/deploy_mujoco/deploy_mujoco.py，
使用 50 Hz 周期运行的 TorchScript 策略网络输出关节目标位置增量，
并结合 500 Hz 底层 PD 力矩控制器驱动 MuJoCo 物理模型。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml


def get_gravity_orientation(quaternion: np.ndarray) -> np.ndarray:
    """根据机身四元数 [w, x, y, z] 计算重力方向在机体系下的投影向量。"""
    qw, qx, qy, qz = quaternion[0], quaternion[1], quaternion[2], quaternion[3]

    gravity_orientation = np.zeros(3, dtype=np.float32)
    gravity_orientation[0] = 2.0 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2.0 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1.0 - 2.0 * (qw * qw + qz * qz)
    return gravity_orientation


def quaternion_to_euler_deg(quaternion: np.ndarray) -> tuple[float, float, float]:
    """将四元数 [w, x, y, z] 转换为欧拉角 (roll, pitch, yaw)，单位为度。"""
    w, x, y, z = float(quaternion[0]), float(quaternion[1]), float(quaternion[2]), float(quaternion[3])

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return float(np.degrees(roll)), float(np.degrees(pitch)), float(np.degrees(yaw))


def pd_control(
    target_q: np.ndarray,
    q: np.ndarray,
    kp: np.ndarray,
    target_dq: np.ndarray,
    dq: np.ndarray,
    kd: np.ndarray,
) -> np.ndarray:
    """位置-速度 PD 力矩控制律。"""
    return (target_q - q) * kp + (target_dq - dq) * kd


class G1LocomotionController:
    """封装 G1 配置加载、47 维观测构建、策略推理与 PD 力矩计算。"""

    def __init__(
        self,
        config_path: Path,
        module_dir: Path,
        cmd_override: tuple[float | None, float | None, float | None] = (None, None, None),
    ) -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.module_dir = module_dir
        self.policy_path = self._resolve_path(cfg["policy_path"])
        self.xml_path = self._resolve_path(cfg["xml_path"])

        self.simulation_duration = float(cfg["simulation_duration"])
        self.simulation_dt = float(cfg["simulation_dt"])
        self.control_decimation = int(cfg["control_decimation"])
        self.gait_period = float(cfg.get("gait_period", 0.8))

        self.kps = np.array(cfg["kps"], dtype=np.float32)
        self.kds = np.array(cfg["kds"], dtype=np.float32)
        self.zero_dq = np.zeros_like(self.kds)
        self.default_angles = np.array(cfg["default_angles"], dtype=np.float32)

        self.ang_vel_scale = float(cfg["ang_vel_scale"])
        self.dof_pos_scale = float(cfg["dof_pos_scale"])
        self.dof_vel_scale = float(cfg["dof_vel_scale"])
        self.action_scale = float(cfg["action_scale"])
        self.cmd_scale = np.array(cfg["cmd_scale"], dtype=np.float32)

        self.num_actions = int(cfg["num_actions"])
        self.num_obs = int(cfg["num_obs"])

        cmd = np.array(cfg["cmd_init"], dtype=np.float32)
        for idx, val in enumerate(cmd_override):
            if val is not None:
                cmd[idx] = float(val)
        self.cmd = cmd

        # 加载预训练 TorchScript 策略网络（纯 CPU 推理，跨平台稳定且低延迟）
        self.policy = torch.jit.load(str(self.policy_path), map_location="cpu")
        self.policy.eval()

        # 内部状态
        self.action = np.zeros(self.num_actions, dtype=np.float32)
        self.target_dof_pos = self.default_angles.copy()
        self.obs = np.zeros(self.num_obs, dtype=np.float32)
        self.counter = 0

    def _resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (self.module_dir / p).resolve()

    def compute_torque(self, qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
        """按 500 Hz 调用，输出 12 个腿部关节的 PD 目标力矩。"""
        return pd_control(
            self.target_dof_pos,
            qpos[7:],
            self.kps,
            self.zero_dq,
            qvel[6:],
            self.kds,
        )

    def post_step(self, qpos: np.ndarray, qvel: np.ndarray) -> bool:
        """物理步进后更新计数，并在达到降采样间隔时（50 Hz）运行策略推理。

        返回值表示本次调用是否执行了策略推理。
        """
        self.counter += 1
        if self.counter % self.control_decimation != 0:
            return False

        n = self.num_actions
        qj = (qpos[7:] - self.default_angles) * self.dof_pos_scale
        dqj = qvel[6:] * self.dof_vel_scale
        quat = qpos[3:7]
        omega = qvel[3:6] * self.ang_vel_scale
        gravity_orientation = get_gravity_orientation(quat)

        sim_time = self.counter * self.simulation_dt
        phase = (sim_time % self.gait_period) / self.gait_period
        sin_phase = np.sin(2.0 * np.pi * phase)
        cos_phase = np.cos(2.0 * np.pi * phase)

        self.obs[:3] = omega
        self.obs[3:6] = gravity_orientation
        self.obs[6:9] = self.cmd * self.cmd_scale
        self.obs[9 : 9 + n] = qj
        self.obs[9 + n : 9 + 2 * n] = dqj
        self.obs[9 + 2 * n : 9 + 3 * n] = self.action
        self.obs[9 + 3 * n : 9 + 3 * n + 2] = np.array([sin_phase, cos_phase], dtype=np.float32)

        obs_tensor = torch.from_numpy(self.obs).unsqueeze(0)
        with torch.no_grad():
            self.action = self.policy(obs_tensor).detach().numpy().squeeze()

        self.target_dof_pos = self.action * self.action_scale + self.default_angles
        return True
