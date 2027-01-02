"""微型四足机器人 Albert 的 PPO 步态推理控制器。

状态空间（24 维）：
    - 8 个关节当前角度 qpos[7:15]
    - 8 个关节当前角速度 qvel[6:14]
    - 8 维增量缓冲状态 delta

动作空间（8 维）：
    - 网络经 tanh 输出归一化的二阶增量 ddelta in [-1, 1]
    - 按步长累积到一阶增量缓冲：delta = clip(delta + ddelta * MAX_DDELTA, -DELTA_LIMIT, DELTA_LIMIT)
    - 再累积到关节目标位置：ctrl = clip(ctrl + delta, JOINT_LO, JOINT_HI)

上游模型与训练算法参考：thinking0things/AlbertPro（MIT License）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn

STATE_DIM = 24
ACTION_DIM = 8
HIDDEN_DIM = 64

SUBSTEPS = 5
SETTLE_TIME = 0.3
INIT_BASE_Z = 0.10

HIP_INIT = 0.90
KNEE_INIT = -1.40
DELTA_HIP = 0.50
DELTA_KNEE = 0.30

MAX_DDELTA = 0.02
DELTA_LIMIT = 0.05

FALL_Z_THRESHOLD = 0.03
FALL_PITCH_DEG = 45.0

JOINT_NAMES = (
    "FL_hip",
    "FL_knee",
    "FR_hip",
    "FR_knee",
    "RL_hip",
    "RL_knee",
    "RR_hip",
    "RR_knee",
)

INIT_POSE = np.array([HIP_INIT, KNEE_INIT] * 4, dtype=np.float32)
JOINT_LO = np.array([HIP_INIT - DELTA_HIP, KNEE_INIT - DELTA_KNEE] * 4, dtype=np.float32)
JOINT_HI = np.array([HIP_INIT + DELTA_HIP, KNEE_INIT + DELTA_KNEE] * 4, dtype=np.float32)


@dataclass(frozen=True)
class TelemetryRow:
    """单控制步（100 Hz）的遥测快照。"""

    time_s: float
    pos_x: float
    pos_y: float
    pos_z: float
    vel_x: float
    vel_y: float
    vel_z: float
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    delta_l2: float
    fallen: int

    def as_list(self) -> list[float]:
        return [
            round(self.time_s, 4),
            round(self.pos_x, 5),
            round(self.pos_y, 5),
            round(self.pos_z, 5),
            round(self.vel_x, 5),
            round(self.vel_y, 5),
            round(self.vel_z, 5),
            round(self.roll_deg, 3),
            round(self.pitch_deg, 3),
            round(self.yaw_deg, 3),
            round(self.delta_l2, 5),
            self.fallen,
        ]


def quat_to_euler_rad(quat: np.ndarray) -> tuple[float, float, float]:
    """将 MuJoCo 四元数 [w, x, y, z] 转换为 ZYX 欧拉角 (roll, pitch, yaw)（弧度）。"""
    qw, qx, qy, qz = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return roll, pitch, yaw


def quat_to_euler_deg(quat: np.ndarray) -> tuple[float, float, float]:
    """将 MuJoCo 四元数 [w, x, y, z] 转换为欧拉角（角度）。"""
    roll, pitch, yaw = quat_to_euler_rad(quat)
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def check_fallen(data: mujoco.MjData) -> bool:
    """判定机器人是否失稳跌倒（与训练终止条件一致：z < 0.03 m 或 |pitch| > 45 deg）。"""
    _, pitch_deg, _ = quat_to_euler_deg(data.qpos[3:7])
    return float(data.qpos[2]) < FALL_Z_THRESHOLD or abs(pitch_deg) > FALL_PITCH_DEG


class ActorCritic(nn.Module):
    """与 AlbertPro 预训练权重结构一致的轻量化 PPO 策略网络。"""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        hidden_dim: int = HIDDEN_DIM,
    ) -> None:
        super().__init__()
        self.pi = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.vf = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def deterministic_action(self, state: torch.Tensor) -> torch.Tensor:
        """推理期关闭随机采样，直接返回 tanh 均值动作。"""
        return torch.tanh(self.pi(state))


def load_policy(weight_path: Path) -> ActorCritic:
    """在 CPU 上安全加载预训练 PPO 策略权重。"""
    if not weight_path.is_file():
        raise FileNotFoundError(f"未找到预训练策略权重文件：{weight_path}")

    checkpoint = torch.load(str(weight_path), map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict):
        if "ac" in checkpoint and isinstance(checkpoint["ac"], dict):
            state_dict = checkpoint["ac"]
        elif "best_w" in checkpoint and isinstance(checkpoint["best_w"], dict):
            state_dict = checkpoint["best_w"]
        elif "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], dict):
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        raise ValueError(f"不支持的权重文件格式：{weight_path}")

    policy = ActorCritic()
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy


class QuadrupedPPOController:
    """封装状态构造、100 Hz 策略推理与 500 Hz MuJoCo 步进的控制器。"""

    def __init__(self, weight_path: Path, substeps: int = SUBSTEPS) -> None:
        if substeps <= 0:
            raise ValueError("substeps 必须为正整数")
        self.weight_path = weight_path
        self.substeps = substeps
        self.policy = load_policy(weight_path)
        self.ctrl = INIT_POSE.copy()
        self.delta = np.zeros(ACTION_DIM, dtype=np.float32)
        self.last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self.x0 = 0.0
        self.y0 = 0.0

    def reset(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """重置仿真至站立初姿并静置 SETTLE_TIME 秒，消除落地瞬态。"""
        mujoco.mj_resetData(model, data)
        data.qpos[7:15] = INIT_POSE
        data.qpos[2] = INIT_BASE_Z
        mujoco.mj_forward(model, data)

        settle_steps = max(1, int(round(SETTLE_TIME / model.opt.timestep)))
        for _ in range(settle_steps):
            data.ctrl[:] = INIT_POSE
            mujoco.mj_step(model, data)

        self.ctrl = INIT_POSE.copy()
        self.delta = np.zeros(ACTION_DIM, dtype=np.float32)
        self.last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self.x0 = float(data.qpos[0])
        self.y0 = float(data.qpos[1])

    def build_observation(self, data: mujoco.MjData) -> np.ndarray:
        """拼接 24 维策略输入：关节角(8) + 关节角速度(8) + 增量缓冲(8)。"""
        return np.concatenate(
            [
                data.qpos[7:15].astype(np.float32),
                data.qvel[6:14].astype(np.float32),
                self.delta.astype(np.float32),
            ]
        )

    def compute_next_ctrl(self, data: mujoco.MjData) -> np.ndarray:
        """执行一次确定性 PPO 推理，经二阶增量积分得到下一控制步目标关节角。"""
        obs = self.build_observation(data)
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs).unsqueeze(0)
            action = self.policy.deterministic_action(obs_tensor).squeeze(0).numpy()

        self.last_action = action.astype(np.float32, copy=False)
        self.delta = np.clip(self.delta + self.last_action * MAX_DDELTA, -DELTA_LIMIT, DELTA_LIMIT)
        self.ctrl = np.clip(self.ctrl + self.delta, JOINT_LO, JOINT_HI)
        return self.ctrl

    def step(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        """执行 1 个策略控制步（100 Hz）与 substeps 个物理步（500 Hz），返回是否跌倒。"""
        target_ctrl = self.compute_next_ctrl(data)
        data.ctrl[:] = target_ctrl
        for _ in range(self.substeps):
            mujoco.mj_step(model, data)
        return check_fallen(data)

    def collect_telemetry(self, sim_time: float, data: mujoco.MjData, fallen: bool) -> TelemetryRow:
        """采集当前时刻的机身位姿、速度、姿态角与增量缓冲范数。"""
        roll_deg, pitch_deg, yaw_deg = quat_to_euler_deg(data.qpos[3:7])
        return TelemetryRow(
            time_s=sim_time,
            pos_x=float(data.qpos[0]),
            pos_y=float(data.qpos[1]),
            pos_z=float(data.qpos[2]),
            vel_x=float(data.qvel[0]),
            vel_y=float(data.qvel[1]),
            vel_z=float(data.qvel[2]),
            roll_deg=roll_deg,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            delta_l2=float(np.linalg.norm(self.delta)),
            fallen=1 if fallen else 0,
        )
