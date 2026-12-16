"""Webots Supervisor controller for TopoBelief DAT-inspired active tracking.

Attach this controller to `DEF TRACKER_UAV` (`supervisor TRUE`) in
`sim/webots/worlds/topobelief_dat_urban.wbt`. It opens a TCP server on
127.0.0.1:5556 (configurable via `WEBOTS_DAT_PORT` env var) and serves:
  - `reset`: Regenerates obstacle geometry (`boxes`, `cylinders`) inside
    `DEF DYNAMIC_OBSTACLES`, resets UAV, target, and DAT distractors, and
    returns synchronized RGB + RangeFinder Depth + 6-DoF state.
  - `step`: Advances tracker UAV pose, target trajectory, and weaving DAT
    distractor agents, steps Webots physics, checks collision, and streams
    back RGB-D frames + kinematics.

Webots DAT 城市环境 Supervisor TCP 服务端控制器（端口 5556），驱动无人机/目标/干扰物并回传观测。
"""

from __future__ import annotations

import json
import math
import os
import socket
import struct
from typing import Any, Dict, List, Tuple

import numpy as np

try:
    from controller import Supervisor  # type: ignore
except ImportError as exc:
    raise RuntimeError(
        "This script must be executed inside Webots as a Supervisor controller "
        "(controller module not found)."
    ) from exc


def _recv_exact(conn: socket.socket, nbytes: int) -> bytes:
    """Execute `_recv_exact`.

    中文说明：
    - 作用：实现 `_recv_exact` 功能逻辑。
    - 输入：`conn` (socket.socket)、`nbytes` (int)。
    - 输出：`bytes` 类型结果。
    - 计算方法：通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
    """
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = conn.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("Client disconnected.")
        buf.extend(chunk)
    return bytes(buf)


def _recv_json(conn: socket.socket) -> Dict[str, Any]:
    """Execute `_recv_json`.

    中文说明：
    - 作用：实现 `_recv_json` 功能逻辑。
    - 输入：`conn` (socket.socket)。
    - 输出：`Dict[str, Any]` 类型结果。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
    """
    hdr_len = struct.unpack("!I", _recv_exact(conn, 4))[0]
    return json.loads(_recv_exact(conn, hdr_len).decode("utf-8"))


def _send_frame(
    conn: socket.socket,
    header: Dict[str, Any],
    rgb_bytes: bytes,
    depth_bytes: bytes,
) -> None:
    """Execute `_send_frame`.

    中文说明：
    - 作用：实现 `_send_frame` 功能逻辑。
    - 输入：`conn` (socket.socket)、`header` (Dict[str, Any])、`rgb_bytes` (bytes)、`depth_bytes` (bytes)。
    - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
    - 计算方法：在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样；通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
    """
    header["rgb_bytes"] = len(rgb_bytes)
    header["depth_bytes"] = len(depth_bytes)
    raw_hdr = json.dumps(header).encode("utf-8")
    conn.sendall(struct.pack("!I", len(raw_hdr)) + raw_hdr + rgb_bytes + depth_bytes)


def _build_T_WC(pos: np.ndarray, yaw: float) -> np.ndarray:
    """Construct 4x4 T_WC in ENU with OpenCV optical axes (+Z forward, +X right, +Y down).

    中文说明：
    - 作用：实现 `_build_T_WC` 功能逻辑。
    - 输入：`pos` (np.ndarray)、`yaw` (float)。
    - 输出：`np.ndarray` 类型结果。
    - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
    """
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float32)
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0], dtype=np.float32)
    down = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    T = np.eye(4, dtype=np.float32)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = fwd
    T[:3, 3] = pos
    return T


class TopoBeliefDATSupervisor:
    """TopoBeliefDATSupervisor implementation.

    中文说明：
    - 作用：`TopoBeliefDATSupervisor` 核心模块类，负责封装对应子系统的状态管理与计算接口。
    - 核心方法：`_rebuild_obstacles`、`_update_distractors`、`_check_collision`、`_capture_rgb_depth`、`_step_sim`、`serve_forever`。
    """
    def __init__(self, host: str = "127.0.0.1", port: int = 5556) -> None:
        self.supervisor = Supervisor()
        self.timestep = int(self.supervisor.getBasicTimeStep())

        self.camera = self.supervisor.getDevice("front_rgb_camera")
        self.camera.enable(self.timestep)
        self.rangefinder = self.supervisor.getDevice("front_depth_camera")
        self.rangefinder.enable(self.timestep)

        self.uav_node = self.supervisor.getSelf()
        self.uav_trans = self.uav_node.getField("translation")
        self.uav_rot = self.uav_node.getField("rotation")

        self.tgt_node = self.supervisor.getFromDef("TARGET_AGENT")
        self.tgt_trans = self.tgt_node.getField("translation") if self.tgt_node else None

        self.distractor_fields = []
        for i in range(4):
            node = self.supervisor.getFromDef(f"DISTRACTOR_{i}")
            if node is not None:
                self.distractor_fields.append(node.getField("translation"))

        self.obs_group = self.supervisor.getFromDef("DYNAMIC_OBSTACLES")
        self.obs_children = self.obs_group.getField("children") if self.obs_group else None

        self.boxes: List[List[float]] = []
        self.cylinders: List[List[float]] = []
        self.prev_obs_pos = np.array([0.0, 0.0, 2.0], dtype=np.float32)
        self.prev_tgt_pos = np.array([3.5, 0.0, 0.85], dtype=np.float32)
        self.obs_yaw = 0.0
        self.sim_time = 0.0
        self.seed = 0

        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((host, port))
        self.server.listen(1)
        print(f"[Webots DAT Supervisor] Listening on {host}:{port} (timestep={self.timestep}ms)")

    def _rebuild_obstacles(self, boxes: List[List[float]], cylinders: List[List[float]]) -> None:
        """Execute `_rebuild_obstacles`.

        中文说明：
        - 作用：实现 `TopoBeliefDATSupervisor._rebuild_obstacles` 功能逻辑。
        - 输入：`boxes` (List[List[float]])、`cylinders` (List[List[float]])。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；在 [0, 1] 时间区间上对耦合流速度场执行 OT-CFM 数值积分/插值采样。
        """
        self.boxes = boxes
        self.cylinders = cylinders
        if self.obs_children is None:
            return
        while self.obs_children.getCount() > 0:
            self.obs_children.removeMF(0)

        for idx, b in enumerate(boxes):
            cx, cy, cz, hx, hy, hz = [float(v) for v in b[:6]]
            vrml = (
                f'Solid {{ translation {cx:.3f} {cy:.3f} {cz:.3f} name "obs_box_{idx}" '
                f'children [ Shape {{ appearance PBRAppearance {{ baseColor 0.50 0.54 0.60 roughness 0.8 }} '
                f'geometry Box {{ size {2*hx:.3f} {2*hy:.3f} {2*hz:.3f} }} }} ] '
                f'boundingObject Box {{ size {2*hx:.3f} {2*hy:.3f} {2*hz:.3f} }} }}'
            )
            self.obs_children.importMFNodeFromString(-1, vrml)

        for idx, c in enumerate(cylinders):
            cx, cy, cz, rad, hh = [float(v) for v in c]
            vrml = (
                f'Solid {{ translation {cx:.3f} {cy:.3f} {cz:.3f} name "obs_cyl_{idx}" '
                f'children [ Shape {{ appearance PBRAppearance {{ baseColor 0.42 0.48 0.44 roughness 0.8 }} '
                f'geometry Cylinder {{ radius {rad:.3f} height {2*hh:.3f} }} }} ] '
                f'boundingObject Cylinder {{ radius {rad:.3f} height {2*hh:.3f} }} }}'
            )
            self.obs_children.importMFNodeFromString(-1, vrml)

    def _update_distractors(self, tgt_pos: np.ndarray) -> List[List[float]]:
        """Execute `_update_distractors`.

        中文说明：
        - 作用：实现 `TopoBeliefDATSupervisor._update_distractors` 功能逻辑。
        - 输入：`tgt_pos` (np.ndarray)。
        - 输出：`List[List[float]]` 类型结果。
        - 计算方法：完成 AirSim NED 与 TopoBelief ENU 坐标系转换并同步仿真器观测/控制指令。
        """
        out: List[List[float]] = []
        for idx, field in enumerate(self.distractor_fields):
            phase = 0.7 * idx + 0.13 * self.seed
            pos = [
                float(tgt_pos[0] + 1.2 * math.cos(0.45 * self.sim_time + phase)),
                float(tgt_pos[1] + 2.0 * math.sin(0.65 * self.sim_time + phase)),
                0.85,
            ]
            field.setSFVec3f(pos)
            out.append(pos)
        return out

    def _check_collision(self, p_obs: np.ndarray, radius: float = 0.35) -> bool:
        """Execute `_check_collision`.

        中文说明：
        - 作用：实现 `TopoBeliefDATSupervisor._check_collision` 功能逻辑。
        - 输入：`p_obs` (np.ndarray)、`radius` (float)。
        - 输出：`bool` 类型结果。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离。
        """
        for b in self.boxes:
            c = np.array(b[:3], dtype=np.float32)
            he = np.array(b[3:6], dtype=np.float32)
            q = np.abs(p_obs - c) - he
            sdf = float(np.linalg.norm(np.maximum(q, 0.0)) + min(float(np.max(q)), 0.0))
            if sdf < radius:
                return True
        for cyl in self.cylinders:
            c = np.array(cyl[:3], dtype=np.float32)
            d_xy = float(np.linalg.norm(p_obs[:2] - c[:2]) - cyl[3])
            d_z = float(abs(p_obs[2] - c[2]) - cyl[4])
            sdf = float(math.hypot(max(d_xy, 0.0), max(d_z, 0.0)) + min(max(d_xy, d_z), 0.0))
            if sdf < radius:
                return True
        return False

    def _capture_rgb_depth(self) -> Tuple[bytes, bytes, int, int]:
        """Execute `_capture_rgb_depth`.

        中文说明：
        - 作用：实现 `TopoBeliefDATSupervisor._capture_rgb_depth` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：`Tuple[bytes, bytes, int, int]` 类型结果。
        - 计算方法：按输入参数执行对应的张量变换、状态更新或配置封装。
        """
        w = self.camera.getWidth()
        h = self.camera.getHeight()
        bgra = np.frombuffer(self.camera.getImage(), dtype=np.uint8).reshape(h, w, 4)
        rgb = np.ascontiguousarray(bgra[:, :, [2, 1, 0]])  # BGRA -> RGB

        depth_list = self.rangefinder.getRangeImage()
        depth = np.asarray(depth_list, dtype=np.float32).reshape(h, w)
        depth = np.clip(np.nan_to_num(depth, nan=20.0, posinf=20.0), 0.0, 20.0)
        return rgb.tobytes(), np.ascontiguousarray(depth).tobytes(), h, w

    def _step_sim(self, dt: float) -> None:
        """Execute `_step_sim`.

        中文说明：
        - 作用：实现 `TopoBeliefDATSupervisor._step_sim` 功能逻辑。
        - 输入：`dt` (float)。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：遍历输入序列/场景批次并逐步累积计算结果。
        """
        n_sub = max(1, int(round(dt * 1000.0 / max(self.timestep, 1))))
        for _ in range(n_sub):
            if self.supervisor.step(self.timestep) == -1:
                raise SystemExit(0)
        self.sim_time += n_sub * (self.timestep / 1000.0)

    def serve_forever(self) -> None:
        """Execute `serve_forever`.

        中文说明：
        - 作用：实现 `TopoBeliefDATSupervisor.serve_forever` 功能逻辑。
        - 输入：无额外输入参数（仅使用实例内部状态或默认配置）。
        - 输出：无返回值（原地更新状态、写入文件或完成断言校验）。
        - 计算方法：基于解析式长方体/圆柱体 SDF 计算点或曲线到障碍物的最小有符号安全距离；通过本地 TCP 协议与 Webots Supervisor 交互同步观测、奖励及动作指令。
        """
        while self.supervisor.step(self.timestep) != -1:
            self.server.settimeout(0.05)
            try:
                conn, addr = self.server.accept()
            except socket.timeout:
                continue
            print(f"[Webots DAT Supervisor] Client connected from {addr}")
            conn.settimeout(30.0)
            try:
                while True:
                    msg = _recv_json(conn)
                    cmd = msg.get("cmd", "")
                    if cmd == "close":
                        break
                    elif cmd == "reset":
                        self.seed = int(msg.get("seed", 0))
                        self.sim_time = 0.0
                        self._rebuild_obstacles(msg.get("boxes", []), msg.get("cylinders", []))
                        p_obs = np.asarray(msg["observer_init"], dtype=np.float32)
                        p_tgt = np.asarray(msg["target_init"], dtype=np.float32)
                        rel = p_tgt - p_obs
                        self.obs_yaw = math.atan2(float(rel[1]), float(rel[0]))
                        self.uav_trans.setSFVec3f(p_obs.tolist())
                        self.uav_rot.setSFRotation([0.0, 0.0, 1.0, self.obs_yaw])
                        if self.tgt_trans is not None:
                            self.tgt_trans.setSFVec3f([float(p_tgt[0]), float(p_tgt[1]), float(p_tgt[2])])
                        distractors = self._update_distractors(p_tgt)
                        self._step_sim(float(msg.get("dt", 0.04)))
                        rgb_b, depth_b, h, w = self._capture_rgb_depth()
                        self.prev_obs_pos = p_obs.copy()
                        self.prev_tgt_pos = p_tgt.copy()
                        _send_frame(
                            conn,
                            {
                                "img_height": h,
                                "img_width": w,
                                "obs_pos": p_obs.tolist(),
                                "obs_vel": [0.0, 0.0, 0.0],
                                "obs_yaw": self.obs_yaw,
                                "tgt_pos": p_tgt.tolist(),
                                "tgt_vel": [0.0, 0.0, 0.0],
                                "distractors": distractors,
                                "T_WC": _build_T_WC(p_obs, self.obs_yaw).tolist(),
                                "boxes": self.boxes,
                                "cylinders": self.cylinders,
                                "collided": False,
                            },
                            rgb_b,
                            depth_b,
                        )
                    elif cmd == "step":
                        dt = float(msg.get("dt", 0.08))
                        p_obs = np.asarray(msg["obs_next_pos"], dtype=np.float32)
                        self.obs_yaw = float(msg.get("obs_yaw", self.obs_yaw))
                        p_tgt = np.asarray(msg["target_pos"], dtype=np.float32)
                        v_tgt = np.asarray(msg.get("target_vel", [0.0, 0.0, 0.0]), dtype=np.float32)

                        self.uav_trans.setSFVec3f(p_obs.tolist())
                        self.uav_rot.setSFRotation([0.0, 0.0, 1.0, self.obs_yaw])
                        if self.tgt_trans is not None:
                            self.tgt_trans.setSFVec3f([float(p_tgt[0]), float(p_tgt[1]), float(p_tgt[2])])
                        distractors = self._update_distractors(p_tgt)
                        self._step_sim(dt)

                        v_obs = (p_obs - self.prev_obs_pos) / max(dt, 1e-3)
                        self.prev_obs_pos = p_obs.copy()
                        self.prev_tgt_pos = p_tgt.copy()
                        rgb_b, depth_b, h, w = self._capture_rgb_depth()
                        collided = self._check_collision(p_obs)
                        _send_frame(
                            conn,
                            {
                                "img_height": h,
                                "img_width": w,
                                "obs_pos": p_obs.tolist(),
                                "obs_vel": v_obs.tolist(),
                                "obs_yaw": self.obs_yaw,
                                "tgt_pos": p_tgt.tolist(),
                                "tgt_vel": v_tgt.tolist(),
                                "distractors": distractors,
                                "T_WC": _build_T_WC(p_obs, self.obs_yaw).tolist(),
                                "collided": collided,
                            },
                            rgb_b,
                            depth_b,
                        )
            except Exception as exc:
                print(f"[Webots DAT Supervisor] Session ended: {exc}")
            finally:
                conn.close()


if __name__ == "__main__":
    port_env = int(os.environ.get("WEBOTS_DAT_PORT", "5556"))
    TopoBeliefDATSupervisor(host="127.0.0.1", port=port_env).serve_forever()
