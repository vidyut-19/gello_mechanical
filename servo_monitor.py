#!/usr/bin/env python3
"""Live GELLO servo bus monitor with MuJoCo UR5e forward kinematics.

Uses first-party gello config/constants from apps/echelon-workcell/gello
and the MuJoCo UR5e model from robot-research for SE(3) end-effector pose.
Raw serial for macOS FTDI compatibility.

Run with: robot-research/.venv/bin/python servo_monitor.py
"""

from __future__ import annotations

import sys
import os
import time
import struct
import signal
from dataclasses import dataclass
from math import pi, atan2, asin

import serial
import numpy as np
import mujoco

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "distillery", "main", "apps", "echelon-workcell"))

from gello.config import GelloConfig, GripperConfig
from gello.driver import (
    ADDR_PRESENT_POSITION,
    ADDR_TORQUE_ENABLE,
    LEN_PRESENT_POSITION,
    TICKS_PER_REV,
)
from gello.config import UR5E_LEFT

ADDR_PRESENT_VOLTAGE = 144
LEN_PRESENT_VOLTAGE = 2
ADDR_PRESENT_TEMP = 146
LEN_PRESENT_TEMP = 1

LOCAL_CONFIG = GelloConfig(
    joint_ids=(1, 2, 3, 4, 5, 6),
    joint_offsets=(2 * pi, 5 * pi / 2, pi, pi / 2, pi, 5 * pi / 2),
    joint_signs=(1, 1, 1, -1, 1, 1),
    gripper=GripperConfig(servo_id=7),
    port="/dev/cu.usbserial-FTBEQDN2",
    baudrate=57600,
)

ALL_IDS = list(LOCAL_CONFIG.joint_ids)
if LOCAL_CONFIG.gripper is not None:
    ALL_IDS.append(LOCAL_CONFIG.gripper.servo_id)
ALL_IDS = tuple(ALL_IDS)

LABELS = {1: "J1 base", 2: "J2 shoulder", 3: "J3 elbow", 4: "J4 wrist1", 5: "J5 wrist2", 6: "J6 wrist3", 7: "Gripper"}
POLL_HZ = 10
INTER_PKT_MS = 8
SLOW_READ_INTERVAL = 10

UR5E_XML = os.path.join(
    os.path.dirname(__file__), "..", "robot-research", "mujoco",
    "mujoco_menagerie", "universal_robots_ur5e", "ur5e.xml",
)

# ---------- MuJoCo FK ----------

class UR5eFK:
    def __init__(self, xml_path: str):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.ee_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "wrist_3_link"
        )
        self.qpos_ids = np.array([
            self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            ]
            for n in [
                "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
            ]
        ])

    def forward(self, joint_angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qpos_ids] = joint_angles[:6]
        mujoco.mj_forward(self.model, self.data)
        pos = self.data.xpos[self.ee_body_id].copy()
        quat = self.data.xquat[self.ee_body_id].copy()
        return pos, quat


def quat_to_rpy(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    roll = atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sinp = 2 * (w * y - z * x)
    pitch = asin(np.clip(sinp, -1, 1))
    yaw = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.degrees(np.array([roll, pitch, yaw]))


# ---------- Protocol 2.0 CRC ----------

CRC_TABLE = [
    0x0000,0x8005,0x800F,0x000A,0x801B,0x001E,0x0014,0x8011,
    0x8033,0x0036,0x003C,0x8039,0x0028,0x802D,0x8027,0x0022,
    0x8063,0x0066,0x006C,0x8069,0x0078,0x807D,0x8077,0x0072,
    0x0050,0x8055,0x805F,0x005A,0x804B,0x004E,0x0044,0x8041,
    0x80C3,0x00C6,0x00CC,0x80C9,0x00D8,0x80DD,0x80D7,0x00D2,
    0x00F0,0x80F5,0x80FF,0x00FA,0x80EB,0x00EE,0x00E4,0x80E1,
    0x00A0,0x80A5,0x80AF,0x00AA,0x80BB,0x00BE,0x00B4,0x80B1,
    0x8093,0x0096,0x009C,0x8099,0x0088,0x808D,0x8087,0x0082,
    0x8183,0x0186,0x018C,0x8189,0x0198,0x819D,0x8197,0x0192,
    0x01B0,0x81B5,0x81BF,0x01BA,0x81AB,0x01AE,0x01A4,0x81A1,
    0x01E0,0x81E5,0x81EF,0x01EA,0x81FB,0x01FE,0x01F4,0x81F1,
    0x81D3,0x01D6,0x01DC,0x81D9,0x01C8,0x81CD,0x81C7,0x01C2,
    0x0140,0x8145,0x814F,0x014A,0x815B,0x015E,0x0154,0x8151,
    0x8173,0x0176,0x017C,0x8179,0x0168,0x816D,0x8167,0x0162,
    0x8123,0x0126,0x012C,0x8129,0x0138,0x813D,0x8137,0x0132,
    0x0110,0x8115,0x811F,0x011A,0x810B,0x010E,0x0104,0x8101,
    0x8303,0x0306,0x030C,0x8309,0x0318,0x831D,0x8317,0x0312,
    0x0330,0x8335,0x833F,0x033A,0x832B,0x032E,0x0324,0x8321,
    0x0360,0x8365,0x836F,0x036A,0x837B,0x037E,0x0374,0x8371,
    0x8353,0x0356,0x035C,0x8359,0x0348,0x834D,0x8347,0x0342,
    0x03C0,0x83C5,0x83CF,0x03CA,0x83DB,0x03DE,0x03D4,0x83D1,
    0x83F3,0x03F6,0x03FC,0x83F9,0x03E8,0x83ED,0x83E7,0x03E2,
    0x83A3,0x03A6,0x03AC,0x83A9,0x03B8,0x83BD,0x83B7,0x03B2,
    0x0390,0x8395,0x839F,0x039A,0x838B,0x038E,0x0384,0x8381,
    0x0280,0x8285,0x828F,0x028A,0x829B,0x029E,0x0294,0x8291,
    0x82B3,0x02B6,0x02BC,0x82B9,0x02A8,0x82AD,0x82A7,0x02A2,
    0x82E3,0x02E6,0x02EC,0x82E9,0x02F8,0x82FD,0x82F7,0x02F2,
    0x02D0,0x82D5,0x82DF,0x02DA,0x82CB,0x02CE,0x02C4,0x82C1,
    0x8243,0x0246,0x024C,0x8249,0x0258,0x825D,0x8257,0x0252,
    0x0270,0x8275,0x827F,0x027A,0x826B,0x026E,0x0264,0x8261,
    0x0220,0x8225,0x822F,0x022A,0x823B,0x023E,0x0234,0x8231,
    0x8213,0x0216,0x021C,0x8219,0x0208,0x820D,0x8207,0x0202,
]


def crc16(data: bytes) -> int:
    crc = 0
    for b in data:
        i = ((crc >> 8) ^ b) & 0xFF
        crc = (crc << 8) ^ CRC_TABLE[i]
        crc &= 0xFFFF
    return crc


# ---------- Packet builders ----------

def _build_pkt(servo_id: int, instruction: int, params: bytes = b"") -> bytes:
    length = 3 + len(params)
    pkt = bytearray([0xFF, 0xFF, 0xFD, 0x00, servo_id,
                      length & 0xFF, (length >> 8) & 0xFF, instruction])
    pkt.extend(params)
    c = crc16(pkt)
    pkt.append(c & 0xFF)
    pkt.append((c >> 8) & 0xFF)
    return bytes(pkt)


def build_read(servo_id: int, addr: int, length: int) -> bytes:
    return _build_pkt(servo_id, 0x02, struct.pack("<HH", addr, length))


def _build_write1(servo_id: int, addr: int, value: int) -> bytes:
    return _build_pkt(servo_id, 0x03, struct.pack("<HB", addr, value))


# ---------- CRC-validated response parser ----------

def parse_response(data: bytes, expected_data_len: int) -> bytes | None:
    if not data or len(data) < 11:
        return None
    hdr_idx = -1
    for i in range(len(data) - 10):
        if data[i] == 0xFF and data[i+1] == 0xFF and data[i+2] == 0xFD and data[i+3] == 0x00:
            hdr_idx = i
            break
    if hdr_idx < 0:
        return None
    pkt = data[hdr_idx:]
    if len(pkt) < 11:
        return None
    pkt_len = pkt[5] | (pkt[6] << 8)
    total = 7 + pkt_len
    if len(pkt) < total:
        return None
    crc_recv = pkt[total - 2] | (pkt[total - 1] << 8)
    if crc_recv != crc16(pkt[:total - 2]):
        return None
    if pkt[8] != 0:
        return None
    payload = pkt[9:9 + expected_data_len]
    return bytes(payload) if len(payload) >= expected_data_len else None


# ---------- Bus I/O ----------

def txrx(ser: serial.Serial, pkt: bytes, expected_data_len: int) -> bytes | None:
    try:
        ser.reset_input_buffer()
        ser.write(pkt)
        time.sleep(INTER_PKT_MS / 1000.0)
        data = ser.read(expected_data_len + 20)
        return parse_response(data, expected_data_len)
    except serial.SerialException:
        return None


def ticks_to_rad(ticks: int) -> float:
    return ticks / TICKS_PER_REV * 2 * pi


# ---------- Per-servo state ----------

@dataclass
class ServoState:
    alive: bool = False
    position_rad: float = 0.0
    position_deg: float = 0.0
    voltage_v: float = 0.0
    temp_c: int = 0
    consec_fails: int = 0
    crc_fails: int = 0
    total_reads: int = 0
    good_reads: int = 0

    @property
    def success_pct(self) -> float:
        return (self.good_reads / self.total_reads * 100) if self.total_reads else 0


# ---------- TUI rendering ----------

RST = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GRN = "\033[32m"
YLW = "\033[33m"
CYN = "\033[36m"
WHT = "\033[37m"
MAG = "\033[35m"
BG_RED = "\033[41m"
CLR = "\033[2J\033[H"
HIDE_CUR = "\033[?25l"
SHOW_CUR = "\033[?25h"

W_ST = 6
W_POS = 10
W_V = 7
W_T = 5
W_CRC = 5
W_PCT = 5


def _rpad(text: str, w: int) -> str:
    return text.rjust(w)


def _color(text: str, w: int, color: str) -> str:
    return f"{color}{_rpad(text, w)}{RST}"


def fmt_status(s: ServoState) -> str:
    if not s.alive:
        return _color("DEAD", W_ST, RED + BOLD)
    return _color("OK", W_ST, GRN + BOLD)


def fmt_pos(s: ServoState) -> str:
    if not s.alive:
        return _color("---", W_POS, DIM)
    norm = s.position_deg % 360
    return _rpad(f"{norm:.1f}\u00b0", W_POS)


def fmt_voltage(s: ServoState) -> str:
    if not s.alive or s.voltage_v == 0:
        return _color("---", W_V, DIM)
    txt = f"{s.voltage_v:.1f}V"
    if s.voltage_v < 4.5:
        return _color(txt, W_V, RED + BOLD)
    if s.voltage_v < 5.0:
        return _color(txt, W_V, YLW)
    return _color(txt, W_V, GRN)


def fmt_temp(s: ServoState) -> str:
    if not s.alive or s.temp_c == 0:
        return _color("---", W_T, DIM)
    txt = f"{s.temp_c}C"
    if s.temp_c > 55:
        return _color(txt, W_T, RED + BOLD)
    if s.temp_c > 45:
        return _color(txt, W_T, YLW)
    return _color(txt, W_T, WHT)


def fmt_crc(s: ServoState) -> str:
    txt = str(s.crc_fails)
    return _color(txt, W_CRC, RED) if s.crc_fails > 10 else _color(txt, W_CRC, DIM)


def fmt_pct(s: ServoState) -> str:
    if s.total_reads == 0:
        return _color("---", W_PCT, DIM)
    pct = s.success_pct
    txt = f"{pct:.0f}%"
    if pct < 50:
        return _color(txt, W_PCT, RED + BOLD)
    if pct < 90:
        return _color(txt, W_PCT, YLW)
    return _color(txt, W_PCT, GRN)


def render(
    states: dict[int, ServoState],
    tick: int,
    dt_ms: float,
    ee_pos: np.ndarray | None,
    ee_rpy: np.ndarray | None,
    cal_joints: np.ndarray | None,
    gripper: float | None,
):
    lines = [CLR]
    lines.append(f"{BOLD}{CYN}  GELLO Servo Monitor{RST}  {DIM}port={LOCAL_CONFIG.port}  baud={LOCAL_CONFIG.baudrate}  tick={tick}  {dt_ms:.0f}ms{RST}")
    lines.append(f"{DIM}  {'─' * 76}{RST}")

    hdr = (f"  {BOLD}{'ID':>3}  {'Name':<14} "
           f"{'Status':>{W_ST}}  {'Position':>{W_POS}}  "
           f"{'Voltage':>{W_V}}  {'Temp':>{W_T}}  "
           f"{'CRC!':>{W_CRC}}  {'Good':>{W_PCT}}{RST}")
    lines.append(hdr)
    lines.append(f"  {DIM}{'─' * 76}{RST}")

    for sid in ALL_IDS:
        s = states[sid]
        label = LABELS.get(sid, f"servo {sid}").ljust(14)
        lines.append(
            f"  {sid:>3}  {label} {fmt_status(s)}  {fmt_pos(s)}  "
            f"{fmt_voltage(s)}  {fmt_temp(s)}  {fmt_crc(s)}  {fmt_pct(s)}"
        )

    alive = sum(1 for s in states.values() if s.alive)
    total = len(ALL_IDS)
    bar = GRN if alive == total else (YLW if alive > 0 else RED)
    lines.append(f"  {DIM}{'─' * 76}{RST}")

    # SE(3) end-effector pose
    if ee_pos is not None and ee_rpy is not None:
        lines.append(f"  {BOLD}{MAG}  EE Pose (MuJoCo FK){RST}")
        x, y, z = ee_pos * 1000
        r, p, yw = ee_rpy
        lines.append(
            f"    {BOLD}xyz{RST}  {x:>+8.1f}  {y:>+8.1f}  {z:>+8.1f} {DIM}mm{RST}"
            f"     {BOLD}rpy{RST}  {r:>+7.1f}  {p:>+7.1f}  {yw:>+7.1f} {DIM}deg{RST}"
        )
    if cal_joints is not None:
        jstr = "  ".join(f"{np.degrees(j):>+7.1f}" for j in cal_joints)
        lines.append(f"    {BOLD}cal{RST}  {jstr} {DIM}deg{RST}")
    if gripper is not None:
        pct = gripper * 100
        lines.append(f"    {BOLD}grip{RST} {pct:.0f}% open")

    lines.append(f"  {DIM}{'─' * 76}{RST}")
    lines.append(f"  {bar}{BOLD}{alive}/{total} servos online{RST}    {DIM}Ctrl-C to exit{RST}")
    lines.append("")

    sys.stdout.write("\n".join(lines))
    sys.stdout.flush()


# ---------- Main loop ----------

def main():
    fk = UR5eFK(UR5E_XML)

    ser = serial.Serial(LOCAL_CONFIG.port, LOCAL_CONFIG.baudrate, timeout=0.1)
    time.sleep(0.5)

    for sid in ALL_IDS:
        ser.reset_input_buffer()
        ser.write(_build_write1(sid, ADDR_TORQUE_ENABLE, 0))
        time.sleep(0.01)
        ser.read(20)

    states: dict[int, ServoState] = {sid: ServoState() for sid in ALL_IDS}
    tick = 0

    def cleanup(*_):
        sys.stdout.write(SHOW_CUR)
        sys.stdout.flush()
        ser.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)
    sys.stdout.write(HIDE_CUR)

    ee_pos = None
    ee_rpy = None
    cal_joints = None
    gripper_val = None

    while True:
        t0 = time.monotonic()
        read_slow = (tick % SLOW_READ_INTERVAL == 0)

        for sid in ALL_IDS:
            s = states[sid]

            s.total_reads += 1
            pos = txrx(ser, build_read(sid, ADDR_PRESENT_POSITION, LEN_PRESENT_POSITION), LEN_PRESENT_POSITION)
            if pos:
                raw = struct.unpack_from("<i", pos, 0)[0]
                s.position_rad = ticks_to_rad(raw)
                s.position_deg = np.degrees(s.position_rad)
                s.good_reads += 1
                s.alive = True
                s.consec_fails = 0
            else:
                s.crc_fails += 1
                s.consec_fails += 1
                if s.consec_fails > 10:
                    s.alive = False

            if read_slow:
                volt = txrx(ser, build_read(sid, ADDR_PRESENT_VOLTAGE, LEN_PRESENT_VOLTAGE), LEN_PRESENT_VOLTAGE)
                if volt:
                    s.voltage_v = struct.unpack_from("<H", volt, 0)[0] * 0.1

                temp = txrx(ser, build_read(sid, ADDR_PRESENT_TEMP, LEN_PRESENT_TEMP), LEN_PRESENT_TEMP)
                if temp:
                    s.temp_c = temp[0]

        all_alive = all(states[sid].alive for sid in LOCAL_CONFIG.joint_ids)
        if all_alive:
            raw_joints = np.array([states[sid].position_rad for sid in LOCAL_CONFIG.joint_ids])
            cal_joints = LOCAL_CONFIG.apply(raw_joints)
            ee_pos, ee_quat = fk.forward(cal_joints)
            ee_rpy = quat_to_rpy(ee_quat)

            if LOCAL_CONFIG.gripper is not None and states[LOCAL_CONFIG.gripper.servo_id].alive:
                grip_rad = states[LOCAL_CONFIG.gripper.servo_id].position_rad
                grip_deg = np.degrees(grip_rad)
                gripper_val = LOCAL_CONFIG.gripper.normalize(grip_deg)

        dt = (time.monotonic() - t0) * 1000
        tick += 1
        render(states, tick, dt, ee_pos, ee_rpy, cal_joints, gripper_val)

        elapsed = time.monotonic() - t0
        sleep_t = max(0, (1.0 / POLL_HZ) - elapsed)
        if sleep_t > 0:
            time.sleep(sleep_t)


if __name__ == "__main__":
    main()
