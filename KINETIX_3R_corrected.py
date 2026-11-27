#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Design and Kinematic Simulation of a 3-DOF Robotic Manipulator
for Automated Pick-and-Place Operations
Def-Space Autumn Internship 2026

Single-file implementation (NumPy + Matplotlib + Pillow only).
Runs locally or in Google Colab:   %run pick_and_place_3dof.py   (or paste into a cell)

SCOPE: purely KINEMATIC simulation. No forces, torques, collisions or grasp
dynamics are modelled or validated. The gripper is a virtual (TCP-only) gripper.

Units: millimetres and radians internally; degrees only for display.
"""
import os
import csv
import math
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

# =============================================================================
# 0. CONFIGURATION
# =============================================================================
SEED = 42
OUTPUT_DIR = "output_3dof_pick_place"

# --- Mechanical specification (mm) ---
H = 100.0     # base height (shoulder axis height above base plane)
L1 = 200.0    # upper arm length
L2 = 150.0    # forearm length
MAX_REACH = L1 + L2          # 350 mm from the shoulder
MIN_REACH = abs(L1 - L2)     # 50 mm from the shoulder (fully folded)

DEG = math.pi / 180.0

# --- Joint limits (rad). Documented choice, see validation_summary.txt ---
#   theta1 : base yaw, +-170 deg (leaves a 20 deg cable/hardstop dead zone)
#   theta2 : shoulder pitch, -30..120 deg (arm may dip slightly below horizontal)
#   theta3 : elbow pitch, -150..-10 deg (elbow-up branch of the IK solution
#            theta3 = -acos(D); -10 deg avoids the stretched singularity,
#            -150 deg avoids the folded-over singularity / self-collision)
JOINT_LIMITS = np.array([[-170.0, 170.0],
                         [-30.0, 120.0],
                         [-150.0, -10.0]]) * DEG
JOINT_NAMES = ("theta1 (base yaw)", "theta2 (shoulder pitch)", "theta3 (elbow pitch)")

# --- Standard DH table: theta (variable), d, a, alpha ---
DH_D = np.array([H, 0.0, 0.0])
DH_A = np.array([0.0, L1, L2])
DH_ALPHA = np.array([math.pi / 2, 0.0, 0.0])

# --- Task waypoints (mm) ---
P_PICK = np.array([200.0, 100.0, 50.0])
P_LIFT = np.array([200.0, 100.0, 150.0])
P_TRANSFER = np.array([100.0, 200.0, 150.0])
P_PLACE = np.array([100.0, 200.0, 50.0])
Q_HOME = np.array([0.0, 45.0 * DEG, -90.0 * DEG])      # home posture (joint space)

# --- Payload / gripper (visual + logic) ---
CUBE_SIZE = 30.0
GAP_OPEN = 52.0
GAP_CLOSED = CUBE_SIZE
PLATFORM_TOP = P_PICK[2] - CUBE_SIZE / 2.0              # 35 mm: cube rests on it

# --- Simulation ---
DT = 0.02             # trajectory sample time (s)
GIF_STRIDE = 4        # one GIF frame every GIF_STRIDE samples (80 ms/frame)
GIF_DPI = 80

TOL_MM = 1e-9         # distance tolerance for reach tests
TOL_RAD = 1e-9        # angular tolerance for joint-limit tests

# Visual palette
BG = "#f1f3f5"
C_BASE, C_PED = "#343a40", "#495057"
C_LINK1, C_LINK2 = "#e9ecef", "#ced4da"
C_JOINT = "#1c7ed6"
C_GRIP, C_FINGER = "#495057", "#212529"
C_CUBE = "#2f9e44"
C_PICKPAD, C_PLACEPAD = "#5c7cfa", "#fab005"
C_WOOD = "#c8a27a"
C_TRAIL = "#e8590c"


# =============================================================================
# 1. KINEMATICS
# =============================================================================
def dh_matrix(theta, d, a, alpha):
    """Standard Denavit-Hartenberg homogeneous transform  Rz(th) Tz(d) Tx(a) Rx(al)."""
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(alpha), math.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def fk_dh(q, return_frames=False):
    """DH-matrix FK. Returns T03 (and optionally [T00, T01, T02, T03])."""
    T = np.eye(4)
    frames = [T.copy()]
    for i in range(3):
        T = T @ dh_matrix(q[i], DH_D[i], DH_A[i], DH_ALPHA[i])
        frames.append(T.copy())
    return (T, frames) if return_frames else T


def fk_analytic(q):
    """Closed-form FK (single configuration) -> position [x, y, z] in mm."""
    t1, t2, t3 = q
    r = L1 * math.cos(t2) + L2 * math.cos(t2 + t3)
    return np.array([r * math.cos(t1), r * math.sin(t1),
                     H + L1 * math.sin(t2) + L2 * math.sin(t2 + t3)])


def fk_analytic_vec(Q):
    """Vectorised closed-form FK for an (N,3) array of joint angles."""
    t1, t2, t3 = Q[:, 0], Q[:, 1], Q[:, 2]
    r = L1 * np.cos(t2) + L2 * np.cos(t2 + t3)
    return np.column_stack([r * np.cos(t1), r * np.sin(t1),
                            H + L1 * np.sin(t2) + L2 * np.sin(t2 + t3)])


@dataclass
class IKResult:
    success: bool
    q: np.ndarray
    reason: str


def inverse_kinematics(p, limits=JOINT_LIMITS, tol=TOL_MM, theta1_hint=0.0):
    """Analytical IK (elbow-up branch, theta3 = -acos(D)).

    Rejects non-finite targets, targets outside the annulus [|L1-L2|, L1+L2]
    around the shoulder, and solutions violating the joint limits.
    `limits=None` disables the joint-limit check (pure geometric reachability).
    Both signed radial branches are checked; theta1_hint prefers the closest base yaw.
    """
    p = np.asarray(p, dtype=float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        return IKResult(False, np.full(3, np.nan), "non-finite target")
    x, y, z = p
    r = math.hypot(x, y)
    s = z - H
    dist = math.hypot(r, s)
    if dist > MAX_REACH + tol:
        return IKResult(False, np.full(3, np.nan),
                        f"unreachable: {dist:.3f} mm from shoulder > max reach {MAX_REACH:.1f} mm")
    if dist < MIN_REACH - tol:
        return IKResult(False, np.full(3, np.nan),
                        f"unreachable: {dist:.3f} mm from shoulder < min reach {MIN_REACH:.1f} mm")
    D = (r * r + s * s - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    D = min(1.0, max(-1.0, D))          # numerical tolerance handling
    yaw = math.atan2(y, x) if r > 1e-9 else float(theta1_hint)
    th3 = -math.acos(D)
    wrap = lambda angle: (angle + math.pi) % (2 * math.pi) - math.pi
    candidates = []
    for signed_r, base in ((r, yaw), (-r, yaw + math.pi)):
        th2 = math.atan2(s, signed_r) - math.atan2(L2 * math.sin(th3), L1 + L2 * math.cos(th3))
        q = np.array([wrap(base), wrap(th2), th3])
        if limits is None or np.all((q >= limits[:, 0] - TOL_RAD) & (q <= limits[:, 1] + TOL_RAD)):
            candidates.append(q)
    if not candidates:
        return IKResult(False, np.full(3, np.nan), "joint limit violation: no valid branch")
    q = min(candidates, key=lambda q: abs(wrap(q[0] - theta1_hint)))
    return IKResult(True, q, "ok")


# =============================================================================
# 2. TASK PLAN AND TRAJECTORY GENERATION
# =============================================================================
P_HOME = fk_analytic(Q_HOME)
WAYPOINTS = {"Home": P_HOME, "Pick": P_PICK, "Lift": P_LIFT,
             "Transfer": P_TRANSFER, "Place": P_PLACE}

# (stage name, start waypoint, end waypoint, duration [s]); same start/end = dwell
PLAN = [
    ("Home (start)",    "Home",     "Home",     0.5),
    ("Approach",        "Home",     "Lift",     2.0),
    ("Descend to pick", "Lift",     "Pick",     1.5),
    ("Grasp",           "Pick",     "Pick",     0.8),
    ("Lift",            "Pick",     "Lift",     1.5),
    ("Transfer",        "Lift",     "Transfer", 2.5),
    ("Lower to place",  "Transfer", "Place",    1.5),
    ("Release",         "Place",    "Place",    0.8),
    ("Retreat",         "Place",    "Transfer", 1.5),
    ("Return home",     "Transfer", "Home",     2.5),
    ("Home (end)",      "Home",     "Home",     0.5),
]
STAGE_NAMES = [s[0] for s in PLAN]
CARRY_STAGES = {"Lift", "Transfer", "Lower to place"}
STAGE_COLORS = {"Home (start)": "#868e96", "Approach": "#1c7ed6", "Descend to pick": "#1098ad",
                "Grasp": "#2f9e44", "Lift": "#74b816", "Transfer": "#f08c00",
                "Lower to place": "#e8590c", "Release": "#c2255c", "Retreat": "#7048e8",
                "Return home": "#3b5bdb", "Home (end)": "#868e96"}


def min_jerk(tau):
    """Minimum-jerk time scaling: zero velocity and acceleration at both ends."""
    return 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5


def smoothstep(tau):
    return tau * tau * (3 - 2 * tau)


def generate_trajectory(dt=DT):
    """Straight-line Cartesian segments with minimum-jerk timing + analytical IK."""
    t_all, p_all, stage_all, tau_all = [], [], [], []
    bounds = []
    t0 = 0.0
    for k, (name, a, b, dur) in enumerate(PLAN):
        n = int(round(dur / dt))
        last = (k == len(PLAN) - 1)
        taus = np.arange(n + (1 if last else 0)) / n
        pa, pb = WAYPOINTS[a], WAYPOINTS[b]
        pts = pa[None, :] + (pb - pa)[None, :] * min_jerk(taus)[:, None]
        t_all.append(t0 + taus * dur)
        p_all.append(pts)
        stage_all.append(np.full(len(taus), k, dtype=int))
        tau_all.append(taus)
        bounds.append((t0, name))
        t0 += dur
    t = np.concatenate(t_all)
    p_des = np.vstack(p_all)
    stage = np.concatenate(stage_all)
    tau = np.concatenate(tau_all)

    q = np.zeros((len(t), 3))
    hint = 0.0
    for i, p in enumerate(p_des):
        res = inverse_kinematics(p, theta1_hint=hint)
        if not res.success:
            raise RuntimeError(f"Trajectory sample {i} (t={t[i]:.2f}s, p={p}) not reachable: {res.reason}")
        q[i] = res.q
        hint = res.q[0]
    return dict(t=t, p_des=p_des, stage=stage, tau=tau, q=q, bounds=bounds, total=t0)


def simulate(traj):
    """Kinematic execution: FK reconstruction, gripper state and payload logic."""
    q, stage, tau, p_des = traj["q"], traj["stage"], traj["tau"], traj["p_des"]
    N = len(q)
    p_fk = np.array([fk_dh(qi)[:3, 3] for qi in q])           # DH-based reconstruction
    p_an = fk_analytic_vec(q)
    err = np.linalg.norm(p_fk - p_des, axis=1)

    gap = np.zeros(N)
    cube = np.zeros((N, 3))
    cube_yaw = np.zeros(N)
    yaw_pick = math.atan2(P_PICK[1], P_PICK[0])
    cube_pos = P_PICK.copy()          # payload starts stationary on the pick platform
    cube_ang = yaw_pick
    released = False
    for i in range(N):
        name = STAGE_NAMES[stage[i]]
        if name == "Grasp":
            gap[i] = GAP_OPEN + (GAP_CLOSED - GAP_OPEN) * smoothstep(tau[i])
        elif name in CARRY_STAGES:
            gap[i] = GAP_CLOSED
        elif name == "Release":
            gap[i] = GAP_CLOSED + (GAP_OPEN - GAP_CLOSED) * smoothstep(tau[i])
        else:
            gap[i] = GAP_OPEN if (not released and name != "Retreat") or released else GAP_OPEN
        if name in CARRY_STAGES:                 # rigidly follows the gripper TCP
            cube_pos = p_fk[i].copy()
            cube_ang = q[i, 0]
        elif name == "Release" and not released:  # release instant: stays where it is now
            cube_pos = p_fk[i].copy()
            cube_ang = q[i, 0]
            released = True
        cube[i] = cube_pos
        cube_yaw[i] = cube_ang
    return dict(p_fk=p_fk, p_an=p_an, err=err, gap=gap, cube=cube, cube_yaw=cube_yaw)


# =============================================================================
# 3. VALIDATION
# =============================================================================
def run_tests(traj, sim, urdf_path):
    rng = np.random.default_rng(SEED)
    results = []

    def add(name, ok, detail):
        results.append((name, bool(ok), detail))

    Q = rng.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1], size=(2000, 3))

    # 1. analytical vs DH FK
    d = max(np.linalg.norm(fk_analytic(q) - fk_dh(q)[:3, 3]) for q in Q)
    add("FK: analytical vs DH-matrix agreement (2000 random configs)", d < 1e-9,
        f"max |difference| = {d:.3e} mm")

    # 2. IK -> FK reconstruction
    max_c, max_j, n_ok, n_used = 0.0, 0.0, 0, 0
    for q in Q:
        p = fk_analytic(q)
        if math.hypot(p[0], p[1]) < 1e-3:
            continue
        n_used += 1
        res = inverse_kinematics(p)
        if res.success:
            n_ok += 1
            max_c = max(max_c, np.linalg.norm(fk_dh(res.q)[:3, 3] - p))
            max_j = max(max_j, np.max(np.abs(res.q - q)))
    add("IK -> FK reconstruction (random configs, elbow-up branch)",
        n_ok == n_used and max_c < 1e-6,
        f"{n_ok}/{n_used} solved; max Cartesian error = {max_c:.3e} mm; "
        f"max joint difference (non-unique IK; not a failure criterion) = {max_j / DEG:.3e} deg")

    # 3. waypoint reachability
    lines, ok = [], True
    for name, p in WAYPOINTS.items():
        res = inverse_kinematics(p)
        ok &= res.success
        dist = math.hypot(math.hypot(p[0], p[1]), p[2] - H)
        lines.append(f"{name}: {'OK' if res.success else 'FAIL'} (shoulder dist {dist:.1f} mm, "
                     f"q = {np.round(res.q / DEG, 2).tolist()} deg)")
    ok &= bool(np.all(np.isfinite(traj["q"])))
    add("Reachability of all task waypoints (and every trajectory sample)", ok, " | ".join(lines))

    # 4. unreachable rejection + tolerance handling
    bad_targets = {"beyond max reach (400,0,100)": (400, 0, 100),
                   "above max reach (0,0,500)": (0, 0, 500),
                   "inside min reach (0,0,100)": (0, 0, 100),
                   "joint limit theta3 (60,0,100)": (60, 0, 100),
                   "NaN target": (float("nan"), 0, 100)}
    rejected = {k: not inverse_kinematics(v).success for k, v in bad_targets.items()}
    edge = inverse_kinematics((MAX_REACH + 1e-10, 0, H), limits=None)     # tolerance edge
    edge_ok = edge.success and abs(edge.q[2]) < 1e-3
    add("Unreachable target rejection + numerical tolerance", all(rejected.values()) and edge_ok,
        f"{sum(rejected.values())}/{len(rejected)} bad targets rejected; "
        f"boundary target at max reach accepted with tolerance: {edge_ok}")

    # 5. link length consistency
    dev1 = dev2 = devh = dreach = 0.0
    for q in Q[:500]:
        _, fr = fk_dh(q, return_frames=True)
        p1, p2, p3 = fr[1][:3, 3], fr[2][:3, 3], fr[3][:3, 3]
        dev1 = max(dev1, abs(np.linalg.norm(p2 - p1) - L1))
        dev2 = max(dev2, abs(np.linalg.norm(p3 - p2) - L2))
        devh = max(devh, abs(p1[2] - H) + math.hypot(p1[0], p1[1]))
        dreach = max(dreach, np.linalg.norm(p3 - p1))
    add("Link length consistency (DH frame origins)",
        max(dev1, dev2, devh) < 1e-9 and dreach <= MAX_REACH + 1e-9,
        f"max |L1 err| = {dev1:.2e}, |L2 err| = {dev2:.2e}, shoulder offset err = {devh:.2e} mm; "
        f"max shoulder-TCP distance = {dreach:.3f} mm (<= {MAX_REACH:.0f})")

    # 6. pick-and-place completion
    st = np.array([STAGE_NAMES[k] for k in traj["stage"]])
    cube, p_fk = sim["cube"], sim["p_fk"]
    pre = np.where((st == "Home (start)") | (st == "Approach") | (st == "Descend to pick") | (st == "Grasp"))[0]
    carry = np.where(np.isin(st, list(CARRY_STAGES)))[0]
    post = np.where(np.isin(st, ["Retreat", "Return home", "Home (end)"]))[0]
    pre_drift = np.max(np.linalg.norm(cube[pre] - P_PICK, axis=1))
    carry_off = np.max(np.linalg.norm(cube[carry] - p_fk[carry], axis=1))
    post_drift = np.max(np.linalg.norm(cube[post] - cube[post[0]], axis=1))
    place_err = np.linalg.norm(cube[-1] - P_PLACE)
    home_err = np.linalg.norm(p_fk[-1] - P_HOME)
    order = [STAGE_NAMES[k] for k in dict.fromkeys(traj["stage"])]
    done = (pre_drift < 1e-6 and carry_off < 1e-9 and post_drift < 1e-9
            and place_err < 1e-6 and home_err < 1e-6 and order == STAGE_NAMES)
    add("Virtual pick-and-place completed", done,
        f"payload drift before grasp = {pre_drift:.1e} mm; payload-TCP offset while carried = "
        f"{carry_off:.1e} mm; drift after release = {post_drift:.1e} mm; "
        f"final placement error = {place_err:.3e} mm; return-to-home error = {home_err:.3e} mm; "
        f"stage order correct: {order == STAGE_NAMES}")

    # 7. URDF consistency (parsed with the standard library, not a simulator)
    try:
        dmax, lim_ok = 0.0, True
        for q in Q[:200]:
            dmax = max(dmax, np.linalg.norm(urdf_fk(urdf_path, q) - fk_dh(q)[:3, 3]))
        root = ET.parse(urdf_path).getroot()
        for j, (lo, hi) in zip([j for j in root.findall("joint") if j.get("type") == "revolute"],
                               JOINT_LIMITS):
            lim = j.find("limit")
            lim_ok &= abs(float(lim.get("lower")) - lo) < 1e-6 and abs(float(lim.get("upper")) - hi) < 1e-6
        add("URDF geometry/limits consistent with DH model (XML-level check only)",
            dmax < 1e-6 and lim_ok, f"max TCP difference = {dmax:.2e} mm; limits match: {lim_ok}")
    except Exception as exc:                                    # pragma: no cover
        add("URDF geometry/limits consistent with DH model", False, f"error: {exc}")
    return results


# =============================================================================
# 4. URDF (optional, lightweight; NOT tested in a dedicated simulator)
# =============================================================================
def write_urdf(path):
    m = 1e-3
    lo = [f"{v:.10f}" for v in JOINT_LIMITS[:, 0]]
    hi = [f"{v:.10f}" for v in JOINT_LIMITS[:, 1]]
    xml = f"""<?xml version="1.0"?>
<!-- 3-DOF RRR manipulator. Same geometry as the DH model (metres, radians).
     Zero pose: arm stretched along +X, theta2 positive lifts the arm (axis -Y).
     NOT tested in RViz/Gazebo/PyBullet. No inertial/collision tags; the effort and
     velocity limits are PLACEHOLDERS (mandatory URDF attributes), not validated values. -->
<robot name="arm_3dof">
  <material name="graphite"><color rgba="0.20 0.22 0.25 1"/></material>
  <material name="silver"><color rgba="0.85 0.88 0.91 1"/></material>
  <material name="blue"><color rgba="0.11 0.49 0.84 1"/></material>

  <link name="base_link">
    <visual><origin xyz="0 0 {50 * m:.4f}"/><geometry><cylinder radius="{58 * m:.4f}" length="{100 * m:.4f}"/></geometry><material name="graphite"/></visual>
  </link>

  <link name="shoulder_link">
    <visual><origin xyz="0 0 0"/><geometry><box size="{64 * m:.4f} {84 * m:.4f} {64 * m:.4f}"/></geometry><material name="silver"/></visual>
  </link>

  <link name="upper_arm_link">
    <visual><origin xyz="{L1 / 2 * m:.4f} 0 0"/><geometry><box size="{L1 * m:.4f} {38 * m:.4f} {40 * m:.4f}"/></geometry><material name="silver"/></visual>
    <visual><origin xyz="0 0 0" rpy="1.5707963 0 0"/><geometry><cylinder radius="{30 * m:.4f}" length="{92 * m:.4f}"/></geometry><material name="blue"/></visual>
  </link>

  <link name="forearm_link">
    <visual><origin xyz="{L2 / 2 * m:.4f} 0 0"/><geometry><box size="{L2 * m:.4f} {30 * m:.4f} {34 * m:.4f}"/></geometry><material name="silver"/></visual>
    <visual><origin xyz="0 0 0" rpy="1.5707963 0 0"/><geometry><cylinder radius="{24 * m:.4f}" length="{60 * m:.4f}"/></geometry><material name="blue"/></visual>
  </link>

  <link name="tcp_link"/>

  <joint name="joint1_base_yaw" type="revolute">
    <parent link="base_link"/><child link="shoulder_link"/>
    <origin xyz="0 0 {H * m:.4f}"/><axis xyz="0 0 1"/>
    <limit lower="{lo[0]}" upper="{hi[0]}" effort="50" velocity="2.0"/>
  </joint>
  <joint name="joint2_shoulder_pitch" type="revolute">
    <parent link="shoulder_link"/><child link="upper_arm_link"/>
    <origin xyz="0 0 0"/><axis xyz="0 -1 0"/>
    <limit lower="{lo[1]}" upper="{hi[1]}" effort="50" velocity="2.0"/>
  </joint>
  <joint name="joint3_elbow_pitch" type="revolute">
    <parent link="upper_arm_link"/><child link="forearm_link"/>
    <origin xyz="{L1 * m:.4f} 0 0"/><axis xyz="0 -1 0"/>
    <limit lower="{lo[2]}" upper="{hi[2]}" effort="50" velocity="2.0"/>
  </joint>
  <joint name="tcp_fixed" type="fixed">
    <parent link="forearm_link"/><child link="tcp_link"/>
    <origin xyz="{L2 * m:.4f} 0 0"/>
  </joint>
</robot>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)


def urdf_fk(path, q):
    """Minimal serial-chain FK straight from the URDF XML (origins + axes), result in mm."""
    root = ET.parse(path).getroot()
    T, qi = np.eye(4), 0
    for j in root.findall("joint"):
        xyz = [float(v) for v in j.find("origin").get("xyz").split()]
        Tj = np.eye(4)
        Tj[:3, 3] = xyz
        T = T @ Tj
        if j.get("type") == "revolute":
            ax = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            ax /= np.linalg.norm(ax)
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            R = np.eye(3) + math.sin(q[qi]) * K + (1 - math.cos(q[qi])) * (K @ K)
            Tr = np.eye(4)
            Tr[:3, :3] = R
            T = T @ Tr
            qi += 1
    return T[:3, 3] / 1e-3


# =============================================================================
# 5. 3D GEOMETRY HELPERS AND SCENE RENDERER
# =============================================================================
LIGHT = np.array([0.35, -0.45, 0.82])
LIGHT /= np.linalg.norm(LIGHT)


def _basis(axis):
    a = axis / np.linalg.norm(axis)
    h = np.array([0, 0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(a, h)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def cylinder_polys(p0, p1, radius, n=22):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u, v = _basis(p1 - p0)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = [(math.cos(t) * u + math.sin(t) * v) * radius for t in ang]
    b = [p0 + r for r in ring]
    t = [p1 + r for r in ring]
    polys = [[b[i], b[(i + 1) % n], t[(i + 1) % n], t[i]] for i in range(n)]
    return polys + [b, t]


def box_polys(center, ex, ey, ez, dims):
    c = np.asarray(center, float)
    E = [np.asarray(e, float) for e in (ex, ey, ez)]
    h = np.asarray(dims, float) / 2.0

    def corner(s):
        return c + sum(s[i] * h[i] * E[i] for i in range(3))

    polys = []
    for ax in range(3):
        o1, o2 = [k for k in range(3) if k != ax]
        for sign in (-1, 1):
            quad = []
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                s = [0, 0, 0]
                s[ax], s[o1], s[o2] = sign, a, b
                quad.append(corner(s))
            polys.append(quad)
    return polys


def shade(polys, color):
    """Simple two-sided Lambert shading -> list of RGBA face colours."""
    base = np.array(matplotlib.colors.to_rgb(color))
    cols = []
    for poly in polys:
        P = np.asarray(poly)
        nrm = np.cross(P[1] - P[0], P[2] - P[0])
        ln = np.linalg.norm(nrm)
        k = abs(np.dot(nrm / ln, LIGHT)) if ln > 0 else 0.5
        cols.append(tuple(np.clip(base * (0.55 + 0.45 * k), 0, 1)) + (1.0,))
    return cols


def build_scene(q, gap, cube_c, cube_yaw):
    """Return (polys, facecolors, joint_points, tcp) of all dynamic solids for pose q."""
    t1, t2, t3 = q
    er = np.array([math.cos(t1), math.sin(t1), 0.0])
    n = np.array([-math.sin(t1), math.cos(t1), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    S = np.array([0.0, 0.0, H])
    u1 = math.cos(t2) * er + math.sin(t2) * ez
    E = S + L1 * u1
    w = math.cos(t2 + t3) * er + math.sin(t2 + t3) * ez
    W = E + L2 * w
    polys, cols = [], []

    def add(ps, colr):
        polys.extend(ps)
        cols.extend(shade(ps, colr))

    # fixed base + pedestal
    add(cylinder_polys((0, 0, 0), (0, 0, 12), 85), C_BASE)
    add(cylinder_polys((0, 0, 12), (0, 0, 55), 58), C_PED)
    add(cylinder_polys((0, 0, 55), (0, 0, 68), 60), C_JOINT)             # joint-1 ring
    add(cylinder_polys((0, 0, 68), (0, 0, 100), 46), C_LINK1)             # turret
    # shoulder housing + joint-2
    add(box_polys(S, er, n, ez, (64, 84, 64)), C_LINK1)
    add(cylinder_polys(S - 46 * n, S + 46 * n, 28), C_JOINT)
    # upper arm
    v1 = np.cross(n, u1)
    add(box_polys((S + E) / 2, u1, n, v1, (L1, 38, 40)), C_LINK1)
    # elbow joint-3
    add(cylinder_polys(E - 31 * n, E + 31 * n, 24), C_JOINT)
    # forearm (stops where the gripper palm starts)
    v2 = np.cross(n, w)
    Lf = L2 - 40
    add(box_polys(E + w * Lf / 2, w, n, v2, (Lf, 30, 34)), C_LINK2)
    # wrist flange + gripper palm + two fingers
    add(cylinder_polys(W - 42 * w, W - 34 * w, 17), C_JOINT)
    add(box_polys(W - 26 * w, w, n, v2, (16, 68, 24)), C_GRIP)
    for sgn in (-1, 1):
        add(box_polys(W - 8 * w + sgn * (gap / 2 + 4) * n, w, n, v2, (36, 8, 14)), C_FINGER)

    # platforms (yaw-aligned with their radial direction) and payload cube
    for p, colr in ((P_PICK, C_PICKPAD), (P_PLACE, C_PLACEPAD)):
        psi = math.atan2(p[1], p[0])
        e1 = np.array([math.cos(psi), math.sin(psi), 0.0])
        e2 = np.array([-math.sin(psi), math.cos(psi), 0.0])
        add(box_polys((p[0], p[1], PLATFORM_TOP / 2), e1, e2, ez, (90, 90, PLATFORM_TOP)), colr)
    e1 = np.array([math.cos(cube_yaw), math.sin(cube_yaw), 0.0])
    e2 = np.array([-math.sin(cube_yaw), math.cos(cube_yaw), 0.0])
    add(box_polys(cube_c, e1, e2, ez, (CUBE_SIZE,) * 3), C_CUBE)
    return polys, cols, (np.array([0, 0, 90.0]), S, E), W


class SimRenderer:
    """Figure with a 3D scene (left) and a live information panel (right)."""

    def __init__(self, traj, sim, dpi=GIF_DPI):
        self.traj, self.sim = traj, sim
        self.fig = plt.figure(figsize=(13, 7.2), dpi=dpi, facecolor=BG)
        self.ax = self.fig.add_axes([-0.04, -0.02, 0.74, 1.04], projection="3d")
        self.info = self.fig.add_axes([0.70, 0.04, 0.29, 0.92])
        self.dyn = []
        self._setup_3d()
        self._setup_panel()

    # ---------------------------------------------------------------- 3D ---
    def _setup_3d(self):
        ax = self.ax
        ax.set_facecolor(BG)
        try:
            ax.computed_zorder = False
        except Exception:
            pass
        ax.set_xlim(-130, 380)
        ax.set_ylim(-130, 380)
        ax.set_zlim(-120, 340)
        ax.set_box_aspect((510, 510, 460))
        ax.view_init(elev=24, azim=-52)
        ax.set_xlabel("X [mm]", labelpad=2)
        ax.set_ylabel("Y [mm]", labelpad=2)
        ax.set_zlabel("Z [mm]", labelpad=-2)
        ax.set_xticks(range(0, 400, 100))
        ax.set_yticks(range(0, 400, 100))
        ax.set_zticks([0, 100, 200, 300])
        ax.tick_params(labelsize=8, pad=-2)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.set_pane_color((0.96, 0.97, 0.98, 0.0))
            a._axinfo["grid"]["color"] = (0.7, 0.7, 0.7, 0.35)

        # wooden table (static)
        x0, x1, y0, y1 = -120, 370, -120, 370
        polys = box_polys(((x0 + x1) / 2, (y0 + y1) / 2, -10), (1, 0, 0), (0, 1, 0), (0, 0, 1),
                          (x1 - x0, y1 - y0, 20))
        for cx, cy in ((x0 + 25, y0 + 25), (x1 - 25, y0 + 25), (x0 + 25, y1 - 25), (x1 - 25, y1 - 25)):
            polys += box_polys((cx, cy, -70), (1, 0, 0), (0, 1, 0), (0, 0, 1), (28, 28, 100))
        tab = Poly3DCollection(polys, facecolors=shade(polys, C_WOOD), edgecolors=(0, 0, 0, 0.15),
                               linewidths=0.4, zorder=0)
        ax.add_collection3d(tab)

        # planned trajectory (static) + target markers
        pd = self.traj["p_des"]
        ax.plot(pd[:, 0], pd[:, 1], pd[:, 2], ls="--", lw=1.3, color="#343a40", zorder=2,
                label="Planned trajectory")
        for name, p in WAYPOINTS.items():
            ax.scatter(*p, s=36, color="#d6336c", edgecolor="k", linewidth=0.6, depthshade=False,
                       zorder=3)
            ax.text(p[0] + 8, p[1] + 8, p[2] + 12, f"{name}\n({p[0]:.0f},{p[1]:.0f},{p[2]:.0f})",
                    fontsize=7, color="#343a40", zorder=6)

        # world frame {0}
        for vec, colr, lab in (((90, 0, 0), "#e03131", "X"), ((0, 90, 0), "#2f9e44", "Y"),
                               ((0, 0, 90), "#1c7ed6", "Z")):
            ax.quiver(0, 0, 0, *vec, color=colr, linewidth=2.2, arrow_length_ratio=0.18, zorder=4)
            ax.text(*(np.array(vec) * 1.18), f"{lab} [mm]", color=colr, fontsize=8, zorder=6)
        ax.plot([], [], color=C_TRAIL, lw=2.4, label="Executed trajectory (FK)")
        ax.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.9,
                  bbox_to_anchor=(0.03, 0.97))

    # ------------------------------------------------------------- panel ---
    def _setup_panel(self):
        p = self.info
        p.set_xlim(0, 1)
        p.set_ylim(0, 1)
        p.axis("off")
        p.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03",
                                   fc="white", ec="#ced4da", lw=1.2))
        mono = dict(family="monospace", va="center")
        p.text(0.5, 0.955, "3-DOF RRR MANIPULATOR", ha="center", fontsize=13, fontweight="bold",
               color="#212529")
        p.text(0.5, 0.918, "Kinematic pick-and-place simulation", ha="center", fontsize=8.5,
               color="#868e96")
        p.text(0.06, 0.865, "TASK STAGE", fontsize=8, color="#868e96", va="center")
        self.t_stage = p.text(0.06, 0.82, "", fontsize=15, fontweight="bold", va="center")
        p.text(0.06, 0.74, "SIMULATION TIME", fontsize=8, color="#868e96", va="center")
        self.t_time = p.text(0.06, 0.70, "", fontsize=12, **mono)
        p.add_patch(Rectangle((0.06, 0.655), 0.88, 0.016, fc="#e9ecef", ec="none"))
        self.bar = p.add_patch(Rectangle((0.06, 0.655), 0.0, 0.016, fc=C_JOINT, ec="none"))
        p.text(0.06, 0.60, "JOINT ANGLES [deg]", fontsize=8, color="#868e96", va="center")
        self.t_q = [p.text(0.06, 0.56 - 0.04 * k, "", fontsize=10.5, **mono) for k in range(3)]
        p.text(0.06, 0.40, "END-EFFECTOR (TCP) [mm]", fontsize=8, color="#868e96", va="center")
        self.t_p = [p.text(0.06, 0.36 - 0.04 * k, "", fontsize=10.5, **mono) for k in range(3)]
        p.text(0.06, 0.20, "GRIPPER / PAYLOAD", fontsize=8, color="#868e96", va="center")
        self.t_g = p.text(0.06, 0.16, "", fontsize=10, **mono)
        self.t_c = p.text(0.06, 0.12, "", fontsize=10, **mono)
        p.text(0.5, 0.04, "Kinematic model only: no forces, torques,\ncollisions or grasp dynamics validated.",
               ha="center", va="center", fontsize=7, color="#868e96")

    # ------------------------------------------------------------- frame ---
    def draw(self, i):
        for art in self.dyn:
            try:
                art.remove()
            except Exception:
                pass
        self.dyn = []
        tr, sm = self.traj, self.sim
        q = tr["q"][i]
        polys, cols, joints, W = build_scene(q, sm["gap"][i], sm["cube"][i], sm["cube_yaw"][i])
        coll = Poly3DCollection(polys, facecolors=cols, edgecolors=(0, 0, 0, 0.18), linewidths=0.3,
                                zorder=1)
        self.ax.add_collection3d(coll)
        self.dyn.append(coll)
        pf = sm["p_fk"][: i + 1]
        (ln,) = self.ax.plot(pf[:, 0], pf[:, 1], pf[:, 2], color=C_TRAIL, lw=2.4, zorder=4)
        (mk,) = self.ax.plot([W[0]], [W[1]], [W[2]], "o", color="#d6336c", ms=5, mec="k", mew=0.7,
                             zorder=5)
        self.dyn += [ln, mk]
        for lab, pt in zip(("J1", "J2", "J3"), joints):
            self.dyn.append(self.ax.text(pt[0] - 30, pt[1] - 30, pt[2] + 22, lab, fontsize=8,
                                         color=C_JOINT, fontweight="bold", zorder=6))

        name = STAGE_NAMES[tr["stage"][i]]
        self.t_stage.set_text(name)
        self.t_stage.set_color(STAGE_COLORS[name])
        self.t_time.set_text(f"t = {tr['t'][i]:5.2f} / {tr['total']:5.2f} s")
        self.bar.set_width(0.88 * tr["t"][i] / tr["total"])
        for k in range(3):
            self.t_q[k].set_text(f"th{k + 1} = {q[k] / DEG:8.2f}")
        for k, lab in enumerate("XYZ"):
            self.t_p[k].set_text(f"{lab}   = {sm['p_fk'][i, k]:8.2f}")
        g = sm["gap"][i]
        self.t_g.set_text(f"gripper: {'OPEN' if g > GAP_CLOSED + 0.5 * (GAP_OPEN - GAP_CLOSED) else 'CLOSED' if g < GAP_CLOSED + 1 else 'MOVING'} ({g:4.1f} mm)")
        if name in CARRY_STAGES:
            status = "carried by gripper"
        elif name in ("Grasp", "Home (start)", "Approach", "Descend to pick"):
            status = "on PICK platform"
        else:
            status = "on PLACE platform"
        self.t_c.set_text(f"payload: {status}")

    def frame_rgb(self):
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


def render_gif(traj, sim, path):
    rend = SimRenderer(traj, sim)
    idx = list(range(0, len(traj["t"]), GIF_STRIDE))
    idx += [len(traj["t"]) - 1] * 8                                 # hold final pose
    frames = []
    t0 = time.time()
    for n, i in enumerate(idx):
        rend.draw(i)
        im = Image.fromarray(rend.frame_rgb()).convert("P", palette=Image.ADAPTIVE, colors=128)
        frames.append(im)
        if n % 40 == 0:
            print(f"  GIF frame {n + 1}/{len(idx)}  ({time.time() - t0:.0f}s)")
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 * DT * GIF_STRIDE),
                   loop=0, optimize=False, disposal=2)
    # still image of the arm in mid-transfer (reuse same renderer at higher dpi)
    mid = int(np.where(np.array([STAGE_NAMES[k] for k in traj["stage"]]) == "Transfer")[0].mean())
    rend.draw(mid)
    rend.fig.savefig(os.path.join(os.path.dirname(path), "robotic_arm.png"), dpi=200, facecolor=BG,
                     bbox_inches=None)
    plt.close(rend.fig)


# =============================================================================
# 6. PERFORMANCE PLOTS
# =============================================================================
def setup_style():
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11.5,
                         "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})


BLUE, ORANGE, YELLOW = "#0072BD", "#D95319", "#EDB120"


def _stage_labels(ax, traj):
    b = traj["bounds"] + [(traj["total"], "")]
    for k in range(len(b) - 1):
        ax.axvline(b[k][0], color="0.65", lw=0.7, ls=":")
        ax.text((b[k][0] + b[k + 1][0]) / 2, 1.01, b[k][1], rotation=90, ha="center", va="bottom",
                fontsize=7.5, color="0.3", transform=ax.get_xaxis_transform())


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name), dpi=300)
    plt.close(fig)


def plot_workspace(out):
    rng = np.random.default_rng(SEED)
    Q = rng.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1], size=(25000, 3))
    P = fk_analytic_vec(Q)
    dist = np.linalg.norm(P - np.array([0, 0, H]), axis=1)
    fig = plt.figure(figsize=(9, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=dist, cmap="turbo_r", s=2.5, alpha=0.75,
                    linewidths=0, rasterized=True)
    cb = fig.colorbar(sc, ax=ax, shrink=0.65, pad=0.08)
    cb.set_label("Distance from shoulder axis [mm]")
    for name, p in WAYPOINTS.items():
        ax.scatter(*p, marker="*", s=130, color="k", edgecolor="w", zorder=10, depthshade=False)
        ax.text(p[0], p[1], p[2] + 18, name, fontsize=9, fontweight="bold", zorder=11)
    ax.scatter(0, 0, H, marker="o", s=60, color="#1c7ed6", edgecolor="k", depthshade=False)
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Y [mm]")
    ax.set_zlabel("Z [mm]")
    ax.set_title("Reachable workspace (25,000 joint samples within joint limits)\n"
                 "black stars = task waypoints, blue dot = shoulder", pad=14)
    ax.set_box_aspect((np.ptp(P[:, 0]), np.ptp(P[:, 1]), np.ptp(P[:, 2])))
    ax.view_init(elev=22, azim=-55)
    _save(fig, out, "workspace.png")


def plot_joint_angles(out, traj):
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for k, (c, lab) in enumerate(zip((BLUE, ORANGE, YELLOW), (r"$\theta_1$ (base)", r"$\theta_2$ (shoulder)",
                                                             r"$\theta_3$ (elbow)"))):
        ax.plot(traj["t"], traj["q"][:, k] / DEG, color=c, lw=2.2, label=lab)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Joint angle [deg]")
    ax.set_xlim(0, traj["total"])
    ax.legend(loc="center right", ncol=1)
    _stage_labels(ax, traj)
    ax.set_title("Joint angles versus time", pad=62)
    _save(fig, out, "joint_angles.png")


def plot_ee_coords(out, traj, sim):
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for k, (c, lab) in enumerate(zip((BLUE, ORANGE, YELLOW), "XYZ")):
        ax.plot(traj["t"], sim["p_fk"][:, k], color=c, lw=2.2, label=f"{lab}")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("End-effector coordinate [mm]")
    ax.set_xlim(0, traj["total"])
    ax.legend(loc="upper right", ncol=3)
    _stage_labels(ax, traj)
    ax.set_title("End-effector coordinates versus time", pad=62)
    _save(fig, out, "end_effector_coordinates.png")


def plot_trajectory(out, traj, sim):
    fig = plt.figure(figsize=(13, 6))
    ax3 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122)
    P, st = sim["p_fk"], traj["stage"]
    for k, name in enumerate(STAGE_NAMES):
        sel = np.where(st == k)[0]
        if k + 1 < len(PLAN):
            sel = np.append(sel, sel[-1] + 1)
        if np.ptp(P[sel], axis=0).max() < 1e-9:
            continue
        ax3.plot(*P[sel].T, color=STAGE_COLORS[name], lw=2.4, label=name)
        ax2.plot(P[sel, 0], P[sel, 1], color=STAGE_COLORS[name], lw=2.4, label=name)
    for name, p in WAYPOINTS.items():
        ax3.scatter(*p, s=45, color="k", depthshade=False)
        ax3.text(p[0], p[1], p[2] + 12, name, fontsize=9)
        ax2.scatter(p[0], p[1], s=45, color="k", zorder=5)
        ax2.annotate(name, (p[0], p[1]), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax3.set_xlabel("X [mm]")
    ax3.set_ylabel("Y [mm]")
    ax3.set_zlabel("Z [mm]")
    ax3.set_title("3D end-effector trajectory")
    ax3.view_init(elev=24, azim=-52)
    ax2.set_xlabel("X [mm]")
    ax2.set_ylabel("Y [mm]")
    ax2.set_title("Top view (XY projection; Pick/Lift and Transfer/Place overlap)")
    ax2.set_aspect("equal")
    ax2.legend(fontsize=8, loc="upper right", ncol=2)
    _save(fig, out, "trajectory.png")


def plot_error(out, traj, sim):
    err = sim["err"]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.semilogy(traj["t"], np.maximum(err, 1e-16), color=ORANGE, lw=1.6)
    ax.axhline(1e-16, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Cartesian position error [mm]")
    ax.set_xlim(0, traj["total"])
    ax.set_ylim(1e-17, max(1e-9, err.max() * 100))
    rms = math.sqrt(float(np.mean(err ** 2)))
    ax.text(0.02, 0.95, f"max = {err.max():.2e} mm   RMS = {rms:.2e} mm\n"
            "|desired - FK(IK(desired))|; values at the 1e-16 floor are exactly zero\n"
            "(floating-point round-off only; not a hardware/controller error)",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(fc="white", ec="0.8", boxstyle="round"))
    ax.set_title("Position tracking (reconstruction) error versus time")
    _save(fig, out, "positioning_error.png")


def plot_velocity(out, traj):
    w = np.gradient(traj["q"], traj["t"], axis=0) / DEG
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for k, (c, lab) in enumerate(zip((BLUE, ORANGE, YELLOW), (r"$\dot\theta_1$", r"$\dot\theta_2$",
                                                             r"$\dot\theta_3$"))):
        ax.plot(traj["t"], w[:, k], color=c, lw=2.0, label=lab)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Joint angular velocity [deg/s]")
    ax.set_xlim(0, traj["total"])
    ax.legend(loc="lower right", ncol=3)
    _stage_labels(ax, traj)
    ax.set_title("Joint angular velocities versus time (finite-difference)", pad=62)
    _save(fig, out, "joint_velocities.png")
    return w


# =============================================================================
# 7. EXPORTS
# =============================================================================
def write_csv(path, traj, sim, w):
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["t_s", "stage", "x_des_mm", "y_des_mm", "z_des_mm", "x_fk_mm", "y_fk_mm", "z_fk_mm",
                     "theta1_rad", "theta2_rad", "theta3_rad", "theta1_deg", "theta2_deg", "theta3_deg",
                     "omega1_deg_s", "omega2_deg_s", "omega3_deg_s", "pos_error_mm", "gripper_gap_mm",
                     "cube_x_mm", "cube_y_mm", "cube_z_mm"])
        for i in range(len(traj["t"])):
            q = traj["q"][i]
            wr.writerow([f"{traj['t'][i]:.4f}", STAGE_NAMES[traj["stage"][i]],
                         *[f"{v:.6f}" for v in traj["p_des"][i]], *[f"{v:.6f}" for v in sim["p_fk"][i]],
                         *[f"{v:.8f}" for v in q], *[f"{v / DEG:.6f}" for v in q],
                         *[f"{v:.6f}" for v in w[i]], f"{sim['err'][i]:.3e}", f"{sim['gap'][i]:.3f}",
                         *[f"{v:.6f}" for v in sim["cube"][i]]])


def write_summary(path, traj, sim, tests, w):
    err = sim["err"]
    rms = math.sqrt(float(np.mean(err ** 2)))
    path_len_des = float(np.sum(np.linalg.norm(np.diff(traj["p_des"], axis=0), axis=1)))
    path_len_fk = float(np.sum(np.linalg.norm(np.diff(sim["p_fk"], axis=0), axis=1)))
    place_err = float(np.linalg.norm(sim["cube"][-1] - P_PLACE))
    qmin, qmax = traj["q"].min(axis=0), traj["q"].max(axis=0)
    L = ["VALIDATION SUMMARY - 3-DOF manipulator pick-and-place (kinematic simulation)",
         "=" * 78,
         "Scope: kinematics only. Forces, torques, collisions and grasp dynamics are NOT modelled or validated.",
         "All values below are computed by this script from the implementation.", "",
         f"Geometry [mm]: base height H = {H:.0f}, L1 = {L1:.0f}, L2 = {L2:.0f}, max reach from shoulder = {MAX_REACH:.0f}",
         f"Random seed: {SEED}   |   Trajectory sample time: {DT} s   |   Samples: {len(traj['t'])}", "",
         "JOINT LIMITS (documented design choice) and utilisation along the trajectory [deg]"]
    for i in range(3):
        L.append(f"  {JOINT_NAMES[i]:<26} limits [{JOINT_LIMITS[i, 0] / DEG:7.1f}, {JOINT_LIMITS[i, 1] / DEG:7.1f}]"
                 f"   used [{qmin[i] / DEG:7.2f}, {qmax[i] / DEG:7.2f}]")
    L += ["", f"Home posture q = {np.round(Q_HOME / DEG, 2).tolist()} deg -> TCP = {np.round(P_HOME, 3).tolist()} mm",
          "", "AUTOMATED TESTS"]
    for name, ok, detail in tests:
        L += [f"[{'PASS' if ok else 'FAIL'}] {name}", f"       {detail}"]
    L += ["", "NUMERICAL RESULTS",
          f"  Max Cartesian reconstruction error      : {err.max():.3e} mm",
          f"  RMS Cartesian reconstruction error      : {rms:.3e} mm",
          f"  Total trajectory length (desired path)  : {path_len_des:.3f} mm",
          f"  Total trajectory length (FK-executed)   : {path_len_fk:.3f} mm",
          f"  Simulation duration                     : {traj['total']:.2f} s",
          f"  Peak joint speeds (deg/s)               : {np.round(np.abs(w).max(axis=0), 2).tolist()}",
          f"  Final payload placement error           : {place_err:.3e} mm",
          f"  Max |analytical FK - DH FK| on path     : {np.max(np.linalg.norm(sim['p_an'] - sim['p_fk'], axis=1)):.3e} mm",
          "", "NOTES",
          "  * 'Tracking error' compares desired Cartesian positions with FK-reconstructed positions of the",
          "    IK joint angles. It measures numerical consistency of IK/FK, not controller or hardware accuracy.",
          "  * Only the TCP position is controlled (3-DOF): gripper orientation follows from the joint angles.",
          "  * URDF was checked only by an XML-level FK/limits comparison, not in RViz/Gazebo/PyBullet."]
    text = "\n".join(L)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return text


def colab_post_actions(gif_path, zip_path):
    """Show the GIF inline and trigger the ZIP download when running in a notebook / Colab."""
    try:
        from IPython import get_ipython
        if get_ipython() is None:
            return
        from IPython.display import Image as IPImage, display
        display(IPImage(filename=gif_path))
    except Exception:
        pass
    if "google.colab" in sys.modules:
        try:
            from google.colab import files
            files.download(zip_path)
        except Exception as exc:
            print("ZIP auto-download failed:", exc)


# =============================================================================
# 8. MAIN
# =============================================================================
def main():
    np.random.seed(SEED)
    setup_style()
    out = os.path.abspath(OUTPUT_DIR)
    os.makedirs(out, exist_ok=True)
    print(f"Output folder: {out}")

    print("Generating trajectory + IK + kinematic execution ...")
    traj = generate_trajectory()
    sim = simulate(traj)
    urdf_path = os.path.join(out, "robot.urdf")
    write_urdf(urdf_path)

    print("Running automated validation ...")
    tests = run_tests(traj, sim, urdf_path)

    print("Creating plots ...")
    plot_workspace(out)
    plot_joint_angles(out, traj)
    plot_ee_coords(out, traj, sim)
    plot_trajectory(out, traj, sim)
    plot_error(out, traj, sim)
    w = plot_velocity(out, traj)

    write_csv(os.path.join(out, "results.csv"), traj, sim, w)
    text = write_summary(os.path.join(out, "validation_summary.txt"), traj, sim, tests, w)

    print("Rendering animation (this takes ~1-3 min) ...")
    gif = os.path.join(out, "simulation.gif")
    render_gif(traj, sim, gif)

    zip_path = shutil.make_archive(out, "zip", root_dir=os.path.dirname(out), base_dir=os.path.basename(out))
    print("\n" + text)
    print(f"\nFiles in {out}:")
    for fn in sorted(os.listdir(out)):
        print(f"  {fn:<32}{os.path.getsize(os.path.join(out, fn)) / 1024:9.1f} kB")
    print(f"\nZIP archive: {zip_path}")
    if not all(ok for _, ok, _ in tests):
        print("WARNING: at least one validation test FAILED - see validation_summary.txt")
    colab_post_actions(gif, zip_path)


if __name__ == "__main__":
    main()