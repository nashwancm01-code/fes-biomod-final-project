"""
Model Muskuloskeletal Lengan Atas 15-Otot & 7-Sendi (Hill-Type + Runge-Kutta Orde-4).
Diporting secara langsung (from scratch) dari `Musculoskeletal.m` dan mengacu pada
persamaan (2)-(8) pada makalah `Musculoskeletal Model for FES Control.pdf`.
"""

from dataclasses import dataclass
import math
from typing import List, Sequence, Tuple

from .motion_equation import DEFAULT_SKELETON_PARAMS, compute_joint_accelerations
from .subject_params import NUM_JOINTS, NUM_MUSCLES


DEF_GR = 9.8
_RAD_TO_DEG = 180.0 / math.pi

# PCSA (cm^2) untuk 15 otot -> Fmax = PCSA * 2.2 * 9.8
_PCSA: Tuple[float, ...] = (
    7.0, 2.5, 2.1, 2.73, 1.46, 2.6, 3.42, 1.99,
    6.1, 6.7, 6.0, 1.33, 4.13, 2.07, 3.4,
)
FMAX: Tuple[float, ...] = tuple(p * 2.2 * DEF_GR for p in _PCSA)

# Panjang optimal otot Lopt (meter) & konstanta bantu 1 / (0.5 * Lopt)
LOPT: Tuple[float, ...] = tuple(
    mm / 1000.0
    for mm in (90.0, 136.0, 150.0, 127.0, 93.7, 182.0, 228.0, 164.0, 63.0, 102.0, 84.0, 175.0, 130.0, 39.3, 33.0)
)
_INV_HALF_LOPT: Tuple[float, ...] = tuple(1.0 / (0.5 * lo) for lo in LOPT)

# Kecepatan kontraksi maksimum Vmax (m/s, bernilai negatif saat memendek)
VMAX: Tuple[float, ...] = tuple(
    -mm * 2.0 / 1000.0
    for mm in (450.0, 680.0, 750.0, 635.0, 468.5, 910.0, 1140.0, 820.0, 315.0, 510.0, 420.0, 875.0, 650.0, 197.5, 165.0)
)


def _precompute_pv(row: Tuple[float, float, float, float, float]) -> Tuple[float, float, float, float]:
    """Pra-hitung (K0, K1 = MMax/exp(PEsh), K2 = PEsh/PExm, B0) agar tidak memanggil exp() tiap langkah."""
    pe_sh, pe_xm, m_max, k0, b0 = row
    k1 = m_max / math.exp(pe_sh)
    k2 = pe_sh / pe_xm if pe_xm != 0.0 else 0.0
    return (k0, k1, k2, b0)


_PASSIVE_PRECOMPUTED: Tuple[Tuple[float, Tuple[float, float, float, float], Tuple[float, float, float, float]], ...] = (
    (0.0,         _precompute_pv((0.0, 0.0, 0.0, 0.0, 0.0)),     _precompute_pv((0.0, 0.0, 0.0, 0.0, 0.0))),
    (0.0,         _precompute_pv((0.0, 0.0, 0.0, 0.0, 0.0)),     _precompute_pv((0.0, 0.0, 0.0, 0.0, 0.0))),
    (0.0,         _precompute_pv((0.0, 0.0, 0.0, 0.0, 0.0)),     _precompute_pv((0.0, 0.0, 0.0, 0.0, 0.0))),
    (math.pi / 2, _precompute_pv((13.0, 90.0, 50.0, 0.75, 0.2)), _precompute_pv((12.0, 90.0, 60.0, 0.75, 0.2))),
    (0.0,         _precompute_pv((5.0, 115.0, 5.0, 0.5, 0.5)),   _precompute_pv((5.0, 115.0, 5.0, 0.5, 0.5))),
    (0.0,         _precompute_pv((14.0, 85.0, 14.0, 0.55, 0.1)), _precompute_pv((12.0, 100.0, 12.0, 0.33, 0.1))),
    (0.0,         _precompute_pv((6.0, 45.0, 15.0, 1.0, 0.5)),   _precompute_pv((8.0, 40.0, 10.0, 0.9, 0.5))),
)

_ML_BASE: Tuple[float, ...] = tuple(
    mm / 1000.0
    for mm in (109.07, 165.05, 181.85, 107.99, 69.65, 204.58, 286.61, 196.78, 21.78, 68.58, 46.98, 210.92, 80.49, 23.08, 39.52)
)

_MA4_SPECS: Tuple[Tuple[int, Tuple[float, ...]], ...] = (
    (0,  (1.5540,  0.0813, -1.6890,  3.5230, -1.8110,  0.2760)),
    (1,  (1.9630, -1.4400,  3.0310,  0.8870, -1.4180,  0.2760)),
    (2,  (1.9630, -1.4400,  3.0310,  0.8870, -1.4180,  0.2760)),
    (3,  (0.00463, -0.2810, 0.1820, -0.1140,  0.0474, -0.0072)),
    (4,  (1.1950,  0.1700, -1.3180,  2.4900, -1.2070,  0.1770)),
    (5,  (-0.2450, -0.8980, 0.3950, -0.2510,  0.1790, -0.0346)),
    (7,  (0.0987,  0.4150, -0.4460,  0.3430, -0.1450,  0.0212)),
    (8,  (-2.3650, -1.0150, 1.9200, -1.0350,  0.2570, -0.0262)),
    (9,  (0.0987,  0.4150, -0.4460,  0.3430, -0.1450,  0.0212)),
    (10, (0.0987,  0.4150, -0.4460,  0.3430, -0.1450,  0.0212)),
    (11, (2.0150, -0.4580,  3.0580, -1.0810,  0.1590, -0.0187)),
    (12, (0.6820, -0.4590,  1.2660, -0.3560, -0.1490,  0.0468)),
)

_MA5_SPECS: Tuple[Tuple[int, Tuple[float, ...]], ...] = (
    (1,  (0.90,  0.01300, -0.000590,  0.00000910, -0.000000053, 0.000000000100)),
    (2,  (0.90,  0.01300, -0.000590,  0.00000910, -0.000000053, 0.000000000100)),
    (11, (0.65, -0.00300, -0.000066,  0.00000022,  0.0,         0.0)),
    (12, (-2.00, 0.00310, -0.000064,  0.0,         0.0,         0.0)),
    (13, (-0.72, -0.01100, 0.000150, -0.00000047,  0.0,         0.0)),
    (14, (1.20, -0.00011,  0.000047,  0.00000110, -0.000000023, 0.000000000088)),
)

_MA6_SPECS: Tuple[Tuple[int, Tuple[float, ...]], ...] = (
    (3, (-1.37,  0.180,  0.21, -0.11, -0.08,  0.04)),
    (4, (-1.02,  0.310,  0.12, -0.12, -0.03,  0.03)),
    (5, (-0.57,  0.280,  0.04, -0.14, -0.02,  0.03)),
    (6, (1.90,   0.140, -0.55,  0.20,  0.22, -0.12)),
    (7, (1.77,  -0.081, -0.24,  0.05,  0.07,  0.04)),
)

_MA7_SPECS: Tuple[Tuple[int, Tuple[float, ...]], ...] = (
    (3, (-1.17, -1.23,  1.22,  0.410)),
    (4, (-2.10, -0.97,  1.22, -0.410)),
    (5, (2.49,   0.02, -0.93, -0.023)),
    (6, (1.61,  -0.74, -0.11,  0.450)),
    (7, (-0.97, -0.80,  0.06,  0.550)),
)


def compute_muscle_lengths(joint_rad: Sequence[float]) -> List[float]:
    """Menghitung panjang ke-15 otot `ML` (meter) dari sudut sendi 4..7 (`Musculoskeletal.m` baris 72-160)."""
    r4, r5, r6, r7 = joint_rad[3], joint_rad[4], joint_rad[5], joint_rad[6]
    r4_2, r4_3 = r4 * r4, r4 * r4 * r4
    r5_n, r5_2, r5_n3 = -r5, r5 * r5, (-r5) * r5 * r5
    r6_2, r6_3 = r6 * r6, r6 * r6 * r6
    r7_n, r7_2, r7_n3 = -r7, r7 * r7, (-r7) * r7 * r7

    lc4_0 = (0.1070 + 0.6110 * r4 + 1.147 * r4_2 - 0.2000 * r4_3) / 100.0
    lc4_1 = (0.1450 + 0.3070 * r4 + 2.460 * r4_2 - 0.4720 * r4_3) / 100.0
    lc4_3 = (0.0011 + 0.0125 * r4 - 0.101 * r4_2 + 0.0186 * r4_3) / 100.0
    lc4_4 = (0.0752 + 0.5620 * r4 + 0.760 * r4_2 - 0.0988 * r4_3) / 100.0
    lc4_5 = (0.0048 - 0.3180 * r4 - 0.462 * r4_2 + 0.1230 * r4_3) / 100.0
    lc4_7 = (0.0001 + 0.1280 * r4 + 0.146 * r4_2 - 0.0407 * r4_3) / 100.0
    lc4_8 = (0.0299 - 2.7750 * r4 + 0.352 * r4_2 - 0.0312 * r4_3) / 100.0
    lc4_11 = (0.1070 + 0.9460 * r4 + 1.798 * r4_2 - 0.1270 * r4_3) / 100.0
    lc4_12 = (0.0278 + 0.3050 * r4 + 0.633 * r4_2 - 0.1500 * r4_3) / 100.0

    lc5_1 = (-1.531 + 1.0650 * r5_n - 0.0318 * r5_2 - 0.0268 * r5_n3) / 100.0
    lc5_11 = (-0.586 + 0.0058 * r5_n + 0.2510 * r5_2 - 0.0070 * r5_n3) / 100.0
    lc5_12 = (3.194 - 2.2400 * r5_n + 0.2410 * r5_2 - 0.0700 * r5_n3) / 100.0
    lc5_13 = (1.394 - 0.8380 * r5_n - 0.0828 * r5_2 + 0.0252 * r5_n3) / 100.0
    lc5_14 = (-2.040 + 1.3280 * r5_n + 0.0526 * r5_2 - 0.0433 * r5_n3) / 100.0

    lc6_3 = (1.68 + 1.33 * r6 - 0.068 * r6_2 - 0.019 * r6_3) / 100.0
    lc6_4 = (1.35 + 0.98 * r6 - 0.120 * r6_2 - 0.007 * r6_3) / 100.0
    lc6_5 = (0.81 + 0.53 * r6 - 0.097 * r6_2 + 0.010 * r6_3) / 100.0
    lc6_6 = (-2.00 - 1.86 * r6 - 0.089 * r6_2 + 0.080 * r6_3) / 100.0
    lc6_7 = (-2.10 - 1.74 * r6 + 0.036 * r6_2 + 0.040 * r6_3) / 100.0

    lc7_3 = (-0.36 - 1.28 * r7_n - 0.51 * r7_2 + 0.56 * r7_n3) / 100.0
    lc7_4 = (-0.69 - 2.18 * r7_n - 0.41 * r7_2 + 0.38 * r7_n3) / 100.0
    lc7_5 = (0.86 + 2.49 * r7_n - 0.05 * r7_2 - 0.39 * r7_n3) / 100.0
    lc7_6 = (0.58 + 1.54 * r7_n - 0.35 * r7_2 + 0.03 * r7_n3) / 100.0
    lc7_7 = (-0.31 - 1.05 * r7_n - 0.38 * r7_2 + 0.14 * r7_n3) / 100.0

    return [
        _ML_BASE[0]  - lc4_0,
        _ML_BASE[1]  - (lc4_1 - lc5_1),
        _ML_BASE[2]  - (lc4_1 - lc5_1),
        _ML_BASE[3]  - (lc4_3 - lc6_3 + lc7_3),
        _ML_BASE[4]  - (lc4_4 - lc6_4 + lc7_4),
        _ML_BASE[5]  - (lc4_5 - lc6_5 + lc7_5),
        _ML_BASE[6]  - (-lc6_6 + lc7_6),
        _ML_BASE[7]  - (lc4_7 - lc6_7 + lc7_7),
        _ML_BASE[8]  - lc4_8,
        _ML_BASE[9]  - lc4_8,
        _ML_BASE[10] - lc4_8,
        _ML_BASE[11] - (lc4_11 - lc5_11),
        _ML_BASE[12] - (lc4_12 - lc5_12),
        _ML_BASE[13] - (-lc5_13),
        _ML_BASE[14] - (-lc5_14),
    ]


def compute_moment_arms(joint_rad: Sequence[float]) -> List[List[float]]:
    """Menghitung matriks moment arm rf(theta) ukuran 7x15 dalam meter (`Musculoskeletal.m` baris 297-388)."""
    ma = [[0.0] * NUM_MUSCLES for _ in range(NUM_JOINTS)]

    r4 = joint_rad[3]
    r4_2 = r4 * r4
    r4_3 = r4_2 * r4
    r4_4 = r4_3 * r4
    r4_5 = r4_4 * r4
    ma4 = ma[3]
    for m_idx, (c0, c1, c2, c3, c4, c5) in _MA4_SPECS:
        ma4[m_idx] = (c0 + c1 * r4 + c2 * r4_2 + c3 * r4_3 + c4 * r4_4 + c5 * r4_5) / 100.0

    d5 = joint_rad[4] * _RAD_TO_DEG + 90.0
    d5_2 = d5 * d5
    d5_3 = d5_2 * d5
    d5_4 = d5_3 * d5
    d5_5 = d5_4 * d5
    ma5 = ma[4]
    for m_idx, (c0, c1, c2, c3, c4, c5) in _MA5_SPECS:
        ma5[m_idx] = (c0 + c1 * d5 + c2 * d5_2 + c3 * d5_3 + c4 * d5_4 + c5 * d5_5) / 100.0

    r6 = joint_rad[5]
    r6_2 = r6 * r6
    r6_3 = r6_2 * r6
    r6_4 = r6_3 * r6
    r6_5 = r6_4 * r6
    ma6 = ma[5]
    for m_idx, (c0, c1, c2, c3, c4, c5) in _MA6_SPECS:
        ma6[m_idx] = (c0 + c1 * r6 + c2 * r6_2 + c3 * r6_3 + c4 * r6_4 + c5 * r6_5) / 100.0

    r7n = -joint_rad[6]
    r7n_2 = r7n * r7n
    r7n_3 = r7n_2 * r7n
    ma7 = ma[6]
    for m_idx, (c0, c1, c2, c3) in _MA7_SPECS:
        ma7[m_idx] = -(c0 + c1 * r7n + c2 * r7n_2 + c3 * r7n_3) / 100.0

    return ma


def _compute_active_torques(joint_rad: Sequence[float], muscle_force: Sequence[float]) -> List[float]:
    """Menghitung torsi aktif untuk sendi 4..7 langsung dari perkalian Force * Moment Arm."""
    ma = compute_moment_arms(joint_rad)
    at = [0.0] * NUM_JOINTS
    for j in (3, 4, 5, 6):
        row = ma[j]
        acc = 0.0
        for m in range(NUM_MUSCLES):
            acc += muscle_force[m] * row[m]
        at[j] = acc
    return at


def compute_passive_torques(joint_rad: Sequence[float], joint_vel: Sequence[float]) -> List[float]:
    """Menghitung torsi pasif viskoelastik sendi (Eq. 7-8 PDF & baris 407-548 `Musculoskeletal.m`)."""
    pt = [0.0] * NUM_JOINTS
    exp = math.exp
    for j in (3, 4, 5, 6):
        base, neg_c, pos_c = _PASSIVE_PRECOMPUTED[j]
        rad, vel = joint_rad[j], joint_vel[j]
        if (rad * _RAD_TO_DEG) < base:
            k0, k1, k2, b0 = neg_c
            pt[j] = k0 * (base - rad) + k1 * (exp(k2 * (base - rad)) - 1.0) - b0 * vel
        else:
            k0, k1, k2, b0 = pos_c
            pt[j] = k0 * (base - rad) - k1 * (exp(k2 * (rad - base)) - 1.0) - b0 * vel
    return pt


@dataclass
class MusculoskeletalStepResult:
    activation: List[float]
    muscle_length: List[float]
    length_force: List[float]
    velocity_force: List[float]
    active_torque: List[float]
    passive_torque: List[float]
    total_torque: List[float]
    rad: List[float]
    vel: List[float]


def step_musculoskeletal(
    u_delayed: Sequence[float],
    a_prev: Sequence[float],
    ml_prev: Sequence[float],
    joint_rad: Sequence[float],
    joint_vel: Sequence[float],
    tr: float,
    tf: float,
    dt: float = 0.001,
    matlab_vel_compat: bool = True,
) -> MusculoskeletalStepResult:
    """
    Menjalankan 1 langkah waktu (DT) model muskuloskeletal lengkap (`Musculoskeletal.m`).
    """
    inv_tr = 1.0 / tr
    inv_tf = 1.0 / tf
    inv_dt = 1.0 / dt

    # 1. Activation Dynamics (Eq. 2 PDF)
    activation = [0.0] * NUM_MUSCLES
    for i in range(NUM_MUSCLES):
        u_i = u_delayed[i]
        diff = u_i - a_prev[i]
        a_dot = (diff * u_i) * inv_tr + (diff - diff * u_i) * inv_tf
        activation[i] = a_prev[i] + a_dot * dt

    # 2. Muscle Length (ML)
    ml = compute_muscle_lengths(joint_rad)

    # 3 & 4. Length-Force k(l) + Velocity-Force h(v)
    lf = [0.0] * NUM_MUSCLES
    velocity = [0.0] * NUM_MUSCLES
    all_non_positive = True

    for i in range(NUM_MUSCLES):
        ratio = (ml[i] - LOPT[i]) * _INV_HALF_LOPT[i]
        lf_val = 1.0 - ratio * ratio
        lf[i] = lf_val if lf_val >= 0.0 else 0.0

        v = 0.0 if ml_prev[i] == 0.0 else (ml[i] - ml_prev[i]) * inv_dt
        vmax_i = VMAX[i]
        if v < vmax_i:
            v = vmax_i
        elif v > -vmax_i:
            v = -vmax_i
        velocity[i] = v
        if v > 0.0:
            all_non_positive = False

    vf = [0.0] * NUM_MUSCLES
    muscle_force = [0.0] * NUM_MUSCLES
    for i in range(NUM_MUSCLES):
        v = velocity[i]
        vmax_i = VMAX[i]
        is_shortening = all_non_positive if matlab_vel_compat else (v <= 0.0)
        if is_shortening:
            vf_i = (vmax_i - v) / (vmax_i + 2.5 * v)
        else:
            vf_i = 1.3 - 0.3 * ((vmax_i + 2.5 * v) / (vmax_i - 6.25 * v))
        vf[i] = vf_i
        # 5. Muscle Force F = A * LF * VF * Fmax (Eq. 3 PDF)
        muscle_force[i] = activation[i] * lf[i] * vf_i * FMAX[i]

    # 6 & 7. Active Torque + Passive Viscoelastic Torque -> Total Torque
    active_torque = _compute_active_torques(joint_rad, muscle_force)
    passive_torque = compute_passive_torques(joint_rad, joint_vel)
    total_torque = [active_torque[j] + passive_torque[j] for j in range(NUM_JOINTS)]

    # 8. Integrasi Runge-Kutta Orde-4 (RK4) dengan torsi konstan selama DT (baris 579-620)
    y0 = list(joint_rad)
    z0 = list(joint_vel)
    x0 = [z0[j] * dt for j in range(NUM_JOINTS)]

    acc0 = compute_joint_accelerations(y0, z0, total_torque, DEFAULT_SKELETON_PARAMS, DEF_GR)
    v0 = [acc0[j] * dt for j in range(NUM_JOINTS)]
    y1 = [y0[j] + 0.5 * x0[j] for j in range(NUM_JOINTS)]
    z1 = [z0[j] + 0.5 * v0[j] for j in range(NUM_JOINTS)]
    x1 = [z1[j] * dt for j in range(NUM_JOINTS)]

    acc1 = compute_joint_accelerations(y1, z1, total_torque, DEFAULT_SKELETON_PARAMS, DEF_GR)
    v1 = [acc1[j] * dt for j in range(NUM_JOINTS)]
    y2 = [y0[j] + 0.5 * x1[j] for j in range(NUM_JOINTS)]
    z2 = [z0[j] + 0.5 * v1[j] for j in range(NUM_JOINTS)]
    x2 = [z2[j] * dt for j in range(NUM_JOINTS)]

    acc2 = compute_joint_accelerations(y2, z2, total_torque, DEFAULT_SKELETON_PARAMS, DEF_GR)
    v2 = [acc2[j] * dt for j in range(NUM_JOINTS)]
    y3 = [y0[j] + x2[j] for j in range(NUM_JOINTS)]
    z3 = [z0[j] + v2[j] for j in range(NUM_JOINTS)]
    x3 = [z3[j] * dt for j in range(NUM_JOINTS)]

    acc3 = compute_joint_accelerations(y3, z3, total_torque, DEFAULT_SKELETON_PARAMS, DEF_GR)
    v3 = [acc3[j] * dt for j in range(NUM_JOINTS)]

    new_rad = [y0[j] + (x0[j] + 2.0 * (x1[j] + x2[j]) + x3[j]) / 6.0 for j in range(NUM_JOINTS)]
    new_vel = [z0[j] + (v0[j] + 2.0 * (v1[j] + v2[j]) + v3[j]) / 6.0 for j in range(NUM_JOINTS)]

    return MusculoskeletalStepResult(
        activation=activation,
        muscle_length=ml,
        length_force=lf,
        velocity_force=vf,
        active_torque=active_torque,
        passive_torque=passive_torque,
        total_torque=total_torque,
        rad=new_rad,
        vel=new_vel,
    )
