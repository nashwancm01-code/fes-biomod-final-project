"""
Mesin Simulasi Open-Loop (Ramp & Step), Closed-Loop (PID Kontrol),
dan Kinematika Maju 3D Lengan Atas (dari scratch).
"""

from dataclasses import dataclass
import math
from typing import List, Literal, Optional, Sequence, Tuple

from .motion_equation import DEFAULT_SKELETON_PARAMS
from .musculoskeletal_model import step_musculoskeletal
from .pid_controller import DiscretePIDController
from .subject_params import (
    FCR_INDEX_1BASED,
    NUM_JOINTS,
    NUM_MUSCLES,
    get_subject_params,
    recruitment_curve,
)


@dataclass
class SimulationTrace:
    """Menyimpan seluruh deret waktu hasil simulasi pada sampling 1 kHz (atau ter-downsample)."""

    time_s: List[float]
    stim_u: List[float]
    target_deg: List[float]
    activation_target: List[float]
    rad_joints: List[List[float]]  # shape: [N][7]
    deg_joints: List[List[float]]  # shape: [N][7]
    wrist_active_torque: List[float]
    wrist_passive_torque: List[float]

    @property
    def wrist_deg(self) -> List[float]:
        """Sudut sendi ke-6 (Wrist dorsiflexion / palmar flexion) dalam derajat."""
        return [row[5] for row in self.deg_joints]

    @property
    def wrist_rad(self) -> List[float]:
        """Sudut sendi ke-6 dalam radian."""
        return [row[5] for row in self.rad_joints]


def _run_plant_loop(
    subject_id: int,
    muscle_index_1based: int,
    duration_s: float,
    dt: float,
    stim_freq_hz: float,
    get_stim_at_tick,
    matlab_vel_compat: bool = True,
) -> SimulationTrace:
    """
    Mesin loop simulasi bersama (1 kHz plant + zero-order hold stimulasi + 50 ms time delay)
    sesuai struktur `Generate_Ramp_Response_FCR.m` dan `Generate_Step_Response_FCR.m`.
    """
    params = get_subject_params(subject_id, dt)
    n_steps = int(round(duration_s / dt)) + 1
    zoh_ticks = max(1, int(round((1.0 / dt) / stim_freq_hz)))

    a_prev = [0.0] * NUM_MUSCLES
    ml_prev = [0.0] * NUM_MUSCLES
    joint_rad = [0.0] * NUM_JOINTS
    joint_vel = [0.0] * NUM_JOINTS

    d_s_history: List[List[float]] = []
    time_s: List[float] = []
    stim_u: List[float] = []
    target_deg: List[float] = []
    act_target: List[float] = []
    rad_joints: List[List[float]] = []
    deg_joints: List[List[float]] = []
    wrist_active_torque: List[float] = []
    wrist_passive_torque: List[float] = []

    count = 0
    uu = 0.0
    t_deg = 0.0
    rad_to_deg = 180.0 / math.pi

    for k in range(n_steps):
        t = k * dt

        # Zero-Order Hold pada frekuensi stimulasi (default 20 Hz -> tiap 50 ms)
        is_control_tick = (count == zoh_ticks)
        if is_control_tick:
            count = 0

        uu, t_deg = get_stim_at_tick(k, t, is_control_tick, uu, joint_rad[5] * rad_to_deg)

        # Kurva rekrutmen statis u -> dS
        d_s = recruitment_curve(params, muscle_index_1based, uu)
        d_s_history.append(d_s)

        # Time delay fisiologis (m_nDeadNum = 50 langkah = 50 ms)
        delayed_idx = k - params.dead_num
        if delayed_idx < 0:
            d_s_delayed = [0.0] * NUM_MUSCLES
        else:
            d_s_delayed = d_s_history[delayed_idx]

        # 1 langkah plant muskuloskeletal + RK4
        res = step_musculoskeletal(
            u_delayed=d_s_delayed,
            a_prev=a_prev,
            ml_prev=ml_prev,
            joint_rad=joint_rad,
            joint_vel=joint_vel,
            tr=params.tr,
            tf=params.tf,
            dt=dt,
            matlab_vel_compat=matlab_vel_compat,
        )

        a_prev = res.activation
        ml_prev = res.muscle_length
        joint_rad = res.rad
        joint_vel = res.vel

        time_s.append(t)
        stim_u.append(uu)
        target_deg.append(t_deg)
        act_target.append(res.activation[muscle_index_1based - 1])
        rad_joints.append(list(res.rad))
        deg_joints.append([r * rad_to_deg for r in res.rad])
        wrist_active_torque.append(res.active_torque[5])
        wrist_passive_torque.append(res.passive_torque[5])

        count += 1

    return SimulationTrace(
        time_s=time_s,
        stim_u=stim_u,
        target_deg=target_deg,
        activation_target=act_target,
        rad_joints=rad_joints,
        deg_joints=deg_joints,
        wrist_active_torque=wrist_active_torque,
        wrist_passive_torque=wrist_passive_torque,
    )


def run_open_loop_ramp(
    subject_id: int = 1,
    muscle_index_1based: int = FCR_INDEX_1BASED,
    duration_s: float = 30.0,
    dt: float = 0.001,
    matlab_vel_compat: bool = True,
) -> SimulationTrace:
    """
    Menjalankan uji Ramp Open-Loop identik dengan `Generate_Ramp_Response_FCR.m`:
    u(t) = 0 untuk t < 10 s, lalu naik linier (t - 10) / 20 hingga u = 1 pada t = 30 s (update 20 Hz).
    """
    def ramp_policy(_k: int, t: float, is_tick: bool, uu_prev: float, _y_deg: float) -> Tuple[float, float]:
        if is_tick:
            uu_new = 0.0 if t < 10.0 else min(1.0, max(0.0, (t - 10.0) / 20.0))
        else:
            uu_new = uu_prev
        return uu_new, 0.0

    return _run_plant_loop(
        subject_id=subject_id,
        muscle_index_1based=muscle_index_1based,
        duration_s=duration_s,
        dt=dt,
        stim_freq_hz=20.0,
        get_stim_at_tick=ramp_policy,
        matlab_vel_compat=matlab_vel_compat,
    )


def run_open_loop_step(
    subject_id: int = 1,
    muscle_index_1based: int = FCR_INDEX_1BASED,
    duration_s: float = 30.0,
    step_amplitude: float = 1.0,
    dt: float = 0.001,
    matlab_vel_compat: bool = True,
) -> SimulationTrace:
    """
    Menjalankan uji Step Open-Loop identik dengan `Generate_Step_Response_FCR.m`:
    u = amplitude untuk 5.001 s .. 24.999 s (k > 5001 && k < 25001 di MATLAB), update 20 Hz.
    """
    def step_policy(k: int, _t: float, is_tick: bool, uu_prev: float, _y_deg: float) -> Tuple[float, float]:
        k1 = k + 1  # Indeks 1-based ala MATLAB
        u_instant = step_amplitude if (5001 < k1 < 25001) else 0.0
        uu_new = u_instant if is_tick else uu_prev
        return uu_new, 0.0

    return _run_plant_loop(
        subject_id=subject_id,
        muscle_index_1based=muscle_index_1based,
        duration_s=duration_s,
        dt=dt,
        stim_freq_hz=20.0,
        get_stim_at_tick=step_policy,
        matlab_vel_compat=matlab_vel_compat,
    )


def make_reference_angle_deg(
    t: float,
    pattern: Literal["sine", "step", "triangle"] = "sine",
    amplitude_deg: float = 40.0,
    baseline_deg: float = 0.0,
    period_s: float = 8.0,
    delay_start_s: float = 1.0,
) -> float:
    """
    Menghasilkan sudut target pergelangan tangan (derajat) seperti Gambar 8 & 9 di PDF:
    - 'sine': osilasi halus dari baseline ke baseline + amplitude (0.5 * A * (1 - cos(2*pi*(t-t0)/T)))
    - 'step': step langsung ke amplitude saat t >= delay_start_s
    - 'triangle': gelombang segitiga linier dari baseline ke amplitude
    """
    if t < delay_start_s:
        return baseline_deg

    tau = t - delay_start_s
    if pattern == "step":
        return baseline_deg + amplitude_deg

    phase = (tau % period_s) / period_s
    if pattern == "sine":
        return baseline_deg + 0.5 * amplitude_deg * (1.0 - math.cos(2.0 * math.pi * phase))
    # triangle
    tri = 2.0 * phase if phase < 0.5 else 2.0 * (1.0 - phase)
    return baseline_deg + amplitude_deg * tri


def run_closed_loop_pid(
    subject_id: int,
    kp: float,
    ki: float,
    kd: float,
    pattern: Literal["sine", "step", "triangle"] = "sine",
    amplitude_deg: float = 30.0,
    baseline_deg: float = 0.0,
    period_s: float = 8.0,
    delay_start_s: float = 1.0,
    duration_s: float = 20.0,
    dt: float = 0.001,
    stim_freq_hz: float = 20.0,
    muscle_index_1based: int = FCR_INDEX_1BASED,
    anti_windup: bool = True,
    matlab_vel_compat: bool = True,
) -> SimulationTrace:
    """
    Menjalankan simulasi Closed-Loop Kontrol PID + Limiter [0, 1] pada 20 Hz
    untuk mengendalikan sudut palmar fleksi pergelangan tangan (sendi 6).
    """
    pid = DiscretePIDController(kp=kp, ki=ki, kd=kd, u_min=0.0, u_max=1.0, anti_windup=anti_windup)

    def pid_policy(k: int, t: float, is_tick: bool, uu_prev: float, y_deg: float) -> Tuple[float, float]:
        target_now = make_reference_angle_deg(
            t=t,
            pattern=pattern,
            amplitude_deg=amplitude_deg,
            baseline_deg=baseline_deg,
            period_s=period_s,
            delay_start_s=delay_start_s,
        )
        # Update PID pertama kali di k=0 atau setiap tick 20 Hz (sesuai blok ZOH)
        if k == 0 or is_tick:
            u_limited, _u_raw, _err = pid.update(target_now, y_deg)
            return u_limited, target_now
        return uu_prev, target_now

    return _run_plant_loop(
        subject_id=subject_id,
        muscle_index_1based=muscle_index_1based,
        duration_s=duration_s,
        dt=dt,
        stim_freq_hz=stim_freq_hz,
        get_stim_at_tick=pid_policy,
        matlab_vel_compat=matlab_vel_compat,
    )


def compute_tracking_metrics(target_deg: Sequence[float], actual_deg: Sequence[float], time_s: Sequence[float], t_eval_start: float = 1.0) -> dict:
    """Menghitung metrik galat tracking tertutup (RMSE, MAE, Max Error, R^2) dari scratch."""
    pairs = [(yd, y) for t, yd, y in zip(time_s, target_deg, actual_deg) if t >= t_eval_start]
    if not pairs:
        return {"rmse_deg": 0.0, "mae_deg": 0.0, "max_err_deg": 0.0}

    n = len(pairs)
    sq_err = sum((yd - y) ** 2 for yd, y in pairs)
    abs_err = [abs(yd - y) for yd, y in pairs]
    rmse = math.sqrt(sq_err / n)
    mae = sum(abs_err) / n
    max_err = max(abs_err)
    return {"rmse_deg": rmse, "mae_deg": mae, "max_err_deg": max_err}


# ==============================================================================
# KINEMATIKA MAJU 3D LENGAN ATAS (FROM SCRATCH: MATRIKS ROTASI 3x3)
# ==============================================================================

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]


def _mat3_mul(a: Mat3, b: Mat3) -> Mat3:
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )  # type: ignore[return-value]


def _mat3_vec(m: Mat3, v: Vec3) -> Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _vec_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _rot_x(a: float) -> Mat3:
    c, s = math.cos(a), math.sin(a)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def _rot_y(a: float) -> Mat3:
    c, s = math.cos(a), math.sin(a)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def _rot_z(a: float) -> Mat3:
    c, s = math.cos(a), math.sin(a)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def forward_kinematics_3d(
    joint_rad: Sequence[float],
    elbow_display_offset_rad: float = math.pi / 2,
) -> dict:
    """
    Menghitung koordinat 3D titik anatomi lengan: Shoulder -> Elbow -> Wrist -> Palm & Fingers
    menggunakan panjang segmen dari `DEFAULT_SKELETON_PARAMS`:
    - Lu = 0.305 m (Upper arm)
    - Lf = 0.265 m (Forearm)
    - Hand visual length = 0.14 m (Pusat massa Lh = 0.04 m, panjang total telapak+jari ~0.14 m agar proporsional di 3D)

    Catatan:
    Di `Musculoskeletal.m`, siku diinisialisasi di 0 rad (menggantung vertikal sesuai persamaan gravitasi -sin(theta4)),
    atau `elbow_display_offset_rad = pi/2` memvisualisasikan lengan bawah horizontal di meja uji FES (seperti Gambar 2 PDF).
    """
    lu = DEFAULT_SKELETON_PARAMS[1][0]  # 0.305 m
    lf = DEFAULT_SKELETON_PARAMS[1][1]  # 0.265 m
    lh_vis = 0.15                       # ~0.15 m telapak + jari agar visual jelas

    r1, r2, r3, r4, r5, r6, r7 = joint_rad[0], joint_rad[1], joint_rad[2], joint_rad[3], joint_rad[4], joint_rad[5], joint_rad[6]

    shoulder: Vec3 = (0.0, 0.0, 0.0)
    # Orientasi lengan atas (fixed pada model saat r1=r2=r3=0, mengarah ke bawah -Z)
    r_upper = _mat3_mul(_rot_z(r3), _mat3_mul(_rot_y(-r2), _rot_x(r1)))
    elbow = _vec_add(shoulder, _mat3_vec(r_upper, (0.0, 0.0, -lu)))

    # Siku fleksi (r4) mengangkat lengan bawah ke depan (+X) mengitari sumbu Y (-r4 memutar -Z ke +X)
    # Pronasi/supinasi (r5) memutar terhadap sumbu memanjang lengan bawah (lokal Z sebelum rotasi)
    r_forearm = _mat3_mul(r_upper, _mat3_mul(_rot_y(-(r4 + elbow_display_offset_rad)), _rot_z(r5)))
    wrist = _vec_add(elbow, _mat3_vec(r_forearm, (0.0, 0.0, -lf)))

    # Pergelangan tangan:
    # - r6 (dorsi/palmar): fleksi palmar menggerakkan telapak ke arah dalam (+X lokal / menekuk ke dalam saat pronasi netral)
    # - r7 (ulnar/radial): deviasi mengitari sumbu X lokal
    r_hand = _mat3_mul(r_forearm, _mat3_mul(_rot_y(-r6), _rot_x(r7)))

    hand_tip = _vec_add(wrist, _mat3_vec(r_hand, (0.0, 0.0, -lh_vis)))
    # Titik sudut telapak tangan (lebar +/- 0.04 m sepanjang Y lokal, tebal +/- 0.012 m) untuk menggambar telapak 3D yang jelas
    w_half = 0.038
    palm_ulnar_base = _vec_add(wrist, _mat3_vec(r_hand, (0.0, -w_half, -0.01)))
    palm_radial_base = _vec_add(wrist, _mat3_vec(r_hand, (0.0, w_half, -0.01)))
    palm_ulnar_tip = _vec_add(wrist, _mat3_vec(r_hand, (0.0, -w_half * 0.85, -lh_vis * 0.65)))
    palm_radial_tip = _vec_add(wrist, _mat3_vec(r_hand, (0.0, w_half * 0.85, -lh_vis * 0.65)))

    return {
        "shoulder": shoulder,
        "elbow": elbow,
        "wrist": wrist,
        "hand_tip": hand_tip,
        "palm_quad": [palm_ulnar_base, palm_radial_base, palm_radial_tip, palm_ulnar_tip],
    }
