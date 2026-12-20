"""
Kontroler PID Diskret, Limiter [0, 1], dan Penalaan Chien-Hrones-Reswick (CHR).
Diimplementasikan dari scratch berdasarkan blok diagram Gambar 7,
Persamaan (2.10), dan Persamaan (2.11) pada PDF `Musculoskeletal Model for FES Control.pdf`.
"""

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class StepCharacteristics:
    """Karakteristik respons undak (Step Response) untuk penalaan CHR."""

    steady_state_deg: float
    gain_k_deg: float       # Penguatan statis K (deg / unit input)
    gain_k_rad: float       # Penguatan statis K (rad / unit input)
    delay_l_s: float        # Time delay / latency L (detik)
    time_const_t_s: float   # Time constant T (detik)
    rise_time_s: float      # Waktu naik 10% -> 90% (detik)
    fall_time_s: float      # Waktu turun 90% -> 10% setelah input turun (detik)


@dataclass(frozen=True)
class PIDGains:
    kp: float
    ki: float
    kd: float
    control_dt: float


def estimate_step_characteristics(
    time_s: Sequence[float],
    input_u: Sequence[float],
    angle_deg: Sequence[float],
    t_step_on: float = 5.05,
    t_step_off: float = 25.0,
) -> StepCharacteristics:
    """
    Mengestimasi parameter (K, L, T, rise time, fall time) dari respons step open-loop
    menggunakan metode garis singgung / persentil standar (tanpa library eksternal).
    """
    import math

    # 1. Nilai steady state diambil dari rata-rata sesaat sebelum input dimatikan (22..24.8 s)
    ss_samples = [y for t, y in zip(time_s, angle_deg) if 22.0 <= t <= 24.8]
    y_ss = sum(ss_samples) / len(ss_samples) if ss_samples else max(angle_deg)
    u_active = max(input_u) if input_u else 1.0
    k_deg = y_ss / u_active if u_active > 0 else 0.0
    k_rad = math.radians(k_deg)

    # 2. Estimasi Rise Time (10% -> 90% y_ss) dan T, L pada fase naik
    t_10 = next((t for t, y in zip(time_s, angle_deg) if t >= t_step_on and y >= 0.10 * y_ss), t_step_on + 0.05)
    t_632 = next((t for t, y in zip(time_s, angle_deg) if t >= t_step_on and y >= 0.632 * y_ss), t_step_on + 0.25)
    t_90 = next((t for t, y in zip(time_s, angle_deg) if t >= t_step_on and y >= 0.90 * y_ss), t_step_on + 0.40)

    rise_time = max(0.001, t_90 - t_10)

    # Estimasi L (waktu dari step_on hingga mulai merespons signifikan / melewati ~2% y_ss atau intersepsi garis singgung)
    t_02 = next((t for t, y in zip(time_s, angle_deg) if t >= t_step_on and y >= 0.02 * y_ss), t_step_on + 0.05)
    # Metode 1st-order + dead-time: t_632 - t_step_on ≈ L + T, dengan L ≈ max(0.05, t_02 - t_step_on)
    delay_l = max(0.05, t_02 - t_step_on)
    time_const_t = max(0.05, (t_632 - t_step_on) - delay_l)

    # 3. Estimasi Fall Time (90% -> 10% setelah step dimatikan)
    t_fall_90 = next((t for t, y in zip(time_s, angle_deg) if t >= t_step_off and y <= 0.90 * y_ss), t_step_off)
    t_fall_10 = next((t for t, y in zip(time_s, angle_deg) if t >= t_step_off and y <= 0.10 * y_ss), t_step_off + 0.5)
    fall_time = max(0.001, t_fall_10 - t_fall_90)

    return StepCharacteristics(
        steady_state_deg=y_ss,
        gain_k_deg=k_deg,
        gain_k_rad=k_rad,
        delay_l_s=delay_l,
        time_const_t_s=time_const_t,
        rise_time_s=rise_time,
        fall_time_s=fall_time,
    )


def compute_chr_gains(
    char: StepCharacteristics,
    control_dt: float = 0.05,
    use_degree_units: bool = True,
) -> PIDGains:
    """
    Menghitung parameter PID awal dengan rumus Chien-Hrones-Reswick (CHR) Eq. (2.11) PDF:
        Kp = 0.6 * T / (K * L)
        Ki = 0.6 * dt / (K * L)
        Kd = 0.3 * T / (K * dt)

    Catatan:
    - Jika error kontroler dalam derajat (`e = target_deg - actual_deg`), gunakan K dalam deg/unit.
    - Jika dalam radian, gunakan K dalam rad/unit.
    """
    k_val = char.gain_k_deg if use_degree_units else char.gain_k_rad
    k_safe = max(1e-6, k_val)
    l_safe = max(1e-3, char.delay_l_s)
    t_safe = max(1e-3, char.time_const_t_s)

    kp = (0.6 * t_safe) / (k_safe * l_safe)
    ki = (0.6 * control_dt) / (k_safe * l_safe)
    kd = (0.3 * t_safe) / (k_safe * control_dt)
    return PIDGains(kp=kp, ki=ki, kd=kd, control_dt=control_dt)


class DiscretePIDController:
    """
    Kontroler PID Diskret + Limiter [0, 1] pada frekuensi 20 Hz (dt = 0.05 s)
    sesuai Persamaan (2.10) dan Gambar 7 pada PDF.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        u_min: float = 0.0,
        u_max: float = 1.0,
        anti_windup: bool = True,
    ) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.u_min = float(u_min)
        self.u_max = float(u_max)
        self.anti_windup = anti_windup

        self._integral_sum = 0.0
        self._prev_error = 0.0
        self._initialized = False

    def reset(self) -> None:
        self._integral_sum = 0.0
        self._prev_error = 0.0
        self._initialized = False

    def update(self, target: float, measured: float) -> tuple[float, float, float]:
        """
        Menghitung sinyal kontrol `u_limited` dalam rentang [0, 1].
        Mengembalikan tuple `(u_limited, u_raw_pid, error)`.
        """
        error = target - measured
        d_error = 0.0 if not self._initialized else (error - self._prev_error)
        self._initialized = True

        candidate_sum = self._integral_sum + error
        u_raw = self.kp * error + self.ki * candidate_sum + self.kd * d_error

        # Limiter [0, 1]: intensitas stimulasi listrik FES tidak boleh negatif atau > 1
        if u_raw > self.u_max:
            u_limited = self.u_max
            # Clamping anti-windup: jangan terus akumulasi integral jika sudah jenuh di atas
            if not self.anti_windup or error < 0.0:
                self._integral_sum = candidate_sum
        elif u_raw < self.u_min:
            u_limited = self.u_min
            if not self.anti_windup or error > 0.0:
                self._integral_sum = candidate_sum
        else:
            u_limited = u_raw
            self._integral_sum = candidate_sum

        self._prev_error = error
        return u_limited, u_raw, error
