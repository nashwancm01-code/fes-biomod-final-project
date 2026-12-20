"""
Skrip Verifikasi Mandiri: Membandingkan hasil simulasi Python (from scratch)
terhadap file CSV keluaran MATLAB dari dosen:
- `Ramp Response Subject 1, FCR.csv`
- `Step Response Subject 1, FCR.csv`
Serta menguji respons kontrol tertutup PID + CHR untuk Subjek 3 (sehat) dan Subjek 16 (AS6/paralyzed).
"""

import csv
import time
from pathlib import Path

from src.pid_controller import compute_chr_gains, estimate_step_characteristics
from src.simulation import (
    compute_tracking_metrics,
    run_closed_loop_pid,
    run_open_loop_ramp,
    run_open_loop_step,
)

REF_DIR = Path(r"d:\Final Project Biomodelling (B)")


def compare_with_csv(trace, csv_path: Path, label: str) -> None:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert len(rows) == len(trace.time_s), f"Length mismatch: {len(rows)} vs {len(trace.time_s)}"

    max_err_rad6 = 0.0
    max_err_deg6 = 0.0
    max_err_rad4 = 0.0
    max_err_stim = 0.0
    worst_t = 0.0

    for idx, row in enumerate(rows):
        err_stim = abs(float(row["Stim"]) - trace.stim_u[idx])
        err_rad4 = abs(float(row["Rad4"]) - trace.rad_joints[idx][3])
        err_rad6 = abs(float(row["Rad6"]) - trace.rad_joints[idx][5])
        err_deg6 = abs(float(row["Deg6"]) - trace.deg_joints[idx][5])

        if err_stim > max_err_stim:
            max_err_stim = err_stim
        if err_rad4 > max_err_rad4:
            max_err_rad4 = err_rad4
        if err_rad6 > max_err_rad6:
            max_err_rad6 = err_rad6
            worst_t = trace.time_s[idx]
        if err_deg6 > max_err_deg6:
            max_err_deg6 = err_deg6

    print(f"[{label}]")
    print(f"  Samples      : {len(rows)} (t = 0 .. {trace.time_s[-1]:.3f} s)")
    print(f"  Max |Stim|   : {max_err_stim:.3e}")
    print(f"  Max |Rad4|   : {max_err_rad4:.3e} rad")
    print(f"  Max |Rad6|   : {max_err_rad6:.3e} rad (at t={worst_t:.3f} s)")
    print(f"  Max |Deg6|   : {max_err_deg6:.3e} deg")
    print(f"  Final Deg6   : Py={trace.deg_joints[-1][5]:.9f}, CSV={float(rows[-1]['Deg6']):.9f}")


def main() -> None:
    print("=== 1. Verifikasi Open-Loop Ramp (Subject 1, FCR) ===")
    t0 = time.perf_counter()
    ramp_compat = run_open_loop_ramp(subject_id=1, matlab_vel_compat=True)
    dt_ramp = time.perf_counter() - t0
    print(f"  Runtime (30,001 langkah RK4 pure-Python): {dt_ramp:.3f} s")
    compare_with_csv(ramp_compat, REF_DIR / "Ramp Response Subject 1, FCR.csv", "Ramp matlab_vel_compat=True")

    ramp_fixed = run_open_loop_ramp(subject_id=1, matlab_vel_compat=False)
    compare_with_csv(ramp_fixed, REF_DIR / "Ramp Response Subject 1, FCR.csv", "Ramp matlab_vel_compat=False")

    print("\n=== 2. Verifikasi Open-Loop Step (Subject 1, FCR) ===")
    t0 = time.perf_counter()
    step_compat = run_open_loop_step(subject_id=1, matlab_vel_compat=True)
    dt_step = time.perf_counter() - t0
    print(f"  Runtime (30,001 langkah RK4 pure-Python): {dt_step:.3f} s")
    compare_with_csv(step_compat, REF_DIR / "Step Response Subject 1, FCR.csv", "Step matlab_vel_compat=True")

    step_fixed = run_open_loop_step(subject_id=1, matlab_vel_compat=False)
    compare_with_csv(step_fixed, REF_DIR / "Step Response Subject 1, FCR.csv", "Step matlab_vel_compat=False")

    print("\n=== 3. Uji Closed-Loop PID + CHR (S3 dan AS6) ===")
    for sid, amp, period in ((3, 30.0, 8.0), (16, 20.0, 10.0)):
        step_tr = run_open_loop_step(subject_id=sid)
        ch = estimate_step_characteristics(step_tr.time_s, step_tr.stim_u, step_tr.wrist_deg)
        gains = compute_chr_gains(ch, control_dt=0.05, use_degree_units=True)
        cl_tr = run_closed_loop_pid(
            subject_id=sid,
            kp=gains.kp,
            ki=gains.ki,
            kd=gains.kd,
            pattern="sine",
            amplitude_deg=amp,
            period_s=period,
            duration_s=20.0,
        )
        metrics = compute_tracking_metrics(cl_tr.target_deg, cl_tr.wrist_deg, cl_tr.time_s, t_eval_start=1.0)
        print(
            f"  Subject {sid:2d}: y_ss={ch.steady_state_deg:.2f} deg, L={ch.delay_l_s:.3f}s, T={ch.time_const_t_s:.3f}s "
            f"-> CHR (Kp={gains.kp:.4f}, Ki={gains.ki:.4f}, Kd={gains.kd:.4f}) "
            f"-> Sine(T={period}s, A={amp}deg) RMSE={metrics['rmse_deg']:.2f} deg"
        )


if __name__ == "__main__":
    main()
