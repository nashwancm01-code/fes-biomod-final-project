"""
Simulasi Model Muskuloskeletal Lengan Atas 7-Sendi / 15-Otot & Kontrol FES (PID + CHR)
beserta Visualisasi 3D Lengan Atas & Pergelangan Tangan.
"""

import csv
import io
import math
from pathlib import Path
from typing import Dict, List

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.pid_controller import compute_chr_gains, estimate_step_characteristics
from src.simulation import (
    compute_tracking_metrics,
    forward_kinematics_3d,
    run_closed_loop_pid,
    run_open_loop_ramp,
    run_open_loop_step,
)
from src.subject_params import (
    FCR_INDEX_1BASED,
    JOINT_NAMES,
    MUSCLE_NAMES,
    SUBJECT_CATALOG,
    get_subject_params,
    recruitment_curve,
)
from src.viewer_3d import build_arm_3d_html


st.set_page_config(
    page_title="FES Biomodeling Simulator",
    page_icon="🦾",
    layout="wide",
)

REF_DIR = Path(r"d:\Final Project Biomodelling (B)")


def _trace_to_dict(trace) -> Dict:
    return {
        "time_s": trace.time_s,
        "stim_u": trace.stim_u,
        "target_deg": trace.target_deg,
        "activation_target": trace.activation_target,
        "rad_joints": trace.rad_joints,
        "deg_joints": trace.deg_joints,
        "wrist_deg": trace.wrist_deg,
        "wrist_active_torque": trace.wrist_active_torque,
        "wrist_passive_torque": trace.wrist_passive_torque,
    }


@st.cache_data(show_spinner="Menjalankan simulasi Open-Loop...")
def cached_open_loop(
    mode: str,
    subject_id: int,
    muscle_idx: int,
    duration_s: float,
    step_amp: float,
    matlab_compat: bool,
    _cache_ver: int = 2,
) -> Dict:
    if mode == "Ramp":
        tr = run_open_loop_ramp(
            subject_id=subject_id,
            muscle_index_1based=muscle_idx,
            duration_s=duration_s,
            matlab_vel_compat=matlab_compat,
        )
    else:
        tr = run_open_loop_step(
            subject_id=subject_id,
            muscle_index_1based=muscle_idx,
            duration_s=duration_s,
            step_amplitude=step_amp,
            matlab_vel_compat=matlab_compat,
        )
    return _trace_to_dict(tr)


@st.cache_data(show_spinner="Menghitung penalaan CHR...")
def cached_chr_from_step(subject_id: int, muscle_idx: int, matlab_compat: bool) -> Dict:
    tr = run_open_loop_step(
        subject_id=subject_id,
        muscle_index_1based=muscle_idx,
        duration_s=30.0,
        step_amplitude=1.0,
        matlab_vel_compat=matlab_compat,
    )
    ch = estimate_step_characteristics(tr.time_s, tr.stim_u, tr.wrist_deg)
    gains = compute_chr_gains(ch, control_dt=0.05, use_degree_units=True)
    return {
        "steady_state_deg": ch.steady_state_deg,
        "gain_k_deg": ch.gain_k_deg,
        "delay_l_s": ch.delay_l_s,
        "time_const_t_s": ch.time_const_t_s,
        "rise_time_s": ch.rise_time_s,
        "fall_time_s": ch.fall_time_s,
        "kp": gains.kp,
        "ki": gains.ki,
        "kd": gains.kd,
    }


@st.cache_data(show_spinner="Menjalankan simulasi Closed-Loop PID...")
def cached_closed_loop(
    subject_id: int,
    muscle_idx: int,
    kp: float,
    ki: float,
    kd: float,
    pattern: str,
    amp_deg: float,
    base_deg: float,
    period_s: float,
    delay_start_s: float,
    duration_s: float,
    anti_windup: bool,
    matlab_compat: bool,
    _cache_ver: int = 2,
) -> Dict:
    tr = run_closed_loop_pid(
        subject_id=subject_id,
        kp=kp,
        ki=ki,
        kd=kd,
        pattern=pattern,  # type: ignore[arg-type]
        amplitude_deg=amp_deg,
        baseline_deg=base_deg,
        period_s=period_s,
        delay_start_s=delay_start_s,
        duration_s=duration_s,
        muscle_index_1based=muscle_idx,
        anti_windup=anti_windup,
        matlab_vel_compat=matlab_compat,
    )
    d = _trace_to_dict(tr)
    d["metrics"] = compute_tracking_metrics(tr.target_deg, tr.wrist_deg, tr.time_s, t_eval_start=delay_start_s)
    return d


def _build_csv_bytes(trace_dict: Dict) -> bytes:
    """Menyusun hasil simulasi ke format CSV 16 kolom."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Time", "Stim",
        "Rad", "Rad2", "Rad3", "Rad4", "Rad5", "Rad6", "Rad7",
        "Deg1", "Deg2", "Deg3", "Deg4", "Deg5", "Deg6", "Deg7",
    ])
    for t, u, rads, degs in zip(
        trace_dict["time_s"],
        trace_dict["stim_u"],
        trace_dict["rad_joints"],
        trace_dict["deg_joints"],
    ):
        writer.writerow([f"{t:.6f}", f"{u:.6f}", *[f"{r:.12g}" for r in rads], *[f"{d:.12g}" for d in degs]])
    return buf.getvalue().encode("utf-8")


def _build_3d_frames(
    trace_dict: Dict,
    include_target: bool = False,
    step_stride: int = 25,
    elbow_offset_deg: float = 90.0,
) -> List[Dict]:
    """Menyiapkan frame kinematika 3D tiap 25 ms untuk pemutaran animasi."""
    frames: List[Dict] = []
    offset_rad = math.radians(elbow_offset_deg)
    n = len(trace_dict["time_s"])
    act_tor = trace_dict.get("wrist_active_torque", [])
    pas_tor = trace_dict.get("wrist_passive_torque", [])
    for idx in range(0, n, step_stride):
        rads = trace_dict["rad_joints"][idx]
        degs = trace_dict["deg_joints"][idx]
        fk = forward_kinematics_3d(rads, elbow_display_offset_rad=offset_rad)
        frames.append({
            "t": round(trace_dict["time_s"][idx], 3),
            "stim": round(trace_dict["stim_u"][idx], 4),
            "deg4": round(degs[3], 2),
            "deg5": round(degs[4], 2),
            "deg6": round(degs[5], 2),
            "deg7": round(degs[6], 2),
            "target_deg": round(trace_dict["target_deg"][idx], 2) if include_target else None,
            "active_t": round(act_tor[idx], 4) if idx < len(act_tor) else 0.0,
            "passive_t": round(pas_tor[idx], 4) if idx < len(pas_tor) else 0.0,
            "shoulder": [round(v, 4) for v in fk["shoulder"]],
            "elbow": [round(v, 4) for v in fk["elbow"]],
            "wrist": [round(v, 4) for v in fk["wrist"]],
            "hand_tip": [round(v, 4) for v in fk["hand_tip"]],
            "palm_quad": [[round(v, 4) for v in pt] for pt in fk["palm_quad"]],
        })
    return frames


# ==============================================================================
# SIDEBAR KONFIGURASI
# ==============================================================================
st.sidebar.title("Pengaturan Simulasi")
subject_id = st.sidebar.selectbox(
    "Subjek",
    options=list(SUBJECT_CATALOG.keys()),
    format_func=lambda sid: f"{sid}. {SUBJECT_CATALOG[sid][0]}",
    index=0,
)

muscle_idx = st.sidebar.selectbox(
    "Otot Stimulasi",
    options=list(range(1, 16)),
    format_func=lambda idx: f"{idx}. {MUSCLE_NAMES[idx - 1]}",
    index=FCR_INDEX_1BASED - 1,
)

subj_params = get_subject_params(subject_id, dt=0.001)
st.sidebar.markdown("---")
st.sidebar.subheader("Parameter Subjek")
st.sidebar.markdown(
    f"- **Kategori:** {subj_params.group}\n"
    f"- **dUc / dUh:** `{subj_params.d_uc[7]:.3f}` / `{subj_params.d_uh[7]:.3f}`\n"
    f"- **dXc / dYc:** `{subj_params.d_xc[7]:.3f}` / `{subj_params.d_yc[7]:.3f}`\n"
    f"- **Time Delay:** `{subj_params.dead_time_ms:.0f} ms`\n"
    f"- **Tr / Tf:** `{subj_params.tr} s` / `{subj_params.tf} s`"
)

with st.sidebar.expander("Pengaturan Lanjutan"):
    matlab_compat = st.checkbox(
        "Kompatibilitas Velocity-Force MATLAB",
        value=True,
        help="Aktifkan untuk menyamakan evaluasi kecepatan kontraksi vektor penuh pada model referensi.",
    )


# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.title("Simulasi Model Muskuloskeletal & Kontrol FES Lengan Atas")

tab_recruit, tab_open, tab_pid, tab_3d = st.tabs([
    "Kurva Rekrutmen & Model",
    "Simulasi Open-Loop",
    "Kontrol Closed-Loop (PID + CHR)",
    "Visualisasi 3D Lengan",
])


# ==============================================================================
# TAB 1: KURVA REKRUTMEN & ANATOMI MODEL
# ==============================================================================
with tab_recruit:
    col_left, col_right = st.columns([1.25, 1.0])
    with col_left:
        st.subheader(f"Kurva Rekrutmen Statis — {subj_params.label}")
        u_grid = [round(i / 100.0, 2) for i in range(101)]
        s_selected = [round(recruitment_curve(subj_params, FCR_INDEX_1BASED, u)[7], 4) for u in u_grid]

        sel_col = f"Terpilih (S{subject_id})"
        data_dict: Dict[str, List[float]] = {"u": u_grid, sel_col: s_selected}
        series_cols = [sel_col]
        color_domain = [sel_col]
        color_range = ["#2563eb"]
        dash_range: List[List[int]] = [[1, 0]]

        if subject_id != 1:
            s1_params = get_subject_params(1)
            data_dict["S1 (Sehat)"] = [round(recruitment_curve(s1_params, FCR_INDEX_1BASED, u)[7], 4) for u in u_grid]
            series_cols.append("S1 (Sehat)")
            color_domain.append("S1 (Sehat)")
            color_range.append("#16a34a")
            dash_range.append([6, 4])
        if subject_id != 16:
            as6_params = get_subject_params(16)
            data_dict["AS6 (Hemiplegic)"] = [round(recruitment_curve(as6_params, FCR_INDEX_1BASED, u)[7], 4) for u in u_grid]
            series_cols.append("AS6 (Hemiplegic)")
            color_domain.append("AS6 (Hemiplegic)")
            color_range.append("#dc2626")
            dash_range.append([2, 3])

        df_rec = pd.DataFrame(data_dict)
        df_long = df_rec.melt(id_vars="u", value_vars=series_cols, var_name="Subjek", value_name="s_u")
        df_end = df_long[df_long["u"] == 1.0].copy()
        df_end["label_txt"] = df_end["s_u"].map(lambda v: f"{v:.3f}")

        hover = alt.selection_point(fields=["u"], nearest=True, on="pointerover", empty=False)
        color_scale = alt.Scale(domain=color_domain, range=color_range)
        dash_scale = alt.Scale(domain=color_domain, range=dash_range)

        lines = (
            alt.Chart(df_long)
            .mark_line(strokeWidth=2.6)
            .encode(
                x=alt.X(
                    "u:Q",
                    title="Normalized Stimulation Intensity (u)",
                    scale=alt.Scale(domain=[0, 1.12]),
                    axis=alt.Axis(values=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
                ),
                y=alt.Y("s_u:Q", title="Normalized Muscle Recruitment s(u)"),
                color=alt.Color("Subjek:N", scale=color_scale, legend=alt.Legend(orient="top-left")),
                strokeDash=alt.StrokeDash("Subjek:N", scale=dash_scale, legend=None),
            )
        )

        end_dots = (
            alt.Chart(df_end)
            .mark_circle(size=55)
            .encode(x="u:Q", y="s_u:Q", color=alt.Color("Subjek:N", scale=color_scale, legend=None))
        )

        end_labels = (
            alt.Chart(df_end)
            .mark_text(align="left", dx=7, fontSize=11, fontWeight="bold")
            .encode(x="u:Q", y="s_u:Q", text="label_txt:N", color=alt.Color("Subjek:N", scale=color_scale, legend=None))
        )

        hover_dots = (
            alt.Chart(df_long)
            .mark_circle(size=65)
            .encode(
                x="u:Q",
                y="s_u:Q",
                color=alt.Color("Subjek:N", scale=color_scale, legend=None),
                opacity=alt.condition(hover, alt.value(1.0), alt.value(0.0)),
            )
        )

        tooltip_fields = [alt.Tooltip("u:Q", title="Stimulasi (u)", format=".2f")] + [
            alt.Tooltip(f"{col}:Q", title=col, format=".4f") for col in series_cols
        ]
        hover_rule = (
            alt.Chart(df_rec)
            .mark_rule(color="#64748b", strokeDash=[3, 3])
            .encode(
                x="u:Q",
                opacity=alt.condition(hover, alt.value(0.8), alt.value(0.0)),
                tooltip=tooltip_fields,
            )
            .add_params(hover)
        )

        chart_rec = (
            (lines + end_dots + end_labels + hover_dots + hover_rule)
            .properties(height=360)
        )
        st.altair_chart(chart_rec, use_container_width=True)

        # Ringkasan angka spesifik subjek terpilih di bawah grafik
        u_active = next((u for u, s in zip(u_grid, s_selected) if s > 0.0), 1.0)
        s_mid = s_selected[50]  # nilai pada u = 0.50
        s_max = s_selected[-1]  # nilai pada u = 1.00
        rm1, rm2, rm3 = st.columns(3)
        rm1.metric("Ambang Aktif (s > 0)", f"u = {u_active:.2f}")
        rm2.metric("Nilai di u = 0.50", f"{s_mid:.4f}")
        rm3.metric("Maksimum di u = 1.00", f"{s_max:.4f}")

    with col_right:
        st.subheader("Struktur Model Muskuloskeletal")
        st.markdown(
            """
            1. **Kurva Rekrutmen:** Memetakan intensitas stimulasi $u \\in [0, 1]$ ke sinyal rekrutmen $s(u)$.
            2. **Time Delay & Aktivasi:** Penundaan $50\\text{ ms}$ dilanjutkan dinamika aktivasi orde-1 ($T_r = 0.02\\text{ s}$, $T_f = 0.2\\text{ s}$).
            3. **Model Otot Hill-Type:** Gaya otot dihitung dari $F_m = A \\cdot k(l) \\cdot h(v) \\cdot F_{\\max}$.
            4. **Dinamika 4-DOF & RK4:** Integrasi persamaan gerak sendi pada $1\\text{ kHz}$ ($dt = 0.001\\text{ s}$).
            """
        )
        df_joints = pd.DataFrame({"Sendi": list(range(1, 8)), "Deskripsi Anatomi": list(JOINT_NAMES)})
        st.dataframe(df_joints, hide_index=True, use_container_width=True)


# ==============================================================================
# TAB 2: SIMULASI OPEN-LOOP (RAMP & STEP)
# ==============================================================================
with tab_open:
    has_local_ref = (REF_DIR / "Ramp Response Subject 1, FCR.csv").exists()
    cols_ol = st.columns([1.1, 1.0, 1.0, 1.1] if has_local_ref else [1.1, 1.0, 1.0])
    with cols_ol[0]:
        ol_mode = st.radio("Jenis Uji", ["Ramp", "Step"], horizontal=True)
    with cols_ol[1]:
        ol_dur = st.number_input("Durasi Simulasi (s)", min_value=5.0, max_value=40.0, value=30.0, step=5.0)
    with cols_ol[2]:
        ol_step_amp = st.slider("Amplitudo Step (u)", 0.1, 1.0, 1.0, 0.05, disabled=(ol_mode == "Ramp"))
    compare_csv = False
    if has_local_ref:
        with cols_ol[3]:
            compare_csv = st.checkbox("Overlay Referensi CSV (S1)", value=(subject_id == 1 and muscle_idx == 8))

    ol_trace = cached_open_loop(ol_mode, subject_id, muscle_idx, float(ol_dur), float(ol_step_amp), matlab_compat)
    st.session_state["last_open_trace"] = ol_trace

    if ol_mode == "Step":
        ch = estimate_step_characteristics(ol_trace["time_s"], ol_trace["stim_u"], ol_trace["wrist_deg"])
        chr_preview = compute_chr_gains(ch, control_dt=0.05, use_degree_units=True)
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Steady-State", f"{ch.steady_state_deg:.2f}°")
        m2.metric("Gain Statis K", f"{ch.gain_k_deg:.2f} °/u")
        m3.metric("Latency L", f"{ch.delay_l_s:.3f} s")
        m4.metric("Time Const T", f"{ch.time_const_t_s:.3f} s")
        m5.metric("Rise Time", f"{ch.rise_time_s:.3f} s")
        m6.metric("Fall Time", f"{ch.fall_time_s:.3f} s")
        st.caption(
            f"Estimasi Gain CHR (Δt = 0.05 s): "
            f"`Kp = {chr_preview.kp:.4f}`, `Ki = {chr_preview.ki:.4f}`, `Kd = {chr_preview.kd:.4f}`"
        )

    fig_ol, axes_raw = plt.subplots(
        1,
        2 if ol_mode == "Ramp" else 1,
        figsize=(11 if ol_mode == "Ramp" else 9, 4.2),
    )
    axes = list(axes_raw) if ol_mode == "Ramp" else [axes_raw]

    ax_time = axes[0]
    ax_time.plot(ol_trace["time_s"], ol_trace["wrist_deg"], color="#2563eb", linewidth=2.2, label="Wrist Angle (deg)")

    if compare_csv:
        csv_name = "Ramp Response Subject 1, FCR.csv" if ol_mode == "Ramp" else "Step Response Subject 1, FCR.csv"
        csv_path = REF_DIR / csv_name
        if csv_path.exists():
            ref_df = pd.read_csv(csv_path)
            ax_time.plot(ref_df["Time"], ref_df["Deg6"], "--", color="#ef4444", linewidth=1.6, label="Referensi CSV (deg)")
            n_cmp = min(len(ref_df), len(ol_trace["wrist_deg"]))
            max_diff = max(abs(float(ref_df["Deg6"].iloc[i]) - ol_trace["wrist_deg"][i]) for i in range(n_cmp))
            st.caption(f"Deviasi maksimum terhadap referensi CSV: `{max_diff:.2e}°`")

    ax_time_r = ax_time.twinx()
    ax_time_r.plot(ol_trace["time_s"], ol_trace["stim_u"], color="#16a34a", alpha=0.65, linewidth=1.5, label="Stimulasi u(t)")
    ax_time.set_xlabel("Time (s)")
    ax_time.set_ylabel("Wrist Palmar Flexion Angle (deg)", color="#2563eb")
    ax_time_r.set_ylabel("Norm. Stimulation u", color="#16a34a")
    ax_time.set_title(f"{ol_mode} Response — Subjek {subject_id}, {MUSCLE_NAMES[muscle_idx - 1]}")
    ax_time.grid(True, linestyle="--", alpha=0.35)
    h1, l1 = ax_time.get_legend_handles_labels()
    h2, l2 = ax_time_r.get_legend_handles_labels()
    ax_time.legend(h1 + h2, l1 + l2, loc="upper left")

    if ol_mode == "Ramp":
        ax_io = axes[1]
        ax_io.plot(ol_trace["stim_u"], ol_trace["wrist_deg"], color="#7c3aed", linewidth=2.2)
        ax_io.set_xlabel("Normalized Stimulation Intensity u")
        ax_io.set_ylabel("Wrist Joint Angle (deg)")
        ax_io.set_title("Karakteristik Statis (Sudut vs Stimulasi)")
        ax_io.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout()
    st.pyplot(fig_ol)
    plt.close(fig_ol)

    st.download_button(
        label=f"Unduh Data {ol_mode} (.csv)",
        data=_build_csv_bytes(ol_trace),
        file_name=f"{ol_mode}_Response_Subject_{subject_id}.csv",
        mime="text/csv",
    )


# ==============================================================================
# TAB 3: KONTROL CLOSED-LOOP (PID + CHR + LIMITER [0, 1])
# ==============================================================================
with tab_pid:
    chr_info = cached_chr_from_step(subject_id, muscle_idx, matlab_compat)

    col_cfg1, col_cfg2, col_cfg3 = st.columns([1.0, 1.0, 1.1])
    with col_cfg1:
        tune_mode = st.radio("Metode Penalaan", ["Auto CHR", "Manual"], horizontal=True)
        anti_windup = st.checkbox("Anti-Windup (Limiter [0, 1])", value=True)
        st.caption(
            f"Parameter Plant (S{subject_id}): `K = {chr_info['gain_k_deg']:.2f}`, "
            f"`L = {chr_info['delay_l_s']:.3f} s`, `T = {chr_info['time_const_t_s']:.3f} s`"
        )

    with col_cfg2:
        if tune_mode == "Auto CHR":
            kp_val, ki_val, kd_val = chr_info["kp"], chr_info["ki"], chr_info["kd"]
            st.metric("Kp", f"{kp_val:.5f}")
            st.metric("Ki", f"{ki_val:.5f}")
            st.metric("Kd", f"{kd_val:.5f}")
        else:
            kp_val = st.number_input("Kp", min_value=0.0, max_value=2.0, value=round(chr_info["kp"], 5), step=0.005, format="%.5f")
            ki_val = st.number_input("Ki", min_value=0.0, max_value=2.0, value=round(chr_info["ki"], 5), step=0.001, format="%.5f")
            kd_val = st.number_input("Kd", min_value=0.0, max_value=2.0, value=round(chr_info["kd"], 5), step=0.005, format="%.5f")

    with col_cfg3:
        ref_pattern = st.selectbox(
            "Pola Target Referensi",
            ["sine", "step", "triangle"],
            format_func=lambda p: {"sine": "Sinusoidal", "step": "Step Target", "triangle": "Segitiga"}[p],
        )
        ref_amp = st.slider("Amplitudo Target (deg)", 5.0, 45.0, 30.0 if subject_id != 16 else 20.0, 1.0)
        ref_period = st.select_slider(
            "Periode Gelombang (s)",
            options=[2.0, 4.0, 8.0, 10.0, 16.0],
            value=8.0 if subject_id != 16 else 10.0,
        )
        cl_dur = st.slider("Durasi Simulasi (s)", 10.0, 30.0, 20.0, 2.0)

    cl_trace = cached_closed_loop(
        subject_id=subject_id,
        muscle_idx=muscle_idx,
        kp=float(kp_val),
        ki=float(ki_val),
        kd=float(kd_val),
        pattern=ref_pattern,
        amp_deg=float(ref_amp),
        base_deg=0.0,
        period_s=float(ref_period),
        delay_start_s=1.0,
        duration_s=float(cl_dur),
        anti_windup=anti_windup,
        matlab_compat=matlab_compat,
    )
    st.session_state["last_closed_trace"] = cl_trace

    met = cl_trace["metrics"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Tracking RMSE (t ≥ 1 s)", f"{met['rmse_deg']:.2f}°")
    k2.metric("Mean Absolute Error (MAE)", f"{met['mae_deg']:.2f}°")
    k3.metric("Galat Maksimum", f"{met['max_err_deg']:.2f}°")

    fig_pid, (ax_ang, ax_ctrl) = plt.subplots(
        2, 1, figsize=(10, 6.0), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]}
    )
    ax_ang.plot(cl_trace["time_s"], cl_trace["target_deg"], "--", color="#64748b", linewidth=1.8, label="Target θd (deg)")
    ax_ang.plot(cl_trace["time_s"], cl_trace["wrist_deg"], color="#2563eb", linewidth=2.2, label="Aktual θ (deg)")
    ax_ang.set_ylabel("Wrist Angle (deg)")
    ax_ang.set_title(f"Closed-Loop PID (20 Hz) — Subjek {subject_id}, Periode {ref_period} s")
    ax_ang.grid(True, linestyle="--", alpha=0.35)
    ax_ang.legend(loc="upper right")

    ax_ctrl.plot(cl_trace["time_s"], cl_trace["stim_u"], color="#16a34a", linewidth=1.6, label="Sinyal Kontrol u [0, 1]")
    ax_ctrl.plot(cl_trace["time_s"], cl_trace["activation_target"], color="#f59e0b", linewidth=1.6, alpha=0.85, label="Aktivasi Otot A(t)")
    ax_ctrl.set_xlabel("Time (s)")
    ax_ctrl.set_ylabel("Normalized [0..1]")
    ax_ctrl.set_ylim(-0.05, 1.08)
    ax_ctrl.grid(True, linestyle="--", alpha=0.35)
    ax_ctrl.legend(loc="upper right")

    plt.tight_layout()
    st.pyplot(fig_pid)
    plt.close(fig_pid)


# ==============================================================================
# TAB 4: VISUALISASI 3D LENGAN ATAS & PERGELANGAN TANGAN
# ==============================================================================
with tab_3d:
    st.subheader("Visualisasi 3D Lengan Atas & Pergelangan Tangan")
    c3d_1, c3d_2 = st.columns([1.4, 1.0])
    with c3d_1:
        source_opt = st.radio(
            "Sumber Gerakan 3D",
            ["Closed-Loop PID", "Open-Loop", "Kontrol Sendi Manual"],
            horizontal=True,
        )
    with c3d_2:
        elbow_pose_deg = st.slider("Orientasi Dasar Siku (deg)", 0, 120, 90, 5)

    if source_opt == "Kontrol Sendi Manual":
        m1, m2, m3, m4 = st.columns(4)
        j4_deg = m1.slider("Elbow Flex/Ext (J4)", -20.0, 60.0, 0.0, 1.0)
        j5_deg = m2.slider("Forearm Pro/Sup (J5)", -60.0, 60.0, 0.0, 1.0)
        j6_deg = m3.slider("Wrist Dorsi/Palmar (J6)", -45.0, 60.0, 25.0, 1.0)
        j7_deg = m4.slider("Wrist Ulnar/Radial (J7)", -30.0, 30.0, 0.0, 1.0)

        manual_rads = [0.0, 0.0, 0.0, math.radians(j4_deg), math.radians(j5_deg), math.radians(j6_deg), math.radians(j7_deg)]
        fk_manual = forward_kinematics_3d(manual_rads, elbow_display_offset_rad=math.radians(elbow_pose_deg))
        frames_3d = [{
            "t": 0.0,
            "stim": 0.0,
            "deg4": j4_deg,
            "deg5": j5_deg,
            "deg6": j6_deg,
            "deg7": j7_deg,
            "target_deg": None,
            "active_t": 0.0,
            "passive_t": 0.0,
            "shoulder": [round(v, 4) for v in fk_manual["shoulder"]],
            "elbow": [round(v, 4) for v in fk_manual["elbow"]],
            "wrist": [round(v, 4) for v in fk_manual["wrist"]],
            "hand_tip": [round(v, 4) for v in fk_manual["hand_tip"]],
            "palm_quad": [[round(v, 4) for v in pt] for pt in fk_manual["palm_quad"]],
        }]
        html_3d = build_arm_3d_html(frames_3d, height_px=580, title="Kontrol Sendi Manual 7-DOF")
    elif source_opt == "Closed-Loop PID":
        trace_src = st.session_state.get("last_closed_trace", cl_trace)
        frames_3d = _build_3d_frames(trace_src, include_target=True, step_stride=25, elbow_offset_deg=elbow_pose_deg)
        html_3d = build_arm_3d_html(frames_3d, height_px=580, title=f"Animasi 3D Closed-Loop PID — Subjek {subject_id}")
    else:
        trace_src = st.session_state.get("last_open_trace", ol_trace)
        frames_3d = _build_3d_frames(trace_src, include_target=False, step_stride=30, elbow_offset_deg=elbow_pose_deg)
        html_3d = build_arm_3d_html(frames_3d, height_px=580, title=f"Animasi 3D Open-Loop {ol_mode} — Subjek {subject_id}")

    components.html(html_3d, height=605, scrolling=False)
