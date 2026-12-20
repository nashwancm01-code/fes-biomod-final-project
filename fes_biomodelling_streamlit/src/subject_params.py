"""
Modul Parameter Subjek, Indeks Anatomi, dan Kurva Rekrutmen Otot FES.
Diporting secara langsung (from scratch) dari `Info.m`, `SubjectParam.m`, dan `RecruitmentCurve.m`.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple


# --- Pemetaan Indeks Sendi (sesuai Info.m & Gambar 2 PDF) ---
# Indeks internal menggunakan 0..6 (mengikuti array 1..7 di MATLAB)
JOINT_NAMES: Tuple[str, ...] = (
    "Shoulder Adduction / Abduction (Fixed)",      # Sendi 1
    "Shoulder Extension / Flexion (Fixed)",        # Sendi 2
    "Shoulder Internal / External Rot. (Fixed)",   # Sendi 3
    "Elbow Extension / Flexion",                   # Sendi 4
    "Forearm Pronation / Supination",              # Sendi 5
    "Wrist Dorsiflexion / Palmar Flexion",         # Sendi 6 (Target utama FCR)
    "Wrist Ulnar / Radial Deviation",              # Sendi 7
)

# --- Pemetaan 15 Otot Lengan Atas & Bawah (sesuai Info.m & Tabel 1 PDF) ---
MUSCLE_NAMES: Tuple[str, ...] = (
    "BRA (Brachialis)",                            # 1
    "BIClh (Biceps Long Head)",                    # 2
    "BICsh (Biceps Short Head)",                   # 3
    "ECRB (Extensor Carpi Radialis Brevis)",       # 4
    "ECRL (Extensor Carpi Radialis Longus)",       # 5
    "ECU (Extensor Carpi Ulnaris)",                # 6
    "FCU (Flexor Carpi Ulnaris)",                  # 7
    "FCR (Flexor Carpi Radialis)",                 # 8 -> Otot target default (indeks 0-based = 7)
    "TRImh (Triceps Medial Head)",                 # 9
    "TRIlh (Triceps Lateral Head)",                # 10
    "TRIth (Triceps Long Head)",                   # 11
    "BRD (Brachioradialis)",                       # 12
    "PT (Pronator Teres)",                         # 13
    "PQ (Pronator Quadratus)",                     # 14
    "SUP (Supinator)",                             # 15
)

FCR_INDEX_1BASED = 8
NUM_JOINTS = 7
NUM_MUSCLES = 15


@dataclass(frozen=True)
class SubjectParameters:
    """Parameter karakteristik subjek untuk kurva rekrutmen, time-delay, dan dinamika aktivasi."""

    subject_id: int
    label: str
    group: str
    # Parameter kurva rekrutmen (hanya otot FCR indeks ke-8 yang terisi di dataset dosen, lainnya 0)
    d_uc: Tuple[float, ...]
    d_uh: Tuple[float, ...]
    d_xc: Tuple[float, ...]
    d_yc: Tuple[float, ...]
    dead_time_ms: float
    dead_num: int
    tr: float  # Konstanta waktu naik aktivasi (Rise time constant, detik)
    tf: float  # Konstanta waktu turun aktivasi (Fall time constant, detik)


# Tabel parameter kurva rekrutmen FCR (indeks 8) untuk 16 subjek dari SubjectParam.m:
# (subject_id, label, kategori, dUc, dUh, dXc, dYc)
_RAW_SUBJECT_TABLE: Tuple[Tuple[int, str, str, float, float, float, float], ...] = (
    (1,  "S1 (Sehat)",              "Normal",     0.462,  6.700, 0.297, 0.025),
    (2,  "S2 (Sehat)",              "Normal",     0.453,  6.964, 0.297, 0.134),
    (3,  "S3 (Sehat)",              "Normal",     0.319,  3.362, 0.479, 0.239),
    (4,  "S4 (Sehat)",              "Normal",     0.582,  7.041, 0.517, 0.220),
    (5,  "S5 (Sehat)",              "Normal",     0.729,  4.310, 0.304, 0.018),
    (6,  "S6 (Fauzan - Sehat)",     "Normal",     0.430,  4.370, 0.550, 0.330),
    (7,  "S7 (Iguchi - Sehat)",     "Normal",     0.470,  4.450, 0.300, 0.200),
    (8,  "S8 (Yoshino - Sehat)",    "Normal",     0.290,  4.600, 0.470, 0.275),
    (9,  "S9 (Katayama - Sehat)",   "Normal",     0.275,  3.500, 0.450, 0.235),
    (10, "S10 (Toshinori - Sehat)", "Normal",     0.590,  3.300, 0.190, 0.075),
    (11, "AS1 (Subjek Akses)",      "Alternatif", 0.700,  6.000, 0.100, 0.100),
    (12, "AS2 (Subjek Akses)",      "Alternatif", 0.700,  3.000, 0.100, 0.100),
    (13, "AS3 (Subjek Akses)",      "Alternatif", 0.500,  3.000, 0.300, 0.300),
    (14, "AS4 (Subjek Akses)",      "Alternatif", 0.500, 12.000, 0.600, 0.300),
    (15, "AS5 (Subjek Akses)",      "Alternatif", 0.500, 12.000, 0.550, 0.000),
    (16, "AS6 (Hemiplegic / Paralyzed)", "Hemiplegia", 0.330, 4.370, 0.650, 0.230),
)

SUBJECT_CATALOG: Dict[int, Tuple[str, str]] = {
    row[0]: (row[1], row[2]) for row in _RAW_SUBJECT_TABLE
}


def _make_fcr_vector(val: float) -> Tuple[float, ...]:
    """Membuat vektor 15 elemen dengan nilai hanya pada indeks otot FCR (indeks 0-based = 7)."""
    vec = [0.0] * NUM_MUSCLES
    vec[FCR_INDEX_1BASED - 1] = val
    return tuple(vec)


def get_subject_params(subject_id: int, dt: float = 0.001) -> SubjectParameters:
    """
    Mengambil parameter subjek sesuai `SubjectParam(s_nIndex, dt)`.
    Note:
    - m_dDeadTime = 50 ms -> dead_num = round((1/1000)*(50/dt)) = 50 langkah pada dt = 0.001 s.
    - Tr = 0.02 s dan Tf = 0.2 s digunakan pada blok Activation Dynamics (Eq. 2 PDF).
    """
    for row in _RAW_SUBJECT_TABLE:
        sid, label, group, uc, uh, xc, yc = row
        if sid == subject_id:
            dead_ms = 50.0
            dead_num = int(round((1.0 / 1000.0) * (dead_ms / dt)))
            return SubjectParameters(
                subject_id=sid,
                label=label,
                group=group,
                d_uc=_make_fcr_vector(uc),
                d_uh=_make_fcr_vector(uh),
                d_xc=_make_fcr_vector(xc),
                d_yc=_make_fcr_vector(yc),
                dead_time_ms=dead_ms,
                dead_num=dead_num,
                tr=0.02,
                tf=0.2,
            )

    zeros = (0.0,) * NUM_MUSCLES
    return SubjectParameters(
        subject_id=subject_id,
        label=f"Unknown ({subject_id})",
        group="Unknown",
        d_uc=zeros,
        d_uh=zeros,
        d_xc=zeros,
        d_yc=zeros,
        dead_time_ms=0.0,
        dead_num=0,
        tr=0.0,
        tf=0.0,
    )


def recruitment_curve(
    params: SubjectParameters,
    muscle_index_1based: int,
    stim_intensity: float,
) -> List[float]:
    """
    Menghitung tingkat perekrutan serabut otot `dS` (0..1) dari intensitas stimulasi ter-normalisasi `u` (0..1).
    Sesuai `RecruitmentCurve.m` & Eq. (1) pada PDF:
        s(u) = max(0, Uc * tanh(Uh * (u - Xc)) + Yc)

    Khusus subjek 16 (hemiplegic/paralyzed AS6), terdapat perubahan parameter piecewise
    saat stimulasi FCR melewati ambang 0.6 dan 0.62 sesuai `RecruitmentCurve.m`.
    """
    stim = [0.0] * NUM_MUSCLES
    if 1 <= muscle_index_1based <= NUM_MUSCLES:
        stim[muscle_index_1based - 1] = float(stim_intensity)

    d_uc = list(params.d_uc)
    d_uh = list(params.d_uh)
    d_xc = list(params.d_xc)
    d_yc = list(params.d_yc)

    # Respons khusus pasien lumpuh (AS6): saturasi bertahap saat stimulasi > 0.6 dan > 0.62
    if params.subject_id == 16:
        fcr_stim = stim[FCR_INDEX_1BASED - 1]
        if fcr_stim > 0.6:
            d_uc[7], d_uh[7], d_xc[7], d_yc[7] = 0.500, 1.000, 0.000, 0.000
        if fcr_stim > 0.62:
            d_uc[7], d_uh[7], d_xc[7], d_yc[7] = 0.500, 1.000, 0.100, 0.100

    d_s = [0.0] * NUM_MUSCLES
    for i in range(NUM_MUSCLES):
        val = d_uc[i] * math.tanh(d_uh[i] * (stim[i] - d_xc[i])) + d_yc[i]
        d_s[i] = val if val >= 0.0 else 0.0
    return d_s
