"""
Persamaan Gerak Euler-Lagrange Lengan Atas 4-DOF (`MotionEquation.m`).
Menghitung percepatan sudut sendi [rad/s^2] untuk 7 sendi:
- Sendi 1..3 (Bahu): fixed (percepatan = 0.0).
- Sendi 4 (Siku fleksi/ekstensi), 5 (Lengan bawah pronasi/supinasi),
  6 (Pergelangan dorsifleksi/palmar fleksi), 7 (Pergelangan ulnar/radial):
  terkopel penuh via matriks inersia P(theta) dan vektor gaya Q(theta, dtheta, tau).
"""

import math
from typing import Sequence, Tuple

_cos = math.cos
_sin = math.sin

# Parameter kerangka standar dari `Musculoskeletal.m` baris 563-567:
# Baris: [Massa (kg), Panjang segmen (m), Jarak pusat massa (m), Inersia aksial IL (kg*m^2), Inersia transversal IT (kg*m^2)]
# Kolom: [Upper arm (u), Forearm (f), Hand (h)]
DEFAULT_SKELETON_PARAMS: Tuple[Tuple[float, float, float], ...] = (
    (0.0,   1.36,     0.53),      # Massa M
    (0.305, 0.265,    0.04),      # Panjang L
    (0.0,   0.11,     0.04),      # Pusat massa l / D
    (0.0,   0.000676, 0.000292),  # Inersia longitudinal IL
    (0.0,   0.00704,  0.000844),  # Inersia transversal IT
)


def compute_joint_accelerations(
    d_x: Sequence[float],
    d_v: Sequence[float],
    d_t: Sequence[float],
    sp: Sequence[Sequence[float]] = DEFAULT_SKELETON_PARAMS,
    def_gr: float = 9.8,
) -> Tuple[float, float, float, float, float, float, float]:
    """
    Menghitung percepatan sudut untuk ke-7 sendi sekaligus (identik dengan `MotionEquation.m`).
    Note: Menghitung P dan Q sekali untuk semua sendi 4..7 menjaga kesetaraan matematis
    penuh dengan MATLAB sambil menghindari redundansi pemanggilan fungsi per sendi.
    """
    x4, x5, x6, x7 = d_x[3], d_x[4], d_x[5], d_x[6]
    c4, c5, c6, c7 = _cos(x4), _cos(x5), _cos(x6), _cos(x7)
    s4, s5, s6, s7 = _sin(x4), _sin(x5), _sin(x6), _sin(x7)

    d4, d5, d6, d7 = d_v[3], d_v[4], d_v[5], d_v[6]
    t4, t5, t6, t7 = d_t[3], d_t[4], d_t[5], d_t[6]

    mf, mh = sp[0][1], sp[0][2]
    lf_seg = sp[1][1]
    lf, lh = sp[2][1], sp[2][2]
    ilf, ilh = sp[3][1], sp[3][2]
    itf, ith = sp[4][1], sp[4][2]
    g = def_gr

    # Subekspresi inersia gabungan yang sering muncul berulang pada matriks P & vektor Q
    mh_lh2 = mh * lh * lh
    inert_a = -mh_lh2 + ilh - ith
    inert_pos = -inert_a
    inert_2a = 2.0 * inert_a
    inert_2pos = -inert_2a
    ilh_m_ith = ilh - ith
    s5_2 = s5 * s5
    s6_2 = s6 * s6
    s7_2 = s7 * s7

    # Matriks inersia simetris P (4x4 untuk sendi 4..7) sesuai Eq. (9) PDF & MotionEquation.m
    p44 = (
        s6 * (s6 * (s5 * (s5 * (s7 * (s7 * inert_a) + inert_pos) + (s7 * (s7 * inert_pos) + inert_a)) + (s7 * (s5 * (c7 * (c5 * inert_2pos))))))
        + (mh * (lh * (lh * (1.0 - s5_2 * s7_2) + (2.0 * lf_seg * c6 * c7)) + (lf_seg * lf_seg))
           + (s7_2 * (s5_2 * ilh_m_ith) + (mf * lf * lf + itf + ith)))
    )
    p45 = c6 * (s7 * (s5 * (c7 * inert_a) + (s7 * (s6 * (c5 * inert_a)))) + (s6 * (c5 * inert_pos))) + (lh * (mh * (lf_seg * (c5 * c7 * s6 - s5 * s7))))
    p46 = s7 * (s6 * (c7 * (c5 * inert_pos)) + (s7 * (s5 * inert_a))) + (s5 * (lh * (mh * (lh + lf_seg * c6 * c7)) + ith))
    p47 = lh * (mh * (lf_seg * (-s5 * s6 * s7 + c5 * c7) + (c5 * c6 * lh))) + (ith * c5 * c6)

    p55 = s7 * (s7 * (s6_2 * inert_a + inert_pos)) + (s6_2 * inert_pos + (ilf + ilh))
    p56 = s7 * (c7 * (c6 * inert_a))
    p57 = s6 * (mh_lh2 + ith)

    p66 = s7_2 * inert_a + (mh_lh2 + ith)
    p77 = mh_lh2 + ith

    # Vektor gaya nonlinier + gravitasi + torsi Q4..Q7
    q4 = (
        mh * (
            lh * (
                c7 * (
                    s5 * (s6 * (lf_seg * (-d6 * d6 - d7 * d7) + (-c4 * g)) + (d7 * (-2.0 * lf_seg * d5 - 2.0 * d6 * lh * s7)))
                    + (c6 * (d6 * (c5 * (2.0 * lf_seg * d5 + d6 * lh * s7)) + (-g * s4)))
                )
                + (s7 * (c5 * (d7 * (-2.0 * d6 * lh * s6 * s7 - lf_seg * d7) + (-lf_seg * d5 * d5 - c4 * g)) + (-2.0 * lf_seg * c6 * d6 * d7 * s5)))
            )
            + (-lf_seg * g * s4)
        )
        + (d6 * (s7 * (c5 * (ith * (-2.0 * d7 * s6 * s7 + c6 * c7 * d6) + (ilh * (2.0 * d7 * s6 * s7 - c6 * c7 * d6))) + (s5 * (d7 * (c7 * (2.0 * ilh - 2.0 * ith))))) + (-ilh * c5 * d7 * s6))
           + (-mf * g * lf * s4 + t4))
    )
    q4 += d4 * (
        s6 * (
            s5 * (
                s7 * (
                    s5 * (c7 * (d5 * (-4.0 * mh_lh2 + 4.0 * ilh - 4.0 * ith) + (s6 * (d7 * inert_2a))) + (s7 * (d6 * (c6 * inert_2a))))
                    + (s7 * (c5 * (s6 * (d5 * inert_2a) + (d7 * (-4.0 * mh_lh2 + 4.0 * ilh)))))
                )
                + (c5 * (s6 * (d5 * inert_2pos) + (d7 * (2.0 * mh_lh2 - 2.0 * ilh))) + (s5 * (d6 * (c6 * inert_2pos))))
            )
            + (
                s7 * (c7 * (s6 * (d7 * inert_2pos) + (d5 * (2.0 * mh_lh2 - 2.0 * ilh))) + (s7 * (d6 * (c6 * inert_2pos))))
                + (d6 * (c6 * inert_2a + (-2.0 * lf_seg * mh * c7 * lh)))
            )
        )
        + (s7 * (c6 * (s5 * (d6 * (c7 * (c5 * (2.0 * mh_lh2 - 2.0 * ilh)))) + (-2.0 * lf_seg * mh * d7 * lh))))
    )
    q4 += d5 * (
        s7 * (
            c5 * (
                s7 * (d6 * (s6 * (s6 * inert_2pos + inert_2a) + (s5 * (d4 * inert_2a))))
                + (c7 * (c6 * (d5 * inert_a + (s6 * (d7 * inert_2a)))) + (-2.0 * lf_seg * mh * d7 * lh * s6))
            )
            + (s7 * (s5 * (c6 * (d7 * inert_2pos + (s6 * (d5 * inert_pos))))) + (2.0 * ith * c7 * d4 * s6))
        )
        + (
            s6 * (s5 * (d5 * (c6 * inert_a + (-lf_seg * mh * c7 * lh))) + (s6 * (d6 * (c5 * inert_2a))))
            + (s5 * (d7 * (c6 * (-2.0 * mh_lh2 + ilh - 2.0 * ith))) + (d6 * (c5 * (2.0 * mh_lh2 - ilh + 2.0 * ith))))
        )
        + (s5 * (d4 * (s7 * (c7 * (s5 * (d7 * inert_2a) + (2.0 * ith * c5 * c6 * d6)) + (-4.0 * ith * c5 * d7 * s6 * s7)) + (2.0 * ith * c5 * d7 * s6))))
    )

    q5 = (
        s7 * (d4 * (d4 * (s5 * (s7 * (c5 * (ith * (s6_2 + 1.0) + (ilh * (-s6_2 - 1.0) + mh_lh2))) + (s6 * (s5 * (c7 * (-2.0 * ilh + 2.0 * ith))))) + (s6 * (c7 * ilh_m_ith)))) + (mh * g * lh * s4 * s5))
        + (s6 * (c5 * (-ith * d4 * d4 * s5 * s6 - mh * c7 * g * lh * s4)) + t5)
    )
    q5 += s7 * (
        s6 * (
            c7 * (d4 * (s5 * (d6 * inert_2pos + (2.0 * mh * d4 * lh * lh * s5)) + (d7 * (c6 * (c5 * inert_2a)) + (-mh * d4 * lh * lh))) + (d6 * (d6 * inert_pos) + (s6 * (d7 * (d5 * inert_2a)))))
            + (s7 * (d6 * (d5 * (c6 * inert_2a) + (s6 * (d4 * (c5 * inert_2pos)))) + (mh * c5 * d4 * d4 * lh * lh * s5 * s6)))
        )
        + (d7 * (s7 * (c6 * (d6 * inert_2pos + (s5 * (d4 * inert_2pos)))) + (d5 * (c7 * inert_2pos))))
    ) + (
        s6 * (d6 * (d5 * (c6 * inert_2pos) + (s6 * (d4 * (c5 * inert_2a)))) + (s6 * (s5 * (d4 * (d4 * (c5 * (-mh_lh2 + ilh)))))))
        + (ilh * (d7 * (c6 * (d4 * s5 + d6)) + (-c5 * d4 * d6)))
    )

    q6 = (
        s6 * (d5 * (d5 * (c6 * (s7_2 * inert_pos + inert_a)) + (-2.0 * ith * c5 * d4 * s6 * s7_2)) + (-mh * c4 * c7 * g * lh))
        + (-mh * c6 * c7 * g * lh * s4 * s5 + t6)
    )
    q6 += d4 * (
        s6 * (
            s7 * (s7 * (d4 * (c6 * (s5_2 * inert_pos + inert_a) + (c5 * (d7 * inert_2a + (s6 * (d5 * (-2.0 * mh_lh2 + 2.0 * ilh)))))) + (s5 * (d5 * (c7 * inert_2a))))
            + (d4 * (c6 * (s5_2 * inert_a + inert_pos) + (lf_seg * mh * c7 * lh)) + (c5 * (s6 * (d5 * inert_2pos) + (d7 * (2.0 * mh_lh2 - ilh + 2.0 * ith)))))
        )
        + (s7 * (s5 * (c7 * (d4 * (c6 * (c5 * inert_a)) + (d7 * inert_2a))))) + (ilh * c5 * d5))
    ) + (
        d7 * (s7 * (d6 * (c7 * inert_2a) + (s7 * (d5 * (c6 * inert_2pos)))) + (d5 * (c6 * (-2.0 * mh_lh2 + ilh - 2.0 * ith))))
    )

    q7 = (
        s7 * (d6 * (d6 * (c7 * inert_pos) + (-2.0 * ith * c6 * d5 * s7)) + (lh * (g * (mh * (s4 * s5 * s6 - c4 * c6)))))
        + (-mh * c5 * c7 * g * lh * s4 + t7)
    )
    q7 += s7 * (
        d4 * (
            s5 * (d4 * (s6 * (s7 * (c5 * inert_2pos + (s6 * (s5 * (c7 * inert_pos)))) + (s5 * (c7 * inert_pos))) + (d6 * (c7 * inert_2pos) + (s7 * (d5 * (c6 * inert_2a)))))
            + (s6 * (c5 * (s7 * (d6 * inert_2pos) + (d5 * (c7 * (c6 * inert_2pos)))) + (s6 * (d4 * (c7 * inert_a)))) + (lf_seg * mh * c6 * d4 * lh))
        )
        + (d5 * (d5 * (c7 * (s6_2 * inert_pos + inert_a)) + (s7 * (d6 * (c6 * (-2.0 * mh_lh2 + 2.0 * ilh))))))
    )) + (
        d4 * (s6 * (c5 * (s5 * (d4 * inert_a) + (d6 * (-2.0 * mh_lh2 - 2.0 * ith + ilh)))) + (-ilh * c6 * d5 * s5))
        + (d6 * (d5 * (c6 * (2.0 * mh_lh2 + 2.0 * ith - ilh))))
    )

    q4, q5, q6, q7 = -q4, -q5, -q6, -q7

    # Penyelesaian simbolik P^-1 * (-Q) dari MotionEquation.m baris 64-80 (p67 == 0)
    denom = (
        p77 * (p45 * (2.0 * p46 * p56 - p45 * p66) + (p44 * (p55 * p66 - p56 * p56) - p46 * p46 * p55))
        + p47 * (p56 * (-2.0 * p46 * p57 + p47 * p56) + p66 * (-p47 * p55 + 2.0 * p45 * p57))
        + p57 * (p57 * (-p44 * p66 + p46 * p46))
    )

    acc4 = (p66 * (p57 * (p57 * q4 - p47 * q5 - p45 * q7) + p55 * (-p77 * q4 + p47 * q7) + p45 * p77 * q5) + p56 * (p77 * (p56 * q4 - p46 * q5 - p45 * q6) + p57 * (p46 * q7 + p47 * q6) - p47 * p56 * q7) + q6 * (p46 * (-p57 * p57 + p55 * p77))) / denom
    acc5 = (p47 * (p66 * (p47 * q5 - p57 * q4 - p45 * q7) + p56 * (-p47 * q6 + p46 * q7) + p46 * p57 * q6) + p77 * (p46 * (p46 * q5 - p56 * q4 - p45 * q6) + p66 * (-p44 * q5 + p45 * q4) + p44 * p56 * q6) + q7 * (p57 * (-p46 * p46 + p44 * p66))) / denom
    acc6 = (p47 * (p57 * (p56 * q4 + p46 * q5 - 2.0 * p45 * q6) + p55 * (p47 * q6 - p46 * q7) + p56 * (-p47 * q5 + p45 * q7)) + p77 * (p45 * (p45 * q6 - p46 * q5 - p56 * q4) + p55 * (-p44 * q6 + p46 * q4) + p44 * p56 * q5) + p57 * (p46 * (p45 * q7 - p57 * q4) + p44 * (-p56 * q7 + p57 * q6))) / denom
    acc7 = (p56 * (p47 * (p46 * q5 - p56 * q4 + p45 * q6) + q7 * (p44 * p56 - 2.0 * p45 * p46) + p57 * (p46 * q4 - p44 * q6)) + p66 * (p45 * (-p57 * q4 - p47 * q5 + p45 * q7) + p55 * (p47 * q4 - p44 * q7) + p44 * p57 * q5) + p46 * (q6 * (p45 * p57 - p47 * p55) + p46 * (-p57 * q5 + p55 * q7))) / denom

    return (0.0, 0.0, 0.0, acc4, acc5, acc6, acc7)
