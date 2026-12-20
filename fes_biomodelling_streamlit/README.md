# Simulasi Model Muskuloskeletal & Kontrol FES Lengan Atas (Python + Streamlit)

Proyek ini merupakan implementasi **from scratch** (tanpa *library* ODE solver atau kontroler PID eksternal) dari model muskuloskeletal lengan atas 7-sendi / 15-otot beserta sistem kontrol *Functional Electrical Stimulation* (FES) berbasis PID dan penalaan *Chien-Hrones-Reswick* (CHR).

Seluruh persamaan, parameter subjek (`S1–S10`, `AS1–AS5`, `AS6`), dinamika aktivasi, kurva *length-force* & *velocity-force*, *moment arm*, torsi pasif viskoelastik, persamaan gerak Lagrange 4-DOF, dan integrator Runge-Kutta Orde-4 (RK4) diporting secara langsung dari materi MATLAB & makalah *Musculoskeletal Model for FES Control.pdf*.

## Struktur Proyek

```text
fes_biomodelling_streamlit/
├── app.py                        # Antarmuka Web Interaktif Streamlit + Viewer 3D HTML5 Canvas
├── requirements.txt              # Dependensi minimal (streamlit, numpy, pandas, matplotlib)
├── verify_matlab.py              # Skrip verifikasi hasil simulasi vs file CSV MATLAB dosen
└── src/
    ├── subject_params.py         # Info sendi/otot, SubjectParam (16 subjek), & RecruitmentCurve
    ├── motion_equation.py        # Persamaan gerak Euler-Lagrange 4-DOF (Matriks P & Vektor Q)
    ├── musculoskeletal_model.py  # Model Hill-type 15-otot, torsi aktif/pasif, & integrator RK4
    ├── pid_controller.py         # Kontroler PID diskret (Eq. 2.10), Limiter [0,1], & CHR (Eq. 2.11)
    └── simulation.py             # Runner Open-Loop (Ramp/Step), Closed-Loop PID, & Kinematika 3D
```

## Cara Menjalankan

1. Jalankan verifikasi terhadap file CSV referensi MATLAB (opsional):
   ```powershell
   python verify_matlab.py
   ```
2. Jalankan aplikasi Streamlit:
   ```powershell
   streamlit run app.py
   ```
