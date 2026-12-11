from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import stft
import librosa

ROOT = Path(__file__).resolve().parent
STATUS_PATH = ROOT / "project_status.json"
FORMAT_PATH = ROOT / "config/audio_format_selected.json"
INPUT_WAV = ROOT / "data/raw/nyala_001.wav"

# ------------------------------------------------------------
# 1. VALIDASI HANDOFF MINI PROJECT 2 (fleksibel — boleh di-skip)
# ------------------------------------------------------------
if STATUS_PATH.exists():
    with open(STATUS_PATH, "r", encoding="utf-8") as f:
        status = json.load(f)
else:
    print(f"[INFO] {STATUS_PATH.name} belum ada, dianggap belum ada mini project sebelumnya.")
    status = {}

if status.get("status") != "ready_for_mp03":
    print(
        "[WARNING] Status bukan 'ready_for_mp03' (MP2 sepertinya belum dijalankan). "
        "Melanjutkan tanpa validasi ketat — pastikan file input & format audio sudah benar."
    )

if FORMAT_PATH.exists():
    with open(FORMAT_PATH, "r", encoding="utf-8") as f:
        audio_format = json.load(f)
else:
    # MP2 belum jalan -> deteksi otomatis dari file WAV yang ada, buat default config
    print(f"[INFO] {FORMAT_PATH.name} belum ada, membuat default dari file WAV input.")
    _fs_probe, _ = wavfile.read(INPUT_WAV)
    audio_format = {
        "sample_rate_hz": int(_fs_probe),
        "channels": 1,
        "bit_depth": 16,
        "note": "auto-generated karena MP2 di-skip",
    }
    FORMAT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(FORMAT_PATH, "w", encoding="utf-8") as f:
        json.dump(audio_format, f, indent=2)

fs, raw = wavfile.read(INPUT_WAV)

if raw.ndim > 1:
    raw = raw.mean(axis=1)

if np.issubdtype(raw.dtype, np.integer):
    scale = float(
        max(abs(np.iinfo(raw.dtype).min), np.iinfo(raw.dtype).max)
    )
    x = raw.astype(np.float32) / scale
else:
    x = raw.astype(np.float32)

if int(fs) != int(audio_format["sample_rate_hz"]):
    print(
        f"[WARNING] Sampling rate WAV ({fs} Hz) berbeda dengan "
        f"audio_format_selected.json ({audio_format['sample_rate_hz']} Hz). "
        "Menggunakan sampling rate dari file WAV yang sebenarnya."
    )

# ------------------------------------------------------------
# 2. PARAMETER SPEKTRAL BAKU PROYEK (sama seperti versi asli)
# ------------------------------------------------------------
frame_ms = 25.0
hop_ms = 10.0
n_frame = int(round(frame_ms * fs / 1000.0))
n_hop = int(round(hop_ms * fs / 1000.0))
nfft = 512
window_name = "hann"
delta_f = fs / nfft

# --- parameter tambahan khusus MFCC ---
n_mfcc = 13          # jumlah koefisien MFCC (standar speech processing: 13)
n_mels = 40          # jumlah filter bank Mel

spectral_config = {
    "sample_rate_hz": int(fs),
    "frame_ms": frame_ms,
    "hop_ms": hop_ms,
    "frame_samples": n_frame,
    "hop_samples": n_hop,
    "window": window_name,
    "nfft": nfft,
    "frequency_resolution_hz": float(delta_f),
    "mfcc": {
        "n_mfcc": n_mfcc,
        "n_mels": n_mels
    }
}

(ROOT / "config").mkdir(exist_ok=True)

with open(
    ROOT / "config/spectral_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(spectral_config, f, indent=2)

# ------------------------------------------------------------
# 3. FFT PADA FRAME DENGAN ENERGI RMS TERBESAR (sama seperti versi asli)
# ------------------------------------------------------------
starts = np.arange(
    0,
    max(1, len(x) - n_frame + 1),
    n_hop
)

if len(starts) == 0:
    starts = np.array([0])

energies = []

for s in starts:
    frame = x[s:s+n_frame]

    if len(frame) < n_frame:
        frame = np.pad(
            frame,
            (0, n_frame - len(frame))
        )

    energies.append(
        np.sqrt(np.mean(frame**2) + 1e-12)
    )

start = int(
    starts[int(np.argmax(energies))]
)

frame = x[start:start+n_frame]

if len(frame) < n_frame:
    frame = np.pad(
        frame,
        (0, n_frame - len(frame))
    )

win = np.hanning(n_frame)

X = np.fft.rfft(
    frame * win,
    n=nfft
)

freq = np.fft.rfftfreq(
    nfft,
    d=1.0/fs
)

mag = np.abs(X)

valid = (
    (freq >= 50)
    & (freq <= min(4000, fs/2))
)

idx_valid = np.where(valid)[0]

top = idx_valid[
    np.argsort(mag[idx_valid])[-5:]
][::-1]

dominant_hz = [
    float(freq[i])
    for i in top
]

# ------------------------------------------------------------
# 4. STFT SELURUH REKAMAN (sama seperti versi asli)
# ------------------------------------------------------------
f_stft, t_stft, Z = stft(
    x,
    fs=fs,
    window="hann",
    nperseg=n_frame,
    noverlap=n_frame-n_hop,
    nfft=nfft,
    boundary=None,
    padded=False
)

mag_stft = np.abs(Z).astype(np.float32)

# ------------------------------------------------------------
# 5. [BARU] EKSTRAKSI MEL SPECTROGRAM & MFCC
# ------------------------------------------------------------
# Mel spectrogram: representasi 2D (waktu x frekuensi Mel), sebelum di-DCT.
# Cocok kalau model berikutnya berbasis CNN (diperlakukan seperti "gambar").
mel_spec = librosa.feature.melspectrogram(
    y=x,
    sr=fs,
    n_fft=nfft,
    hop_length=n_hop,
    win_length=n_frame,
    window="hann",
    n_mels=n_mels,
    fmin=50,
    fmax=min(4000, fs / 2),
)  # shape: (n_mels, n_frames)

# Konversi ke skala dB (log), karena persepsi kekerasan suara itu logaritmik
mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

# MFCC dihitung LANGSUNG dari mel spectrogram yang sudah ada di atas
# (lebih efisien daripada librosa.feature.mfcc yang akan menghitung ulang
# mel spectrogram dari nol secara internal)
mfcc = librosa.feature.mfcc(
    S=librosa.power_to_db(mel_spec),
    n_mfcc=n_mfcc,
)  # shape: (n_mfcc, n_frames_mfcc)

# Zero Crossing Rate: seberapa sering sinyal melewati nol per frame.
# ZCR tinggi -> bunyi unvoiced/desis (mis. "s", "sh"), noise
# ZCR rendah -> bunyi voiced (vokal), sinyal lebih halus/periodik
zcr = librosa.feature.zero_crossing_rate(
    y=x,
    frame_length=n_frame,
    hop_length=n_hop,
)[0]  # shape: (n_frames,)

zcr_mean = float(np.mean(zcr))
zcr_std = float(np.std(zcr))

# delta & delta-delta: menangkap dinamika perubahan MFCC antar frame,
# sering membantu untuk klasifikasi keyword karena menambah info temporal
mfcc_delta = librosa.feature.delta(mfcc)
mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

mfcc_mean = mfcc.mean(axis=1)
mfcc_std = mfcc.std(axis=1)

# ------------------------------------------------------------
# 6. SIMPAN ARRAY UNTUK MINI PROJECT BERIKUTNYA
# ------------------------------------------------------------
feat_dir = ROOT / "features/intermediate"
fig_dir = ROOT / "results/figures"
met_dir = ROOT / "results/metrics"

for p in [feat_dir, fig_dir, met_dir]:
    p.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    feat_dir / "mp03_reference_stft.npz",
    frequencies_hz=f_stft.astype(np.float32),
    times_s=t_stft.astype(np.float32),
    magnitude=mag_stft
)

# [BARU] simpan fitur MFCC & mel spectrogram, siap dipakai sebagai input model
np.savez_compressed(
    feat_dir / "mp03_reference_mfcc.npz",
    mfcc=mfcc.astype(np.float32),
    mfcc_delta=mfcc_delta.astype(np.float32),
    mfcc_delta2=mfcc_delta2.astype(np.float32),
    mfcc_mean=mfcc_mean.astype(np.float32),
    mfcc_std=mfcc_std.astype(np.float32),
)

np.savez_compressed(
    feat_dir / "mp03_reference_melspec.npz",
    mel_spectrogram=mel_spec.astype(np.float32),
    mel_spectrogram_db=mel_spec_db.astype(np.float32),
    n_mels=n_mels,
)

# [BARU] simpan fitur Zero Crossing Rate
np.savez_compressed(
    feat_dir / "mp03_reference_zcr.npz",
    zcr=zcr.astype(np.float32),
    zcr_mean=zcr_mean,
    zcr_std=zcr_std,
)

# ------------------------------------------------------------
# 7. GAMBAR WAVEFORM + SPECTRUM BASELINE (sama seperti versi asli)
# ------------------------------------------------------------
fig, ax = plt.subplots(
    2,
    1,
    figsize=(9, 6)
)

time = np.arange(len(x)) / fs

ax[0].plot(
    time,
    x,
    linewidth=0.8
)

ax[0].set(
    title="Waveform audio referensi",
    xlabel="Waktu (s)",
    ylabel="Amplitudo"
)

ax[0].grid(alpha=0.2)

ax[1].plot(
    freq,
    20 * np.log10(
        mag / (mag.max() + 1e-12) + 1e-12
    ),
    linewidth=0.9
)

ax[1].set_xlim(0, 4000)
ax[1].set_ylim(-100, 3)

ax[1].set(
    title="Spectrum frame energi terbesar",
    xlabel="Frekuensi (Hz)",
    ylabel="Magnitudo (dB)"
)

ax[1].grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    fig_dir / "mp03_time_frequency.png",
    dpi=180
)

plt.close(fig)

# ------------------------------------------------------------
# 8. GAMBAR SPEKTROGRAM (sama seperti versi asli)
# ------------------------------------------------------------
S_db = 20 * np.log10(
    mag_stft + 1e-6
)

fig, ax = plt.subplots(
    figsize=(9, 4.8)
)

mesh = ax.pcolormesh(
    t_stft,
    f_stft,
    S_db,
    shading="auto"
)

ax.set_ylim(0, 4000)

ax.set(
    title="STFT audio referensi",
    xlabel="Waktu (s)",
    ylabel="Frekuensi (Hz)"
)

fig.colorbar(
    mesh,
    ax=ax,
    label="Magnitudo (dB)"
)

fig.tight_layout()

fig.savefig(
    fig_dir / "mp03_spectrogram.png",
    dpi=180
)

plt.close(fig)

# ------------------------------------------------------------
# 9. [BARU] GAMBAR MEL SPECTROGRAM & MFCC
# ------------------------------------------------------------
t_mel = np.arange(mel_spec.shape[1]) * (n_hop / fs)
mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=50, fmax=min(4000, fs / 2))

fig, ax = plt.subplots(figsize=(9, 4.8))
mesh = ax.pcolormesh(
    t_mel,
    mel_freqs,
    mel_spec_db,
    shading="auto",
    cmap="magma",
)
ax.set(
    title="Mel Spectrogram audio referensi",
    xlabel="Waktu (s)",
    ylabel="Frekuensi Mel (Hz)",
)
fig.colorbar(mesh, ax=ax, label="Magnitudo (dB)")
fig.tight_layout()
fig.savefig(fig_dir / "mp03_melspectrogram.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.8))

t_mfcc = np.arange(mfcc.shape[1]) * (n_hop / fs)

mesh = ax.pcolormesh(
    t_mfcc,
    np.arange(1, n_mfcc + 1),
    mfcc,
    shading="auto",
    cmap="viridis",
)

ax.set(
    title="MFCC audio referensi",
    xlabel="Waktu (s)",
    ylabel="Koefisien MFCC ke-",
)

fig.colorbar(mesh, ax=ax, label="Nilai MFCC")

fig.tight_layout()
fig.savefig(fig_dir / "mp03_mfcc.png", dpi=180)
plt.close(fig)

# [BARU] gambar Zero Crossing Rate seiring waktu
t_zcr = np.arange(len(zcr)) * (n_hop / fs)

fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(t_zcr, zcr, linewidth=0.9, color="darkorange")
ax.set(
    title="Zero Crossing Rate audio referensi",
    xlabel="Waktu (s)",
    ylabel="ZCR",
)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(fig_dir / "mp03_zcr.png", dpi=180)
plt.close(fig)

# ------------------------------------------------------------
# 10. SIMPAN METRIK
# ------------------------------------------------------------
metrics = {
    "duration_s": float(len(x) / fs),
    "sample_rate_hz": int(fs),
    "frame_samples": n_frame,
    "hop_samples": n_hop,
    "nfft": nfft,
    "frequency_resolution_hz": float(delta_f),
    "number_of_stft_frames": int(len(t_stft)),
    "dominant_frequencies_hz": dominant_hz,
    "mfcc": {
        "n_mfcc": n_mfcc,
        "n_mels": n_mels,
        "number_of_mfcc_frames": int(mfcc.shape[1]),
        "mfcc_mean": mfcc_mean.tolist(),
        "mfcc_std": mfcc_std.tolist(),
    },
    "zero_crossing_rate": {
        "mean": zcr_mean,
        "std": zcr_std,
        "number_of_frames": int(len(zcr)),
    },
}

with open(
    met_dir / "mp03_fft_stft.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(metrics, f, indent=2)

# ------------------------------------------------------------
# 11. HANDOFF KE MINI PROJECT 4
# ------------------------------------------------------------
status["status"] = "ready_for_mp04"
status["last_completed_mini_project"] = 3
status["spectral_config"] = "config/spectral_config.json"
status["stft_reference"] = "features/intermediate/mp03_reference_stft.npz"
status["mfcc_reference"] = "features/intermediate/mp03_reference_mfcc.npz"
status["melspec_reference"] = "features/intermediate/mp03_reference_melspec.npz"
status["zcr_reference"] = "features/intermediate/mp03_reference_zcr.npz"

if "next_input" not in status:
    status["next_input"] = str(INPUT_WAV.relative_to(ROOT))

with open(
    STATUS_PATH,
    "w",
    encoding="utf-8"
) as f:
    json.dump(status, f, indent=2)

print("Mini Project 3 (modifikasi: + MFCC) selesai")
print("Δf =", delta_f, "Hz")
print("Frekuensi dominan =", dominant_hz)
print("Shape MFCC =", mfcc.shape, "(n_mfcc x frame)")
print("ZCR mean =", round(zcr_mean, 4), "| ZCR std =", round(zcr_std, 4))
print("Status = ready_for_mp04")