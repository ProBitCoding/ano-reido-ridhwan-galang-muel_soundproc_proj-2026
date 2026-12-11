from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import fftconvolve, find_peaks
import librosa

ROOT = Path(__file__).resolve().parent
STATUS_PATH = ROOT / "project_status.json"
SPECTRAL_PATH = ROOT / "config/spectral_config.json"
INPUT_WAV = ROOT / "data/raw/nyala_001.wav"
MP03_STFT = ROOT / "features/intermediate/mp03_reference_stft.npz"

# 1. Validasi handoff Mini Project 3
with open(STATUS_PATH, "r", encoding="utf-8") as f:
    status = json.load(f)

if status.get("status") != "ready_for_mp04":
    raise RuntimeError("Mini Project 3 belum berstatus ready_for_mp04")

with open(SPECTRAL_PATH, "r", encoding="utf-8") as f:
    spectral = json.load(f)

if not MP03_STFT.exists():
    raise FileNotFoundError("Artefak STFT Mini Project 3 tidak ditemukan")

fs, raw = wavfile.read(INPUT_WAV)

if raw.ndim > 1:
    raw = raw.mean(axis=1)

if np.issubdtype(raw.dtype, np.integer):
    scale = float(
        max(
            abs(np.iinfo(raw.dtype).min),
            np.iinfo(raw.dtype).max
        )
    )
    x = raw.astype(np.float32) / scale
else:
    x = raw.astype(np.float32)

if int(fs) != int(spectral["sample_rate_hz"]):
    raise ValueError(
        "Sampling rate tidak konsisten dengan spectral_config.json"
    )

# 2. Buat respons impuls sintetis yang reproducible
rng = np.random.default_rng(2026)

ir_duration_s = 0.35

rir = np.zeros(
    int(round(ir_duration_s * fs)),
    dtype=np.float32
)

rir[0] = 1.0

reflection_delays_ms = [16, 34, 58]
reflection_gains = [0.42, -0.27, 0.18]

for delay_ms, gain in zip(
    reflection_delays_ms,
    reflection_gains
):
    idx = int(round(delay_ms * fs / 1000.0))
    rir[idx] += gain

# Reverberation tail: random noise dengan envelope eksponensial
rt60_target_s = 0.35
tail_start_s = 0.075
tail_start = int(round(tail_start_s * fs))

t_tail = np.arange(
    len(rir) - tail_start
) / fs

# Amplitudo turun 60 dB = faktor 0.001 pada rt60_target_s
amp_env = np.exp(
    np.log(0.001) * t_tail / rt60_target_s
)

rir[tail_start:] += (
    0.055
    * amp_env
    * rng.normal(size=len(t_tail))
)

# 3. Konvolusi dan normalisasi agar tidak clipping
y = fftconvolve(
    x,
    rir,
    mode="full"
).astype(np.float32)

peak_before = float(
    np.max(np.abs(y)) + 1e-12
)

target_peak = 0.95

normalization_gain = (
    target_peak / peak_before
)

y *= normalization_gain

# 4. Karakterisasi respons frekuensi dan Energy Decay Curve
nfft = int(
    spectral.get("nfft", 512)
)

# [BARU] dibutuhkan untuk ekstraksi F0 (pyin) di bagian 5b
n_frame = int(spectral.get("frame_samples", int(round(25.0 * fs / 1000.0))))
n_hop = int(spectral.get("hop_samples", int(round(10.0 * fs / 1000.0))))

nfft_ir = max(
    8192,
    2 ** int(
        np.ceil(np.log2(len(rir)))
    )
)

freqs = np.fft.rfftfreq(
    nfft_ir,
    d=1.0/fs
)

H = np.fft.rfft(
    rir,
    n=nfft_ir
)

mag_db = 20 * np.log10(
    np.abs(H)
    / (np.max(np.abs(H)) + 1e-12)
    + 1e-10
)

energy = np.cumsum(
    (rir[::-1] ** 2)
)[::-1]

edc_db = 10 * np.log10(
    energy / (energy[0] + 1e-15)
    + 1e-15
)

time_ir = np.arange(
    len(rir)
) / fs

# Estimasi RT60 dari slope -5 sampai -35 dB bila titik cukup
mask = (
    (edc_db <= -5.0)
    & (edc_db >= -35.0)
)

if np.count_nonzero(mask) >= 10:
    slope, intercept = np.polyfit(
        time_ir[mask],
        edc_db[mask],
        1
    )

    rt60_est = (
        float(-60.0 / slope)
        if slope < 0
        else float("nan")
    )
else:
    slope = float("nan")
    rt60_est = float("nan")

# ------------------------------------------------------------
# 4b. [BARU] DIRECT-TO-REVERBERANT RATIO (DRR)
# ------------------------------------------------------------
# DRR mengukur perbandingan energi suara langsung (direct sound)
# terhadap energi suara pantulan (reverberant sound) dalam satu RIR.
#
# direct_window_ms: lebar window di sekitar direct peak yang dianggap
# "direct sound". Konvensi umum di literatur akustik: 2.5 ms - 5 ms
# (di sini dipakai 2.5 ms sebelum & sesudah peak).
direct_window_ms = 2.5
direct_window_samples = int(round(direct_window_ms * fs / 1000.0))

# Cari posisi direct peak (harusnya di index 0 sesuai desain RIR sintetis,
# tapi dicari otomatis via argmax supaya kode tetap benar untuk RIR lain)
direct_peak_idx = int(np.argmax(np.abs(rir)))

direct_start = max(0, direct_peak_idx - direct_window_samples)
direct_end = min(len(rir), direct_peak_idx + direct_window_samples + 1)

direct_energy = float(np.sum(rir[direct_start:direct_end] ** 2))
total_energy = float(np.sum(rir ** 2))
reverberant_energy = max(total_energy - direct_energy, 1e-15)

drr_db = float(10.0 * np.log10(direct_energy / reverberant_energy))

# Energy Decay Curve versi "dari direct peak" (buat plot DRR biar jelas
# batas direct vs reverberant-nya kelihatan)
drr_config = {
    "direct_window_ms": direct_window_ms,
    "direct_peak_idx": direct_peak_idx,
    "direct_energy": direct_energy,
    "reverberant_energy": reverberant_energy,
    "drr_db": drr_db,
}

# ------------------------------------------------------------
# 4c. [BARU] EKSTRAKSI LATENSI AKUSTIK RUANGAN (deteksi reflection arrival)
# ------------------------------------------------------------
# Alih-alih pakai parameter reflection_delays_ms yang sudah diketahui saat
# generate RIR, di sini pantulan dideteksi ULANG langsung dari sinyal RIR
# memakai peak-picking — mensimulasikan kondisi RIR hasil pengukuran nyata
# yang delay/gain pantulannya belum diketahui sebelumnya.
peak_search_end = tail_start  # cuma cari di early reflection, sebelum tail reverb acak
peak_threshold_ratio = 0.05   # ambang: peak dianggap "reflection" kalau >= 5% amplitudo direct

direct_amplitude = float(np.abs(rir[direct_peak_idx]))
search_region = np.abs(rir[direct_peak_idx + 1:peak_search_end])

peak_indices_rel, _ = find_peaks(
    search_region,
    height=peak_threshold_ratio * direct_amplitude,
)

# konversi index relatif (dalam search_region) ke index absolut di rir
peak_indices_abs = peak_indices_rel + direct_peak_idx + 1

detected_reflections = []
for idx in peak_indices_abs:
    delay_ms = float((idx - direct_peak_idx) / fs * 1000.0)
    gain = float(rir[idx])
    detected_reflections.append({"delay_ms": delay_ms, "gain": gain})

# ITDG (Initial Time Delay Gap): jeda antara direct sound dan pantulan PERTAMA
# yang terdeteksi. Metrik akustik standar buat menggambarkan "seberapa besar/
# dekat" ruangan terhadap sumber suara.
itdg_ms = detected_reflections[0]["delay_ms"] if detected_reflections else float("nan")

room_latency_analysis = {
    "peak_threshold_ratio": peak_threshold_ratio,
    "search_window_ms": float(peak_search_end / fs * 1000.0),
    "detected_reflections": detected_reflections,
    "num_reflections_detected": len(detected_reflections),
    "itdg_ms": itdg_ms,
}

# 5. Bandingkan spektrum clean dan channel pada panjang FFT yang sama
N = min(
    len(x),
    len(y)
)

Nspec = 4096

X = np.abs(
    np.fft.rfft(
        x[:N],
        n=Nspec
    )
)

Y = np.abs(
    np.fft.rfft(
        y[:N],
        n=Nspec
    )
)

Xdb = 20 * np.log10(
    X / (X.max() + 1e-12)
    + 1e-9
)

Ydb = 20 * np.log10(
    Y / (Y.max() + 1e-12)
    + 1e-9
)

f_audio = np.fft.rfftfreq(
    Nspec,
    1/fs
)

spectral_distance_db = float(
    np.sqrt(
        np.mean(
            (Xdb - Ydb) ** 2
        )
    )
)

# ------------------------------------------------------------
# 5b. [BARU] ANALISIS F0 & VOICE CUTOFF DARI SUARA ASLI (clean, bukan channel)
# ------------------------------------------------------------
# F0 (fundamental frequency): frekuensi dasar pita suara, diekstrak dengan
# algoritma pYIN. fmin=80Hz dipilih agar sesuai batas bawah suara manusia
# (pria dewasa ~85 Hz ke atas) sekaligus muat dalam frame_length yang dipakai
# proyek ini (25 ms) tanpa warning "kurang dari 2 periode per frame".
f0, voiced_flag, voiced_prob = librosa.pyin(
    x,
    sr=fs,
    fmin=80.0,
    fmax=500.0,
    frame_length=n_frame,
    hop_length=n_hop,
)

f0_voiced = f0[~np.isnan(f0)]
f0_mean = float(np.mean(f0_voiced)) if len(f0_voiced) > 0 else float("nan")
f0_median = float(np.median(f0_voiced)) if len(f0_voiced) > 0 else float("nan")
voiced_ratio = float(np.mean(voiced_flag))

# Voice cutoff (spectral rolloff): frekuensi di mana sebagian besar (mis. 95%)
# energi spektral suara sudah terkumpul di bawahnya. Dipakai spektrum clean (X)
# yang sudah dihitung di section 5 di atas.
energy_spectrum = X ** 2
cumulative_energy = np.cumsum(energy_spectrum)
total_spectral_energy = cumulative_energy[-1] + 1e-15
rolloff_threshold = 0.95

cutoff_idx = int(np.searchsorted(cumulative_energy, rolloff_threshold * total_spectral_energy))
cutoff_idx = min(cutoff_idx, len(f_audio) - 1)
voice_cutoff_hz = float(f_audio[cutoff_idx])

voice_analysis = {
    "f0_mean_hz": f0_mean,
    "f0_median_hz": f0_median,
    "voiced_ratio": voiced_ratio,
    "voice_cutoff_hz": voice_cutoff_hz,
    "voice_cutoff_energy_threshold": rolloff_threshold,
}

# 6. Siapkan folder output
out_audio = (
    ROOT
    / "data/processed/mp04_channel"
)

out_feat = (
    ROOT
    / "features/intermediate"
)

out_fig = (
    ROOT
    / "results/figures"
)

out_met = (
    ROOT
    / "results/metrics"
)

for p in [
    out_audio,
    out_feat,
    out_fig,
    out_met
]:
    p.mkdir(
        parents=True,
        exist_ok=True
    )

# Simpan WAV PCM16
wavfile.write(
    out_audio / "nyala_001_channel.wav",
    fs,
    np.int16(
        np.clip(y, -1, 1)
        * 32767
    )
)

# Simpan artefak numerik
np.savez_compressed(
    out_feat / "mp04_synthetic_rir.npz",
    rir=rir,
    time_s=time_ir,
    freqs_hz=freqs,
    magnitude_db=mag_db,
    edc_db=edc_db,
)

channel_config = {
    "sample_rate_hz": int(fs),
    "ir_duration_s": ir_duration_s,
    "reflection_delays_ms": reflection_delays_ms,
    "reflection_gains": reflection_gains,
    "tail_start_s": tail_start_s,
    "rt60_target_s": rt60_target_s,
    "random_seed": 2026,
    "output_target_peak": target_peak,
    "normalization_gain": float(
        normalization_gain
    ),
    "drr": drr_config,
    "room_latency": room_latency_analysis,
}

with open(
    ROOT / "config/channel_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        channel_config,
        f,
        indent=2
    )

metrics = {
    "rt60_estimated_s": rt60_est,
    "decay_slope_db_per_s": float(slope),
    "rir_duration_s": ir_duration_s,
    "peak_before_normalization": peak_before,
    "normalization_gain": float(
        normalization_gain
    ),
    "spectral_distance_db_rms": spectral_distance_db,
    "drr_db": drr_db,
    "direct_window_ms": direct_window_ms,
    "itdg_ms": itdg_ms,
    "num_reflections_detected": len(detected_reflections),
    "f0_mean_hz": f0_mean,
    "f0_median_hz": f0_median,
    "voiced_ratio": voiced_ratio,
    "voice_cutoff_hz": voice_cutoff_hz,
}

with open(
    out_met / "mp04_channel_metrics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        metrics,
        f,
        indent=2
    )

# 7. Figure karakterisasi channel
fig, ax = plt.subplots(
    3,
    1,
    figsize=(9, 9)
)

ax[0].plot(
    time_ir,
    rir,
    linewidth=0.8
)

ax[0].set_title(
    "Synthetic room impulse response"
)

ax[0].set_xlabel("Time (s)")
ax[0].set_ylabel("Amplitude")
ax[0].grid(alpha=0.2)

ax[1].plot(
    freqs,
    mag_db,
    linewidth=0.9
)

ax[1].set_xlim(
    0,
    min(6000, fs / 2)
)

ax[1].set_ylim(-45, 3)

ax[1].set_title(
    "Channel magnitude response"
)

ax[1].set_xlabel("Frequency (Hz)")
ax[1].set_ylabel("Magnitude (dB)")
ax[1].grid(alpha=0.2)

ax[2].plot(
    time_ir,
    edc_db,
    linewidth=0.9
)

ax[2].axhline(
    -5,
    linestyle="--",
    linewidth=0.8
)

ax[2].axhline(
    -35,
    linestyle="--",
    linewidth=0.8
)

ax[2].set_ylim(-65, 2)

ax[2].set_title(
    f"Energy decay curve | RT60 est. = {rt60_est:.3f} s"
)

ax[2].set_xlabel("Time (s)")
ax[2].set_ylabel("Energy (dB)")
ax[2].grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    out_fig / "mp04_channel_characterization.png",
    dpi=180
)

plt.close()

# ------------------------------------------------------------
# 7b. [BARU] Figure DRR — zoom di sekitar direct peak
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4))

zoom_ms = 80  # tampilkan 80ms pertama biar direct peak & early reflection kelihatan
zoom_samples = int(round(zoom_ms * fs / 1000.0))
zoom_samples = min(zoom_samples, len(rir))

ax.plot(
    time_ir[:zoom_samples] * 1000,  # tampilkan dalam ms
    rir[:zoom_samples],
    linewidth=0.9,
    color="steelblue",
)

# tandai window direct sound
ax.axvspan(
    max(0, direct_start) / fs * 1000,
    min(len(rir), direct_end) / fs * 1000,
    color="orange",
    alpha=0.3,
    label=f"Direct window (±{direct_window_ms} ms)",
)

# [BARU] tandai posisi pantulan yang terdeteksi via peak-picking
if len(detected_reflections) > 0:
    refl_times_ms = [r["delay_ms"] for r in detected_reflections]
    refl_gains = [r["gain"] for r in detected_reflections]
    ax.scatter(
        refl_times_ms,
        refl_gains,
        color="red",
        marker="x",
        s=60,
        zorder=5,
        label="Reflection terdeteksi",
    )

ax.set_title(f"RIR (zoom) — DRR = {drr_db:.2f} dB | ITDG = {itdg_ms:.2f} ms")
ax.set_xlabel("Waktu (ms)")
ax.set_ylabel("Amplitudo")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(out_fig / "mp04_drr.png", dpi=180)
plt.close(fig)

# 8. Figure clean vs channel
fig, ax = plt.subplots(
    2,
    1,
    figsize=(9, 6)
)

t = np.arange(N) / fs

show = min(
    N,
    int(0.25 * fs)
)

ax[0].plot(
    t[:show],
    x[:show],
    label="clean",
    linewidth=0.8
)

ax[0].plot(
    t[:show],
    y[:show],
    label="channel",
    linewidth=0.8,
    alpha=0.8
)

ax[0].set_title(
    "Waveform comparison"
)

ax[0].set_xlabel("Time (s)")
ax[0].legend()
ax[0].grid(alpha=0.2)

ax[1].plot(
    f_audio,
    Xdb,
    label="clean",
    linewidth=0.9
)

ax[1].plot(
    f_audio,
    Ydb,
    label="channel",
    linewidth=0.9
)

ax[1].set_xlim(
    0,
    min(6000, fs / 2)
)

ax[1].set_ylim(-80, 3)

ax[1].set_title(
    "Normalized spectrum comparison"
)

ax[1].set_xlabel("Frequency (Hz)")
ax[1].set_ylabel("Magnitude (dB)")

ax[1].legend()
ax[1].grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    out_fig / "mp04_clean_vs_channel.png",
    dpi=180
)

plt.close()

# ------------------------------------------------------------
# 8b. [BARU] Figure F0 contour & voice cutoff
# ------------------------------------------------------------
fig, ax = plt.subplots(2, 1, figsize=(9, 6))

t_f0 = np.arange(len(f0)) * (n_hop / fs)
ax[0].plot(t_f0, f0, linewidth=1.2, color="darkgreen", label="F0")
ax[0].set_title(
    f"F0 contour (mean={f0_mean:.1f} Hz, median={f0_median:.1f} Hz, "
    f"voiced ratio={voiced_ratio:.2f})"
)
ax[0].set_xlabel("Waktu (s)")
ax[0].set_ylabel("Frekuensi (Hz)")
ax[0].grid(alpha=0.2)
ax[0].legend()

ax[1].plot(f_audio, Xdb, linewidth=0.9, color="steelblue", label="Spektrum clean")
ax[1].axvline(
    voice_cutoff_hz,
    color="red",
    linestyle="--",
    label=f"Voice cutoff ({voice_cutoff_hz:.0f} Hz, {int(rolloff_threshold*100)}% energi)",
)
ax[1].set_xlim(0, min(6000, fs / 2))
ax[1].set_ylim(-80, 3)
ax[1].set_title("Spektrum frekuensi rendah suara asli & voice cutoff")
ax[1].set_xlabel("Frekuensi (Hz)")
ax[1].set_ylabel("Magnitudo (dB)")
ax[1].grid(alpha=0.2)
ax[1].legend()

fig.tight_layout()
fig.savefig(out_fig / "mp04_f0_voice_cutoff.png", dpi=180)
plt.close(fig)

# 9. Handoff ke Mini Project 5
status.update({
    "status": "ready_for_mp05",
    "last_completed_mini_project": 4,
    "channel_audio":
        "data/processed/mp04_channel/nyala_001_channel.wav",
    "channel_config":
        "config/channel_config.json",
    "channel_rir":
        "features/intermediate/mp04_synthetic_rir.npz",
    "channel_metrics":
        "results/metrics/mp04_channel_metrics.json",
})

with open(
    STATUS_PATH,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        status,
        f,
        indent=2
    )

print("Mini Project 4 (modifikasi: + DRR) selesai")
print(
    "RT60 estimated (s):",
    round(rt60_est, 3)
)
print(
    "DRR (dB):",
    round(drr_db, 3)
)
print(
    "ITDG (ms):",
    round(itdg_ms, 3) if not np.isnan(itdg_ms) else "N/A",
    "| Reflections detected:", len(detected_reflections)
)
print(
    "F0 mean/median (Hz):",
    round(f0_mean, 1), "/", round(f0_median, 1),
    "| Voiced ratio:", round(voiced_ratio, 3)
)
print(
    "Voice cutoff (Hz):",
    round(voice_cutoff_hz, 1)
)
print(
    "Spectral distance RMS (dB):",
    round(spectral_distance_db, 3)
)
print("Status: ready_for_mp05")