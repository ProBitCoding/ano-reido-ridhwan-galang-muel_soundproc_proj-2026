from pathlib import Path
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import firwin, iirnotch, freqz, lfilter, welch

ROOT = Path(__file__).resolve().parent
STATUS_PATH = ROOT / "project_status.json"
CHANNEL_CFG = ROOT / "config/channel_config.json"
MP04_METRICS = ROOT / "results/metrics/mp04_channel_metrics.json"

# 1. Validasi handoff Mini Project 4
with open(STATUS_PATH, "r", encoding="utf-8") as f:
    status = json.load(f)

# if status.get("status") != "ready_for_mp05":
#     raise RuntimeError("Mini Project 4 belum berstatus ready_for_mp05")

channel_audio = ROOT / status.get(
    "channel_audio",
    "data/processed/mp04_channel/nyala_001_channel.wav"
)
if not channel_audio.exists():
    raise FileNotFoundError("Audio channel Mini Project 4 tidak ditemukan")
if not CHANNEL_CFG.exists() or not MP04_METRICS.exists():
    raise FileNotFoundError("Konfigurasi atau metrik Mini Project 4 tidak lengkap")

# 2. Baca audio channel sebagai float -1..1
fs, raw = wavfile.read(channel_audio)
if raw.ndim > 1:
    raw = raw.mean(axis=1)
if np.issubdtype(raw.dtype, np.integer):
    scale = float(max(abs(np.iinfo(raw.dtype).min), np.iinfo(raw.dtype).max))
    x_channel = raw.astype(np.float32) / scale
else:
    x_channel = raw.astype(np.float32)

# 3. Tambahkan hum 50 Hz yang terkontrol
hum_frequency_hz = 50.0
hum_amplitude = 0.04
n = np.arange(len(x_channel))
hum = hum_amplitude * np.sin(2*np.pi*hum_frequency_hz*n/fs)
x_hum = x_channel + hum

# Sisakan headroom jika puncak terlalu besar
peak = np.max(np.abs(x_hum)) + 1e-12
if peak > 0.98:
    x_hum = x_hum * (0.98 / peak)

# 4. FIR high-pass sederhana: parameter tetap untuk MP5
fir_numtaps = 129
fir_cutoff_hz = 100.0
b_fir = firwin(
    fir_numtaps,
    fir_cutoff_hz,
    pass_zero=False,
    fs=fs
).astype(np.float64)
a_fir = np.array([1.0])
y_fir = lfilter(b_fir, a_fir, x_hum).astype(np.float32)
fir_group_delay_samples = (fir_numtaps - 1) // 2
fir_group_delay_ms = 1000.0 * fir_group_delay_samples / fs

# 5. IIR notch sederhana: parameter tetap untuk MP5
notch_q = 30.0
b_iir, a_iir = iirnotch(hum_frequency_hz, Q=notch_q, fs=fs)
y_iir = lfilter(b_iir, a_iir, x_hum).astype(np.float32)

# 5b. INOVASI: dua varian tambahan (filter asli di atas tidak diubah)
#   (a) FIR band-pass 100 Hz - ~4 kHz  -> satu langkah, buang hum + noise HF
#   (b) Kaskade: IIR notch 50 Hz -> FIR low-pass ~4 kHz (dua langkah)
bp_numtaps = 129
bp_low_hz = 100.0
bp_high_hz = min(4000.0, 0.95 * fs / 2)
bp_group_delay_samples = (bp_numtaps - 1) // 2
bp_group_delay_ms = 1000.0 * bp_group_delay_samples / fs

b_bp = firwin(
    bp_numtaps,
    [bp_low_hz, bp_high_hz],
    pass_zero=False,
    fs=fs
).astype(np.float64)
a_bp = np.array([1.0])
y_bp = lfilter(b_bp, a_bp, x_hum).astype(np.float32)

b_lp = firwin(bp_numtaps, bp_high_hz, fs=fs).astype(np.float64)
a_lp = np.array([1.0])
y_casc = lfilter(b_lp, a_lp, y_iir).astype(np.float32)

# 6. Respons frekuensi semua filter
f_resp, H_fir = freqz(b_fir, a_fir, worN=8192, fs=fs)
_, H_iir = freqz(b_iir, a_iir, worN=8192, fs=fs)
_, H_bp = freqz(b_bp, a_bp, worN=8192, fs=fs)
_, H_lp = freqz(b_lp, a_lp, worN=8192, fs=fs)
H_casc = H_iir * H_lp  # respons kaskade = hasil kali respons tiap tahap
mag_fir_db = 20*np.log10(np.abs(H_fir) + 1e-12)
mag_iir_db = 20*np.log10(np.abs(H_iir) + 1e-12)
mag_bp_db = 20*np.log10(np.abs(H_bp) + 1e-12)
mag_casc_db = 20*np.log10(np.abs(H_casc) + 1e-12)

# 7. PSD input dan output
nperseg = min(2048, len(x_hum))
f_psd, P_in = welch(x_hum, fs=fs, nperseg=nperseg)
_, P_fir = welch(y_fir, fs=fs, nperseg=nperseg)
_, P_iir = welch(y_iir, fs=fs, nperseg=nperseg)
_, P_bp = welch(y_bp, fs=fs, nperseg=nperseg)
_, P_casc = welch(y_casc, fs=fs, nperseg=nperseg)

# Daya lokal di sekitar 50 Hz
def band_power(freq, psd, lo=45.0, hi=55.0):
    mask = (freq >= lo) & (freq <= hi)
    if np.count_nonzero(mask) < 1:
        return float("nan")
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integrate(psd[mask], freq[mask]))

p50_in = band_power(f_psd, P_in)
p50_fir = band_power(f_psd, P_fir)
p50_iir = band_power(f_psd, P_iir)
p50_bp = band_power(f_psd, P_bp)
p50_casc = band_power(f_psd, P_casc)

def attenuation_db(p_after, p_before):
    return float(10*np.log10((p_after + 1e-20)/(p_before + 1e-20)))

fir_50_db = attenuation_db(p50_fir, p50_in)
iir_50_db = attenuation_db(p50_iir, p50_in)
bp_50_db = attenuation_db(p50_bp, p50_in)
casc_50_db = attenuation_db(p50_casc, p50_in)

# Distorsi terhadap audio channel asli pada pita 150 Hz - 4 kHz.
# Filter FIR dikompensasi delay hanya untuk metrik pembanding ini.
Nspec = 8192
Xref = np.abs(np.fft.rfft(x_channel, n=Nspec))
f_spec = np.fft.rfftfreq(Nspec, 1/fs)
mask_voice = (f_spec >= 150) & (f_spec <= min(4000, fs/2))
ref_db = 20*np.log10(Xref/(Xref.max()+1e-12)+1e-9)

def align_delay(y, delay_samples, length):
    if delay_samples < len(y):
        return np.pad(y[delay_samples:], (0, delay_samples))[:length]
    return y

def spectral_distortion(y_aligned):
    Y = np.abs(np.fft.rfft(y_aligned, n=Nspec))
    y_db = 20*np.log10(Y/(Y.max()+1e-12)+1e-9)
    return float(np.sqrt(np.mean((ref_db[mask_voice]-y_db[mask_voice])**2)))

fir_dist = spectral_distortion(align_delay(y_fir, fir_group_delay_samples, len(x_channel)))
iir_dist = spectral_distortion(y_iir)
bp_dist = spectral_distortion(align_delay(y_bp, bp_group_delay_samples, len(x_channel)))
casc_dist = spectral_distortion(align_delay(y_casc, bp_group_delay_samples, len(x_channel)))

# 8. Estimasi waktu komputasi relatif di komputer (bukan benchmark MCU)
def bench(b, a, x, repeat=40):
    t0 = time.perf_counter()
    for _ in range(repeat):
        lfilter(b, a, x)
    return (time.perf_counter()-t0)/repeat

fir_time_s = bench(b_fir, a_fir, x_hum)
iir_time_s = bench(b_iir, a_iir, x_hum)
bp_time_s = bench(b_bp, a_bp, x_hum)
casc_time_s = iir_time_s + bench(b_lp, a_lp, y_iir)

# 9. Folder output
out_audio = ROOT / "data/processed/mp05_filter"
out_feat = ROOT / "features/intermediate"
out_fig = ROOT / "results/figures"
out_met = ROOT / "results/metrics"
for p in [out_audio, out_feat, out_fig, out_met]:
    p.mkdir(parents=True, exist_ok=True)

# Simpan WAV PCM16
def save_pcm16(path, x):
    x = np.asarray(x, dtype=np.float32)
    peak = np.max(np.abs(x)) + 1e-12
    if peak > 0.999:
        x = x * (0.999/peak)
    wavfile.write(path, fs, np.int16(np.clip(x, -1, 1)*32767))

save_pcm16(out_audio / "nyala_001_channel_hum.wav", x_hum)
save_pcm16(out_audio / "nyala_001_fir_hp.wav", y_fir)
save_pcm16(out_audio / "nyala_001_iir_notch.wav", y_iir)
# Output inovasi
save_pcm16(out_audio / "nyala_001_fir_bp.wav", y_bp)
save_pcm16(out_audio / "nyala_001_cascade_notch_lp.wav", y_casc)

np.savez_compressed(
    out_feat / "mp05_filter_coefficients.npz",
    b_fir=b_fir,
    a_fir=a_fir,
    b_iir=b_iir,
    a_iir=a_iir,
    b_bp=b_bp,
    a_bp=a_bp,
    b_lp=b_lp,
    a_lp=a_lp,
    frequency_hz=f_resp,
    H_fir=H_fir,
    H_iir=H_iir,
    H_bp=H_bp,
    H_cascade=H_casc,
)

config = {
    "sample_rate_hz": int(fs),
    "hum_frequency_hz": hum_frequency_hz,
    "hum_amplitude": hum_amplitude,
    "fir": {
        "type": "highpass",
        "numtaps": fir_numtaps,
        "cutoff_hz": fir_cutoff_hz,
        "group_delay_samples": fir_group_delay_samples,
        "group_delay_ms": fir_group_delay_ms,
    },
    "iir": {
        "type": "notch",
        "center_hz": hum_frequency_hz,
        "Q": notch_q,
    },
    "innovation": {
        "fir_bandpass": {
            "type": "bandpass",
            "numtaps": bp_numtaps,
            "low_cutoff_hz": bp_low_hz,
            "high_cutoff_hz": bp_high_hz,
            "group_delay_samples": bp_group_delay_samples,
            "group_delay_ms": bp_group_delay_ms,
        },
        "cascade_notch_lowpass": {
            "stage_1": "iir_notch (parameter sama dengan iir)",
            "stage_2": "fir_lowpass",
            "lowpass_numtaps": bp_numtaps,
            "lowpass_cutoff_hz": bp_high_hz,
        },
    },
    "design_stage": "behavior_experiment_not_final_design",
    "recommended_problem_for_mp06": "suppress_50hz_hum_with_minimal_speech_distortion",
}
with open(ROOT / "config/filter_experiment_config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, indent=2)

metrics = {
    "power_45_55hz_input": p50_in,
    "power_45_55hz_fir": p50_fir,
    "power_45_55hz_iir": p50_iir,
    "fir_attenuation_50hz_db": fir_50_db,
    "iir_attenuation_50hz_db": iir_50_db,
    "fir_spectral_distortion_150_4000hz_db_rms": fir_dist,
    "iir_spectral_distortion_150_4000hz_db_rms": iir_dist,
    "fir_group_delay_ms": fir_group_delay_ms,
    "fir_estimated_multiplies_per_sample": fir_numtaps,
    "iir_estimated_multiplies_per_sample": 5,
    "fir_pc_processing_time_s": fir_time_s,
    "iir_pc_processing_time_s": iir_time_s,
    # Metrik inovasi
    "power_45_55hz_bp": p50_bp,
    "power_45_55hz_cascade": p50_casc,
    "bp_attenuation_50hz_db": bp_50_db,
    "cascade_attenuation_50hz_db": casc_50_db,
    "bp_spectral_distortion_150_4000hz_db_rms": bp_dist,
    "cascade_spectral_distortion_150_4000hz_db_rms": casc_dist,
    "bp_group_delay_ms": bp_group_delay_ms,
    "cascade_group_delay_ms": bp_group_delay_ms,
    "bp_estimated_multiplies_per_sample": bp_numtaps,
    "cascade_estimated_multiplies_per_sample": bp_numtaps + 5,
    "bp_pc_processing_time_s": bp_time_s,
    "cascade_pc_processing_time_s": casc_time_s,
}
with open(out_met / "mp05_filter_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

# 10. Figure respons filter
fig, ax = plt.subplots(3, 1, figsize=(9, 10))
ax[0].plot(f_resp, mag_fir_db, label="FIR HP 100 Hz")
ax[0].plot(f_resp, mag_iir_db, label="IIR notch 50 Hz")
ax[0].plot(f_resp, mag_bp_db, label="FIR BP 100 Hz - 4 kHz", linestyle="--")
ax[0].plot(f_resp, mag_casc_db, label="Cascade notch + LP", linestyle=":")
ax[0].set_xlim(0, min(800, fs/2))
ax[0].set_ylim(-80, 5)
ax[0].set_xlabel("Frequency (Hz)")
ax[0].set_ylabel("Magnitude (dB)")
ax[0].set_title("Magnitude response (zoom 0 - 800 Hz)")
ax[0].legend(); ax[0].grid(alpha=0.2)

ax[1].plot(f_resp, np.unwrap(np.angle(H_fir)), label="FIR HP")
ax[1].plot(f_resp, np.unwrap(np.angle(H_iir)), label="IIR notch")
ax[1].plot(f_resp, np.unwrap(np.angle(H_bp)), label="FIR BP", linestyle="--")
ax[1].plot(f_resp, np.unwrap(np.angle(H_casc)), label="Cascade", linestyle=":")
ax[1].set_xlim(0, min(800, fs/2))
ax[1].set_xlabel("Frequency (Hz)")
ax[1].set_ylabel("Phase (rad)")
ax[1].set_title("Phase response")
ax[1].legend(); ax[1].grid(alpha=0.2)

ax[2].plot(f_resp, mag_fir_db, label="FIR HP 100 Hz")
ax[2].plot(f_resp, mag_iir_db, label="IIR notch 50 Hz")
ax[2].plot(f_resp, mag_bp_db, label="FIR BP 100 Hz - 4 kHz", linestyle="--")
ax[2].plot(f_resp, mag_casc_db, label="Cascade notch + LP", linestyle=":")
ax[2].set_xlim(0, fs/2)
ax[2].set_ylim(-80, 5)
ax[2].set_xlabel("Frequency (Hz)")
ax[2].set_ylabel("Magnitude (dB)")
ax[2].set_title("Magnitude response (full band)")
ax[2].legend(); ax[2].grid(alpha=0.2)
plt.tight_layout()
plt.savefig(out_fig / "mp05_filter_response.png", dpi=180)
plt.close()

# 11. Figure efek pada PSD
fig, ax = plt.subplots(2, 1, figsize=(9, 7))
show = min(len(x_hum), int(0.20*fs))
t = np.arange(show)/fs
ax[0].plot(t, x_hum[:show], label="channel + hum", linewidth=0.8)
ax[0].plot(t, y_iir[:show], label="IIR notch", linewidth=0.8, alpha=0.85)
ax[0].plot(t, y_bp[:show], label="FIR BP", linewidth=0.8, alpha=0.85)
ax[0].set_title("Waveform comparison")
ax[0].set_xlabel("Time (s)")
ax[0].legend(); ax[0].grid(alpha=0.2)
ax[1].plot(f_psd, 10*np.log10(P_in+1e-18), label="input")
ax[1].plot(f_psd, 10*np.log10(P_fir+1e-18), label="FIR HP")
ax[1].plot(f_psd, 10*np.log10(P_iir+1e-18), label="IIR notch")
ax[1].plot(f_psd, 10*np.log10(P_bp+1e-18), label="FIR BP", linestyle="--")
ax[1].plot(f_psd, 10*np.log10(P_casc+1e-18), label="Cascade", linestyle=":")
ax[1].set_xlim(0, min(1000, fs/2))
ax[1].set_xlabel("Frequency (Hz)")
ax[1].set_ylabel("PSD (dB/Hz)")
ax[1].set_title("PSD before and after filtering")
ax[1].legend(); ax[1].grid(alpha=0.2)
plt.tight_layout()
plt.savefig(out_fig / "mp05_filter_effect.png", dpi=180)
plt.close()

# 12. Handoff ke Mini Project 6
status.update({
    "status": "ready_for_mp06",
    "last_completed_mini_project": 5,
    "filter_experiment_config": "config/filter_experiment_config.json",
    "filter_coefficients": "features/intermediate/mp05_filter_coefficients.npz",
    "filter_metrics": "results/metrics/mp05_filter_metrics.json",
    "filter_input_hum": "data/processed/mp05_filter/nyala_001_channel_hum.wav",
    "filter_output_fir": "data/processed/mp05_filter/nyala_001_fir_hp.wav",
    "filter_output_iir": "data/processed/mp05_filter/nyala_001_iir_notch.wav",
    "filter_output_bp": "data/processed/mp05_filter/nyala_001_fir_bp.wav",
    "filter_output_cascade": "data/processed/mp05_filter/nyala_001_cascade_notch_lp.wav",
    "mp06_design_problem": "suppress_50hz_hum_with_minimal_speech_distortion",
})
with open(STATUS_PATH, "w", encoding="utf-8") as f:
    json.dump(status, f, indent=2)

print("Mini Project 5 selesai")
print("FIR attenuation 45-55 Hz (dB):", round(fir_50_db, 2))
print("IIR attenuation 45-55 Hz (dB):", round(iir_50_db, 2))
print("BP  attenuation 45-55 Hz (dB):", round(bp_50_db, 2))
print("Cascade attenuation 45-55 Hz (dB):", round(casc_50_db, 2))
print("FIR spectral distortion RMS (dB):", round(fir_dist, 2))
print("IIR spectral distortion RMS (dB):", round(iir_dist, 2))
print("BP  spectral distortion RMS (dB):", round(bp_dist, 2))
print("Cascade spectral distortion RMS (dB):", round(casc_dist, 2))
print("Status: ready_for_mp06")