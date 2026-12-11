"""Mini Project 6 + Multi-Profile Filter Optimizer

Based on the required workflow in the Mini Project 6 handout.

Default run preserves the handout's official selection rule:
    python mini_project_06.py

Optional profile runs:
    python mini_project_06.py --profile high_quality
    python mini_project_06.py --profile low_latency
    python mini_project_06.py --profile embedded_efficient

The profile optimizer only selects a candidate meeting the required quality
criteria when at least one candidate passes. If none passes, it reports that
fact and uses a best-score fallback, consistent with the handout's fallback.
"""

from pathlib import Path
import argparse
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import (
    lfilter,
    firwin,
    remez,
    iirdesign,
    iirnotch,
    freqz,
    welch,
    group_delay,
)

ROOT = Path(__file__).resolve().parent
STATUS_PATH = ROOT / "project_status.json"

# Additional profiles. Weights are used on normalized metrics, so different
# units (dB, ms, and multiply counts) do not directly dominate the score.
# Higher weight means that metric matters more for that profile.
PROFILE_WEIGHTS = {
    "high_quality": {
        "distortion": 0.60,
        "attenuation": 0.25,
        "delay": 0.10,
        "compute": 0.05,
    },
    "low_latency": {
        "distortion": 0.20,
        "attenuation": 0.20,
        "delay": 0.55,
        "compute": 0.05,
    },
    "embedded_efficient": {
        "distortion": 0.15,
        "attenuation": 0.10,
        "delay": 0.20,
        "compute": 0.55,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Mini Project 6 filter selection with optional multi-profile optimization."
    )
    parser.add_argument(
        "--profile",
        choices=["official", *PROFILE_WEIGHTS.keys()],
        default="official",
        help=(
            "Selection profile. 'official' preserves the selection rule from the handout; "
            "other values run the additional Multi-Profile Filter Optimizer."
        ),
    )
    return parser.parse_args()


def read_project_status():
    if not STATUS_PATH.exists():
        raise FileNotFoundError(
            f"File project_status.json tidak ditemukan di {ROOT}. "
            "Jalankan Mini Project 5 atau buka terminal dari root proyek."
        )
    with open(STATUS_PATH, "r", encoding="utf-8") as f:
        status = json.load(f)
    current_status = status.get("status")
    # A second run is allowed when MP6 has already completed, so the team can
    # compare another profile without manually editing project_status.json.
    valid_first_run = current_status == "ready_for_mp06"
    valid_profile_rerun = (
        current_status == "ready_for_mp07"
        and status.get("last_completed_mini_project") == 6
    )
    if not (valid_first_run or valid_profile_rerun):
        raise RuntimeError(
            "Status proyek harus 'ready_for_mp06' untuk run pertama, atau "
            "'ready_for_mp07' dengan last_completed_mini_project=6 untuk membandingkan profil. "
            f"Status sekarang: {current_status!r}"
        )
    if not status.get("filter_input_hum"):
        raise KeyError(
            "Kunci 'filter_input_hum' tidak ditemukan di project_status.json. "
            "Pastikan handoff Mini Project 5 sudah lengkap."
        )
    return status


def band_power(power, frequencies, low_hz, high_hz):
    mask = (frequencies >= low_hz) & (frequencies <= high_hz)
    if not np.any(mask):
        return 0.0
    # np.trapezoid is preferred in newer NumPy versions; np.trapz keeps this
    # script compatible with older NumPy installations.
    if hasattr(np, "trapezoid"):
        area = np.trapezoid(power[mask], frequencies[mask])
    else:
        area = np.trapz(power[mask], frequencies[mask])
    return float(area)


def normalize_lower_is_better(values):
    """Normalize a metric to [0, 1], where 0 is best (smaller value)."""
    values = np.asarray(values, dtype=float)
    lo = float(np.min(values))
    hi = float(np.max(values))
    if np.isclose(hi, lo):
        return np.zeros_like(values, dtype=float)
    return (values - lo) / (hi - lo)


def normalize_higher_is_better(values):
    """Normalize a metric to [0, 1], where 0 is best (larger value)."""
    return 1.0 - normalize_lower_is_better(values)


def calculate_profile_scores(candidate_names, metrics):
    """Calculate a separate normalized score for each candidate/profile."""
    metric_arrays = {
        "distortion": [metrics[name]["speech_spectral_distortion_db_rms"] for name in candidate_names],
        "attenuation": [metrics[name]["hum_attenuation_db"] for name in candidate_names],
        "delay": [metrics[name]["additional_delay_ms"] for name in candidate_names],
        "compute": [metrics[name]["estimated_multiplies_per_sample"] for name in candidate_names],
    }
    normalized_costs = {
        "distortion": normalize_lower_is_better(metric_arrays["distortion"]),
        "attenuation": normalize_higher_is_better(metric_arrays["attenuation"]),
        "delay": normalize_lower_is_better(metric_arrays["delay"]),
        "compute": normalize_lower_is_better(metric_arrays["compute"]),
    }

    scores = {name: {} for name in candidate_names}
    for profile, weights in PROFILE_WEIGHTS.items():
        for idx, candidate in enumerate(candidate_names):
            score = sum(
                weights[metric_name] * float(normalized_costs[metric_name][idx])
                for metric_name in weights
            )
            scores[candidate][profile] = float(score)
    return scores


def make_c_array(name, array):
    values = ", ".join(f"{float(value):.9g}f" for value in array)
    return f"static const float {name}[{len(array)}] = {{ {values} }};"


def main():
    args = parse_args()
    status = read_project_status()

    input_wav = ROOT / status["filter_input_hum"]
    if not input_wav.exists():
        raise FileNotFoundError(f"Audio input dari MP5 tidak ditemukan: {input_wav}")

    fs, x_pcm = wavfile.read(input_wav)
    if x_pcm.size == 0:
        raise ValueError(f"File audio kosong: {input_wav}")
    if x_pcm.ndim > 1:
        x_pcm = x_pcm[:, 0]

    if np.issubdtype(x_pcm.dtype, np.integer):
        x = x_pcm.astype(np.float64) / np.iinfo(x_pcm.dtype).max
    else:
        x = x_pcm.astype(np.float64)

    if not np.all(np.isfinite(x)):
        raise ValueError("Audio input mengandung nilai NaN atau tak hingga.")
    if fs / 2 < 4000:
        raise ValueError(
            f"Sample rate audio {fs} Hz terlalu rendah untuk evaluasi pita 150-4000 Hz."
        )

    # 1. Acceptance criteria dari modul Mini Project 6.
    spec = {
        "sample_rate_hz": int(fs),
        "target_interference_hz": 50.0,
        "hum_attenuation_min_db": 25.0,
        "speech_band_hz": [150.0, 4000.0],
        "speech_spectral_distortion_max_db_rms": 1.5,
        "additional_delay_max_ms": 10.0,
        "multiplies_per_sample_target": 30,
        "selection_rule": "meet quality first, then minimize distortion + compute cost + delay",
        "note": "Compute target is reported separately; the handout's quality gate checks attenuation, distortion, and delay.",
    }

    config_dir = ROOT / "config"
    feat_dir = ROOT / "features" / "intermediate"
    out_audio = ROOT / "data" / "processed" / "mp06_design"
    out_met = ROOT / "results" / "metrics"
    out_fig = ROOT / "results" / "figures"
    firmware = ROOT / "firmware"
    for directory in [config_dir, feat_dir, out_audio, out_met, out_fig, firmware]:
        directory.mkdir(parents=True, exist_ok=True)

    with open(config_dir / "filter_design_spec.json", "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)

    # 2. Kandidat filter formal dari modul: jangan mengubah daftar kandidat wajib.
    candidates = {}

    b = firwin(161, 115.0, pass_zero=False, window="hamming", fs=fs)
    candidates["fir_hamming_hp"] = {
        "b": b,
        "a": np.array([1.0]),
        "type": "FIR",
        "delay_ms": (len(b) - 1) / 2 / fs * 1000,
    }

    b = remez(
        161,
        [0, 80, 150, fs / 2],
        [0, 1],
        weight=[10, 1],
        fs=fs,
        maxiter=1000,
    )
    candidates["fir_remez_hp"] = {
        "b": b,
        "a": np.array([1.0]),
        "type": "FIR",
        "delay_ms": (len(b) - 1) / 2 / fs * 1000,
    }

    b, a = iirdesign(wp=150, ws=80, gpass=1, gstop=40, fs=fs, ftype="ellip", output="ba")
    candidates["iir_ellip_hp"] = {"b": b, "a": a, "type": "IIR", "delay_ms": 0.0}

    for q in [20.0, 30.0, 40.0]:
        b, a = iirnotch(50.0, Q=q, fs=fs)
        candidates[f"iir_notch_q{int(q)}"] = {"b": b, "a": a, "type": "IIR", "delay_ms": 0.0}

    # 3. Metrik kandidat.
    nperseg = min(4096, len(x))
    f_psd, p_in = welch(x, fs=fs, nperseg=nperseg)

    speech_mask_in = (f_psd >= spec["speech_band_hz"][0]) & (f_psd <= spec["speech_band_hz"][1])
    if not np.any(speech_mask_in):
        raise ValueError("Tidak ada bin frekuensi pada speech band 150-4000 Hz.")

    def speech_distortion_db(y):
        f_y, p_y = welch(y, fs=fs, nperseg=min(4096, len(y)))
        mask = (f_y >= spec["speech_band_hz"][0]) & (f_y <= spec["speech_band_hz"][1])
        if not np.any(mask):
            return float("inf")
        in_db = 10 * np.log10(p_in[mask] + 1e-18)
        y_db = 10 * np.log10(p_y[mask] + 1e-18)
        return float(np.sqrt(np.mean((y_db - in_db) ** 2)))

    p_hum_in = band_power(p_in, f_psd, 45, 55)
    metrics = {}
    outputs = {}

    for name, candidate in candidates.items():
        y = lfilter(candidate["b"], candidate["a"], x)
        outputs[name] = y

        f_y, p_y = welch(y, fs=fs, nperseg=min(4096, len(y)))
        p_hum_y = band_power(p_y, f_y, 45, 55)
        attenuation_db = 10 * np.log10((p_hum_in + 1e-18) / (p_hum_y + 1e-18))
        distortion_db = speech_distortion_db(y)

        # Direct-form estimate: numerator + feedback multiplies per sample.
        multiplies = len(candidate["b"]) + max(0, len(candidate["a"]) - 1)
        if candidate["type"] == "FIR":
            delay_ms = float(candidate["delay_ms"])
        else:
            gd_f = np.linspace(spec["speech_band_hz"][0], spec["speech_band_hz"][1], 256)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, gd_samples = group_delay((candidate["b"], candidate["a"]), w=gd_f, fs=fs)
            gd_samples = gd_samples[np.isfinite(gd_samples)]
            delay_ms = (
                float(np.percentile(np.abs(gd_samples), 95) / fs * 1000)
                if len(gd_samples)
                else 0.0
            )

        meets = (
            attenuation_db >= spec["hum_attenuation_min_db"]
            and distortion_db <= spec["speech_spectral_distortion_max_db_rms"]
            and delay_ms <= spec["additional_delay_max_ms"]
        )
        official_score = distortion_db + 0.01 * multiplies + 0.05 * delay_ms - 0.005 * attenuation_db

        metrics[name] = {
            "hum_attenuation_db": float(attenuation_db),
            "speech_spectral_distortion_db_rms": float(distortion_db),
            "estimated_multiplies_per_sample": int(multiplies),
            "meets_compute_target": bool(multiplies <= spec["multiplies_per_sample_target"]),
            "additional_delay_ms": float(delay_ms),
            "meets_quality_requirements": bool(meets),
            "selection_score": float(official_score),
            "b_len": int(len(candidate["b"])),
            "a_len": int(len(candidate["a"])),
        }

    eligible = [name for name in candidates if metrics[name]["meets_quality_requirements"]]
    fallback_used = not bool(eligible)
    selection_pool = eligible if eligible else list(candidates)

    # Original/official decision from the handout remains available and is the default.
    official_selected = min(selection_pool, key=lambda name: metrics[name]["selection_score"])

    # Additional Multi-Profile Filter Optimizer. Profile costs are normalized
    # against candidates in the selection pool and are not mixed with the official score.
    profile_scores = calculate_profile_scores(selection_pool, metrics)
    profile_recommendations = {}
    for candidate_name, score_map in profile_scores.items():
        metrics[candidate_name]["profile_scores"] = score_map

    for profile_name in PROFILE_WEIGHTS:
        selected_for_profile = min(
            selection_pool,
            key=lambda name: profile_scores[name][profile_name],
        )
        profile_recommendations[profile_name] = {
            "selected_filter": selected_for_profile,
            "profile_score": float(profile_scores[selected_for_profile][profile_name]),
            "meets_quality_requirements": bool(metrics[selected_for_profile]["meets_quality_requirements"]),
            "selection_pool": "all_candidates_fallback" if fallback_used else "eligible_candidates",
        }

    if args.profile == "official":
        selected = official_selected
    else:
        selected = profile_recommendations[args.profile]["selected_filter"]

    final = candidates[selected]
    y_raw_final = outputs[selected]
    peak = float(np.max(np.abs(y_raw_final))) if len(y_raw_final) else 0.0
    output_gain = 0.98 / peak if peak > 0.999 else 1.0
    y_audio_final = y_raw_final * output_gain

    # 4. Save final PCM16 audio; gain prevents clipping in the WAV artifact.
    wav_out = out_audio / "nyala_001_filter_final.wav"
    wavfile.write(wav_out, fs, np.int16(np.clip(y_audio_final, -1.0, 1.0) * 32767))

    # 5. Save coefficients for every candidate and the selected final filter.
    npz_all = {}
    for name, candidate in candidates.items():
        npz_all[f"{name}_b"] = np.asarray(candidate["b"], dtype=np.float64)
        npz_all[f"{name}_a"] = np.asarray(candidate["a"], dtype=np.float64)
    np.savez(feat_dir / "mp06_filter_candidates.npz", **npz_all)
    np.savez(
        feat_dir / "mp06_filter_final.npz",
        b=np.asarray(final["b"], dtype=np.float64),
        a=np.asarray(final["a"], dtype=np.float64),
        sample_rate_hz=np.array([fs]),
        selected_name=np.array([selected]),
        selected_profile=np.array([args.profile]),
    )

    # 6. Test vector: reference output of the selected filter before WAV-only gain.
    n_test = min(len(x), int(0.25 * fs))
    test_x = x[:n_test]
    test_y = lfilter(final["b"], final["a"], test_x)
    np.savez(
        feat_dir / "mp06_filter_test_vector.npz",
        input=test_x.astype(np.float32),
        output=test_y.astype(np.float32),
        sample_rate_hz=np.array([fs]),
    )

    # 7. Export C header for firmware.
    b32 = np.asarray(final["b"], dtype=np.float32)
    a32 = np.asarray(final["a"], dtype=np.float32)
    header_lines = [
        "#pragma once",
        "/* Auto-generated by Mini Project 6 + Multi-Profile Filter Optimizer */",
        f"#define AUDIO_FS_HZ {fs}",
        f"#define FILTER_B_LEN {len(b32)}",
        f"#define FILTER_A_LEN {len(a32)}",
        f"#define FILTER_OUTPUT_GAIN {output_gain:.9g}f",
        make_c_array("FILTER_B", b32),
        make_c_array("FILTER_A", a32),
        "/* Keep filter state between audio blocks; do not reset per frame. */",
    ]
    header_path = firmware / "mp06_filter_coefficients.h"
    with open(header_path, "w", encoding="utf-8") as f:
        f.write("\n".join(header_lines) + "\n")

    # 8. Save final configuration and optimizer recommendation report.
    final_config = {
        "selected_filter": selected,
        "selected_profile": args.profile,
        "official_recommended_filter": official_selected,
        "profile_recommendations_file": "results/metrics/mp06_filter_profile_recommendations.json",
        "sample_rate_hz": int(fs),
        "b_length": int(len(final["b"])),
        "a_length": int(len(final["a"])),
        "output_gain_for_wav": float(output_gain),
        "input_audio": str(input_wav.relative_to(ROOT)),
        "output_audio": str(wav_out.relative_to(ROOT)),
        "coefficients": "features/intermediate/mp06_filter_final.npz",
        "firmware_header": "firmware/mp06_filter_coefficients.h",
        "test_vector": "features/intermediate/mp06_filter_test_vector.npz",
        "profile_selection_note": (
            "The official profile preserves the selection rule in the handout. "
            "Additional profiles use normalized metric weights and only select from eligible candidates when any pass."
        ),
    }
    with open(config_dir / "filter_final_config.json", "w", encoding="utf-8") as f:
        json.dump(final_config, f, indent=2)

    profile_report = {
        "selected_profile_for_this_run": args.profile,
        "selected_filter_for_this_run": selected,
        "official_recommended_filter": official_selected,
        "quality_eligible_candidates": eligible,
        "fallback_used_because_no_candidate_passed": fallback_used,
        "profile_weights": PROFILE_WEIGHTS,
        "profile_recommendations": profile_recommendations,
        "profile_scores_by_candidate": profile_scores,
        "note": (
            "Scores are normalized within the current selection pool; compare candidates within a profile. "
            "If no candidate meets the required quality criteria, the best-score fallback is reported explicitly."
        ),
    }
    profile_report_path = out_met / "mp06_filter_profile_recommendations.json"
    with open(profile_report_path, "w", encoding="utf-8") as f:
        json.dump(profile_report, f, indent=2)

    design_report = {
        "spec": spec,
        "selected_filter": selected,
        "selected_profile": args.profile,
        "official_recommended_filter": official_selected,
        "fallback_used_because_no_candidate_passed": fallback_used,
        "profile_recommendations": profile_recommendations,
        "candidates": metrics,
    }
    with open(out_met / "mp06_filter_design_metrics.json", "w", encoding="utf-8") as f:
        json.dump(design_report, f, indent=2)

    # 9. Plot all candidate frequency responses.
    fig, ax = plt.subplots(1, 1, figsize=(9, 5.5))
    for name, candidate in candidates.items():
        f_resp, response = freqz(candidate["b"], candidate["a"], worN=8192, fs=fs)
        ax.plot(f_resp, 20 * np.log10(np.abs(response) + 1e-12), label=name, linewidth=1.0)
    ax.axvline(50, linestyle="--", linewidth=0.8, label="50 Hz target")
    ax.axvspan(150, 4000, alpha=0.08, label="Speech band")
    ax.set_xlim(0, min(4500, fs / 2))
    ax.set_ylim(-90, 5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("Mini Project 6 - Candidate Filter Responses")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_fig / "mp06_filter_candidates.png", dpi=180)
    plt.close(fig)

    # 10. Plot final effect on waveform and PSD.
    f_final, p_final = welch(y_audio_final, fs=fs, nperseg=min(4096, len(y_audio_final)))
    fig, axes = plt.subplots(2, 1, figsize=(9, 7))
    show = min(len(x), int(0.2 * fs))
    time = np.arange(show) / fs
    axes[0].plot(time, x[:show], label="input + hum", linewidth=0.8)
    axes[0].plot(time, y_audio_final[:show], label=f"final: {selected}", linewidth=0.8)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_title("Waveform")
    axes[0].legend()
    axes[0].grid(alpha=0.2)
    axes[1].plot(f_psd, 10 * np.log10(p_in + 1e-18), label="input")
    axes[1].plot(f_final, 10 * np.log10(p_final + 1e-18), label="final")
    axes[1].set_xlim(0, min(1000, fs / 2))
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("PSD (dB/Hz)")
    axes[1].set_title("PSD Before / After Final Filter")
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_fig / "mp06_filter_final_effect.png", dpi=180)
    plt.close(fig)

    # 11. Extra plot: compare the normalized optimizer scores for each profile.
    profile_names = list(PROFILE_WEIGHTS.keys())
    pool_names = list(selection_pool)
    x_positions = np.arange(len(pool_names), dtype=float)
    bar_width = 0.8 / max(1, len(profile_names))
    fig, ax = plt.subplots(1, 1, figsize=(10, 5.5))
    for idx, profile_name in enumerate(profile_names):
        values = [profile_scores[name][profile_name] for name in pool_names]
        offsets = x_positions - 0.4 + bar_width / 2 + idx * bar_width
        ax.bar(offsets, values, width=bar_width, label=profile_name)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(pool_names, rotation=20, ha="right")
    ax.set_ylabel("Normalized profile score (lower is better)")
    ax.set_title("Multi-Profile Filter Optimizer - Candidate Comparison")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_fig / "mp06_filter_profile_comparison.png", dpi=180)
    plt.close(fig)

    # 12. Handoff ke Mini Project 7.
    status.update(
        {
            "status": "ready_for_mp07",
            "last_completed_mini_project": 6,
            "filter_design_spec": "config/filter_design_spec.json",
            "filter_final_config": "config/filter_final_config.json",
            "filter_final_coefficients": "features/intermediate/mp06_filter_final.npz",
            "filter_test_vector": "features/intermediate/mp06_filter_test_vector.npz",
            "filter_final_audio": "data/processed/mp06_design/nyala_001_filter_final.wav",
            "filter_design_metrics": "results/metrics/mp06_filter_design_metrics.json",
            "filter_profile_recommendations": "results/metrics/mp06_filter_profile_recommendations.json",
            "filter_profile_comparison_figure": "results/figures/mp06_filter_profile_comparison.png",
            "mp07_input_audio": "data/processed/mp06_design/nyala_001_filter_final.wav",
        }
    )
    with open(STATUS_PATH, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)

    # 13. Terminal summary.
    print("=" * 68)
    print("MINI PROJECT 6 + MULTI-PROFILE FILTER OPTIMIZER SELESAI")
    print("=" * 68)
    print(f"Profil yang dipakai pada run ini : {args.profile}")
    print(f"Filter final                    : {selected}")
    print(f"Rekomendasi aturan resmi modul  : {official_selected}")
    print(f"Ada kandidat yang lulus quality: {bool(eligible)}")
    if fallback_used:
        print("PERINGATAN: tidak ada kandidat yang memenuhi semua quality criteria;")
        print("            filter dipilih dengan fallback skor terbaik.")

    print("\nRekomendasi tiap profil:")
    for profile_name, rec in profile_recommendations.items():
        print(
            f"  {profile_name:20s} -> {rec['selected_filter']:18s} "
            f"(score={rec['profile_score']:.4f}, pass={rec['meets_quality_requirements']})"
        )

    print("\nMetrik kandidat:")
    for name, item in metrics.items():
        print(
            f"  {name:18s} atten={item['hum_attenuation_db']:7.2f} dB | "
            f"dist={item['speech_spectral_distortion_db_rms']:6.3f} dB RMS | "
            f"mult={item['estimated_multiplies_per_sample']:3d} | "
            f"delay={item['additional_delay_ms']:7.3f} ms | "
            f"pass={item['meets_quality_requirements']}"
        )

    print("\nArtefak tambahan optimizer:")
    print(f"  {profile_report_path.relative_to(ROOT)}")
    print("  results/figures/mp06_filter_profile_comparison.png")
    print("\nStatus: ready_for_mp07")
    print("Catatan: pastikan file audio final dapat diputar dan dengarkan hasilnya.")


if __name__ == "__main__":
    main()
