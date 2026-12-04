import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter

from vocoder import SigsalyVocoder
from crypto import Modulo6OTP
from metrics import (
    empirical_distribution,
    shannon_entropy,
    mutual_information,
    kl_divergence_from_uniform,
    log_spectral_distance,
)
import matplotlib.pyplot as plt


def generate_synthetic_speech(sample_rate=8000, duration_sec=4.0):
    """
    Synthesizes realistic speech-like formant utterances with voiced vowels,
    pitch intonation, pauses, and unvoiced fricatives for reproducible testing.
    """
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    signal = np.zeros_like(t)

    # Syllable schedule: (start_s, end_s, voiced, f0_hz, [F1, F2, F3])
    syllables = [
        (0.10, 0.45, True,  135.0, [730, 1090, 2440]),   # /a/
        (0.45, 0.58, False, 0.0,   [3200, 3600, 3900]),  # /s/
        (0.58, 0.95, True,  150.0, [270, 2290, 3010]),   # /i/
        (1.15, 1.55, True,  125.0, [570, 840, 2410]),    # /o/
        (1.55, 1.70, False, 0.0,   [2800, 3400, 3800]),  # /sh/
        (1.70, 2.15, True,  140.0, [530, 1840, 2480]),   # /e/
        (2.40, 2.85, True,  160.0, [300, 870, 2240]),    # /u/
        (2.85, 3.00, False, 0.0,   [3100, 3500, 3900]),  # /s/
        (3.00, 3.65, True,  120.0, [660, 1720, 2410]),   # /ae/
    ]

    rng = np.random.default_rng(123)
    nyquist = 0.5 * sample_rate

    for start_s, end_s, voiced, f0, formants in syllables:
        i0 = int(start_s * sample_rate)
        i1 = int(end_s * sample_rate)
        seg_t = t[i0:i1] - start_s
        n_seg = len(seg_t)

        # Smooth syllable amplitude envelope
        env = np.sin(np.pi * np.linspace(0, 1, n_seg)) ** 0.6

        if voiced:
            # Glottal harmonic source with natural pitch contour
            f0_curve = f0 * (1.0 + 0.08 * np.sin(2 * np.pi * 2.5 * seg_t))
            phase = 2 * np.pi * np.cumsum(f0_curve) / sample_rate
            source = np.zeros(n_seg)
            for k in range(1, 18):
                source += (1.0 / k) * np.sin(k * phase)
        else:
            source = rng.normal(0.0, 0.6, n_seg)

        # Shape source through vocal-tract formant resonators
        shaped = np.zeros(n_seg)
        for f_center in formants:
            low = max(50.0, f_center - 90.0) / nyquist
            high = min(nyquist - 50.0, f_center + 90.0) / nyquist
            b, a = butter(2, [low, high], btype="band")
            shaped += lfilter(b, a, source)

        signal[i0:i1] += shaped * env

    signal = signal / (np.max(np.abs(signal)) + 1e-12) * 0.9
    return signal


def load_or_create_audio(wav_path="data/clean_speech.wav", target_sr=8000):
    if os.path.exists(wav_path):
        sr, data = wavfile.read(wav_path)
        if data.ndim > 1:
            data = data[:, 0]
        data = data.astype(float) / (np.max(np.abs(data)) + 1e-12)
        return sr, data

    audio = generate_synthetic_speech(sample_rate=target_sr, duration_sec=4.0)
    wavfile.write(wav_path, target_sr, (audio * 32767).astype(np.int16))
    return target_sr, audio


def save_analysis_plots(orig_audio, rec_audio, plaintext, ciphertext, sr, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("SIGSALY Prototype: Vocoder Reconstruction & Perfect Secrecy Proof", fontsize=13, fontweight="bold")

    # 1. Original vs Reconstructed Waveform
    time_axis = np.arange(len(rec_audio)) / sr
    axes[0, 0].plot(time_axis, orig_audio[: len(rec_audio)], label="Original Speech", alpha=0.75, color="#1f77b4")
    axes[0, 0].plot(time_axis, rec_audio, label="Vocoder Decrypted", alpha=0.65, color="#ff7f0e")
    axes[0, 0].set_title("Time-Domain Waveform Comparison")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].legend(loc="upper right")

    # 2. Quantized Plaintext M vs Ciphertext C Heatmap (first 80 frames)
    axes[0, 1].imshow(ciphertext[:80].T, aspect="auto", cmap="viridis", interpolation="nearest")
    axes[0, 1].set_title("Intercepted Base-6 Ciphertext C = (M + K) mod 6")
    axes[0, 1].set_xlabel("Frame Index (20 ms steps)")
    axes[0, 1].set_ylabel("Vocoder Channel (0-9 Bands, 10 Voice, 11 Pitch)")

    # 3. Symbol Probability Distribution: Plaintext M vs Ciphertext C
    p_m = empirical_distribution(plaintext, 6)
    p_c = empirical_distribution(ciphertext, 6)
    x_vals = np.arange(6)
    width = 0.36
    axes[1, 0].bar(x_vals - width / 2, p_m, width, label="Plaintext M (Structured)", color="#2ca02c")
    axes[1, 0].bar(x_vals + width / 2, p_c, width, label="Ciphertext C (Uniform)", color="#9467bd")
    axes[1, 0].axhline(1.0 / 6.0, color="red", linestyle="--", linewidth=1.2, label="Ideal Uniform (1/6 = 0.1667)")
    axes[1, 0].set_title("Base-6 Symbol Distribution (Marginal Indistinguishability)")
    axes[1, 0].set_xlabel("Quantized Level")
    axes[1, 0].set_ylabel("Probability")
    axes[1, 0].set_xticks(x_vals)
    axes[1, 0].legend()

    # 4. Conditional Distribution P(C | M = m) Heatmap
    joint = np.zeros((6, 6))
    m_flat = plaintext.flatten()
    c_flat = ciphertext.flatten()
    for i in range(len(m_flat)):
        joint[m_flat[i], c_flat[i]] += 1
    cond_prob = joint / (joint.sum(axis=1, keepdims=True) + 1e-12)

    im = axes[1, 1].imshow(cond_prob, cmap="Blues", vmin=0.0, vmax=0.35)
    axes[1, 1].set_title("Conditional P(C = c | M = m) ≈ 1/6 Everywhere")
    axes[1, 1].set_xlabel("Ciphertext Symbol c")
    axes[1, 1].set_ylabel("Plaintext Symbol m")
    axes[1, 1].set_xticks(range(6))
    axes[1, 1].set_yticks(range(6))
    for r in range(6):
        for col in range(6):
            axes[1, 1].text(col, r, f"{cond_prob[r, col]:.2f}", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    sr, clean_audio = load_or_create_audio("data/clean_speech.wav", target_sr=8000)

    # 1. Vocoder Analysis & 6-level PCM Quantization
    vocoder = SigsalyVocoder(sample_rate=sr, frame_ms=20, num_bands=10, levels=6)
    plaintext_symbols = vocoder.encode(clean_audio)

    # 2. Modulo-6 One-Time Pad Encryption & Decryption
    otp = Modulo6OTP(modulus=6)
    key_pad = otp.generate_key(plaintext_symbols.shape)
    ciphertext_symbols = otp.encrypt(plaintext_symbols, key_pad)
    decrypted_symbols = otp.decrypt(ciphertext_symbols, key_pad)

    # 3. Vocoder Speech Synthesis
    reconstructed_audio = vocoder.decode(decrypted_symbols)
    wavfile.write("results/reconstructed.wav", sr, (reconstructed_audio * 32767).astype(np.int16))

    # 4. Statistical & Information-Theoretic Evaluation
    h_m, h_c, mi = mutual_information(plaintext_symbols, ciphertext_symbols, num_classes=6)
    max_entropy = np.log2(6)
    p_c = empirical_distribution(ciphertext_symbols, 6)
    kl_div = kl_divergence_from_uniform(p_c)
    symbol_recovery = np.mean(plaintext_symbols == decrypted_symbols) * 100.0
    lsd_db = log_spectral_distance(clean_audio, reconstructed_audio, sample_rate=sr)

    print("=== SIGSALY PROTOTYPE EVALUATION ===")
    print(f"Total Frames (20 ms)       : {plaintext_symbols.shape[0]} frames ({plaintext_symbols.size} base-6 symbols)")
    print(f"Plaintext Entropy H(M)     : {h_m:.4f} bits (structured speech)")
    print(f"Ciphertext Entropy H(C)    : {h_c:.4f} bits (theoretical max log2(6) = {max_entropy:.4f} bits)")
    print(f"Mutual Information I(M; C) : {mi:.6f} bits (perfect secrecy = 0.000000)")
    print(f"KL Divergence D_KL(C || U) : {kl_div:.6f} bits")
    print(f"Symbol Recovery Accuracy   : {symbol_recovery:.2f}%")
    print(f"Log-Spectral Distance (LSD): {lsd_db:.2f} dB")

    save_analysis_plots(
        clean_audio,
        reconstructed_audio,
        plaintext_symbols,
        ciphertext_symbols,
        sr,
        "results/sigsaly_analysis.png",
    )
    print("\nSaved reconstructed audio to results/reconstructed.wav")
    print("Saved diagnostic plots to results/sigsaly_analysis.png")


if __name__ == "__main__":
    main()