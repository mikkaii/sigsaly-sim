import numpy as np
from scipy.signal import stft


def empirical_distribution(symbols, num_classes=6):
    counts = np.zeros(num_classes, dtype=float)
    flat = symbols.flatten()
    for val in flat:
        counts[int(val)] += 1.0
    return counts / len(flat)


def shannon_entropy(probs):
    """Computes H(X) = -sum p(x) log2 p(x) in bits."""
    entropy = 0.0
    for p in probs:
        if p > 0.0:
            entropy -= p * np.log2(p)
    return float(entropy)


def mutual_information(plaintext, ciphertext, num_classes=6):
    """
    Computes empirical Mutual Information I(M; C) = H(M) + H(C) - H(M, C) in bits.
    For a perfectly secret cipher, I(M; C) -> 0.
    """
    m_flat = plaintext.flatten()
    c_flat = ciphertext.flatten()
    n = len(m_flat)

    p_m = empirical_distribution(m_flat, num_classes)
    p_c = empirical_distribution(c_flat, num_classes)

    joint_counts = np.zeros((num_classes, num_classes), dtype=float)
    for idx in range(n):
        joint_counts[int(m_flat[idx]), int(c_flat[idx])] += 1.0
    p_mc = joint_counts / n

    h_m = shannon_entropy(p_m)
    h_c = shannon_entropy(p_c)
    h_mc = shannon_entropy(p_mc.flatten())

    mi = max(0.0, h_m + h_c - h_mc)
    return h_m, h_c, mi


def kl_divergence_from_uniform(probs):
    """Measures how far ciphertext distribution deviates from Uniform(1/6)."""
    k = len(probs)
    u = 1.0 / k
    kl = 0.0
    for p in probs:
        if p > 0.0:
            kl += p * np.log2(p / u)
    return float(kl)


def log_spectral_distance(ref_audio, deg_audio, sample_rate=8000):
    """
    Computes Log-Spectral Distance (LSD) in dB between original and reconstructed speech.
    Lower LSD indicates closer spectral envelope preservation.
    """
    min_len = min(len(ref_audio), len(deg_audio))
    ref = ref_audio[:min_len]
    deg = deg_audio[:min_len]

    _, _, z_ref = stft(ref, fs=sample_rate, nperseg=256)
    _, _, z_deg = stft(deg, fs=sample_rate, nperseg=256)

    mag_ref = np.abs(z_ref) ** 2 + 1e-10
    mag_deg = np.abs(z_deg) ** 2 + 1e-10

    log_diff = (10.0 * np.log10(mag_ref) - 10.0 * np.log10(mag_deg)) ** 2
    frame_lsd = np.sqrt(np.mean(log_diff, axis=0))
    return float(np.mean(frame_lsd))