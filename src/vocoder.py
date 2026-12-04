import numpy as np
from scipy.signal import butter, lfilter, correlate


class SigsalyVocoder:
    """
    Simulates SIGSALY's 12-channel vocoder and 6-level logarithmic PCM quantizer:
    - 10 spectral amplitude channels spanning 250 Hz to 2950 Hz
    - 1 voicing/noise energy channel
    - 1 pitch frequency channel
    - Frame rate: 50 Hz (20 ms per frame)
    - Quantization: 6 discrete levels {0, 1, 2, 3, 4, 5}
    """

    def __init__(self, sample_rate=8000, frame_ms=20, num_bands=10, levels=6):
        self.sample_rate = sample_rate
        self.frame_len = int(sample_rate * (frame_ms / 1000.0))
        self.num_bands = num_bands
        self.levels = levels

        # 10 logarithmically spaced frequency bands from 250 Hz to 2950 Hz
        self.band_edges = np.geomspace(250.0, 2950.0, num_bands + 1)
        self.filters = []
        nyquist = 0.5 * sample_rate
        for i in range(num_bands):
            low = self.band_edges[i] / nyquist
            high = self.band_edges[i + 1] / nyquist
            b, a = butter(2, [low, high], btype="band")
            self.filters.append((b, a))

    def _log_quantize(self, values, min_val, max_val):
        """Compands continuous values onto a logarithmic scale into {0..5}."""
        clipped = np.clip(values, min_val, max_val)
        norm = (clipped - min_val) / (max_val - min_val + 1e-12)
        mu = 15.0
        companded = np.log1p(mu * norm) / np.log1p(mu)
        quantized = np.floor(companded * (self.levels - 1e-6)).astype(int)
        return np.clip(quantized, 0, self.levels - 1)

    def _log_dequantize(self, symbols, min_val, max_val):
        """Inverts the 6-level logarithmic quantization back to continuous values."""
        mu = 15.0
        # Map symbol center (s + 0.5) / 6 back through inverse mu-law
        companded = (symbols.astype(float) + 0.5) / self.levels
        norm = (np.expm1(companded * np.log1p(mu))) / mu
        return min_val + norm * (max_val - min_val)

    def _estimate_pitch_and_voicing(self, frame):
        """Estimates fundamental pitch (Hz) and voiced-to-total energy ratio."""
        energy = np.mean(frame ** 2)
        if energy < 1e-5:
            return 120.0, 0.0

        # Autocorrelation for pitch detection between 80 Hz and 320 Hz
        corr = correlate(frame, frame, mode="full")
        corr = corr[len(corr) // 2:]
        min_lag = int(self.sample_rate / 320.0)
        max_lag = int(self.sample_rate / 80.0)

        if max_lag >= len(corr):
            return 120.0, 0.0

        segment = corr[min_lag:max_lag]
        peak_idx = int(np.argmax(segment)) + min_lag
        voicing_ratio = float(corr[peak_idx] / (corr[0] + 1e-12))
        pitch_hz = float(self.sample_rate / peak_idx)
        return pitch_hz, np.clip(voicing_ratio, 0.0, 1.0)

    def encode(self, audio):
        """
        Converts 1D audio array into an (N_frames, 12) matrix of base-6 integers.
        """
        num_frames = len(audio) // self.frame_len
        trimmed = audio[: num_frames * self.frame_len]

        # Filter full signal through the 10 analysis bandpass filters
        band_signals = []
        for b, a in self.filters:
            band_signals.append(lfilter(b, a, trimmed))

        message_symbols = np.zeros((num_frames, self.num_bands + 2), dtype=int)

        for f_idx in range(num_frames):
            start = f_idx * self.frame_len
            end = start + self.frame_len
            frame = trimmed[start:end]

            # Channels 0..9: RMS energy in each of the 10 frequency bands
            band_rms = np.zeros(self.num_bands)
            for b_idx in range(self.num_bands):
                seg = band_signals[b_idx][start:end]
                band_rms[b_idx] = np.sqrt(np.mean(seg ** 2) + 1e-12)

            q_bands = self._log_quantize(band_rms, min_val=0.001, max_val=0.35)
            for b_idx in range(self.num_bands):
                message_symbols[f_idx, b_idx] = q_bands[b_idx]

            # Channel 10: Voicing ratio; Channel 11: Pitch frequency
            pitch_hz, voicing = self._estimate_pitch_and_voicing(frame)
            message_symbols[f_idx, 10] = int(self._log_quantize(np.array([voicing]), 0.1, 0.9)[0])
            message_symbols[f_idx, 11] = int(self._log_quantize(np.array([pitch_hz]), 80.0, 320.0)[0])

        return message_symbols

    def decode(self, symbols):
        """
        Reconstructs speech waveform from an (N_frames, 12) matrix of base-6 integers.
        """
        num_frames = symbols.shape[0]
        total_samples = num_frames * self.frame_len
        excitation = np.zeros(total_samples)

        rng = np.random.default_rng(seed=42)
        phase_counter = 0.0

        # Build buzz (voiced pulse train) + hiss (unvoiced noise) excitation
        for f_idx in range(num_frames):
            start = f_idx * self.frame_len
            voicing = self._log_dequantize(np.array([symbols[f_idx, 10]]), 0.1, 0.9)[0]
            pitch_hz = self._log_dequantize(np.array([symbols[f_idx, 11]]), 80.0, 320.0)[0]
            period_samples = self.sample_rate / max(pitch_hz, 80.0)

            noise = rng.normal(0.0, 0.3, self.frame_len)
            pulses = np.zeros(self.frame_len)
            for n in range(self.frame_len):
                phase_counter += 1.0
                if phase_counter >= period_samples:
                    pulses[n] = 1.5
                    phase_counter -= period_samples

            mix = voicing * pulses + (1.0 - voicing) * noise
            excitation[start : start + self.frame_len] = mix

        # Modulate excitation through the 10 synthesis bandpass filters
        reconstructed = np.zeros(total_samples)
        for b_idx in range(self.num_bands):
            b, a = self.filters[b_idx]
            filtered_band = lfilter(b, a, excitation)

            # Apply frame-by-frame amplitude envelope
            for f_idx in range(num_frames):
                start = f_idx * self.frame_len
                end = start + self.frame_len
                target_rms = self._log_dequantize(np.array([symbols[f_idx, b_idx]]), 0.001, 0.35)[0]
                current_rms = np.sqrt(np.mean(filtered_band[start:end] ** 2) + 1e-12)
                gain = target_rms / current_rms
                reconstructed[start:end] += filtered_band[start:end] * gain

        # Normalize output safely to [-0.95, 0.95]
        peak = np.max(np.abs(reconstructed)) + 1e-12
        return (reconstructed / peak) * 0.95