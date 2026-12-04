# SIGSALY Secure Speech Prototype

A Python simulation of **SIGSALY** (Project X), the World War II Bell Labs secure speech system developed with contributions from Harry Nyquist, Alan Turing, and Claude Shannon. This project models the end-to-end signal processing and cryptographic pipeline—combining a 12-channel vocoder, 6-level logarithmic Pulse-Code Modulation (PCM), and a Modulo-6 One-Time Pad (OTP)—and evaluates both speech reconstruction quality and information-theoretic perfect secrecy.

## System Architecture

SIGSALY bridged analog voice transmission and Shannon's information-theoretic secrecy through five stages modeled in this repository:

1. **12-Channel Vocoder Analysis (`src/vocoder.py`):** Slices speech into 20 ms frames (50 Hz frame rate), passes the signal through 10 logarithmically spaced Butterworth bandpass filters (250 Hz to 2950 Hz), and extracts fundamental pitch ($f_0$) and voiced/unvoiced energy ratios.
2. **6-Level Logarithmic PCM (`src/vocoder.py`):** Applies $\mu$-law companding to map continuous spectral amplitudes, voicing, and pitch into base-6 symbols $\{0, 1, 2, 3, 4, 5\}$.
3. **Modulo-6 One-Time Pad (`src/crypto.py`):** Generates a cryptographically secure random keystream $K \in \{0..5\}^{N \times 12}$ (simulating SIGSALY's quantized thermal-noise vinyl records) and computes ciphertext $C_i = (M_i + K_i) \pmod 6$.
4. **Decryption (`src/crypto.py`):** Recovers exact base-6 vocoder symbols at the receiver via $\hat{M}_i = (C_i - K_i) \pmod 6$.
5. **Vocoder Synthesis (`src/vocoder.py`):** Reconstructs speech by driving the 10 synthesis bandpass filters with a mixed periodic pulse train (voiced) and Gaussian noise (unvoiced) excitation shaped by the decrypted amplitude envelopes.

## Information-Theoretic Verification

To demonstrate Shannon's condition for perfect secrecy ($\Pr(M = m \mid C = c) = \Pr(M = m)$), `src/metrics.py` computes:

- **Shannon Entropy $H(M)$ vs. $H(C)$:** Shows structured plaintext entropy rising to the theoretical base-6 maximum $\log_2(6) \approx 2.5850$ bits/symbol in the ciphertext.
- **Mutual Information $I(M; C)$:** Evaluates $I(M; C) = H(M) + H(C) - H(M, C)$, collapsing to $\approx 0$ bits and confirming statistical independence between speech symbols and intercepted ciphertext.
- **KL Divergence $D_{\text{KL}}(P_C \,\Vert{}\, U_6)$:** Measures deviation of the empirical ciphertext distribution from a uniform distribution over $\{0..5\}$.
- **Reconstruction Metrics:** Evaluates symbol recovery accuracy (%) and Log-Spectral Distance (LSD in dB) between original and vocoder-synthesized speech.

## Outputs

- **Console Report:** Prints frame counts, $H(M)$, $H(C)$, $I(M; C)$, $D_{\text{KL}}$, symbol recovery accuracy, and Log-Spectral Distance.
- **`results/reconstructed.wav`:** Audio file containing the decrypted vocoder speech.
- **`results/sigsaly_analysis.png`:** Four-panel diagnostic figure showing time-domain waveform reconstruction, the intercepted base-6 ciphertext matrix, marginal symbol distributions, and the conditional probability matrix $P(C = c \mid M = m)$.

![SIGSALY Prototype Analysis](results/sigsaly_analysis.png)

## Project Structure

```text
sigsaly-sim/
├── data/
│   └── clean_speech.wav         # Input speech sample (auto-generated if absent)
├── results/
│   ├── sigsaly_analysis.png     # Waveform, ciphertext heatmap, and distribution plots
│   └── reconstructed.wav        # Decrypted vocoder speech output
├── src/
│   ├── vocoder.py               # 12-channel vocoder and 6-level logarithmic quantizer
│   ├── crypto.py                # Modulo-6 One-Time Pad key generation, encryption, and decryption
│   ├── metrics.py               # Entropy, mutual information, KL divergence, and LSD metrics
│   └── main.py                  # Experiment runner, formant speech synthesizer, and plotter
├── requirements.txt             # numpy, scipy, matplotlib
└── README.md