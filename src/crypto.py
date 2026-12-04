import secrets
import numpy as np


class Modulo6OTP:
    """
    SIGSALY Modulo-6 One-Time Pad Engine:
    - Key K is drawn uniformly from {0, 1, 2, 3, 4, 5} using OS cryptographic randomness.
    - Encryption: C = (M + K) mod 6
    - Decryption: M_hat = (C - K) mod 6
    """

    def __init__(self, modulus=6):
        self.modulus = modulus

    def generate_key(self, shape):
        """Generates a fresh one-time pad of exact shape with uniform base-6 symbols."""
        rows, cols = shape
        key = np.zeros((rows, cols), dtype=int)
        for r in range(rows):
            for c in range(cols):
                key[r, c] = secrets.randbelow(self.modulus)
        return key

    def encrypt(self, plaintext_symbols, key):
        if plaintext_symbols.shape != key.shape:
            raise ValueError("Key shape must match plaintext symbol shape for a One-Time Pad.")
        return (plaintext_symbols + key) % self.modulus

    def decrypt(self, ciphertext_symbols, key):
        if ciphertext_symbols.shape != key.shape:
            raise ValueError("Key shape must match ciphertext symbol shape.")
        return (ciphertext_symbols - key) % self.modulus