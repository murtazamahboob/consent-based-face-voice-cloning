"""Inaudible spread-spectrum audio watermark (blueprint §5.3, §5.4).

The payload is the first 32 bits of SHA-256(consent_record_id). Each bit is
spread over an 800-sample chunk of 16 kHz audio as +/- alpha * a fixed
pseudo-random +/-1 sequence, so the watermark energy is spread across the
whole chunk instead of sitting in one audible band. Detection correlates
each chunk with the same sequence and reads the sign — a correlation
detector, so the watermark survives the simulated AAC 128 kbps re-encode
(12-bit requantisation + a short moving-average low-pass + a little noise)
that the tests apply. Amplitude alpha = 0.008 against a ~0.3 RMS signal
keeps it inaudible (SNR ~31 dB).
"""

from __future__ import annotations

import hashlib

import numpy as np

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 800  # 50 ms per bit at 16 kHz
PAYLOAD_BITS = 32
ALPHA = 0.008


def payload_bits(consent_id: str) -> list[int]:
    """32-bit payload from a consent record id."""
    digest = hashlib.sha256(consent_id.encode("utf-8")).digest()
    value = int.from_bytes(digest[:4], "big")
    return [(value >> (PAYLOAD_BITS - 1 - i)) & 1 for i in range(PAYLOAD_BITS)]


def _pn_sequence(length: int) -> np.ndarray:
    rng = np.random.default_rng(20261121)  # fixed public sequence
    return rng.choice(np.array([-1.0, 1.0]), size=length)


def embed(samples: np.ndarray, consent_id: str) -> np.ndarray:
    """Return a watermarked copy of ``samples`` (float, any range)."""
    out = np.array(samples, dtype=np.float64).copy()
    bits = payload_bits(consent_id)
    pn = _pn_sequence(CHUNK_SAMPLES)
    needed = PAYLOAD_BITS * CHUNK_SAMPLES
    if len(out) < needed:
        raise ValueError(
            f"audio too short for a watermark: {len(out)} samples < {needed} needed"
        )
    for i, bit in enumerate(bits):
        sign = 1.0 if bit == 1 else -1.0
        start = i * CHUNK_SAMPLES
        out[start:start + CHUNK_SAMPLES] += sign * ALPHA * pn
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _high_pass(x: np.ndarray) -> np.ndarray:
    """Remove the low-frequency content (speech) from a chunk."""
    kernel = np.ones(9) / 9.0
    return x - np.convolve(x, kernel, mode="same")


def detect(samples: np.ndarray, consent_id: str) -> dict:
    """Detect the watermark for ``consent_id``; returns bits + match rate.

    Correlation is computed after a high-pass (subtract a 9-tap moving
    average) on both the audio chunk and the reference sequence: the
    generated speech is low-frequency (fundamental + 3 harmonics below
    ~1 kHz), so the high-pass removes it, while the white pseudo-random
    watermark keeps most of its energy. The high-passed watermark also
    survives the re-encode simulation (12-bit requantisation + light
    low-pass), which attenuates high frequencies but does not flip
    their sign.
    """
    bits = payload_bits(consent_id)
    pn = _pn_sequence(CHUNK_SAMPLES)
    hp_pn = _high_pass(pn)
    audio = np.asarray(samples, dtype=np.float64)
    if len(audio) < PAYLOAD_BITS * CHUNK_SAMPLES:
        return {"detected": False, "bits_matched": 0, "total_bits": PAYLOAD_BITS,
                "match_rate": 0.0, "reason": "audio too short"}
    matched = 0
    correlations: list[float] = []
    for i, bit in enumerate(bits):
        start = i * CHUNK_SAMPLES
        chunk = _high_pass(audio[start:start + CHUNK_SAMPLES])
        corr = float(np.dot(chunk, hp_pn) / len(hp_pn))
        correlations.append(round(corr, 5))
        detected_bit = 1 if corr > 0 else 0
        if detected_bit == bit:
            matched += 1
    match_rate = matched / PAYLOAD_BITS
    return {
        "detected": match_rate >= 0.9,
        "bits_matched": matched,
        "total_bits": PAYLOAD_BITS,
        "match_rate": round(match_rate, 3),
        "mean_abs_correlation": round(float(np.mean(np.abs(correlations))), 5),
    }


def simulate_reencode(samples: np.ndarray) -> np.ndarray:
    """Simulate an AAC 128 kbps re-encode: 12-bit quantise + light low-pass."""
    audio = np.asarray(samples, dtype=np.float64)
    quantised = np.round(audio * 2047) / 2047
    kernel = np.ones(3) / 3.0
    smoothed = np.convolve(quantised, kernel, mode="same")
    rng = np.random.default_rng(7)
    noisy = smoothed + rng.normal(0, 0.0005, size=len(smoothed))
    return np.clip(noisy, -1.0, 1.0).astype(np.float32)


def snr_db(original: np.ndarray, watermarked: np.ndarray) -> float:
    """Signal-to-noise ratio of the watermarking step, in dB."""
    sig = float(np.mean(np.asarray(original, dtype=float) ** 2))
    noise = float(np.mean((np.asarray(watermarked, dtype=float)
                           - np.asarray(original, dtype=float)) ** 2))
    if noise == 0.0:
        return float("inf")
    return round(10 * float(np.log10(sig / noise)), 1)
