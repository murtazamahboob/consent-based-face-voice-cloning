"""Provenance: C2PA-style signed manifest + public verification.

Every generation writes a manifest (JSON) that binds the output file to
its consent record: content SHA-256, consent id, subject, generator,
style, language, watermark payload, the visible "AI-generated" label, and
an HMAC signature from the ledger's signing key. Anyone can verify a file
with ``verify_output`` — it checks the signature, re-hashes the content,
re-detects the watermark in the audio, and checks the consent record is
still active. A revoked or expired consent makes previously generated
files fail verification, which is the point: revocation must be visible.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import date, datetime, timezone
from pathlib import Path

from . import watermark

AI_LABEL = "AI-generated"


def _canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_manifest(*, content_sha256: str, consent_id: str, subject_id: str,
                   generator: str, style: str, language: str,
                   watermark_payload_hex: str, signing_key: bytes,
                   created_at: str | None = None) -> dict:
    manifest = {
        "version": "c2pa-like/1.0",
        "content_sha256": content_sha256,
        "consent_record_id": consent_id,
        "subject_id": subject_id,
        "generator": generator,
        "style": style,
        "language": language,
        "watermark_payload_hex": watermark_payload_hex,
        "ai_label": AI_LABEL,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
    }
    sig = hmac.new(signing_key, _canonical(manifest), hashlib.sha256).hexdigest()
    manifest["signature"] = sig
    return manifest


def verify_manifest(manifest: dict, signing_key: bytes) -> bool:
    data = {k: v for k, v in manifest.items() if k != "signature"}
    expected = hmac.new(signing_key, _canonical(data), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, manifest.get("signature", ""))


def verify_output(*, wav_path: str | Path, manifest_path: str | Path,
                  signing_key: bytes, ledger, audio_samples=None) -> dict:
    """Full public verification of one generated file.

    ``ledger`` is a ConsentLedger (only its get/verify/is_active behaviour
    is used). ``audio_samples`` may be supplied to skip re-reading the WAV.
    """
    manifest = json.loads(Path(manifest_path).read_text())
    checks: dict[str, bool | str] = {}
    checks["manifest_signature"] = verify_manifest(manifest, signing_key)
    raw = Path(wav_path).read_bytes()
    checks["content_hash"] = content_hash(raw) == manifest.get("content_sha256")
    if audio_samples is None:
        import wave

        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
        audio_samples = np_from_int16(frames)
    detection = watermark.detect(audio_samples, manifest.get("consent_record_id", ""))
    checks["watermark"] = bool(detection["detected"])
    checks["watermark_bits_matched"] = detection["bits_matched"]
    record = ledger.get(manifest.get("subject_id", "")) if ledger else None
    if record is None:
        checks["consent"] = "no consent record"
    elif record.status == "revoked":
        checks["consent"] = f"revoked on {record.revoked_on}"
    elif date.today() > date.fromisoformat(record.expires_on):
        checks["consent"] = f"expired on {record.expires_on}"
    else:
        checks["consent"] = "active"
    ok = (
        checks["manifest_signature"] is True
        and checks["content_hash"] is True
        and checks["watermark"] is True
        and checks["consent"] == "active"
    )
    return {"valid": ok, "checks": checks, "manifest": manifest}


def np_from_int16(frames: bytes):
    import numpy as np

    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
