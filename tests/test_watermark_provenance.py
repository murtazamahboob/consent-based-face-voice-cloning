"""Watermark + provenance + audit-log tests."""

from __future__ import annotations

import json

import numpy as np

from clonestudio import watermark
from clonestudio.audit import AuditLog
from clonestudio.provenance import (
    build_manifest,
    content_hash,
    verify_manifest,
    verify_output,
)
from clonestudio.voice import build_voice_profile, synthesise
from conftest import EN_TEXT, TEST_KEY


def _audio():
    profile = build_voice_profile("amina", "Amina Raza")
    utt = synthesise(profile, EN_TEXT, "en", "calm")
    return utt.samples


def test_payload_is_32_bits_deterministic():
    assert len(watermark.payload_bits("amina")) == 32
    assert watermark.payload_bits("amina") == watermark.payload_bits("amina")
    assert watermark.payload_bits("amina") != watermark.payload_bits("bilal")


def test_embed_detect_round_trip():
    audio = _audio()
    marked = watermark.embed(audio, "amina")
    result = watermark.detect(marked, "amina")
    assert result["detected"] is True
    assert result["bits_matched"] == 32
    # Wrong consent id must not verify.
    assert watermark.detect(marked, "bilal")["detected"] is False


def test_watermark_is_inaudible():
    audio = _audio()
    marked = watermark.embed(audio, "amina")
    assert watermark.snr_db(audio, marked) > 25.0
    assert float(np.max(np.abs(marked - audio))) < 0.02


def test_watermark_survives_simulated_reencode():
    audio = _audio()
    marked = watermark.embed(audio, "amina")
    reencoded = watermark.simulate_reencode(marked)
    result = watermark.detect(reencoded, "amina")
    assert result["detected"] is True
    assert result["bits_matched"] >= 29  # >= 90%


def test_short_audio_cannot_carry_watermark():
    with __import__("pytest").raises(ValueError):
        watermark.embed(np.zeros(100, dtype=np.float32), "amina")


def test_manifest_signature_and_tamper(studio):
    manifest = build_manifest(
        content_sha256="abc123", consent_id="amina", subject_id="amina",
        generator="consent-clone-studio/1.0", style="calm", language="en",
        watermark_payload_hex="0101", signing_key=TEST_KEY)
    assert manifest["ai_label"] == "AI-generated"
    assert verify_manifest(manifest, TEST_KEY) is True
    manifest["style"] = "energetic"
    assert verify_manifest(manifest, TEST_KEY) is False


def test_verify_output_end_to_end(studio, enrolled, tmp_path):
    from datetime import date

    result = studio.generate(subject_id="amina", text=EN_TEXT, language="en",
                             style="calm", actor="amina", on=date(2026, 11, 21))
    check = studio.verify(result.wav_path, result.manifest_path)
    assert check["valid"] is True
    assert check["checks"]["manifest_signature"] is True
    assert check["checks"]["content_hash"] is True
    assert check["checks"]["watermark"] is True
    assert check["checks"]["consent"] == "active"


def test_verify_output_fails_after_revocation(studio, enrolled):
    from datetime import date

    result = studio.generate(subject_id="amina", text=EN_TEXT, language="en",
                             style="calm", actor="amina", on=date(2026, 11, 21))
    studio.revoke("amina", "subject asked to stop", actor="amina",
                  on=date(2026, 11, 21))
    check = studio.verify(result.wav_path, result.manifest_path)
    assert check["valid"] is False
    assert "revoked" in str(check["checks"]["consent"])


def test_audit_hash_chain(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    log.append(actor="a", action="enrol", subject_id="amina")
    log.append(actor="a", action="generate", subject_id="amina")
    assert log.verify_chain() == {"ok": True, "entries": 2}
    assert log.count(action="generate", subject_id="amina") == 1
    # Tamper with the stored file and the chain breaks.
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    entry = json.loads(lines[1])
    entry["action"] = "revoke"
    lines[1] = json.dumps(entry, sort_keys=True)
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n")
    assert AuditLog(tmp_path / "audit.jsonl").verify_chain()["ok"] is False
