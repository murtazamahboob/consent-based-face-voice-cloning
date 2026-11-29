"""Studio pipeline tests: caps, blocklist, accessibility, outputs."""

from __future__ import annotations

from datetime import date

import pytest

from clonestudio.consent import ConsentError
from conftest import EN_TEXT, enrol_subject

ES_TEXT = (
    "Hola a todos, bienvenidos a mi estudio. Hoy vamos a mostrar como "
    "funciona un gemelo digital. Esta voz es mia y solo se usa cuando yo digo."
)


def test_generate_writes_wav_frames_manifest(studio, enrolled):
    result = studio.generate(subject_id="amina", text=EN_TEXT, language="en",
                             style="calm", actor="amina", on=date(2026, 11, 21))
    assert result.wav_path.exists()
    assert result.frames_path.exists()
    assert result.manifest_path.exists()
    assert result.frames_path.read_text().startswith("<svg")
    assert "AI-generated" in result.frames_path.read_text()
    m = result.metrics
    assert m["speaker_similarity_pass"] and m["wer_pass"]
    assert m["face_similarity_pass"] and m["lip_sync_pass"]
    assert m["watermark_detected"] is True
    assert m["watermark_bits_matched"] == 32


def test_multilingual_twin_same_voice(studio, enrolled):
    en = studio.generate(subject_id="amina", text=EN_TEXT, language="en",
                         style="calm", actor="amina", on=date(2026, 11, 21))
    es = studio.generate(subject_id="amina", text=ES_TEXT, language="es",
                         style="energetic", actor="amina", on=date(2026, 11, 21))
    assert es.metrics["wer"] == 0.0
    assert es.metrics["speaker_similarity"] >= 0.75
    assert es.wav_path.name != en.wav_path.name


def test_blocked_content_refused_and_logged(studio, enrolled):
    with pytest.raises(ConsentError, match="political endorsement"):
        studio.generate(subject_id="amina",
                        text="Hello everyone, welcome to my studio. Please vote for "
                        "our candidate in the election today, thank you for listening "
                        "to my voice and my words about the future.",
                        actor="amina", on=date(2026, 11, 21))
    with pytest.raises(ConsentError, match="financial claims"):
        studio.generate(subject_id="amina",
                        text="Hello everyone, welcome to my studio. Invest in this "
                        "opportunity for guaranteed returns and double your money "
                        "today, thank you for listening to my voice.",
                        actor="amina", on=date(2026, 11, 21))
    assert studio.audit.count(action="generate_refused", subject_id="amina") == 2


def test_daily_cap_enforced(studio, enrolled, monkeypatch):
    import clonestudio.studio as studio_mod

    monkeypatch.setattr(studio_mod, "DAILY_GENERATION_CAP", 2)
    for _ in range(2):
        studio.generate(subject_id="amina", text=EN_TEXT, language="en",
                        style="calm", actor="amina", on=date(2026, 11, 21))
    with pytest.raises(ConsentError, match="daily generation cap"):
        studio.generate(subject_id="amina", text=EN_TEXT, language="en",
                        style="calm", actor="amina", on=date(2026, 11, 21))


def test_accessibility_subject_only_generates_for_self(studio):
    enrol_subject(
        studio, subject_id="sara", name="Sara Malik",
        scopes=["voice", "face", "accessibility"],
        purposes=["accessibility voice banking"],
        statement="I, Sara Malik, consent to creating a digital voice and face model "
                  "for accessibility voice banking, until 2027-11-21",
        accessibility=True)
    with pytest.raises(ConsentError, match="only generate for themselves"):
        studio.generate(subject_id="sara", text=EN_TEXT, language="en",
                        style="calm", actor="studio-admin", on=date(2026, 11, 21))
    result = studio.generate(subject_id="sara", text=EN_TEXT, language="en",
                             style="calm", actor="sara", on=date(2026, 11, 21))
    assert result.metrics["wer"] == 0.0


def test_generation_is_deterministic(studio, enrolled):
    a = studio.generate(subject_id="amina", text=EN_TEXT, language="en",
                        style="calm", actor="amina", on=date(2026, 11, 21))
    b = studio.generate(subject_id="amina", text=EN_TEXT, language="en",
                        style="calm", actor="amina", on=date(2026, 11, 21))
    assert a.wav_path.read_bytes() == b.wav_path.read_bytes()  # deterministic output
    assert a.wav_path != b.wav_path  # but written to different files
    assert a.metrics == b.metrics  # identical quality numbers


def test_list_subjects(studio, enrolled):
    rows = studio.list_subjects()
    assert len(rows) == 1
    assert rows[0]["subject_id"] == "amina"
    assert rows[0]["status"] == "active"
