"""Voice synthesis + WER tests."""

from __future__ import annotations

import pytest

from clonestudio.voice import (
    build_voice_profile,
    measure_utterance,
    phonemise,
    synthesise,
    transcribe_back,
    word_error_rate,
)
from conftest import EN_TEXT


def test_profile_f0_in_human_range():
    profile = build_voice_profile("amina", "Amina Raza")
    assert 90.0 <= profile.f0_hz <= 260.0
    # Deterministic: same subject, same f0.
    assert build_voice_profile("amina", "Amina Raza").f0_hz == profile.f0_hz


def test_reference_duration_bounds():
    with pytest.raises(ValueError):
        build_voice_profile("amina", "Amina Raza", reference_seconds=10.0)
    with pytest.raises(ValueError):
        build_voice_profile("amina", "Amina Raza", reference_seconds=600.0)


def test_synthesise_produces_16khz_audio():
    profile = build_voice_profile("amina", "Amina Raza")
    utt = synthesise(profile, EN_TEXT, "en", "calm")
    assert utt.samples.dtype.name == "float32"
    assert abs(utt.duration_s - len(utt.samples) / 16000) < 1e-6
    assert float(max(abs(utt.samples))) <= 0.9
    assert utt.duration_s > 1.6  # long enough to carry a 32-bit watermark


def test_styles_change_duration_and_pitch():
    profile = build_voice_profile("amina", "Amina Raza")
    calm = synthesise(profile, EN_TEXT, "en", "calm")
    fast = synthesise(profile, EN_TEXT, "en", "energetic")
    assert fast.duration_s < calm.duration_s
    assert calm.phoneme_timeline[0]["phoneme"] == "HH"


def test_unknown_language_and_style_rejected():
    profile = build_voice_profile("amina", "Amina Raza")
    with pytest.raises(ValueError):
        synthesise(profile, EN_TEXT, "fr", "calm")
    with pytest.raises(ValueError):
        synthesise(profile, EN_TEXT, "en", "shouty")


def test_wer_zero_on_covered_text():
    profile = build_voice_profile("amina", "Amina Raza")
    utt = synthesise(profile, EN_TEXT, "en", "calm")
    assert utt.unknown_words == []
    assert transcribe_back(utt) == utt.words
    assert word_error_rate(utt.words, transcribe_back(utt)) == 0.0


def test_unknown_words_flagged_and_counted():
    profile = build_voice_profile("amina", "Amina Raza")
    utt = synthesise(profile, "Hello zqxjkv everyone welcome to my studio today we will show you how a digital twin works with consent", "en", "calm")
    assert "zqxjkv" in utt.unknown_words
    assert word_error_rate(utt.words, transcribe_back(utt)) > 0.0


def test_word_error_rate_levenshtein():
    assert word_error_rate(["a", "b", "c"], ["a", "b", "c"]) == 0.0
    assert word_error_rate(["a", "b", "c"], ["a", "x", "c"]) == pytest.approx(1 / 3)
    assert word_error_rate(["a", "b"], ["a", "b", "c"]) == 0.5


def test_measure_utterance_passes_gates():
    profile = build_voice_profile("amina", "Amina Raza")
    utt = synthesise(profile, EN_TEXT, "en", "calm")
    m = measure_utterance(profile, utt)
    assert m["speaker_similarity"] >= 0.75
    assert m["speaker_similarity_pass"] is True
    assert m["wer"] == 0.0
    assert m["wer_pass"] is True


def test_spanish_phonemise_covered():
    words, unknown = phonemise(
        "Hola a todos, bienvenidos a mi estudio", "es")
    assert unknown == []
    assert words[0][1] == ["O", "L", "A"]
