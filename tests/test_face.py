"""Talking-head animation tests."""

from __future__ import annotations

import numpy as np

from clonestudio.face import (
    animate,
    build_face_profile,
    frames_to_svg,
    measure_animation,
    viseme_openness,
)
from clonestudio.voice import build_voice_profile, synthesise
from conftest import EN_TEXT


def _utterance():
    profile = build_voice_profile("amina", "Amina Raza")
    return synthesise(profile, EN_TEXT, "en", "calm")


def test_face_profile_is_deterministic_and_symmetric():
    a = build_face_profile("amina", "Amina Raza")
    b = build_face_profile("amina", "Amina Raza")
    assert a.landmarks == b.landmarks
    assert len(a.landmarks) == 20
    # Left/right eye landmarks mirror around x = 0.5.
    assert abs((a.landmarks[8][0] + a.landmarks[10][0]) / 2 - 0.5) < 0.05


def test_vowels_open_wider_than_bilabials():
    assert viseme_openness("AA") > viseme_openness("M")
    assert viseme_openness("M") < 0.1


def test_animate_frame_count_matches_duration():
    face = build_face_profile("amina", "Amina Raza")
    utt = _utterance()
    frames = animate(face, utt.phoneme_timeline, utt.samples, utt.duration_s)
    assert len(frames) == round(utt.duration_s * 25)
    assert frames[0].time_s == 0.0
    assert all(0.0 <= f.mouth_openness <= 1.0 for f in frames)


def test_animation_passes_blueprint_gates():
    face = build_face_profile("amina", "Amina Raza")
    utt = _utterance()
    frames = animate(face, utt.phoneme_timeline, utt.samples, utt.duration_s)
    m = measure_animation(face, frames, utt.samples)
    assert m["face_similarity"] >= 0.60
    assert m["face_similarity_pass"] is True
    assert m["lip_sync"] > 6.0
    assert m["lip_sync_pass"] is True
    assert m["mouth_envelope_correlation"] > 0.5


def test_blinks_happen_and_mouth_closes():
    face = build_face_profile("amina", "Amina Raza")
    utt = _utterance()
    frames = animate(face, utt.phoneme_timeline, utt.samples, utt.duration_s)
    assert any(f.blink for f in frames)
    blink_frames = [f for f in frames if f.blink]
    assert all(f.mouth_openness <= 0.15 for f in blink_frames)


def test_svg_storyboard_labels_ai_generated():
    face = build_face_profile("amina", "Amina Raza")
    utt = _utterance()
    frames = animate(face, utt.phoneme_timeline, utt.samples, utt.duration_s)
    svg = frames_to_svg(face, frames)
    assert svg.startswith("<svg")
    assert "AI-generated" in svg
    assert svg.count("<ellipse") >= 2
