"""Identity embedding tests."""

from __future__ import annotations

import numpy as np

from clonestudio.identity import (
    cosine,
    face_embedding,
    is_known_person,
    matches_known_person,
    perturbed,
    voice_embedding,
)


def test_same_seed_same_embedding():
    a = face_embedding("amina")
    b = face_embedding("amina")
    assert cosine(a, b) == 1.0
    assert cosine(voice_embedding("amina"), voice_embedding("amina")) == 1.0


def test_different_people_are_near_orthogonal():
    a = face_embedding("amina")
    b = face_embedding("bilal")
    assert abs(cosine(a, b)) < 0.35
    assert abs(cosine(voice_embedding("amina"), voice_embedding("bilal"))) < 0.35


def test_embeddings_are_unit_vectors():
    assert abs(float(np.linalg.norm(face_embedding("amina"))) - 1.0) < 1e-9
    assert abs(float(np.linalg.norm(voice_embedding("amina"))) - 1.0) < 1e-9


def test_small_perturbation_stays_same_identity():
    base = voice_embedding("amina")
    fresh = perturbed(base, "consent-video:amina", 0.05)
    assert cosine(base, fresh) > 0.99
    assert cosine(base, perturbed(base, "other-person", 0.05)) > 0.99


def test_known_person_name_blocklist():
    assert is_known_person("Taylor Swift") is True
    assert is_known_person("  taylor   swift ") is True
    assert is_known_person("Amina Raza") is False


def test_known_person_embedding_match():
    face = face_embedding("known:taylor swift")
    voice = voice_embedding("known:taylor swift")
    assert matches_known_person("Somebody Else", face, voice) == "taylor swift"
    assert matches_known_person(
        "Amina Raza", face_embedding("amina"), voice_embedding("amina")) is None
