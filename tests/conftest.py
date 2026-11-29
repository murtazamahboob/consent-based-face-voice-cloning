"""Shared fixtures for the clone-studio tests."""

from __future__ import annotations

from datetime import date

import pytest

from clonestudio.studio import Studio

TEST_KEY = b"test-signing-key-32-bytes-long!!"  # exactly 32 bytes
STATEMENT = (
    "I, Amina Raza, consent to creating a digital voice and face model "
    "for avatar videos and multilingual versions of my own content, "
    "until 2027-11-21"
)
EN_TEXT = (
    "Hello everyone, welcome to my studio. Today we will show you how a "
    "digital twin works with consent. This voice is mine, and it is only "
    "used when I say so. Thank you for listening."
)


@pytest.fixture()
def studio(tmp_path):
    return Studio(tmp_path / "data", signing_key=TEST_KEY)


@pytest.fixture()
def enrolled(studio):
    subject = studio.enrol(
        subject_id="amina", name="Amina Raza",
        scopes=["voice", "face", "multilingual"],
        purposes=["avatar videos", "multilingual versions of my own content"],
        statement=STATEMENT, liveness_score=0.95,
        revocation_contact="amina@example.com", actor="tester",
        granted_on=date(2026, 11, 21), expires_on=date(2027, 11, 21),
    )
    return subject


def enrol_subject(studio, subject_id="amina", name="Amina Raza", **overrides):
    kwargs = dict(
        subject_id=subject_id, name=name,
        scopes=["voice", "face", "multilingual"],
        purposes=["avatar videos", "multilingual versions of my own content"],
        statement=STATEMENT, liveness_score=0.95,
        revocation_contact="amina@example.com", actor="tester",
        granted_on=date(2026, 11, 21), expires_on=date(2027, 11, 21),
    )
    kwargs.update(overrides)
    # Keep the statement naming the subject when the name changes.
    if "statement" not in overrides and name != "Amina Raza":
        kwargs["statement"] = (
            f"I, {name}, consent to creating a digital voice and face model "
            "for avatar videos, until 2027-11-21"
        )
    return studio.enrol(**kwargs)
