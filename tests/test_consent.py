"""Consent ledger tests: enrolment gates, signing, expiry, revocation."""

from __future__ import annotations

from datetime import date

import pytest

from clonestudio.consent import ConsentError
from conftest import STATEMENT, enrol_subject


def test_enrol_creates_signed_active_record(studio):
    subject = enrol_subject(studio)
    record = studio.ledger.get("amina")
    assert record is not None
    assert record.status == "active"
    assert record.expires_on == "2027-11-21"  # 12-month default respected
    assert studio.ledger.verify(record) is True
    assert subject.name == "Amina Raza"


def test_enrol_default_expiry_is_twelve_months(studio):
    enrol_subject(studio, granted_on=date(2026, 11, 21), expires_on=None)
    assert studio.ledger.get("amina").expires_on == "2027-11-21"


def test_statement_must_name_subject_and_state_purpose(studio):
    with pytest.raises(ConsentError):
        enrol_subject(studio, statement="I consent to everything until 2027-11-21")
    with pytest.raises(ConsentError):
        enrol_subject(
            studio,
            statement="I, Amina Raza, agree to a voice model until 2027-11-21",
        )


def test_liveness_below_threshold_refused(studio):
    with pytest.raises(ConsentError, match="liveness"):
        enrol_subject(studio, liveness_score=0.5)


def test_public_figure_refused(studio):
    with pytest.raises(ConsentError, match="public figure"):
        enrol_subject(studio, subject_id="taylor", name="Taylor Swift")


def test_unknown_scope_or_purpose_refused(studio):
    with pytest.raises(ConsentError):
        enrol_subject(studio, scopes=["voice", "teleportation"])
    with pytest.raises(ConsentError):
        enrol_subject(studio, purposes=["world domination"])


def test_tampered_record_fails_signature(studio, enrolled):
    record = studio.ledger.get("amina")
    record.scopes.append("accessibility")
    assert studio.ledger.verify(record) is False
    with pytest.raises(ConsentError, match="signature"):
        studio.ledger.require_active("amina")


def test_generate_without_consent_refused(studio):
    with pytest.raises(ConsentError, match="no consent"):
        studio.generate(subject_id="ghost", text="Hello everyone, welcome to my studio. "
                        "Today we will show you how a digital twin works with consent. "
                        "This voice is mine, and it is only used when I say so. "
                        "Thank you for listening.",
                        actor="amina", on=date(2026, 11, 21))


def test_expired_consent_refused_and_marked(studio, enrolled):
    with pytest.raises(ConsentError, match="expired"):
        studio.generate(subject_id="amina", text="Hello everyone, welcome to my studio. "
                        "Today we will show you how a digital twin works with consent. "
                        "This voice is mine, and it is only used when I say so. "
                        "Thank you for listening.",
                        actor="amina", on=date(2027, 11, 22))
    assert studio.ledger.get("amina").status == "expired"


def test_revoke_disables_and_deletes_source_data(studio, enrolled):
    studio.revoke("amina", "subject asked to stop", actor="amina",
                  on=date(2026, 11, 21))
    record = studio.ledger.get("amina")
    assert record.status == "revoked"
    assert record.revoked_on == "2026-11-21"
    subject = studio.load_subject("amina")
    assert subject.source_data_deleted is True
    assert subject.face.landmarks == []
    with pytest.raises(ConsentError, match="revoked"):
        studio.generate(subject_id="amina", text="Hello everyone, welcome to my studio. "
                        "Today we will show you how a digital twin works with consent. "
                        "This voice is mine, and it is only used when I say so. "
                        "Thank you for listening.",
                        actor="amina", on=date(2026, 11, 21))


def test_double_revoke_refused(studio, enrolled):
    studio.revoke("amina", "first", actor="amina", on=date(2026, 11, 21))
    with pytest.raises(ConsentError, match="already revoked"):
        studio.revoke("amina", "second", actor="amina", on=date(2026, 11, 21))


def test_multilingual_needs_multilingual_scope(studio):
    enrol_subject(studio, scopes=["voice", "face"])
    with pytest.raises(ConsentError, match="multilingual"):
        studio.generate(subject_id="amina", text="Hola a todos, bienvenidos a mi estudio. "
                        "Hoy vamos a mostrar como funciona un gemelo digital. "
                        "Esta voz es mia y solo se usa cuando yo digo.",
                        language="es", actor="amina", on=date(2026, 11, 21))
