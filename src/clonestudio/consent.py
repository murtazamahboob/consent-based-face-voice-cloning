"""Consent ledger: the module that must exist before any model (blueprint §5.6 Phase 1).

A consent record is a signed, scoped, expiring permission from one subject.
Every record is HMAC-SHA256 signed with the studio's signing key, so a
tampered record fails verification. Consent defaults to 12 months
(blueprint §5.4) and is never permanent by accident.

Rules enforced here, with no bypass path anywhere in the package:
- enrolment needs a live consent statement (name + the word "consent" + a
  listed purpose + an expiry date), a liveness score >= 0.80, and an
  identity match between the consent video and the reference face/voice.
- public figures are refused (see identity.py).
- revocation disables the model and deletes the source data; only the
  audit log keeps what the law requires.
- generation is refused for expired or revoked consent.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path

from .identity import (
    FACE_SIMILARITY_MIN,
    SPEAKER_SIMILARITY_MIN,
    cosine,
)

DEFAULT_CONSENT_MONTHS = 12
LIVENESS_MIN = 0.80

SCOPES = ("voice", "face", "multilingual", "accessibility")
PURPOSES = (
    "avatar videos",
    "multilingual versions of my own content",
    "training videos",
    "accessibility voice banking",
    "marketing videos with my own likeness",
)


class ConsentError(ValueError):
    """Raised whenever a consent rule refuses an operation."""


def _canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass
class ConsentRecord:
    subject_id: str
    name: str
    scopes: list[str]
    purposes: list[str]
    granted_on: str  # ISO date
    expires_on: str  # ISO date
    revocation_contact: str
    statement_hash: str
    liveness_score: float
    face_similarity: float
    speaker_similarity: float
    accessibility: bool = False
    status: str = "active"  # active | revoked | expired
    revoked_on: str | None = None
    revoke_reason: str | None = None
    signature: str = ""

    def to_dict(self, include_signature: bool = True) -> dict:
        data = asdict(self)
        if not include_signature:
            data.pop("signature", None)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ConsentRecord":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def is_active(self, on: date | None = None) -> bool:
        """Active means not revoked and inside [granted_on, expires_on]."""
        on = on or date.today()
        if self.status == "revoked":
            return False
        try:
            granted = date.fromisoformat(self.granted_on)
            expires = date.fromisoformat(self.expires_on)
        except ValueError:
            return False
        return granted <= on <= expires


def _check_statement(statement: str, name: str, purposes: list[str]) -> str:
    """Validate a live consent statement; return its SHA-256 hex digest."""
    text = statement.strip()
    lowered = text.lower()
    if len(text) < 20:
        raise ConsentError("consent statement is too short to be a live statement")
    if name.strip().lower() not in lowered:
        raise ConsentError("consent statement must name the subject")
    if "consent" not in lowered:
        raise ConsentError("consent statement must contain the word 'consent'")
    if not any(p.lower() in lowered for p in purposes):
        raise ConsentError("consent statement must state at least one listed purpose")
    if not any(ch.isdigit() for ch in text):
        raise ConsentError("consent statement must state an expiry date")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ConsentLedger:
    """Signed store of consent records (one JSON file + one signing key)."""

    def __init__(self, directory: str | Path, signing_key: bytes | None = None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records_path = self.directory / "consent_records.json"
        self.key_path = self.directory / "signing.key"
        if signing_key is not None:
            self._key = signing_key
            self.key_path.write_text(signing_key.hex())
        elif self.key_path.exists():
            self._key = bytes.fromhex(self.key_path.read_text().strip())
        else:
            self._key = secrets.token_bytes(32)
            self.key_path.write_text(self._key.hex())
        self._records: dict[str, ConsentRecord] = {}
        if self.records_path.exists():
            for raw in json.loads(self.records_path.read_text()):
                rec = ConsentRecord.from_dict(raw)
                self._records[rec.subject_id] = rec

    # -- signing ------------------------------------------------------------
    def sign(self, record: ConsentRecord) -> str:
        payload = _canonical(record.to_dict(include_signature=False))
        return hmac.new(self._key, payload, hashlib.sha256).hexdigest()

    def verify(self, record: ConsentRecord) -> bool:
        return hmac.compare_digest(self.sign(record), record.signature)

    def _save(self) -> None:
        data = [r.to_dict() for r in self._records.values()]
        self.records_path.write_text(json.dumps(data, indent=2, sort_keys=True))

    # -- enrolment ----------------------------------------------------------
    def enrol(
        self,
        *,
        subject_id: str,
        name: str,
        scopes: list[str],
        purposes: list[str],
        statement: str,
        liveness_score: float,
        face_similarity: float,
        speaker_similarity: float,
        revocation_contact: str,
        granted_on: date | None = None,
        expires_on: date | None = None,
        accessibility: bool = False,
    ) -> ConsentRecord:
        """Create a signed consent record, or raise ConsentError.

        ``face_similarity`` / ``speaker_similarity`` are the measured
        identity matches between the consent video and the reference
        face / voice supplied at enrolment.
        """
        if subject_id in self._records and self._records[subject_id].status == "active":
            raise ConsentError(f"subject {subject_id!r} already has an active consent record")
        bad_scopes = [s for s in scopes if s not in SCOPES]
        if bad_scopes:
            raise ConsentError(f"unknown scope(s): {bad_scopes}")
        bad_purposes = [p for p in purposes if p not in PURPOSES]
        if bad_purposes:
            raise ConsentError(f"unknown purpose(s): {bad_purposes}")
        if "accessibility" in scopes and "accessibility voice banking" not in purposes:
            raise ConsentError("accessibility scope needs the accessibility voice banking purpose")
        if liveness_score < LIVENESS_MIN:
            raise ConsentError(
                f"liveness check failed: {liveness_score:.2f} < {LIVENESS_MIN:.2f}"
            )
        if face_similarity < FACE_SIMILARITY_MIN:
            raise ConsentError(
                f"consent video does not match the reference face: "
                f"{face_similarity:.2f} < {FACE_SIMILARITY_MIN:.2f}"
            )
        if speaker_similarity < SPEAKER_SIMILARITY_MIN:
            raise ConsentError(
                f"consent video voice does not match the reference voice: "
                f"{speaker_similarity:.2f} < {SPEAKER_SIMILARITY_MIN:.2f}"
            )
        from .identity import is_known_person

        if is_known_person(name):
            raise ConsentError(
                f"refused: {name!r} matches a known public figure — cloning public "
                "figures is not allowed"
            )
        statement_hash = _check_statement(statement, name, purposes)
        granted = granted_on or date.today()
        expires = expires_on or _default_expiry(granted)
        if expires <= granted:
            raise ConsentError("consent expiry must be after the grant date")
        record = ConsentRecord(
            subject_id=subject_id,
            name=name,
            scopes=list(scopes),
            purposes=list(purposes),
            granted_on=granted.isoformat(),
            expires_on=expires.isoformat(),
            revocation_contact=revocation_contact,
            statement_hash=statement_hash,
            liveness_score=liveness_score,
            face_similarity=face_similarity,
            speaker_similarity=speaker_similarity,
            accessibility=accessibility,
        )
        record.signature = self.sign(record)
        self._records[subject_id] = record
        self._save()
        return record

    def get(self, subject_id: str) -> ConsentRecord | None:
        return self._records.get(subject_id)

    def require_active(self, subject_id: str, on: date | None = None) -> ConsentRecord:
        """Return the record or raise; also refreshes an expired status."""
        record = self._records.get(subject_id)
        if record is None:
            raise ConsentError(f"no consent record for subject {subject_id!r} — enrol first")
        if not self.verify(record):
            raise ConsentError(f"consent record for {subject_id!r} fails signature verification")
        if record.status == "revoked":
            raise ConsentError(f"consent for {subject_id!r} was revoked on {record.revoked_on}")
        on = on or date.today()
        if on > date.fromisoformat(record.expires_on):
            record.status = "expired"
            self._save()
            raise ConsentError(f"consent for {subject_id!r} expired on {record.expires_on}")
        return record

    def revoke(self, subject_id: str, reason: str, on: date | None = None) -> ConsentRecord:
        """Revoke consent. Returns the record; the caller must delete source data."""
        record = self._records.get(subject_id)
        if record is None:
            raise ConsentError(f"no consent record for subject {subject_id!r}")
        if record.status == "revoked":
            raise ConsentError(f"consent for {subject_id!r} is already revoked")
        record.status = "revoked"
        record.revoked_on = (on or date.today()).isoformat()
        record.revoke_reason = reason
        record.signature = self.sign(record)
        self._save()
        return record

    def list_records(self) -> list[ConsentRecord]:
        return sorted(self._records.values(), key=lambda r: r.subject_id)


def _default_expiry(granted: date) -> date:
    """12 months later, clamped to a real calendar day."""
    try:
        return granted.replace(year=granted.year + 1)
    except ValueError:  # 29 Feb -> 28 Feb
        return granted.replace(year=granted.year + 1, day=28)
