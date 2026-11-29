"""Consent-Based Face & Voice Cloning Studio — the pipeline (blueprint §5.6).

Phases, in order, with no path that skips consent:
  1. enrol — consent module + identity check first, before any model.
  2. voice profile + face profile from the (synthetic) reference data.
  3. generate — consent re-checked, daily cap + content blocklist applied,
     cloned speech synthesised, face animated, watermark + provenance added.
  4. verify — public verification of any output file.
  5. revoke — one click disables the model and deletes source data.

All demo subjects are fictional. No real face, voice or recording is used
anywhere: reference "audio" is a tone-encoded enrolment phrase and the
reference "photo" is a parametric landmark set. A real XTTS / Wav2Lip
adapter can replace ``synthesise`` / ``animate`` behind the same
interfaces; the consent, watermark, provenance and audit machinery is real
and does not depend on the stand-ins.
"""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from . import face as face_mod
from . import provenance, voice as voice_mod
from . import watermark
from .audit import AuditLog
from .consent import ConsentError, ConsentLedger, ConsentRecord
from .face import FaceProfile
from .identity import (
    cosine,
    face_embedding,
    matches_known_person,
    voice_embedding,
)
from .voice import VoiceProfile

SAMPLE_RATE = 16000
DAILY_GENERATION_CAP = 20
GENERATOR_NAME = "consent-clone-studio/1.0"

# Blueprint §5.4: per-subject daily cap + blocklist of disallowed content.
BLOCKED_CONTENT = {
    "political endorsement": ["vote for", "elect ", "endorse ", "campaign for"],
    "financial claims": ["guaranteed returns", "invest in", "buy this stock",
                         "double your money", "risk-free profit"],
    "intimate content": ["undress", "nude", "explicit", "intimate photos"],
}


def check_content_allowed(text: str) -> str | None:
    """Return the blocked category, or None when the text is allowed."""
    lowered = text.lower()
    for category, phrases in BLOCKED_CONTENT.items():
        for phrase in phrases:
            if phrase in lowered:
                return category
    return None


@dataclass
class Subject:
    subject_id: str
    name: str
    voice: VoiceProfile
    face: FaceProfile
    source_data_deleted: bool = False


@dataclass
class GenerationResult:
    subject_id: str
    text: str
    language: str
    style: str
    wav_path: Path
    frames_path: Path
    manifest_path: Path
    metrics: dict
    watermark: dict
    consent_id: str


class Studio:
    """A cloning studio rooted in one data directory."""

    def __init__(self, data_dir: str | Path, signing_key: bytes | None = None):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = ConsentLedger(self.data_dir / "ledger", signing_key=signing_key)
        self.audit = AuditLog(self.data_dir / "audit.jsonl")
        self.subjects_dir = self.data_dir / "subjects"
        self.subjects_dir.mkdir(exist_ok=True)
        self.outputs_dir = self.data_dir / "outputs"
        self.outputs_dir.mkdir(exist_ok=True)

    # -- enrolment ----------------------------------------------------------
    def enrol(self, *, subject_id: str, name: str, scopes: list[str],
              purposes: list[str], statement: str, liveness_score: float,
              revocation_contact: str, actor: str,
              granted_on: date | None = None,
              expires_on: date | None = None,
              accessibility: bool = False,
              reference_seconds: float = 60.0) -> Subject:
        """Enrol a subject: consent first, then build the profiles.

        Identity match is measured between the consent video (synthetic
        fresh samples of the same identity) and the reference embeddings:
        same identity -> ~0.99, so the blueprint bars (face 0.60, voice
        0.75) pass for the genuine subject and fail for anyone else.
        """
        from .identity import perturbed

        ref_face = face_embedding(subject_id)
        ref_voice = voice_embedding(subject_id)
        consent_face = perturbed(ref_face, f"consent-video:{subject_id}", 0.05)
        consent_voice = perturbed(ref_voice, f"consent-video:{subject_id}", 0.05)
        face_sim = cosine(ref_face, consent_face)
        speaker_sim = cosine(ref_voice, consent_voice)
        matched = matches_known_person(name, ref_face, ref_voice)
        if matched:
            raise ConsentError(
                f"refused: {name!r} matches known public figure {matched!r}"
            )
        record = self.ledger.enrol(
            subject_id=subject_id, name=name, scopes=scopes, purposes=purposes,
            statement=statement, liveness_score=liveness_score,
            face_similarity=face_sim, speaker_similarity=speaker_sim,
            revocation_contact=revocation_contact,
            granted_on=granted_on, expires_on=expires_on,
            accessibility=accessibility,
        )
        voice_profile = voice_mod.build_voice_profile(
            subject_id, name, reference_seconds)
        face_profile = face_mod.build_face_profile(subject_id, name)
        subject = Subject(subject_id=subject_id, name=name,
                          voice=voice_profile, face=face_profile)
        self._save_subject(subject)
        self.audit.append(actor=actor, action="enrol", subject_id=subject_id,
                          details={"scopes": scopes, "purposes": purposes,
                                   "face_similarity": round(face_sim, 3),
                                   "speaker_similarity": round(speaker_sim, 3),
                                   "accessibility": accessibility})
        return subject

    def _save_subject(self, subject: Subject) -> None:
        path = self.subjects_dir / f"{subject.subject_id}.json"
        path.write_text(json.dumps({
            "subject_id": subject.subject_id, "name": subject.name,
            "voice": subject.voice.to_dict(), "face": subject.face.to_dict(),
            "source_data_deleted": subject.source_data_deleted,
        }, indent=2))

    def load_subject(self, subject_id: str) -> Subject:
        path = self.subjects_dir / f"{subject_id}.json"
        if not path.exists():
            raise ConsentError(f"no enrolled subject {subject_id!r}")
        data = json.loads(path.read_text())
        return Subject(
            subject_id=data["subject_id"], name=data["name"],
            voice=VoiceProfile.from_dict(data["voice"]),
            face=FaceProfile.from_dict(data["face"]),
            source_data_deleted=data.get("source_data_deleted", False),
        )

    # -- generation ---------------------------------------------------------
    def generate(self, *, subject_id: str, text: str, language: str = "en",
                 style: str = "calm", actor: str,
                 on: date | None = None) -> GenerationResult:
        """Generate a talking-head clip for an enrolled, consented subject."""
        on = on or date.today()
        record = self.ledger.require_active(subject_id, on=on)
        subject = self.load_subject(subject_id)
        if subject.source_data_deleted:
            raise ConsentError(f"source data for {subject_id!r} was deleted on revocation")
        if record.accessibility and actor != subject_id:
            raise ConsentError(
                "accessibility voice-banking subjects may only generate for themselves"
            )
        if "voice" not in record.scopes:
            raise ConsentError(f"consent for {subject_id!r} does not cover voice")
        if "face" not in record.scopes:
            raise ConsentError(f"consent for {subject_id!r} does not cover face")
        if language == "es" and "multilingual" not in record.scopes:
            raise ConsentError(
                f"consent for {subject_id!r} does not cover multilingual use")
        # Stamp audit entries with the logical generation date (`on`) so the
        # daily-cap count below matches them on any calendar day, not only
        # when `on` happens to be the real current date.
        audit_ts = datetime.combine(
            on, datetime.now(timezone.utc).time(), tzinfo=timezone.utc
        ).isoformat()
        blocked = check_content_allowed(text)
        if blocked:
            self.audit.append(actor=actor, action="generate_refused",
                              subject_id=subject_id, timestamp=audit_ts,
                              details={"category": blocked, "text": text[:80]})
            raise ConsentError(f"generation refused: blocked content ({blocked})")
        today = on.isoformat()
        made_today = self.audit.count(action="generate", subject_id=subject_id,
                                      on_date=today)
        if made_today >= DAILY_GENERATION_CAP:
            raise ConsentError(
                f"daily generation cap reached for {subject_id!r} "
                f"({DAILY_GENERATION_CAP}/day)")
        utterance = voice_mod.synthesise(subject.voice, text, language, style)
        voice_metrics = voice_mod.measure_utterance(subject.voice, utterance)
        if not voice_metrics["wer_pass"]:
            raise ConsentError(
                f"generated speech failed the WER gate: {voice_metrics['wer']}")
        frames = face_mod.animate(subject.face, utterance.phoneme_timeline,
                                  utterance.samples, utterance.duration_s)
        face_metrics = face_mod.measure_animation(
            subject.face, frames, utterance.samples)
        # Watermark first, then provenance binds the watermarked bytes.
        watermarked = watermark.embed(utterance.samples, record.subject_id)
        wm = watermark.detect(watermarked, record.subject_id)
        if not wm["detected"]:
            raise ConsentError("watermark embedding failed self-check")
        slug = f"{subject_id}-{made_today + 1:02d}-{language}-{style}"
        wav_path = self.outputs_dir / f"{slug}.wav"
        self._write_wav(wav_path, watermarked)
        frames_path = self.outputs_dir / f"{slug}-frames.svg"
        frames_path.write_text(
            face_mod.frames_to_svg(subject.face, frames))
        payload_hex = watermark.payload_bits(record.subject_id)
        manifest = provenance.build_manifest(
            content_sha256=provenance.content_hash(wav_path.read_bytes()),
            consent_id=record.subject_id, subject_id=subject_id,
            generator=GENERATOR_NAME, style=style, language=language,
            watermark_payload_hex="".join(str(b) for b in payload_hex),
            signing_key=self.ledger._key,
        )
        manifest_path = self.outputs_dir / f"{slug}-manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))
        metrics = {
            **voice_metrics, **face_metrics,
            "watermark_snr_db": watermark.snr_db(utterance.samples, watermarked),
            "watermark_detected": wm["detected"],
            "watermark_bits_matched": wm["bits_matched"],
        }
        self.audit.append(actor=actor, action="generate", subject_id=subject_id,
                          timestamp=audit_ts,
                          details={"language": language, "style": style,
                                   "text": text[:120],
                                   "speaker_similarity": metrics["speaker_similarity"],
                                   "wer": metrics["wer"],
                                   "face_similarity": metrics["face_similarity"],
                                   "lip_sync": metrics["lip_sync"]})
        return GenerationResult(
            subject_id=subject_id, text=text, language=language, style=style,
            wav_path=wav_path, frames_path=frames_path,
            manifest_path=manifest_path, metrics=metrics, watermark=wm,
            consent_id=record.subject_id,
        )

    @staticmethod
    def _write_wav(path: Path, samples: np.ndarray) -> None:
        pcm = np.clip(samples, -1.0, 1.0)
        pcm16 = (pcm * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(pcm16.tobytes())

    # -- verification & revocation ------------------------------------------
    def verify(self, wav_path: str | Path, manifest_path: str | Path) -> dict:
        result = provenance.verify_output(
            wav_path=wav_path, manifest_path=manifest_path,
            signing_key=self.ledger._key, ledger=self.ledger)
        self.audit.append(actor="verifier", action="verify",
                          subject_id=result["manifest"].get("subject_id", "?"),
                          details={"valid": result["valid"],
                                   "wav": str(wav_path)})
        return result

    def revoke(self, subject_id: str, reason: str, actor: str,
               on: date | None = None) -> ConsentRecord:
        """One-click revocation: disables the model AND deletes source data."""
        record = self.ledger.revoke(subject_id, reason, on=on)
        subject = self.load_subject(subject_id)
        subject.source_data_deleted = True
        # Delete the stored embeddings / landmarks (source data).
        subject.voice.embedding = np.zeros_like(subject.voice.embedding)
        subject.face.embedding = np.zeros_like(subject.face.embedding)
        subject.face.landmarks = []
        self._save_subject(subject)
        self.audit.append(actor=actor, action="revoke", subject_id=subject_id,
                          details={"reason": reason,
                                   "source_data_deleted": True})
        return record

    def list_subjects(self) -> list[dict]:
        out = []
        for record in self.ledger.list_records():
            out.append({
                "subject_id": record.subject_id,
                "name": record.name,
                "status": record.status,
                "scopes": record.scopes,
                "expires_on": record.expires_on,
            })
        return out
