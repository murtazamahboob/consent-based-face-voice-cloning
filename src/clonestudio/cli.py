"""CLI for the Consent-Based Face & Voice Cloning Studio.

    clonestudio enrol --subject amina --name "Amina Raza" \
        --scopes voice face --purposes "avatar videos" \
        --statement "I, Amina Raza, consent to creating a digital voice and \
            face model for avatar videos, until 2027-11-21" \
        --liveness 0.95 --contact amina@example.com
    clonestudio generate --subject amina --text "Hello, welcome to my studio." \
        --style calm --actor amina
    clonestudio verify --wav outputs/amina-01-en-calm.wav \
        --manifest outputs/amina-01-en-calm-manifest.json
    clonestudio revoke --subject amina --reason "subject asked to stop"
    clonestudio list
    clonestudio demo
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .consent import ConsentError
from .studio import Studio


def _studio(data_dir: str) -> Studio:
    return Studio(data_dir)


def _parse_date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="clonestudio",
        description="Consent-first digital-twin studio (voice + talking head).")
    parser.add_argument("--data", default="data",
                        help="studio data directory (default: data)")
    sub = parser.add_subparsers(dest="command", required=True)

    enrol = sub.add_parser("enrol", help="enrol a subject with signed consent")
    enrol.add_argument("--subject", required=True)
    enrol.add_argument("--name", required=True)
    enrol.add_argument("--scopes", nargs="+", default=["voice", "face"])
    enrol.add_argument("--purposes", nargs="+", default=["avatar videos"])
    enrol.add_argument("--statement", required=True,
                       help="live consent statement (name + 'consent' + purpose + expiry date)")
    enrol.add_argument("--liveness", type=float, default=0.95)
    enrol.add_argument("--contact", required=True, help="revocation contact")
    enrol.add_argument("--actor", default="studio-admin")
    enrol.add_argument("--granted", default=None, help="YYYY-MM-DD")
    enrol.add_argument("--expires", default=None, help="YYYY-MM-DD")
    enrol.add_argument("--accessibility", action="store_true")
    enrol.add_argument("--reference-seconds", type=float, default=60.0)

    gen = sub.add_parser("generate", help="generate a talking-head clip")
    gen.add_argument("--subject", required=True)
    gen.add_argument("--text", required=True)
    gen.add_argument("--language", default="en", choices=["en", "es"])
    gen.add_argument("--style", default="calm",
                     choices=["calm", "energetic", "storytelling"])
    gen.add_argument("--actor", required=True)
    gen.add_argument("--on", default=None, help="YYYY-MM-DD (default: today)")

    verify = sub.add_parser("verify", help="publicly verify a generated file")
    verify.add_argument("--wav", required=True)
    verify.add_argument("--manifest", required=True)

    revoke = sub.add_parser("revoke", help="revoke consent and delete source data")
    revoke.add_argument("--subject", required=True)
    revoke.add_argument("--reason", required=True)
    revoke.add_argument("--actor", default="studio-admin")
    revoke.add_argument("--on", default=None, help="YYYY-MM-DD")

    sub.add_parser("list", help="list subjects and consent status")
    sub.add_parser("demo", help="run the bundled end-to-end demo")
    sub.add_parser("benchmark", help="run the quality-gate benchmark")

    args = parser.parse_args(argv)
    studio = _studio(args.data)
    try:
        if args.command == "enrol":
            subject = studio.enrol(
                subject_id=args.subject, name=args.name, scopes=args.scopes,
                purposes=args.purposes, statement=args.statement,
                liveness_score=args.liveness, revocation_contact=args.contact,
                actor=args.actor, granted_on=_parse_date(args.granted),
                expires_on=_parse_date(args.expires),
                accessibility=args.accessibility,
                reference_seconds=args.reference_seconds)
            print(f"enrolled {subject.name} ({subject.subject_id})")
            print(f"  voice f0 {subject.voice.f0_hz} Hz, "
                  f"reference {subject.voice.reference_duration_s:.0f} s")
            print(f"  consent expires "
                  f"{studio.ledger.get(subject.subject_id).expires_on}")
            return 0
        if args.command == "generate":
            result = studio.generate(
                subject_id=args.subject, text=args.text,
                language=args.language, style=args.style, actor=args.actor,
                on=_parse_date(args.on))
            m = result.metrics
            print(f"generated {result.wav_path}")
            print(f"  speaker similarity {m['speaker_similarity']} "
                  f"(>= 0.75: {'pass' if m['speaker_similarity_pass'] else 'FAIL'})")
            print(f"  WER {m['wer']} (< 0.05: {'pass' if m['wer_pass'] else 'FAIL'})")
            print(f"  face similarity {m['face_similarity']} "
                  f"(>= 0.60: {'pass' if m['face_similarity_pass'] else 'FAIL'})")
            print(f"  lip-sync {m['lip_sync']} "
                  f"(> 6: {'pass' if m['lip_sync_pass'] else 'FAIL'})")
            print(f"  watermark {m['watermark_bits_matched']}/32 bits, "
                  f"SNR {m['watermark_snr_db']} dB")
            print(f"  manifest {result.manifest_path}")
            return 0
        if args.command == "verify":
            result = studio.verify(args.wav, args.manifest)
            print(f"valid: {result['valid']}")
            for key, value in result["checks"].items():
                print(f"  {key}: {value}")
            return 0 if result["valid"] else 1
        if args.command == "revoke":
            record = studio.revoke(args.subject, args.reason, args.actor,
                                   on=_parse_date(args.on))
            print(f"revoked consent for {record.name} ({record.subject_id})")
            print("  source data deleted; the model is disabled.")
            return 0
        if args.command == "list":
            for row in studio.list_subjects():
                print(f"{row['subject_id']:12} {row['name']:20} "
                      f"{row['status']:8} expires {row['expires_on']} "
                      f"scopes={','.join(row['scopes'])}")
            return 0
        if args.command == "demo":
            from .demo import run_demo

            return run_demo(studio)
        if args.command == "benchmark":
            from .demo import run_benchmark

            return run_benchmark(studio)
    except ConsentError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
