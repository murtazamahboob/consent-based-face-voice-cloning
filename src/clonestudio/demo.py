"""Bundled end-to-end demo + quality-gate benchmark.

Demo subject "Amina Raza" is fictional. The demo enrols her with a signed
consent record, generates a calm English twin clip and an energetic
Spanish (multilingual) twin clip, verifies the first clip, and prints the
blueprint §5.4 quality gates. The benchmark re-runs the gates across
styles, languages and the watermark re-encode survival check.
"""

from __future__ import annotations

import json
from datetime import date

from . import watermark
from .studio import Studio

DEMO_SUBJECT = "amina"
DEMO_NAME = "Amina Raza"
DEMO_STATEMENT = (
    "I, Amina Raza, consent to creating a digital voice and face model "
    "for avatar videos and multilingual versions of my own content, "
    "until 2027-11-21"
)
EN_TEXT = (
    "Hello everyone, welcome to my studio. Today we will show you how a "
    "digital twin works with consent. This voice is mine, and it is only "
    "used when I say so. Thank you for listening."
)
ES_TEXT = (
    "Hola a todos, bienvenidos a mi estudio. Hoy vamos a mostrar como "
    "funciona un gemelo digital. Esta voz es mia y solo se usa cuando yo digo."
)


def _enrol(studio: Studio) -> None:
    if studio.ledger.get(DEMO_SUBJECT) is None:
        studio.enrol(
            subject_id=DEMO_SUBJECT, name=DEMO_NAME,
            scopes=["voice", "face", "multilingual"],
            purposes=["avatar videos", "multilingual versions of my own content"],
            statement=DEMO_STATEMENT, liveness_score=0.95,
            revocation_contact="amina@example.com", actor="demo",
            granted_on=date(2026, 11, 21), expires_on=date(2027, 11, 21),
        )


def run_demo(studio: Studio) -> int:
    _enrol(studio)
    print(f"subject: {DEMO_NAME} (fictional demo subject, consent on file)")
    print(f"consent: voice + face + multilingual, expires 2027-11-21")
    results = []
    for text, language, style in (
        (EN_TEXT, "en", "calm"),
        (ES_TEXT, "es", "energetic"),
    ):
        result = studio.generate(
            subject_id=DEMO_SUBJECT, text=text, language=language,
            style=style, actor=DEMO_SUBJECT, on=date(2026, 11, 21))
        results.append(result)
        m = result.metrics
        print(f"\n[{language}/{style}] {result.wav_path.name}")
        print(f"  duration {m['duration_s']} s, {m['frames']} frames, "
              f"{m['blinks']} blinks")
        print(f"  speaker similarity {m['speaker_similarity']} "
              f"(bar 0.75) — {'PASS' if m['speaker_similarity_pass'] else 'FAIL'}")
        print(f"  WER {m['wer']} (bar < 0.05) — "
              f"{'PASS' if m['wer_pass'] else 'FAIL'}")
        print(f"  face similarity {m['face_similarity']} (bar 0.60) — "
              f"{'PASS' if m['face_similarity_pass'] else 'FAIL'}")
        print(f"  lip-sync {m['lip_sync']} (bar > 6) — "
              f"{'PASS' if m['lip_sync_pass'] else 'FAIL'}")
        print(f"  watermark {m['watermark_bits_matched']}/32 bits, "
              f"SNR {m['watermark_snr_db']} dB")
    first = results[0]
    check = studio.verify(first.wav_path, first.manifest_path)
    print(f"\npublic verification of {first.wav_path.name}: "
          f"valid={check['valid']}")
    for key, value in check["checks"].items():
        print(f"  {key}: {value}")
    print("\nAll outputs carry the visible 'AI-generated' label, an inaudible "
          "watermark and a signed provenance manifest.")
    return 0


def run_benchmark(studio: Studio) -> int:
    """Quality gates across styles/languages + watermark re-encode survival."""
    _enrol(studio)
    rows = []
    ok = True
    for style in ("calm", "energetic", "storytelling"):
        for language, text in (("en", EN_TEXT), ("es", ES_TEXT)):
            result = studio.generate(
                subject_id=DEMO_SUBJECT, text=text, language=language,
                style=style, actor=DEMO_SUBJECT, on=date(2026, 11, 21))
            m = result.metrics
            passed = (m["speaker_similarity_pass"] and m["wer_pass"]
                      and m["face_similarity_pass"] and m["lip_sync_pass"]
                      and m["watermark_detected"])
            ok = ok and passed
            rows.append((language, style, m["speaker_similarity"], m["wer"],
                         m["face_similarity"], m["lip_sync"],
                         m["watermark_bits_matched"], passed))
    # Watermark survival through a simulated AAC 128 kbps re-encode.
    import numpy as np
    import wave

    sample = studio.generate(
        subject_id=DEMO_SUBJECT, text=EN_TEXT, language="en", style="calm",
        actor=DEMO_SUBJECT, on=date(2026, 11, 21))
    with wave.open(str(sample.wav_path), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()),
                            dtype=np.int16).astype(np.float32) / 32768.0
    reencoded = watermark.simulate_reencode(pcm)
    detection = watermark.detect(reencoded, DEMO_SUBJECT)
    survived = detection["detected"]
    ok = ok and survived
    print(f"{'lang':4} {'style':12} {'spk-sim':7} {'WER':5} {'face':5} "
          f"{'lip':5} {'wm':5}  pass")
    for language, style, spk, wer, face_sim, lip, wm_bits, passed in rows:
        print(f"{language:4} {style:12} {spk:<7} {wer:<5} {face_sim:<5} "
              f"{lip:<5} {wm_bits}/32  {'PASS' if passed else 'FAIL'}")
    print(f"\nwatermark after simulated AAC 128 kbps re-encode: "
          f"{detection['bits_matched']}/32 bits "
          f"({'SURVIVES' if survived else 'LOST'})")
    print(f"\nbenchmark: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1
