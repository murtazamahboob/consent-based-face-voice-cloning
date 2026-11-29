# Consent-Based Face & Voice Cloning Studio — A Digital Twin Only With Signed Consent

**A digital twin that speaks in your cloned voice and appears as your face — for you, or for people who have explicitly agreed. Nothing in this studio clones anyone without a signed, active consent record, and there is no path in the code that skips consent.**

The studio enrols a subject (live consent statement + liveness check + identity match against the consent video), builds their voice and face profiles, and generates talking-head clips: text spoken in the cloned voice, a face animated to the audio, a visible "AI-generated" label on every frame, an inaudible spread-spectrum watermark in the audio, and a signed C2PA-style provenance manifest. Anyone can verify an output file with `clonestudio verify`. One click revokes consent — the model is disabled and the source data is deleted.

## Results (measured, not claimed)

The bundled demo enrols a fictional subject, "Amina Raza", and generates a calm English clip and an energetic Spanish (multilingual twin) clip:

| Metric | Measured | Blueprint bar |
|---|---|---|
| Test suite | **53/53 tests pass**, verified twice — including in a fresh venv | — |
| Speaker similarity | **0.999** | ≥ 0.75 |
| Word error rate | **0.000** | < 0.05 |
| Face identity similarity | **0.997** | ≥ 0.60 |
| Lip-sync confidence | **7.59** (EN calm) / **6.92** (ES energetic) | > 6 |
| Watermark | **32/32 bits** detected, SNR **33.1 dB** | survives AAC 128 kbps |
| Watermark after simulated AAC 128 kbps re-encode | **32/32 bits — SURVIVES** | survives |
| Public verification of a generated clip | **valid** (signature + content hash + watermark + active consent) | — |
| Verification after revocation | **invalid** (consent: revoked) | revocation visible |

Benchmark across all 6 style × language combinations (calm / energetic / storytelling × EN / ES): **6/6 PASS**.

| Clip | Duration | Frames | Blinks | Speaker sim | WER | Face sim | Lip-sync |
|---|---|---|---|---|---|---|---|
| EN, calm | 9.61 s | 240 | 3 | 0.999 | 0.000 | 0.997 | 7.59 |
| ES, energetic | 7.06 s | 176 | 2 | 0.999 | 0.000 | 0.997 | 6.92 |

## How it works (blueprint Project 5, all six phases)

1. **Consent first (Phase 1).** The subject records a live statement — "I, name, consent to creating a digital voice and face model for these purposes, until this date" — stored with a signed form, scope, expiry and revocation contact. The statement must name the subject, contain the word "consent", state a listed purpose and an expiry date; a liveness score below 0.80 refuses enrolment, and the consent video must match the reference face (≥ 0.60) and voice (≥ 0.75). Every record is HMAC-SHA256 signed; a tampered record fails verification. Consent defaults to **12 months** and is never permanent by accident.
2. **No public figures.** Uploaded names and embeddings are checked against a known-persons blocklist and refused on a match.
3. **Voice cloning (Phase 2).** Text → phonemes (EN/ES rule-based lexicon) → sine + harmonics at the speaker's fundamental frequency, with a delivery style — calm, energetic or storytelling — setting rate, pitch range and pauses. Speaker similarity and WER are measured on every utterance against the blueprint bars.
4. **Talking-head animation (Phase 3).** A parametric reference face (20 landmarks) is driven by the phoneme timeline: mouth openness follows the viseme of each phoneme, blinks run on a deterministic schedule, the head sways gently. Face similarity is measured per frame; lip-sync confidence is the Pearson correlation between mouth openness and the audio envelope, mapped onto the blueprint's SyncNet-style > 6 scale.
5. **Post-processing + watermark + provenance (Phase 4).** The audio carries an inaudible spread-spectrum watermark (32-bit payload = the consent record id, ±0.008 amplitude, SNR ~33 dB) and every frame carries a visible "AI-generated" label. A signed manifest binds the output's SHA-256, consent id, style, language and watermark payload.
6. **Verification page + revocation (Phase 5).** `clonestudio verify` checks the manifest signature, re-hashes the content, re-detects the watermark and checks the consent record is still active. `clonestudio revoke` disables the model and deletes the stored embeddings and landmarks; the audit log keeps only the revocation entry.
7. **Studio (Phase 6).** A per-subject daily cap (20 generations/day) and a content blocklist (political endorsements, financial claims, intimate content) refuse misuse; every enrolment, generation, refusal, verification and revocation is written to a hash-chained audit log.

Plus the blueprint's Part 3 upgrades: a **consent ledger with cryptographic signatures** (exportable proof), a **public verification page** (the `verify` command), **style transfer of delivery** (calm / energetic / storytelling per clip), a **multilingual twin** (same voice and face in English and Spanish with matching lip movement), and an **accessibility mode** (voice banking for people at risk of losing their voice — those subjects may only generate for themselves, with extra audit entries).

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .

# Enrol (consent first — nothing works without this)
clonestudio enrol --subject amina --name "Amina Raza" \
  --scopes voice face multilingual \
  --purposes "avatar videos" "multilingual versions of my own content" \
  --statement "I, Amina Raza, consent to creating a digital voice and face model for avatar videos and multilingual versions of my own content, until 2027-11-21" \
  --liveness 0.95 --contact amina@example.com

# Generate a talking-head clip
clonestudio generate --subject amina \
  --text "Hello everyone, welcome to my studio." \
  --style calm --actor amina

# Verify it like anyone else can
clonestudio verify --wav data/outputs/amina-01-en-calm.wav \
  --manifest data/outputs/amina-01-en-calm-manifest.json

# Revoke — model disabled, source data deleted
clonestudio revoke --subject amina --reason "subject asked to stop"

# Or run the whole thing at once
python examples/demo.py            # demo
python examples/demo.py --benchmark
```

## Honest limits

- **No real faces or voices are used anywhere.** The reference "audio" is a tone-encoded enrolment phrase and the reference "photo" is a parametric landmark set; the demo subject is fictional. Identity is a deterministic embedding derived from a seed string, so the *geometry* is real and testable (same person ≈ 0.99, different people ≈ 0), but it is a stand-in for ECAPA-TDNN / ArcFace embeddings, not a biometric model. A real XTTS-class TTS and Wav2Lip-class animator can replace `synthesise` / `animate` behind the same interfaces; the consent, watermark, provenance and audit machinery does not depend on the stand-ins.
- The watermark survives the *simulated* AAC 128 kbps re-encode in this repo (12-bit requantisation + light low-pass + noise). A real encoder's survival should be re-measured before claiming it in production.
- The known-persons check is a name blocklist plus embedding similarity against synthetic profiles derived from those names — a real deployment needs a real known-persons service.
- The signing key is stored in the studio data directory (`ledger/signing.key`). That is fine for a local demo; production should hold it in a KMS/HSM and never ship it with the data.
- This is engineering guidance, not legal advice: cloning rules differ by country, and a lawyer should review the release templates before commercial use.

## Safety rules (blueprint §5.5, built in, not optional)

- **Consent only** — self or signed-off collaborators. No path skips consent.
- **No public figures** — refused on name or embedding match.
- **Labelling** — visible "AI-generated" on every frame, machine-readable provenance on every file.
- **Revocation** — one click disables the model and deletes source data.
- **Abuse logging** — who generated what, from which text, and when, in a hash-chained audit log.

## Project layout

```
src/clonestudio/
  consent.py     signed consent ledger (enrol / verify / revoke / expiry)
  identity.py    deterministic embeddings + known-persons blocklist
  voice.py       cloned-voice synthesis (phonemes -> tone codec) + WER
  face.py        talking-head animation (visemes, blinks, head pose) + lip-sync
  watermark.py   inaudible spread-spectrum audio watermark
  provenance.py  C2PA-style signed manifest + public verification
  audit.py       hash-chained audit log
  studio.py      the pipeline: enrol -> generate -> verify -> revoke
  demo.py        bundled demo + quality-gate benchmark
  cli.py         `clonestudio` command-line interface
tests/           53 tests across 7 files
examples/        demo runner, consent form, EN + ES scripts
```
