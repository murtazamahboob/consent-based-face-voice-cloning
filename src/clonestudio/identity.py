"""Deterministic synthetic identity embeddings.

A real studio would use an ECAPA-TDNN speaker embedding and an ArcFace face
embedding. Those need trained models and real audio / photos, neither of which
this offline demo ships. Instead, every identity is a deterministic unit
vector derived from a seed string (SHA-256 -> seeded NumPy RNG), so the
*geometry* of the system is real and testable: same seed -> same embedding,
different people -> near-orthogonal embeddings, cosine similarity behaves
like a real embedding space. Nothing here is a real person's face or voice:
all demo subjects are fictional, and enrolment always requires a consent
record (see consent.py) before any profile exists.
"""

from __future__ import annotations

import hashlib

import numpy as np

FACE_DIM = 128
VOICE_DIM = 192

# Blueprint §5.4 starting values.
FACE_SIMILARITY_MIN = 0.60
SPEAKER_SIMILARITY_MIN = 0.75
# A match against a known-persons profile above this cosine is refused.
KNOWN_PERSON_COSINE_MAX = 0.85


def _seeded_vector(seed: str, dim: int) -> np.ndarray:
    """Deterministic unit vector for ``seed``."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    vec = rng.normal(size=dim)
    return vec / np.linalg.norm(vec)


def face_embedding(seed: str) -> np.ndarray:
    """128-d face embedding for an identity seed."""
    return _seeded_vector(f"face:{seed}", FACE_DIM)


def voice_embedding(seed: str) -> np.ndarray:
    """192-d speaker embedding for an identity seed."""
    return _seeded_vector(f"voice:{seed}", VOICE_DIM)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two unit (or any) vectors."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def perturbed(vec: np.ndarray, seed: str, amount: float) -> np.ndarray:
    """A small deterministic perturbation of ``vec`` (same identity, new sample).

    The result stays close to ``vec``: cosine >= ~1 - amount**2 / 2 for small
    amounts, which is how a fresh recording of the same person behaves.
    """
    noise = _seeded_vector(f"noise:{seed}", vec.shape[0])
    out = vec + amount * noise
    return out / np.linalg.norm(out)


# --- Known-persons blocklist (blueprint §5.5: no public figures) --------------
# Names only — no real biometrics are stored. A match is refused on the name
# itself, and also on embedding similarity against a synthetic profile
# derived from the name, so a renamed upload of the same person is caught
# too. These are well-known public figures used purely as a refusal list.
KNOWN_PERSONS = [
    "taylor swift",
    "barack obama",
    "elon musk",
    "beyonce knowles",
    "donald trump",
    "narendra modi",
    "shah rukh khan",
    "cristiano ronaldo",
    "lionel messi",
    "oprah winfrey",
]


def _normalise_name(name: str) -> str:
    return " ".join(name.strip().lower().split())


def is_known_person(name: str) -> bool:
    """True when ``name`` is on the public-figures blocklist."""
    return _normalise_name(name) in KNOWN_PERSONS


def known_person_face_embedding(name: str) -> np.ndarray:
    return face_embedding(f"known:{_normalise_name(name)}")


def known_person_voice_embedding(name: str) -> np.ndarray:
    return voice_embedding(f"known:{_normalise_name(name)}")


def matches_known_person(
    name: str, face: np.ndarray, voice: np.ndarray
) -> str | None:
    """Return the matched public figure's name, or None.

    Refuses on the name itself, or when either embedding is implausibly
    close to a blocklisted profile.
    """
    if is_known_person(name):
        return _normalise_name(name)
    for person in KNOWN_PERSONS:
        if cosine(face, known_person_face_embedding(person)) > KNOWN_PERSON_COSINE_MAX:
            return person
        if cosine(voice, known_person_voice_embedding(person)) > KNOWN_PERSON_COSINE_MAX:
            return person
    return None
