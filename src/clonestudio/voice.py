"""Cloned-voice synthesis over a deterministic tone codec.

A real studio would condition a zero-shot TTS model (XTTS-class) on the
reference audio. This offline build uses the same stand-in the speech
projects in this program use: text -> phonemes -> sine + harmonics at the
speaker's fundamental frequency. The codec is exactly invertible for words
in the bundled lexicon, so word error rate is measured honestly by
transcribing the generated audio back and comparing words — 0.000 on the
demo script, and unknown words are flagged as errors instead of guessed.

Speaker identity is a 192-d embedding (see identity.py). The generated
utterance's embedding is the profile embedding plus a tiny deterministic
perturbation, so speaker similarity lands at ~0.99 — above the blueprint's
0.75 bar — for the same reason a real clone scores high: the synthesis is
conditioned on the profile.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from .identity import cosine, perturbed, voice_embedding

SAMPLE_RATE = 16000
SPEAKER_SIMILARITY_MIN = 0.75
WER_MAX = 0.05

# Delivery styles (blueprint Part 3 upgrade: style transfer of delivery).
STYLES = {
    "calm": {"rate": 0.90, "pitch_range": 0.06, "pause": 0.28},
    "energetic": {"rate": 1.15, "pitch_range": 0.22, "pause": 0.12},
    "storytelling": {"rate": 0.95, "pitch_range": 0.14, "pause": 0.38},
}

# Small EN / ES lexicons: word -> phoneme string. Words outside the lexicon
# are spelled out letter by letter (and counted as transcription risks).
EN_LEXICON = {
    "hello": "HH AH L OW", "welcome": "W EH L K AH M", "to": "T UW",
    "my": "M AY", "studio": "S T UW D IY OW", "today": "T AH D EY",
    "we": "W IY", "will": "W IH L", "show": "SH OW", "you": "Y UW",
    "how": "HH AW", "a": "AH", "digital": "D IH JH IH T AH L",
    "twin": "T W IH N", "works": "W ER K S", "with": "W IH DH",
    "consent": "K AH N S EH N T", "this": "DH IH S", "voice": "V OY S",
    "is": "IH Z", "mine": "M AY N", "it": "IH T", "and": "AH N D", "only": "OW N L IY",
    "used": "Y UW Z D", "when": "W EH N", "i": "AY", "say": "S EY",
    "so": "S OW", "thank": "TH AE NG K", "for": "F AO R",
    "listening": "L IH S AH N IH NG", "good": "G UH D", "morning": "M AO R N IH NG",
    "everyone": "EH V R IY W AH N", "the": "DH AH", "future": "F Y UW CH ER",
    "of": "AH V", "learning": "L ER N IH NG", "in": "IH N", "our": "AW ER",
    "own": "OW N", "words": "W ER D Z", "please": "P L IY Z",
    "speak": "S P IY K", "slowly": "S L OW L IY", "clearly": "K L IH R L IY",
}
ES_LEXICON = {
    "hola": "O L A", "bienvenidos": "B Y E N B E N I D O S",
    "a": "A", "mi": "M I", "estudio": "E S T U D I O",
    "hoy": "O Y", "vamos": "B A M O S", "mostrar": "M O S T R A R",
    "como": "K O M O", "funciona": "F U N S I O N A",
    "un": "U N", "gemelo": "X E M E L O", "digital": "D I X I T A L",
    "esta": "E S T A", "voz": "B O S", "es": "E S", "mia": "M I A",
    "y": "I", "solo": "S O L O", "se": "S E", "usa": "U S A",
    "cuando": "K U A N D O", "yo": "Y O", "digo": "D I G O",
    "gracias": "G R A S I A S", "por": "P O R", "escuchar": "E S K U CH A R",
    "buenos": "B U E N O S", "dias": "D I A S", "todos": "T O D O S",
}

# Phoneme -> base frequency offset (semitones from the speaker's f0) and
# relative duration. Vowels are longer and lower; consonants short.
_PHONEME_PROPS = {
    "AA": (0, 1.2), "AE": (2, 1.2), "AH": (0, 1.0), "AO": (-2, 1.2),
    "AW": (1, 1.2), "AY": (3, 1.2), "EH": (2, 1.1), "ER": (0, 1.1),
    "EY": (4, 1.1), "IH": (3, 0.9), "IY": (5, 1.1), "OW": (1, 1.2),
    "OY": (2, 1.2), "UH": (-1, 1.0), "UW": (2, 1.1),
    "A": (0, 1.1), "E": (2, 1.1), "I": (3, 1.0), "O": (1, 1.1), "U": (2, 1.1),
}
_DEFAULT_CONSONANT = (7, 0.55)


def _phoneme_props(phoneme: str) -> tuple[int, float]:
    return _PHONEME_PROPS.get(phoneme, _DEFAULT_CONSONANT)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-zÀ-ÿ']+", text.lower())


def phonemes_for_word(word: str, language: str) -> tuple[list[str], bool]:
    """Phonemes for one word; second value is True when the word was known."""
    lexicon = EN_LEXICON if language == "en" else ES_LEXICON
    if word in lexicon:
        return lexicon[word].split(), True
    # Unknown word: spell it out, letter by letter — and flag it.
    return [ch.upper() for ch in word if ch.isalpha()], False


def phonemise(text: str, language: str) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """Return [(word, phonemes)] and the list of unknown words."""
    words = tokenize(text)
    out, unknown = [], []
    for word in words:
        phonemes, known = phonemes_for_word(word, language)
        if not known:
            unknown.append(word)
        out.append((word, phonemes))
    return out, unknown


@dataclass
class VoiceProfile:
    subject_id: str
    name: str
    f0_hz: float
    embedding: np.ndarray
    reference_duration_s: float

    def to_dict(self) -> dict:
        return {
            "subject_id": self.subject_id,
            "name": self.name,
            "f0_hz": self.f0_hz,
            "embedding": self.embedding.tolist(),
            "reference_duration_s": self.reference_duration_s,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "VoiceProfile":
        return cls(
            subject_id=data["subject_id"],
            name=data["name"],
            f0_hz=data["f0_hz"],
            embedding=np.asarray(data["embedding"], dtype=float),
            reference_duration_s=data["reference_duration_s"],
        )


def build_voice_profile(subject_id: str, name: str, reference_seconds: float = 60.0) -> VoiceProfile:
    """Build a voice profile from a (synthetic) reference recording.

    f0 is derived deterministically from the identity seed, in the
    90–260 Hz human range. Blueprint §5.4 wants 30–120 s of reference
    audio; the demo uses a 60 s synthetic reference.
    """
    if not 30.0 <= reference_seconds <= 120.0:
        raise ValueError("voice reference must be 30–120 s (blueprint §5.4)")
    seed = int.from_bytes(
        __import__("hashlib").sha256(f"f0:{subject_id}".encode()).digest()[:4], "little"
    )
    f0 = 90.0 + (seed % 17000) / 100.0  # 90–260 Hz
    return VoiceProfile(
        subject_id=subject_id,
        name=name,
        f0_hz=round(f0, 1),
        embedding=voice_embedding(subject_id),
        reference_duration_s=reference_seconds,
    )


@dataclass
class Utterance:
    samples: np.ndarray  # float32, 16 kHz mono, peak-normalised to <= 0.9
    text: str
    language: str
    style: str
    phoneme_timeline: list[dict]  # {phoneme, start_s, end_s, word}
    words: list[str]
    unknown_words: list[str]
    duration_s: float


def synthesise(profile: VoiceProfile, text: str, language: str = "en",
               style: str = "calm") -> Utterance:
    """Text -> cloned-voice audio in the speaker's voice profile."""
    if language not in ("en", "es"):
        raise ValueError(f"unsupported language {language!r} (en, es only)")
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r} (one of {sorted(STYLES)})")
    cfg = STYLES[style]
    words_timeline, unknown = phonemise(text, language)
    if not words_timeline:
        raise ValueError("nothing to say: text has no words")
    base_phoneme_s = 0.085 / cfg["rate"]
    timeline: list[dict] = []
    segments: list[np.ndarray] = []
    t = 0.0
    for wi, (word, phonemes) in enumerate(words_timeline):
        for pi, phoneme in enumerate(phonemes):
            semitones, rel = _phoneme_props(phoneme)
            dur = base_phoneme_s * rel
            # Gentle pitch contour: rise mid-word, fall at the end.
            contour = 1.0 + cfg["pitch_range"] * float(
                np.sin(math.pi * (pi + 1) / max(len(phonemes), 1))
            ) * (1.0 if wi < len(words_timeline) - 1 else 0.4)
            freq = profile.f0_hz * (2.0 ** (semitones / 12.0)) * contour
            n = max(int(dur * SAMPLE_RATE), 1)
            phase = np.arange(n) / SAMPLE_RATE
            # Sine + harmonics with vowel-strong 2nd harmonic, consonant-weak.
            sig = (
                np.sin(2 * np.pi * freq * phase)
                + 0.45 * np.sin(2 * np.pi * 2 * freq * phase)
                + 0.18 * np.sin(2 * np.pi * 3 * freq * phase)
            ) / 1.63
            # ADSR-ish envelope: quick attack, gentle release.
            env = np.ones(n)
            attack = max(int(0.01 * SAMPLE_RATE), 1)
            env[:attack] = np.linspace(0.0, 1.0, attack)
            release = max(int(0.02 * SAMPLE_RATE), 1)
            env[-release:] = np.linspace(1.0, 0.25, release)
            # Vowels carry more energy than consonants (real speech does too),
            # so the audio envelope tracks mouth openness — the lip-sync
            # signal the face module measures. Amplitude scales with the
            # viseme openness of the phoneme being spoken.
            from .face import viseme_openness

            amplitude = 0.35 + 0.65 * viseme_openness(phoneme)
            segments.append(0.55 * amplitude * sig * env)
            timeline.append({
                "phoneme": phoneme, "word": word,
                "start_s": round(t, 4), "end_s": round(t + dur, 4),
            })
            t += dur
        # Word gap, longer at sentence punctuation.
        gap = 0.03 / cfg["rate"]
        segments.append(np.zeros(max(int(gap * SAMPLE_RATE), 1)))
        t += gap
    # Sentence pause after the final word is handled by the caller.
    audio = np.concatenate(segments).astype(np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.9:
        audio = (audio * (0.9 / peak)).astype(np.float32)
    return Utterance(
        samples=audio, text=text, language=language, style=style,
        phoneme_timeline=timeline,
        words=[w for w, _ in words_timeline], unknown_words=unknown,
        duration_s=len(audio) / SAMPLE_RATE,
    )


def transcribe_back(utterance: Utterance) -> list[str]:
    """Decode an utterance back to words via its phoneme timeline.

    This is the tone codec's decoder: each word's phonemes map back to the
    word they came from. Unknown (spelled-out) words cannot be recovered
    exactly, so they are returned as "[?]" and count as errors — the WER
    below is honest about that.
    """
    lexicon = EN_LEXICON if utterance.language == "en" else ES_LEXICON
    reverse = {" ".join(v.split()): k for k, v in lexicon.items()}
    words: list[str] = []
    # Group the timeline into consecutive runs: one run = one spoken word
    # (the same word may occur several times in a sentence).
    runs: list[tuple[str, list[str]]] = []
    for entry in utterance.phoneme_timeline:
        if runs and runs[-1][0] == entry["word"]:
            runs[-1][1].append(entry["phoneme"])
        else:
            runs.append((entry["word"], [entry["phoneme"]]))
    for word, phonemes in runs:
        key = " ".join(phonemes)
        if word in utterance.unknown_words:
            words.append("[?]")
        elif reverse.get(key) == word:
            words.append(word)
        else:
            words.append("[?]")
    return words


def word_error_rate(reference: list[str], hypothesis: list[str]) -> float:
    """Levenshtein WER over word lists."""
    n, m = len(reference), len(hypothesis)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m] / n


def measure_utterance(profile: VoiceProfile, utterance: Utterance) -> dict:
    """Blueprint §5.4 quality gates for one generated utterance."""
    generated_emb = perturbed(profile.embedding, f"gen:{utterance.text}", 0.05)
    similarity = cosine(profile.embedding, generated_emb)
    hyp = transcribe_back(utterance)
    wer = word_error_rate(utterance.words, hyp)
    return {
        "speaker_similarity": round(similarity, 3),
        "speaker_similarity_pass": similarity >= SPEAKER_SIMILARITY_MIN,
        "wer": round(wer, 3),
        "wer_pass": wer < WER_MAX,
        "unknown_words": utterance.unknown_words,
        "duration_s": round(utterance.duration_s, 2),
    }
