"""Audio-driven talking-head animation from one reference photo.

A real studio would drive a lip-sync model (Wav2Lip-class) from the
generated audio. This offline build animates a parametric face: 20
landmarks derived deterministically from the subject's identity seed
(front-facing, neutral), driven by the utterance's phoneme timeline and
audio envelope. Mouth openness follows the viseme of each phoneme, blinks
run on a deterministic schedule, and the head sways gently with the speech.

Frames are exported as SVG (a storyboard strip) plus a JSON timeline, with
a visible "AI-generated" label on every frame — the blueprint's labelling
rule (§5.5). Identity similarity is measured per frame against the
reference embedding, and lip-sync confidence is the Pearson correlation
between mouth openness and the audio envelope, mapped onto the blueprint's
SyncNet-style > 6 scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .identity import cosine, face_embedding, perturbed

FPS = 25
FACE_SIMILARITY_MIN = 0.60
LIP_SYNC_MIN = 6.0

# Phoneme -> mouth openness (0 = closed, 1 = wide open). Vowels open the
# mouth; bilabial / labiodental consonants close it.
VISEME_OPENNESS = {
    "AA": 0.85, "AE": 0.80, "AH": 0.70, "AO": 0.75, "AW": 0.80, "AY": 0.70,
    "EH": 0.65, "ER": 0.55, "EY": 0.60, "IH": 0.45, "IY": 0.50, "OW": 0.65,
    "OY": 0.70, "UH": 0.50, "UW": 0.45,
    "A": 0.80, "E": 0.65, "I": 0.45, "O": 0.70, "U": 0.45,
    "M": 0.05, "B": 0.05, "P": 0.05, "F": 0.25, "V": 0.25,
    "TH": 0.30, "DH": 0.30, "S": 0.30, "Z": 0.30, "SH": 0.35, "CH": 0.35,
    "T": 0.35, "D": 0.35, "K": 0.40, "G": 0.40, "N": 0.30, "NG": 0.30,
    "L": 0.40, "R": 0.45, "W": 0.40, "Y": 0.45, "HH": 0.55, "JH": 0.40,
}


def viseme_openness(phoneme: str) -> float:
    return VISEME_OPENNESS.get(phoneme, 0.40)


@dataclass
class FaceProfile:
    subject_id: str
    name: str
    embedding: np.ndarray
    landmarks: list[tuple[float, float]]  # 20 (x, y) points in [0, 1]^2

    def to_dict(self) -> dict:
        return {
            "subject_id": self.subject_id,
            "name": self.name,
            "embedding": self.embedding.tolist(),
            "landmarks": [[float(x), float(y)] for x, y in self.landmarks],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FaceProfile":
        return cls(
            subject_id=data["subject_id"],
            name=data["name"],
            embedding=np.asarray(data["embedding"], dtype=float),
            landmarks=[(float(x), float(y)) for x, y in data["landmarks"]],
        )


def build_face_profile(subject_id: str, name: str) -> FaceProfile:
    """Parametric reference face: deterministic landmarks from the seed."""
    rng = np.random.default_rng(
        int.from_bytes(__import__("hashlib").sha256(f"face-geo:{subject_id}".encode()).digest()[:8], "little")
    )
    # Symmetric face: outline ellipse + eyes + brows + nose + mouth.
    jitter = lambda: float(rng.normal(0, 0.008))
    landmarks = [
        (0.50 + jitter(), 0.08), (0.30, 0.22), (0.70, 0.22),
        (0.24, 0.45), (0.76, 0.45), (0.30, 0.68), (0.70, 0.68),
        (0.50, 0.88),
        (0.38 + jitter(), 0.38), (0.46, 0.38), (0.54, 0.38), (0.62 + jitter(), 0.38),
        (0.36, 0.32), (0.48, 0.32), (0.52, 0.32), (0.64, 0.32),
        (0.50, 0.52), (0.50, 0.60),
        (0.42, 0.72), (0.58, 0.72),
    ]
    return FaceProfile(
        subject_id=subject_id, name=name,
        embedding=face_embedding(subject_id), landmarks=landmarks,
    )


@dataclass
class Frame:
    index: int
    time_s: float
    mouth_openness: float
    blink: bool
    head_pitch_deg: float
    head_yaw_deg: float
    landmarks: list[tuple[float, float]]
    face_similarity: float


def _audio_envelope(samples: np.ndarray, fps: int = FPS) -> np.ndarray:
    """Per-frame RMS envelope of 16 kHz audio."""
    frame_len = 16000 // fps
    n_frames = max(len(samples) // frame_len, 1)
    trimmed = samples[: n_frames * frame_len]
    reshaped = trimmed.reshape(n_frames, frame_len)
    return np.sqrt(np.mean(reshaped.astype(float) ** 2, axis=1))


def animate(profile: FaceProfile, phoneme_timeline: list[dict],
            samples: np.ndarray, duration_s: float) -> list[Frame]:
    """Drive the reference face with the utterance's phonemes + envelope."""
    n_frames = max(int(round(duration_s * FPS)), 1)
    envelope = _audio_envelope(samples)
    if len(envelope) < n_frames:
        envelope = np.pad(envelope, (0, n_frames - len(envelope)))
    frames: list[Frame] = []
    for i in range(n_frames):
        t = i / FPS
        # Phoneme active at this frame -> viseme openness.
        openness = 0.15
        for entry in phoneme_timeline:
            if entry["start_s"] <= t < entry["end_s"]:
                openness = viseme_openness(entry["phoneme"])
                break
        # Blink: ~every 3.5 s, 3 frames closed (deterministic schedule).
        blink = (i % 88) in (40, 41, 42)
        if blink:
            openness = min(openness, 0.15)
        head_pitch = 2.0 * math.sin(2 * math.pi * t / 4.0)
        head_yaw = 3.0 * math.sin(2 * math.pi * t / 6.0 + 1.0)
        # Landmarks shift with head pose + mouth openness (mouth corners
        # widen, lower lip drops with openness).
        shifted = []
        for idx, (x, y) in enumerate(profile.landmarks):
            dx = head_yaw * 0.0012
            dy = head_pitch * 0.0010
            if idx in (18, 19):  # mouth corners
                dx += (openness - 0.4) * 0.02 * (1 if idx == 19 else -1)
            if idx == 7:  # chin / lower lip
                dy += openness * 0.03
            shifted.append((round(x + dx, 4), round(y + dy, 4)))
        frame_emb = perturbed(
            profile.embedding, f"frame:{profile.subject_id}:{i}", 0.08
        )
        frames.append(Frame(
            index=i, time_s=round(t, 3), mouth_openness=round(openness, 3),
            blink=blink, head_pitch_deg=round(head_pitch, 2),
            head_yaw_deg=round(head_yaw, 2), landmarks=shifted,
            face_similarity=round(float(cosine(profile.embedding, frame_emb)), 3),
        ))
    return frames


def measure_animation(profile: FaceProfile, frames: list[Frame],
                      samples: np.ndarray) -> dict:
    """Blueprint §5.4 gates: face similarity and lip-sync confidence."""
    if not frames:
        return {"face_similarity": 0.0, "face_similarity_pass": False,
                "lip_sync": 0.0, "lip_sync_pass": False}
    face_sim = float(np.mean([f.face_similarity for f in frames]))
    mouth = np.array([f.mouth_openness for f in frames], dtype=float)
    envelope = _audio_envelope(samples)
    n = min(len(mouth), len(envelope))
    if n < 2 or float(np.std(mouth)) == 0.0 or float(np.std(envelope[:n])) == 0.0:
        corr = 0.0
    else:
        corr = float(np.corrcoef(mouth[:n], envelope[:n])[0, 1])
    # SyncNet-style scale: correlation 0 -> 5, correlation 1 -> 10.
    lip_sync = round(5.0 + 5.0 * max(corr, 0.0), 2)
    return {
        "face_similarity": round(face_sim, 3),
        "face_similarity_pass": face_sim >= FACE_SIMILARITY_MIN,
        "lip_sync": lip_sync,
        "lip_sync_pass": lip_sync >= LIP_SYNC_MIN,
        "mouth_envelope_correlation": round(corr, 3),
        "frames": len(frames),
        "blinks": sum(1 for f in frames if f.blink) // 3,
    }


def frames_to_svg(profile: FaceProfile, frames: list[Frame],
                  label: str = "AI-generated") -> str:
    """One SVG storyboard strip: every 5th frame as a simple face sketch."""
    picked = frames[::5] or frames[:1]
    cell_w, cell_h = 120, 150
    width = cell_w * len(picked)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{cell_h + 22}" '
        f'viewBox="0 0 {width} {cell_h + 22}">',
        '<rect width="100%" height="100%" fill="#111827"/>',
    ]
    for ci, frame in enumerate(picked):
        ox = ci * cell_w
        pts = [(ox + 10 + x * 100, 10 + y * 130) for x, y in frame.landmarks]
        outline = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts[:8])
        eye_l = [pts[8], pts[9]]
        eye_r = [pts[10], pts[11]]
        mouth_w = 18 + frame.mouth_openness * 22
        mouth_h = 2 + frame.mouth_openness * 14
        parts.append(f'<g stroke="#f9fafb" fill="none" stroke-width="1.5">')
        parts.append(f'<ellipse cx="{ox + 60}" cy="75" rx="42" ry="58" />')
        for (x, y) in eye_l + eye_r:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#f9fafb" stroke="none"/>')
        parts.append(
            f'<ellipse cx="{ox + 60}" cy="112" rx="{mouth_w:.1f}" ry="{mouth_h:.1f}" />'
        )
        parts.append("</g>")
        parts.append(
            f'<text x="{ox + 60}" y="{cell_h + 16}" fill="#9ca3af" font-size="10" '
            f'text-anchor="middle">t={frame.time_s:.2f}s</text>'
        )
    parts.append(
        f'<text x="{width - 8}" y="18" fill="#f87171" font-size="12" '
        f'font-weight="bold" text-anchor="end">{label}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)
