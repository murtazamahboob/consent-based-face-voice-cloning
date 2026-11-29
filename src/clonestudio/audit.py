"""Append-only audit log with a hash chain (blueprint §5.5: abuse logging).

Every enrolment, generation, revocation and verification is logged with
who did what, from which text, and when. Each entry hashes the previous
entry's hash, so deleting or editing an entry breaks the chain and
``verify_chain`` reports exactly where.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

GENESIS_HASH = "0" * 64


def _canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: list[dict] = []
        if self.path.exists() and self.path.stat().st_size:
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self._entries.append(json.loads(line))

    def append(self, *, actor: str, action: str, subject_id: str,
               details: dict | None = None,
               timestamp: str | None = None) -> dict:
        prev = self._entries[-1]["hash"] if self._entries else GENESIS_HASH
        entry = {
            "seq": len(self._entries) + 1,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "actor": actor,
            "action": action,
            "subject_id": subject_id,
            "details": details or {},
            "prev_hash": prev,
        }
        entry["hash"] = hashlib.sha256(
            _canonical(entry) + prev.encode()
        ).hexdigest()
        self._entries.append(entry)
        with self.path.open("a") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def entries(self) -> list[dict]:
        return list(self._entries)

    def count(self, *, action: str | None = None, subject_id: str | None = None,
              on_date: str | None = None) -> int:
        total = 0
        for entry in self._entries:
            if action and entry["action"] != action:
                continue
            if subject_id and entry["subject_id"] != subject_id:
                continue
            if on_date and not entry["timestamp"].startswith(on_date):
                continue
            total += 1
        return total

    def verify_chain(self) -> dict:
        """Recompute every hash; return ok + first bad seq (if any)."""
        prev = GENESIS_HASH
        for i, entry in enumerate(self._entries):
            if entry["prev_hash"] != prev:
                return {"ok": False, "bad_seq": entry["seq"],
                        "reason": "prev_hash mismatch"}
            data = {k: v for k, v in entry.items() if k != "hash"}
            expected = hashlib.sha256(_canonical(data) + prev.encode()).hexdigest()
            if expected != entry["hash"]:
                return {"ok": False, "bad_seq": entry["seq"],
                        "reason": "hash mismatch"}
            prev = entry["hash"]
        return {"ok": True, "entries": len(self._entries)}
