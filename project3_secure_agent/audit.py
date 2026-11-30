"""Tamper-evident JSONL audit logger with SHA-256 hash chaining."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from project3_secure_agent.models import AuditEntry, UserContext


class AuditLogger:
    """Append-only structured audit log where every entry hashes the previous entry."""

    GENESIS_HASH = "0" * 64

    def __init__(self, log_path: str | Path = "project3_secure_agent/logs/audit.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._last_hash = self.GENESIS_HASH
        self._sync_tail()

    def _sync_tail(self) -> None:
        """Resume sequence number and tail hash if the audit file already exists."""
        if not self.log_path.exists():
            return
        lines = [ln for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return
        last = AuditEntry.model_validate_json(lines[-1])
        self._seq = last.seq
        self._last_hash = last.entry_hash

    @staticmethod
    def _compute_hash(payload: dict[str, Any], prev_hash: str) -> str:
        canonical = json.dumps({"prev_hash": prev_hash, **payload}, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def log(
        self,
        event_type: str,
        user: UserContext,
        outcome: Literal["allow", "deny", "info", "error"],
        details: dict[str, Any] | None = None,
    ) -> AuditEntry:
        self._seq += 1
        base_entry = AuditEntry(
            seq=self._seq,
            event_type=event_type,
            tenant_id=user.tenant_id,
            user_id=user.user_id,
            role=user.role.value,
            outcome=outcome,
            details=details or {},
            prev_hash=self._last_hash,
            entry_hash="",
        )
        hashable = base_entry.model_dump(exclude={"entry_hash"})
        entry_hash = self._compute_hash(hashable, self._last_hash)
        entry = base_entry.model_copy(update={"entry_hash": entry_hash})

        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(entry.model_dump_json() + "\n")

        self._last_hash = entry_hash
        return entry

    def read_entries(self, tenant_id: str | None = None) -> list[AuditEntry]:
        """Read audit entries (optionally filtered to a single tenant for tenant export)."""
        if not self.log_path.exists():
            return []
        entries = [
            AuditEntry.model_validate_json(ln)
            for ln in self.log_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if tenant_id is not None:
            entries = [e for e in entries if e.tenant_id == tenant_id]
        return entries

    def verify_chain(self) -> tuple[bool, str]:
        """Verify cryptographic integrity of the entire audit log file."""
        entries = self.read_entries()
        expected_prev = self.GENESIS_HASH
        for idx, entry in enumerate(entries, start=1):
            if entry.seq != idx:
                return False, f"Sequence mismatch at line {idx}: got seq={entry.seq}"
            if entry.prev_hash != expected_prev:
                return False, f"Broken hash chain at seq={entry.seq}: prev_hash mismatch."
            hashable = entry.model_dump(exclude={"entry_hash"})
            recomputed = self._compute_hash(hashable, expected_prev)
            if recomputed != entry.entry_hash:
                return False, f"Tampered payload detected at seq={entry.seq}: hash mismatch."
            expected_prev = entry.entry_hash
        return True, f"Verified {len(entries)} audit record(s) with intact SHA-256 chain."

