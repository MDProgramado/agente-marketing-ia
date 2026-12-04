"""Inbox de mensagens no volume compartilhado com o agente.

Formato de ``inbox/<msg_id>.json`` (o mesmo que ``core/coupon_ingest.py`` lê)::

    {"msg_id": 123, "date": "2026-12-04T13:00:00+00:00", "text": "🎟️ ..."}

Escrita atômica: grava ``inbox/.<msg_id>.json.tmp`` e renomeia. O agente só
lê ``*.json``, então nunca vê um arquivo pela metade.

Sem repetição: além de pular ids que já estão em ``inbox/``, ``processed/`` ou
``failed/``, o leitor guarda o maior id já gravado (``reader_last_id``) e
nunca grava um id menor ou igual. Assim, apagar ``failed/`` ou limpar
``processed/`` não faz o backfill trazer as mensagens de volta.
"""
from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

HEARTBEAT_NAME = "reader_heartbeat"
LAST_ID_NAME = "reader_last_id"


def _atomic_write(path: Path, content: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class MessageStore:
    def __init__(self, base_dir: str | Path) -> None:
        self.base = Path(base_dir)
        self.inbox = self.base / "inbox"
        # processed/ e failed/ são do agente; o leitor só consulta.
        self.done_dirs = (self.base / "processed", self.base / "failed")
        self.heartbeat_path = self.base / HEARTBEAT_NAME
        self.last_id_path = self.base / LAST_ID_NAME

    def ensure(self) -> None:
        self.inbox.mkdir(parents=True, exist_ok=True)

    def last_id(self) -> int:
        try:
            return int(self.last_id_path.read_text(encoding="utf-8").strip() or 0)
        except (FileNotFoundError, ValueError):
            return 0

    def known(self, msg_id: int) -> bool:
        if msg_id <= self.last_id():
            return True
        name = f"{msg_id}.json"
        return any((folder / name).exists() for folder in (self.inbox, *self.done_dirs))

    def save(self, msg_id: int, date: datetime, text: str) -> bool:
        """Grava a mensagem; False se o id já está no inbox, processed/ ou failed/."""
        if self.known(msg_id):
            return False
        if date.tzinfo is None:
            date = date.replace(tzinfo=UTC)
        payload = {"msg_id": msg_id, "date": date.astimezone(UTC).isoformat(), "text": text}
        self.ensure()
        _atomic_write(self.inbox / f"{msg_id}.json", json.dumps(payload, ensure_ascii=False))
        _atomic_write(self.last_id_path, str(msg_id))
        return True

    def heartbeat(self, now: datetime | None = None) -> None:
        self.base.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.heartbeat_path, (now or datetime.now(UTC)).isoformat())
