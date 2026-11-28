"""Destinos de publicação: a geração do post é separada da entrega."""
from __future__ import annotations

from abc import ABC, abstractmethod

from models.db import ScheduledPost


class Sink(ABC):
    """Entrega um post já montado (legenda, imagem e link vêm do banco)."""

    name: str = ""

    @abstractmethod
    async def send(self, post: ScheduledPost) -> int | None:
        """Entrega o post. Retorna o id da mensagem quando houver."""
