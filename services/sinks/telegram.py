"""TelegramSink: o comportamento de sempre (foto + legenda HTML no canal do nicho)."""
from __future__ import annotations

from models.db import ScheduledPost
from services.sinks.base import Sink
from services.telegram import TelegramService


class TelegramSink(Sink):
    name = "telegram"

    def __init__(self, telegram: TelegramService):
        self.telegram = telegram

    async def send(self, post: ScheduledPost) -> int | None:
        if post.image_url:
            return await self.telegram.send_photo(post.channel_id, post.image_url, post.caption)
        return await self.telegram.send_message(post.channel_id, post.caption)
