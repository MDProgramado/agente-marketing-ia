"""Serviço de download e processamento de vídeos.

A busca de vídeos via Serper foi removida: a descoberta de produtos agora
usa exclusivamente a API da Shopee. Sem uma fonte de vídeo configurada,
``search_and_download`` retorna ``None`` e o produto é pulado (ou ignorado
em ``--dry-run``).
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime
from typing import Callable, Optional, Tuple

import yt_dlp
from loguru import logger

from config.settings import settings, FFMPEG_EXECUTABLE


class VideoService:
    """Baixa e processa vídeos de review/unboxing.

    ``search_fn`` é um callable opcional ``(product_name) -> list[dict]``
    que retorna candidatos de vídeo com chave ``link``. Quando não informado,
    não há fonte de vídeo e o serviço não baixa nada.
    """

    GENERIC_KEYWORDS = [
        "como escolher",
        "guia",
        "dicas",
        "melhor",
        "top",
        "vários modelos",
        "comparação",
    ]

    def __init__(
        self,
        search_fn: Optional[Callable[[str], list]] = None,
    ) -> None:
        self.search_fn = search_fn

    async def search_and_download(
        self, product_name: str
    ) -> Optional[Tuple[str, str]]:
        """Busca e baixa um vídeo para o produto. Retorna (path, url) ou None."""
        if self.search_fn is None:
            logger.warning(
                "Sem fonte de vídeo configurada (Serper removida). "
                f"Pulando download para: {product_name}"
            )
            return None

        logger.info(f"🔍 [VÍDEO] Buscando vídeos para: {product_name}")

        loop = asyncio.get_running_loop()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(
            c for c in product_name if c.isalnum() or c in " ._-"
        ).replace(" ", "_")[:50]

        try:
            videos = await loop.run_in_executor(None, self.search_fn, product_name)
        except Exception as e:
            logger.error(f"Falha ao buscar vídeos: {e}")
            return None

        if not videos:
            return None

        candidates = self._prioritize_videos(videos)
        candidates = self._filter_generic(candidates)

        for idx, v in enumerate(candidates):
            video_url = v.get("link") if isinstance(v, dict) else getattr(v, "link", None)
            if not video_url:
                continue

            logger.info(f"🎥 Tentando baixar: {video_url}")
            output_filename = f"{safe_name}_{timestamp}_{idx}.mp4"
            output_path = os.path.join(settings.video_output_dir, output_filename)

            try:
                success = await loop.run_in_executor(
                    None, self._download_sync, video_url, output_path
                )
                if success and os.path.exists(output_path):
                    size_mb = os.path.getsize(output_path) / (1024 * 1024)
                    if size_mb > settings.max_video_size_mb:
                        logger.warning(
                            f"Vídeo muito grande ({size_mb:.1f}MB > {settings.max_video_size_mb}MB). "
                            "Pulando..."
                        )
                        os.remove(output_path)
                        continue
                    logger.success(f"✅ Vídeo baixado: {output_path} ({size_mb:.1f}MB)")
                    return (os.path.abspath(output_path), video_url)
                else:
                    logger.warning(f"Falha no download: {video_url}")
            except Exception as e:
                logger.error(f"Erro ao baixar vídeo {video_url}: {e}")

        logger.error(f"Nenhum vídeo baixado para {product_name}.")
        return None

    def _prioritize_videos(self, videos: list) -> list:
        """Prioriza YouTube > Shopee > Outros."""
        youtube = [v for v in videos if "youtube.com" in str(v.get("link", "")).lower()]
        shopee = [
            v
            for v in videos
            if "shopee" in str(v.get("title", "")).lower()
            or "shopee" in str(v.get("link", "")).lower()
        ]
        if youtube:
            logger.info(f"🎯 Priorizando {len(youtube)} vídeos do YouTube.")
            return youtube
        elif shopee:
            logger.info(f"🎯 Priorizando {len(shopee)} vídeos da Shopee.")
            return shopee
        return videos

    def _filter_generic(self, candidates: list) -> list:
        """Remove vídeos genéricos (guias, comparações, etc.)."""
        filtered = [
            v
            for v in candidates
            if not any(
                kw in str(v.get("title", "")).lower() for kw in self.GENERIC_KEYWORDS
            )
        ]
        if filtered:
            logger.info(f"✅ Após filtro de genéricos: {len(filtered)} vídeos.")
            return filtered
        return candidates

    @staticmethod
    def _download_sync(url: str, output_path: str) -> bool:
        """Download síncrono via yt-dlp (roda em thread executor)."""
        try:
            ydl_opts = {
                "outtmpl": output_path,
                "format": "best[height<=720]",
                "quiet": True,
                "no_warnings": True,
                "extract_flat": False,
                "restrictfilenames": True,
                "writesubtitles": False,
                "writeautomaticsub": False,
                "postprocessors": [
                    {"key": "FFmpegVideoConvertor", "preferedformat": "mp4"}
                ],
                "noplaylist": True,
                "ffmpeg_location": os.path.dirname(FFMPEG_EXECUTABLE),
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])
            return True
        except Exception as e:
            logger.error(f"yt-dlp error: {e}")
            return False
