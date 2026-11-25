"""Serviço de busca — Serper API (Google Search)."""
import json
from typing import Optional

import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings


class SearchService:
    """Encapsula todas as buscas via Serper API."""

    def __init__(self, http_client: httpx.AsyncClient):
        self.http_client = http_client
        self._headers = {
            "X-API-KEY": settings.serper_api_key,
            "Content-Type": "application/json",
        }

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def search_trends(self, query: str) -> dict:
        """Busca tendências no Google via Serper com filtro Shopee."""
        full_query = f"{query} site:shopee.com.br"
        logger.info(f"🔍 [COLETA] Google Trends: '{full_query}'")

        payload = json.dumps({"q": full_query, "gl": "br", "hl": "pt-br", "num": 10})
        response = await self.http_client.post(
            "https://google.serper.dev/search", headers=self._headers, content=payload
        )
        response.raise_for_status()
        data = response.json()

        organic_count = len(data.get("organic", []))
        logger.info(f"📄 Serper retornou {organic_count} resultados orgânicos.")
        if organic_count == 0:
            logger.warning(f"Resposta completa: {data}")
        return data

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def search_videos(self, query: str, max_results: int = 10) -> list:
        """Busca vídeos no Google via Serper Videos API."""
        payload = json.dumps({"q": query, "gl": "br", "hl": "pt-br", "num": max_results})
        response = await self.http_client.post(
            "https://google.serper.dev/videos", headers=self._headers, content=payload
        )
        response.raise_for_status()
        return response.json().get("videos", [])

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def find_shopee_product_url(self, product_name: str) -> Optional[str]:
        """Busca a URL do produto na Shopee via Google."""
        logger.info(f"🔗 Buscando URL na Shopee para: {product_name}")
        query = f"{product_name} site:shopee.com.br"
        payload = json.dumps({"q": query, "gl": "br", "hl": "pt-br", "num": 1})

        try:
            response = await self.http_client.post(
                "https://google.serper.dev/search", headers=self._headers, content=payload
            )
            response.raise_for_status()
            data = response.json()
        except Exception as e:
            logger.error(f"Falha na busca do produto na Shopee: {e}")
            return None

        organic_results = data.get("organic", [])
        if not organic_results:
            logger.warning(f"Nenhum resultado encontrado na Shopee para: {product_name}")
            return None

        shopee_url = organic_results[0].get("link")
        if shopee_url and "shopee.com.br" in shopee_url:
            logger.success(f"✅ URL da Shopee encontrada: {shopee_url}")
            return shopee_url

        logger.warning(f"Resultado não é da Shopee: {shopee_url}")
        return None
