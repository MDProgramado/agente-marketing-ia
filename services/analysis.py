"""Serviço de análise de mercado via LLM."""
from loguru import logger

from models.schemas import MarketAnalysisResult


class AnalysisService:
    """Analisa resultados de busca com LLM para identificar oportunidades."""

    def __init__(self, reasoning_client, model: str = "openai/gpt-4o-mini"):
        self.reasoning_client = reasoning_client
        self.model = model

    async def analyze_market(self, search_data: dict) -> MarketAnalysisResult:
        """Envia snippets ao LLM e recebe análise estruturada."""
        logger.info("🧠 [ANÁLISE] Processando via LLM...")
        organic = search_data.get("organic", [])

        if not organic:
            logger.warning("Nenhum resultado orgânico retornado pela Serper.")
            return MarketAnalysisResult(
                top_opportunities=[], market_mood="Estável", strategy_advice="N/A"
            )

        snippets = "\n".join([
            f"- {item.get('title')} (Link: {item.get('link')}): {item.get('snippet')}"
            for item in organic
        ])
        logger.debug(f"Enviando ao LLM os seguintes snippets:\n{snippets}")

        try:
            result = await self.reasoning_client.chat.completions.create(
                model=self.model,
                response_model=MarketAnalysisResult,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Você é um Caçador de Produtos Virais. "
                            "Identifique produtos físicos vendidos na Shopee. "
                            "Extraia o nome do produto, a URL de venda e avalie "
                            "o potencial de viralidade de 0 a 100."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Analise estes resultados. Extraia o produto e a URL de venda:\n{snippets}",
                    },
                ],
            )
            logger.info(f"LLM retornou {len(result.top_opportunities)} oportunidades.")
            if not result.top_opportunities:
                logger.warning("LLM não encontrou produtos físicos nos snippets.")
            return result

        except Exception as e:
            logger.error(f"Falha na análise LLM: {e}")
            return MarketAnalysisResult(
                top_opportunities=[], market_mood="Estável", strategy_advice="Erro na LLM"
            )
