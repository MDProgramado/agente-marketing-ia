"""Serviço de geração de legendas via LLM."""
from loguru import logger
from openai import AsyncOpenAI

from models.schemas import ProductOpportunity
from config.settings import settings


class CaptionService:
    """Gera legendas criativas para produtos usando LLM."""

    def __init__(self, openai_client: AsyncOpenAI, model: str = "openai/gpt-4o-mini"):
        self.client = openai_client
        self.model = model

    async def generate(self, product: ProductOpportunity, tone: str = "entusiasmado") -> str:
        """Gera legenda para o produto. Fallback para template em caso de erro."""
        logger.info(f"✍️ [LEGENDA] Gerando legenda para {product.product_name}")

        prompt = f"""
        Produto: {product.product_name}
        Score de viralidade: {product.virality_score}/100
        Público-alvo: {product.target_audience}
        Gancho de marketing: {product.marketing_hook}
        Hashtags sugeridas: {' '.join(product.hashtags[:5])}

        Gere uma legenda em português para este produto. A legenda deve:
        - Ter até 200 caracteres.
        - Usar emojis relevantes.
        - Incluir um call-to-action (ex.: "Corre que é sucesso!").
        - Incorporar as hashtags no final.
        - Tom: {tone}.

        Retorne apenas a legenda, sem explicações adicionais.
        """

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Você é um redator criativo especializado em marketing "
                            "para redes sociais. Suas legendas são curtas, impactantes "
                            "e usam linguagem jovem."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=150,
            )
            caption = response.choices[0].message.content.strip()
            logger.success(f"✅ Legenda gerada: {caption[:80]}...")
            return caption

        except Exception as e:
            logger.error(f"Falha ao gerar legenda: {e}")
            return self._fallback_caption(product)

    @staticmethod
    def _fallback_caption(product: ProductOpportunity) -> str:
        """Template de fallback quando a LLM falha."""
        return (
            f"🔥 {product.product_name.upper()} imperdível! "
            f"{product.marketing_hook}\n\n"
            f"{' '.join(product.hashtags[:5])}"
        )
