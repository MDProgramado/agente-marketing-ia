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
        Score: {product.score}/100
        Preço: R${product.price if product.price is not None else 'não informado'}
        Desconto: {product.discount if product.discount is not None else 'não informado'}%
        Comissão: R${product.commission if product.commission is not None else 'não informado'}
        Vendas: {product.sales if product.sales is not None else 'não informado'}
        Nota: {product.rating if product.rating is not None else 'não informado'}/5

        Gere uma legenda em português para este produto de afiliado Shopee. A legenda deve:
        - Ter até 200 caracteres.
        - Usar emojis relevantes.
        - Incluir um call-to-action (ex.: "Corre que é sucesso!").
        - Mencionar o preço e o desconto, se disponíveis.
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
        desconto = f" com {product.discount}% de desconto" if product.discount else ""
        preco = f" por R${product.price}" if product.price else ""
        return (
            f"🔥 {product.product_name.upper()}{desconto}{preco}! "
            f"Oferta imperdível na Shopee. Corre que é sucesso! #Shopee #Oferta"
        )
