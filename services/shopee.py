"""Serviço de integração com Shopee Affiliate API."""
from typing import Optional

from loguru import logger

from config.settings import settings

# Import opcional — agente funciona sem esse pacote
try:
    from shopee_affiliate import client as shopee_client_module
    SHOPEE_AVAILABLE = True
except ImportError:
    SHOPEE_AVAILABLE = False
    logger.warning(
        "Pacote 'shopee_affiliate' não instalado. "
        "Links de afiliado não serão gerados."
    )


class ShopeeService:
    """Gera links de afiliado via Shopee Affiliate API."""

    def __init__(self):
        self.client = None
        if (
            SHOPEE_AVAILABLE
            and settings.shopee_api_app_id
            and settings.shopee_api_secret
        ):
            try:
                self.client = shopee_client_module.create_async_client(
                    partner_id=settings.shopee_api_app_id,
                    partner_key=settings.shopee_api_secret,
                )
                logger.info("✅ Cliente Shopee Affiliate configurado.")
            except Exception as e:
                logger.error(f"Falha ao criar cliente Shopee: {e}")
        else:
            logger.warning(
                "Credenciais da Shopee não configuradas ou pacote não disponível. "
                "Links de afiliado não serão gerados."
            )

    @property
    def is_available(self) -> bool:
        """Retorna True se o cliente Shopee está configurado."""
        return self.client is not None

    async def generate_affiliate_link(self, shopee_url: str) -> Optional[str]:
        """Gera link de afiliado encurtado. Retorna None se falhar."""
        if not self.is_available:
            return None

        if not shopee_url or not shopee_url.startswith("https://shopee.com.br"):
            return None

        try:
            short_url = await self.client.generate_short_url(shopee_url)
            logger.info(f"🔗 Link de afiliado gerado: {short_url}")
            return short_url
        except Exception as e:
            logger.warning(f"Erro ao gerar link de afiliado: {e}")
            return None
