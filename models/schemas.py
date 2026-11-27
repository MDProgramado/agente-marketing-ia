"""Schemas Pydantic para dados intermediários do agente."""

from typing import List, Optional

from pydantic import BaseModel, Field


class ProductOpportunity(BaseModel):
    """Oportunidade de produto descoberta pela API da Shopee.

    O ``score`` é calculado de forma determinística a partir de dados reais
    (vendas, nota, desconto, comissão) e nunca pela LLM.
    """

    product_name: str = Field(..., description="Nome curto do produto.")
    score: int = Field(..., ge=0, le=100, description="Score determinístico 0-100.")
    source_url: Optional[str] = Field(
        None, description="offerLink devolvido pela Shopee (não é postado)."
    )
    product_link: Optional[str] = Field(
        None, description="productLink da Shopee; origem do link curto com sub_ids."
    )
    price: Optional[float] = Field(None, description="Preço atual do produto.")
    discount: Optional[float] = Field(
        None, description="Percentual de desconto (0-100)."
    )
    commission: Optional[float] = Field(
        None, description="Comissão oferecida pela Shopee."
    )
    sales: Optional[int] = Field(None, description="Vendas acumuladas do produto.")
    rating: Optional[float] = Field(
        None, ge=0, le=5, description="Avaliação média do produto (0-5)."
    )
    image: Optional[str] = Field(None, description="URL da imagem do produto.")
    shop_id: Optional[str] = Field(None, description="ID da loja na Shopee.")
    item_id: Optional[str] = Field(None, description="ID do item na Shopee.")


class ViralMoment(BaseModel):
    """Momento viral identificado na transcrição do vídeo."""

    start: float = Field(..., description="Tempo de início em segundos.")
    end: float = Field(..., description="Tempo de fim em segundos.")
    reason: str = Field(..., description="Justificativa para o corte.")


class ViralMomentsResult(BaseModel):
    """Lista de momentos virais para edição de vídeo."""

    moments: List[ViralMoment] = Field(
        ..., description="Lista de intervalos virais, ordenados por impacto."
    )
