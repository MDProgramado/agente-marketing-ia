"""Schemas Pydantic para dados intermediários do agente."""


from pydantic import BaseModel, Field


class ProductOpportunity(BaseModel):
    """Oportunidade de produto descoberta pela API da Shopee.

    O ``score`` é calculado de forma determinística a partir de dados reais
    (vendas, nota, desconto, comissão) e nunca pela LLM.
    """

    product_name: str = Field(..., description="Nome curto do produto.")
    score: int = Field(..., ge=0, le=100, description="Score determinístico 0-100.")
    source_url: str | None = Field(
        None, description="offerLink devolvido pela Shopee (não é postado)."
    )
    product_link: str | None = Field(
        None, description="productLink da Shopee; origem do link curto com sub_ids."
    )
    price: float | None = Field(None, description="Preço atual do produto.")
    discount: float | None = Field(
        None, description="Percentual de desconto (0-100)."
    )
    commission: float | None = Field(
        None, description="Comissão oferecida pela Shopee."
    )
    sales: int | None = Field(None, description="Vendas acumuladas do produto.")
    rating: float | None = Field(
        None, ge=0, le=5, description="Avaliação média do produto (0-5)."
    )
    image: str | None = Field(None, description="URL da imagem do produto.")
    shop_id: str | None = Field(None, description="ID da loja na Shopee.")
    item_id: str | None = Field(None, description="ID do item na Shopee.")
    niche: str | None = Field(None, description="Grupo de destino (config/routing.py).")

