"""Modelos de banco de dados (SQLModel)."""
from datetime import datetime, timezone
from typing import Optional

from sqlmodel import SQLModel, Field


class SentProduct(SQLModel, table=True):
    """Produto já enviado — evita duplicação."""
    __tablename__ = "sent_product"
    id: Optional[int] = Field(default=None, primary_key=True)
    product_name: str = Field(index=True)
    virality_score: int
    sent_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ProductPerformance(SQLModel, table=True):
    """Métricas de desempenho de produtos postados."""
    __tablename__ = "product_performance"
    id: Optional[int] = Field(default=None, primary_key=True)
    product_name: str = Field(index=True)
    source_url: str
    posted_at: datetime
    views: int = 0
    clicks: int = 0
    orders: int = 0
    commission_earned: float = 0.0
    items_sold: int = 0
    last_updated: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ScheduledPost(SQLModel, table=True):
    """Post pronto para publicação (foto + legenda + link curto).

    O agente só agenda; quem publica é o ``SchedulerService``.
    """
    __tablename__ = "scheduled_posts"
    id: Optional[int] = Field(default=None, primary_key=True)
    product_name: str
    item_id: Optional[str] = Field(default=None, index=True)
    image_url: str = ""
    caption: str = ""
    affiliate_link: str = ""
    scheduled_time: datetime
    status: str = "pending"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    posted_at: Optional[datetime] = None


class PriceHistory(SQLModel, table=True):
    """Histórico de preços capturados por produto (para regra de promoção real)."""

    __tablename__ = "price_history"
    id: Optional[int] = Field(default=None, primary_key=True)
    product_id: str = Field(index=True, description="ID do item na Shopee.")
    price: float = Field(..., description="Preço capturado no momento.")
    captured_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
