"""Modelos de banco de dados (SQLModel).

O schema de bancos legados é levado até aqui por ``models/migrations.py``.
"""
from datetime import UTC, datetime

from sqlalchemy import UniqueConstraint
from sqlmodel import Field, SQLModel


def _now() -> datetime:
    return datetime.now(UTC)


class SentProduct(SQLModel, table=True):
    """Produto já agendado/enviado (um por item): base do cooldown de republicação.

    ``item_id`` é a chave de dedup (Shopee: itemId puro; outros: "fonte:id").
    Linhas legadas (antes da migração 002) têm ``item_id`` nulo.
    """
    __tablename__ = "sent_product"
    id: int | None = Field(default=None, primary_key=True)
    item_id: str | None = Field(default=None, unique=True, index=True)
    product_name: str = Field(index=True)
    score: int = 0
    niche: str | None = None
    sent_at: datetime = Field(default_factory=_now)
    # Último envio (cooldown de republicação): data e preço que o público viu.
    last_sent_at: datetime | None = None
    last_sent_price: float | None = None


class ScheduledPost(SQLModel, table=True):
    """Um post: o que foi (ou será) publicado, onde, com qual link e a que preço.

    Status: draft → pending → sending → published | failed | unknown;
    também link_refused, cancelled, expired.
    """
    __tablename__ = "scheduled_posts"
    id: int | None = Field(default=None, primary_key=True)
    product_name: str
    item_id: str | None = Field(default=None, index=True)
    shop_id: str | None = None
    niche: str | None = Field(default=None, index=True)
    channel_id: str | None = Field(default=None, index=True)
    sub_ids: str | None = None  # JSON: lista de sub_ids enviados à Shopee
    price: float | None = None
    image_url: str = ""
    caption: str = ""
    affiliate_link: str = ""
    scheduled_time: datetime
    status: str = Field(default="pending", index=True)
    created_at: datetime = Field(default_factory=_now)
    sending_at: datetime | None = None
    posted_at: datetime | None = None
    telegram_message_id: int | None = None
    # Marketplace de origem (models.offer.SOURCES).
    source: str = "shopee"
    # Cupom anexado (sempre vindo da tabela coupon, nunca do LLM). Post com
    # cupom só sai se coupon_valid_until ainda estiver no futuro.
    coupon_code: str | None = None
    coupon_valid_until: datetime | None = None
    # Oferta relâmpago: expira por deal_ends_at, não pelo TTL normal.
    deal_kind: str = Field(default="regular", index=True)
    deal_ends_at: datetime | None = None
    # Destino: "telegram" (publicado pelo scheduler) ou "whatsapp". No WhatsApp,
    # channel_id diz como sai: "wa:<nicho>" = fila assistida (wa_queued →
    # wa_batched); "...@g.us" = grupo, pelo WAHA (pending → sending → published).
    destination: str = Field(default="telegram", index=True)
    batch_id: int | None = Field(default=None, index=True)
    # Item do WhatsApp: post do Telegram de origem (aprovação/rejeição valem para os dois).
    parent_post_id: int | None = Field(default=None, index=True)
    # Id da mensagem no grupo do WhatsApp (texto; o do Telegram é inteiro).
    wa_message_id: str | None = None
    # Score da oferta quando o post nasceu (destaques do WhatsApp, estatísticas).
    score: int | None = None
    # Grupo do WhatsApp em lote: id do primeiro item da mensagem (todos os itens
    # dela têm o mesmo; None = saiu sozinho) e a linha da oferta no lote.
    wa_batch_id: int | None = Field(default=None, index=True)
    wa_line: str = ""


class WhatsAppBatch(SQLModel, table=True):
    """Lote de ofertas do WhatsApp entregue ao admin para postar no Canal.

    Status: closed → delivering → delivered_admin → posted.
    ``slot`` (data+hora local do fechamento) garante um lote por nicho por horário.
    """
    __tablename__ = "whatsapp_batch"
    # Um lote por nicho por horário, garantido pelo banco (não só pela checagem no código).
    __table_args__ = (UniqueConstraint("niche", "slot", name="uq_whatsapp_batch_slot"),)
    id: int | None = Field(default=None, primary_key=True)
    niche: str = Field(index=True)
    slot: str = Field(index=True)
    status: str = Field(default="closed", index=True)
    text: str = ""
    item_count: int = 0
    created_at: datetime = Field(default_factory=_now)
    delivered_at: datetime | None = None
    posted_at: datetime | None = None
    admin_message_ids: str | None = None  # JSON
    # Legado: envio automático com Baileys (removido). Ninguém mais grava aqui.
    auto_status: str | None = None
    auto_sent_at: datetime | None = None


class ChannelPause(SQLModel, table=True):
    """Canal pausado (pause_channel): o scheduler não publica nele até ``paused_until``."""
    __tablename__ = "channel_pause"
    channel_id: str = Field(primary_key=True)
    paused_until: datetime
    reason: str = ""
    updated_at: datetime = Field(default_factory=_now)


class AuditLog(SQLModel, table=True):
    """Auditoria das ações do operador (ferramentas MCP)."""
    __tablename__ = "audit_log"
    id: int | None = Field(default=None, primary_key=True)
    at: datetime = Field(default_factory=_now, index=True)
    actor: str = "mcp"
    tool: str = Field(index=True)
    args: str = ""  # JSON, sem segredos
    ok: bool = True
    result: str = ""


class AppState(SQLModel, table=True):
    """Chave/valor pequeno para estado do processo (ex.: offset do getUpdates)."""
    __tablename__ = "app_state"
    key: str = Field(primary_key=True)
    value: str = ""
    updated_at: datetime = Field(default_factory=_now)


class AffiliateConversion(SQLModel, table=True):
    """Uma conversão do conversionReport da Shopee, atribuída a um post via sub_id.

    Guardar por conversão (upsert pelo id da Shopee) torna o job de métricas
    idempotente e permite recalcular os totais mesmo fora da janela consultada.
    """
    __tablename__ = "affiliate_conversion"
    conversion_id: str = Field(primary_key=True)
    post_id: int | None = Field(default=None, index=True)
    utm_content: str = ""
    # Status da conversão como veio da Shopee (PENDING/COMPLETED/CANCELLED).
    status: str | None = None
    # Pedidos e itens NÃO cancelados.
    orders: int = 0
    items_sold: int = 0
    # Comissão líquida não cancelada (= pendente + concluída).
    net_commission: float = 0.0
    commission_pending: float = 0.0
    commission_completed: float = 0.0
    commission_cancelled: float = 0.0
    purchase_time: datetime | None = None
    updated_at: datetime = Field(default_factory=_now)


class ProductPerformance(SQLModel, table=True):
    """Métricas agregadas por post (atualizadas por core/metrics.py)."""
    __tablename__ = "product_performance"
    id: int | None = Field(default=None, primary_key=True)
    post_id: int | None = Field(default=None, unique=True, index=True)
    product_name: str = Field(index=True)
    source_url: str
    niche: str | None = Field(default=None, index=True)
    channel_id: str | None = Field(default=None, index=True)
    posted_at: datetime
    views: int = 0
    clicks: int = 0
    orders: int = 0
    # Comissão de pedidos CONCLUÍDOS (confirmada). Cancelados não entram.
    commission_earned: float = 0.0
    # Comissão de pedidos ainda pendentes (pode virar concluída ou cancelada).
    commission_pending: float = 0.0
    items_sold: int = 0
    last_updated: datetime = Field(default_factory=_now)


class Coupon(SQLModel, table=True):
    """Cupom cadastrado pelo admin. Única fonte de código de cupom nos posts.

    Escopo, do mais específico ao mais geral: ``item_id`` > ``niche`` > global
    (ambos nulos). ``valid_until`` é obrigatório: cupom sem validade não é usado.
    """
    __tablename__ = "coupon"
    id: int | None = Field(default=None, primary_key=True)
    source: str = Field(default="shopee", index=True)
    code: str
    description: str = ""
    min_value: float | None = None
    valid_until: datetime
    niche: str | None = Field(default=None, index=True)
    item_id: str | None = Field(default=None, index=True)
    active: bool = True
    # active (vale nos posts) | pending_review (veio do Hermes/MCP: espera o
    # admin no bot) | rejected. Só "active" entra em post.
    status: str = Field(default="active", index=True)
    created_at: datetime = Field(default_factory=_now)


class PriceHistory(SQLModel, table=True):
    """Observações de preço: um registro por (fonte, item, dia local), com o MENOR preço do dia.

    Alimentado por TODO resultado de busca/watchlist, antes de qualquer filtro,
    para que a regra de queda real (services/price_history.py) tenha base.
    ``product_id`` é o id do item no marketplace (sem prefixo).
    """

    __tablename__ = "price_history"
    __table_args__ = (UniqueConstraint("source", "product_id", "day", name="uq_price_history_obs"),)
    id: int | None = Field(default=None, primary_key=True)
    source: str = Field(default="shopee", index=True)
    product_id: str = Field(index=True, description="ID do item no marketplace.")
    shop_id: str | None = None
    niche: str | None = None
    price: float = Field(..., description="Menor preço observado no dia.")
    day: str = Field(index=True, description="Dia local (TIMEZONE), AAAA-MM-DD.")
    captured_at: datetime = Field(default_factory=_now)


class MlCoupon(SQLModel, table=True):
    """Cupom do canal oficial de afiliados do ML no Telegram (services/ml_coupons.py).

    Separado de ``coupon`` (cupons do admin): estes trazem tipo/valor/teto e o
    link da lista de produtos elegíveis; o preço com eles é sempre ESTIMATIVA.
    Valores em reais/percentual guardados como float (no máximo 2 casas) e
    lidos de volta como Decimal. ``valid_until`` em UTC.
    """

    __tablename__ = "ml_coupon"
    __table_args__ = (UniqueConstraint("code", "valid_until", name="uq_ml_coupon_code_validade"),)
    id: int | None = Field(default=None, primary_key=True)
    code: str = Field(index=True)
    kind: str  # "pct" | "fixed"
    value: float
    min_purchase: float
    max_discount: float | None = None
    category: str | None = None
    valid_until: datetime = Field(index=True)
    scope: str = "desconhecido"  # "categoria" | "elegiveis" | "desconhecido"
    link: str | None = None
    source_msg_id: int = Field(index=True)
    # ativo | vencido (valid_until no passado).
    status: str = Field(default="ativo", index=True)
    created_at: datetime = Field(default_factory=_now)
    # Quando o CouponJob já tentou gerar posts com ele (None = ainda não).
    posts_checked_at: datetime | None = None


class NicheCache(SQLModel, table=True):
    """Nicho já classificado para um item_id (LLM do cupom), com expiração.

    Evita perguntar ao LLM de novo pelo mesmo produto por 30 dias.
    ``niche`` é None quando a classificação foi "nenhum".
    """

    __tablename__ = "niche_cache"
    item_id: str = Field(primary_key=True, index=True)
    niche: str | None = None
    expires_at: datetime = Field(index=True)


class OnDemandRequest(SQLModel, table=True):
    """Pedido do operador (MCP/Hermes) que o agente executa: busca ou publicação sob demanda.

    O servidor MCP não tem as chaves da Shopee, do ml_service nem do bot: ele grava
    o pedido aqui e espera; o agente (core/on_demand.py) executa e grava o resultado.
    Status: queued → running → done | error; ``expired`` se o MCP desistiu de esperar.
    """

    __tablename__ = "on_demand_request"
    id: int | None = Field(default=None, primary_key=True)
    kind: str = Field(index=True)  # "search" | "publish"
    args: str = "{}"  # JSON
    actor: str = ""
    status: str = Field(default="queued", index=True)
    result: str = ""  # JSON
    error: str = ""
    created_at: datetime = Field(default_factory=_now, index=True)
    finished_at: datetime | None = None


class OnDemandOffer(SQLModel, table=True):
    """Oferta achada por uma busca sob demanda, à espera de publish_offers (id público "b<id>")."""

    __tablename__ = "on_demand_offer"
    id: int | None = Field(default=None, primary_key=True)
    request_id: int = Field(index=True)
    offer: str  # JSON da models.offer.Offer
    category: str
    groups: str = "[]"  # JSON
    score: int = 0
    created_at: datetime = Field(default_factory=_now)
    expires_at: datetime = Field(index=True)
    published_at: datetime | None = None


class StockCandidate(SQLModel, table=True):
    """Oferta aprovada pela busca, à espera da vez de publicar no grupo (core/stock.py).

    Uma linha por oferta e grupo de destino. Status: candidate → scheduled (virou
    post) | discarded (barrada na hora de publicar) | expired (ESTOQUE_TTL_HOURS).
    Link de afiliado e legenda só nascem na publicação.
    """

    __tablename__ = "stock_candidate"
    id: int | None = Field(default=None, primary_key=True)
    source: str = Field(index=True)
    item_id: str = Field(index=True)
    group: str = Field(index=True)
    category: str
    offer: str  # JSON da models.offer.Offer
    score: int = Field(default=0, index=True)
    price: float | None = None
    status: str = Field(default="candidate", index=True)
    reason: str = ""
    post_id: int | None = None
    created_at: datetime = Field(default_factory=_now, index=True)
    updated_at: datetime = Field(default_factory=_now)
    expires_at: datetime = Field(index=True)
