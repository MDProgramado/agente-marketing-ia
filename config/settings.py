"""Configuração centralizada do agente de marketing."""
import json
import re
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

_GROUP_JID = re.compile(r"^\d+(-\d+)?@g\.us$")


def _parse_json_map(value: Any, name: str, example: str, hint: str) -> Any:
    """Texto do .env com JSON {"nicho": "id"} → dict, com erro legível."""
    if not isinstance(value, str):
        return value
    if not value.strip():
        return {}
    if "…" in value or "..." in value:
        raise ValueError(f"{name} ainda tem o texto de exemplo ('…' ou '...'). {hint}")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{name} não é JSON válido ({exc.msg}, posição {exc.pos}). "
            f"Formato: {example} (aspas duplas, numa linha, sem vírgula sobrando)."
        ) from None
    if not isinstance(parsed, dict):
        raise ValueError(f'{name} deve ser um objeto JSON, ex.: {example}')
    return parsed


# Chaves de nicho antigas ignoradas, por variável (o agente avisa e pede a troca).
LEGACY_KEYS: dict[str, list[str]] = {}


def _by_group(value: dict[str, str], name: str) -> dict[str, str]:
    """Chaves do .env → ids dos grupos de config/routing.py ("pet" vale como "grupo_pet")."""
    from config.routing import GROUPS, LEGACY_NICHES, resolve_group

    out: dict[str, str] = {}
    LEGACY_KEYS[name] = []
    for key, chat in value.items():
        group = resolve_group(str(key))
        if group is None and str(key).strip().lower() in LEGACY_NICHES:
            LEGACY_KEYS[name].append(str(key))
            continue
        if group is None:
            raise ValueError(
                f"{name}: {key!r} não é um grupo; válidos: {sorted(GROUPS)} "
                "(os nichos antigos viraram grupos, ver config/routing.py)"
            )
        if group in out:
            raise ValueError(f"{name}: o grupo {group} aparece duas vezes")
        out[group] = str(chat).strip()
    return out


class Settings(BaseSettings):
    """Configurações do agente, carregadas do .env."""

    # APIs externas
    # Obrigatórias para o AGENTE (validadas em MarketingAgent); opcionais aqui
    # para que dashboard e servidor MCP rodem sem receber segredos.
    openrouter_api_key: str = ""
    telegram_bot_token: str = ""

    # Canais por grupo (config/routing.py): JSON {"grupo": "chat_id"}, ex.:
    # TELEGRAM_CHANNELS={"grupo_pet":"-1001234567890","grupo_tecnologia":"@meu_canal_tech"}
    # A oferta vai para o canal de cada grupo de destino; grupos sem canal são ignorados.
    # NoDecode: o JSON é lido pelo validador abaixo, que dá um erro legível.
    telegram_channels: Annotated[dict[str, str], NoDecode] = {}
    # Descontinuado (substituído por TELEGRAM_CHANNELS); lido só para avisar.
    telegram_chat_id: str = ""

    # Frequência de postagem (por canal)
    max_posts_per_channel_per_day: int = 8
    min_minutes_between_posts: int = 60
    # Janela de publicação no fuso abaixo: [início, fim) em horas (0-24). Vale
    # para o Telegram, o estoque (core/stock.py) e o WhatsApp. No .env:
    # PUBLISH_START_HOUR e PUBLISH_END_HOUR (POSTING_HOURS_* ainda vale, nome antigo).
    posting_hours_start: int = Field(8, validation_alias=AliasChoices("publish_start_hour", "posting_hours_start"))
    posting_hours_end: int = Field(23, validation_alias=AliasChoices("publish_end_hour", "posting_hours_end"))
    timezone: str = "America/Sao_Paulo"
    # Posts pendentes há mais que isso viram "expired" (preço pode ter mudado).
    pending_ttl_hours: int = 24
    # Posts aguardando aprovação há mais que isso expiram (com o item do WhatsApp ligado).
    approval_ttl_hours: int = 48

    # Pista de ofertas relâmpago (deal_kind="flash"), separada da fila normal:
    # busca a cada FLASH_POLL_MINUTES (só em marketplaces que identificam
    # relâmpago), só posta se faltar >= FLASH_MIN_REMAINING_MINUTES para o fim,
    # tem prioridade sobre a fila normal, não conta no limite diário normal e
    # tem limite próprio por canal. Expira pelo deal_ends_at, não pelo TTL.
    flash_poll_minutes: int = 15
    flash_min_remaining_minutes: int = 30
    flash_max_posts_per_day: int = 4

    # Chat privado do admin com o bot (recebe os lotes do WhatsApp e aceita
    # comandos como /feito). Descubra com scripts/debug_telegram.py.
    admin_chat_id: str = ""

    # Fila ASSISTIDA do WhatsApp: o agente monta lotes por nicho e entrega ao
    # admin no Telegram para colar no Canal do WhatsApp. Nada é enviado ao
    # WhatsApp automaticamente por aqui.
    whatsapp_enabled: bool = False
    whatsapp_digest_size: int = 4
    # Horas locais (TIMEZONE) em que os lotes fecham, ex.: "9,13,19".
    whatsapp_digest_hours: Annotated[list[int], NoDecode] = [9, 13, 19]
    whatsapp_item_ttl_hours: int = 24
    whatsapp_digest_title: str = "🔥 *Ofertas de {nicho}* — {data}"
    # Descontinuada (envio com Baileys, substituído por WHATSAPP_MODE=waha); lida só para avisar.
    whatsapp_auto: str = ""
    whatsapp_digest_footer: str = (
        "_Links de afiliado: posso receber comissão pelas compras, sem custo extra para você. "
        "Preços e estoque podem mudar a qualquer momento._"
    )

    # Modo do WhatsApp: "fila" (assistida, acima; liga com WHATSAPP_ENABLED) ou
    # "waha" (as ofertas vão em mensagens ao grupo do nicho, em lotes; NÃO OFICIAL).
    whatsapp_mode: Literal["fila", "waha"] = "fila"
    # Grupos por grupo de destino (config/routing.py): JSON {"grupo_pet": "1203...@g.us"}
    # (scripts/waha_groups.py). Grupo sem id aqui não vai para o WhatsApp.
    whatsapp_groups: Annotated[dict[str, str], NoDecode] = {}
    whatsapp_max_per_group_per_day: int = 6
    whatsapp_max_per_day: int = 30
    whatsapp_min_minutes_per_group: int = 30
    # Entre quaisquer dois envios, com variação aleatória de ±30%.
    whatsapp_min_seconds_between: int = 180
    # Rodada do laço próprio do WhatsApp (independente do scheduler): no máximo 1 envio por rodada.
    whatsapp_tick_seconds: int = 30
    # Início do aquecimento do número (AAAA-MM-DD); vazio = sem aquecimento.
    whatsapp_warmup_start: date | None = None
    # Lote: até N ofertas prontas do mesmo grupo numa mensagem de texto (1 = uma
    # oferta por mensagem, com foto). Cada lote conta como 1 mensagem nos limites.
    whatsapp_batch_size: int = 5
    # Com lote: as ofertas de maior score do dia em cada grupo saem sozinhas, com foto.
    whatsapp_highlights_per_day: int = 3

    # WAHA (API HTTP do WhatsApp, container próprio; docs/WHATSAPP.md). O agente
    # só tem a chave da API: a sessão do WhatsApp fica no container do WAHA.
    waha_url: str = "http://waha:3000"
    waha_api_key: str = ""
    waha_session: str = "default"

    # Dashboard (HTTP Basic). Sem senha o dashboard não sobe.
    dashboard_user: str = "admin"
    dashboard_password: str = ""

    # Arquivo de heartbeat do agente (healthcheck do container). Vazio = desligado.
    heartbeat_path: str = ""

    # Banco de dados
    database_url: str = "sqlite+aiosqlite:///marketing_agent.db"

    # Shopee (obrigatórias: ShopeeService falha ao iniciar sem elas)
    shopee_api_app_id: str = ""
    shopee_api_secret: str = ""

    # Timing do agente
    cycle_interval_hours: int = 6
    scheduler_interval_seconds: int = 600

    # Score determinístico (pesos devem somar 1.0)
    score_weight_sales: float = 0.40
    score_weight_rating: float = 0.30
    score_weight_discount: float = 0.20
    score_weight_commission: float = 0.10

    # Máximo de produtos agendados por ciclo (os de maior score). Só no CICLO_MODO=direto.
    max_posts_per_cycle: int = 3

    # Ciclo (core/stock.py): "estoque" busca em lote e guarda candidatas por grupo,
    # que um laço próprio publica aos poucos; "direto" é o ciclo antigo (uma busca
    # por ciclo, publicada na hora).
    ciclo_modo: Literal["estoque", "direto"] = "estoque"
    # Meta de posts por grupo por dia no Telegram (o teto continua sendo
    # MAX_POSTS_PER_CHANNEL_PER_DAY e o intervalo, MIN_MINUTES_BETWEEN_POSTS).
    telegram_target_per_group_per_day: int = 30
    # Buscas por grupo em cada ciclo e no ciclo inteiro (os grupos mais atrasados primeiro).
    searches_per_cycle: int = 4
    max_searches_per_cycle: int = 16
    # Garantia mínima: grupo sem busca há mais de N horas passa na frente no ciclo
    # e busca mesmo com o estoque cheio.
    group_max_hours_without_search: int = 6
    # Resultados pedidos por busca (a Shopee devolve no máximo 50; o ML, 100).
    search_results_per_query: int = 50
    # Candidata no estoque vence depois de N horas.
    estoque_ttl_hours: int = 24
    # Rodada do laço que publica o estoque.
    stock_tick_seconds: int = 60

    # Legenda: "llm" (frase de copy do LLM) ou "template" (só os dados da
    # oferta, sem LLM: título, preço, desconto, nota e link).
    legenda_modo: Literal["llm", "template"] = "llm"

    # Quase duplicados: títulos com similaridade >= limite (0-1) são pulados,
    # no mesmo ciclo e contra posts do nicho nos últimos N dias.
    near_duplicate_threshold: float = 0.5
    near_duplicate_days: int = 7

    # Aprovação humana: com true, posts ficam em "awaiting_approval" até
    # approve_post (MCP/Hermes); sem aprovação, nada é publicado.
    require_approval: bool = False

    # Alerta de saúde: erros seguidos da Shopee a partir dos quais avisar.
    shopee_error_alert_threshold: int = 3
    # Watchdog (core/health.py): canal pausado há mais de N horas, lote do
    # WhatsApp sem /feito há N horas, e queda de pedidos só em nicho com pelo
    # menos N pedidos/semana de média (abaixo disso é ruído).
    health_pause_alert_hours: int = 24
    health_batch_alert_hours: int = 12
    health_min_weekly_orders: float = 5

    # Filtro de score mínimo para postar
    min_score: int = 75

    # Regra de promoção: preço atual deve estar X% abaixo da mediana dos últimos N dias
    # (legado, usados só por services.scoring.is_real_promotion; o agente usa os de baixo)
    price_drop_min_pct: int = 20
    price_history_days: int = 30

    # Queda real com histórico próprio (services/price_history.py):
    # mínimo de observações na janela
    price_history_min_points: int = 5
    # a base precisa cobrir pelo menos N dias (da observação mais antiga até hoje)
    price_history_min_days: int = 7
    # janela de observações consideradas, em dias
    price_history_window_days: int = 30
    # dias recentes excluídos da referência (anti-inflação antes da "promoção")
    price_ref_exclude_recent_days: int = 3
    # mínimo de observações que sobram para a referência (fora dos dias recentes)
    price_ref_min_basis_points: int = 3
    # o preço atual precisa ficar abaixo deste percentil da janela (anti "preço habitual")
    real_promo_max_percentile: float = 25
    # queda mínima, em %, sobre a mediana para ser promoção real
    real_promo_min_drop_pct: float = 10
    # cooldown: item enviado há menos de N dias só volta com queda real...
    repost_cooldown_days: int = 14
    # ...e pelo menos X% abaixo do preço do último envio
    repost_min_drop_pct: float = 10

    # Watchlist diária: reconsulta o preço dos itens já vistos (fora do horário de postagem).
    # itens vistos nos últimos N dias entram na watchlist
    watchlist_days: int = 30
    # máximo de itens consultados por execução
    watchlist_max_items_per_run: int = 200
    # hora local (TIMEZONE) em que a watchlist roda
    watchlist_hour: int = 3
    # pausa entre consultas por item (rate limit do marketplace)
    watchlist_request_interval_seconds: float = 1.0
    # observações de preço mais antigas que N dias são apagadas
    price_history_retention_days: int = 90

    # Ordenação da busca na Shopee (productOfferV2 sortType): 2 = mais vendidos,
    # 0 = relevância. Mais vendidos tende a passar no MIN_SCORE.
    shopee_sort_type: int = 2
    # Só ofertas do programa AMS (isAMSOffer: true, comissão extra do vendedor).
    shopee_ams_only: bool = True
    # Desconto mínimo (priceDiscountRate, %) para uma oferta da busca seguir; 0 desliga.
    shopee_min_discount_pct: float = 10.0

    # Mercado Livre automático (ml_service na VPS, ver docs/ML_SERVICE.md).
    # Sem ML_SERVICE_URL o ML continua só pelo /ml manual.
    ml_service_url: str = ""
    ml_service_token: str = ""
    # Link de afiliado gerado é reaproveitado por item durante N horas (0 = sem cache).
    ml_link_cache_hours: float = 24
    # Alerta de saúde: erros seguidos do ml_service (busca ou link) a partir dos quais avisar.
    # Sessão expirada no Chrome do serviço alerta já no primeiro erro.
    ml_error_alert_threshold: int = 3
    # Score mínimo só para ofertas do ML (0-100). Vazio = usa MIN_SCORE.
    ml_min_score: int | None = None

    # Cupons do canal oficial de afiliados do ML (docs/CUPONS.md). O serviço
    # coupon_reader grava as mensagens em <COUPONS_DIR>/inbox; o agente lê a
    # cada COUPON_POLL_MINUTES. Desligado por padrão.
    coupons_enabled: bool = False
    coupons_dir: str = "data/coupons"
    coupon_poll_minutes: int = 2
    # Posts gerados por cupom novo (os de maior desconto efetivo) e se vão para aprovação.
    coupon_max_posts_per_coupon: int = 2
    # Critério próprio dos posts com cupom (no lugar do score normal do ML):
    # desconto efetivo mínimo (%, preço estimado com o cupom contra o preço
    # anterior ou o atual) e nota mínima (sem nota = passa).
    coupon_min_effective_discount: float = 20.0
    coupon_min_rating: float = 4.0
    coupon_require_approval: bool = True
    # Fontes de descoberta do ciclo, em rodízio: "shopee" ou "shopee,mercadolivre".
    discovery_sources: Annotated[list[str], NoDecode] = ["shopee"]

    # Métricas: job que consulta conversionReport da Shopee
    metrics_interval_hours: int = 6
    metrics_lookback_days: int = 30

    # Modelo LLM (usado apenas para copy/legenda)
    llm_model: str = "openai/gpt-4o-mini"

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True,
    )

    @field_validator("telegram_channels", mode="before")
    @classmethod
    def _parse_channels(cls, value: Any) -> Any:
        return _parse_json_map(
            value, "TELEGRAM_CHANNELS", '{"grupo_pet":"-1001234567890","grupo_casa":"-1009876543210"}',
            'Troque pelos chat_id reais, ex.: {"grupo_pet":"-1001234567890"}. Rode: python scripts/debug_telegram.py',
        )

    @field_validator("telegram_channels")
    @classmethod
    def _niches_conhecidos(cls, value: dict[str, str]) -> dict[str, str]:
        value = _by_group(value, "TELEGRAM_CHANNELS")
        vazios = sorted(k for k, v in value.items() if not v)
        if vazios:
            raise ValueError(f"TELEGRAM_CHANNELS sem chat_id para {vazios}")
        return value

    @field_validator("ciclo_modo", "legenda_modo", mode="before")
    @classmethod
    def _modo_minusculo(cls, value: Any, info) -> Any:
        # Vazio no .env é o mesmo que não definir.
        if isinstance(value, str):
            return value.strip().lower() or cls.model_fields[info.field_name].default
        return value

    @field_validator("whatsapp_mode", mode="before")
    @classmethod
    def _modo_whatsapp(cls, value: Any) -> Any:
        # WHATSAPP_MODE= (vazio no .env) é o mesmo que não definir.
        if isinstance(value, str):
            return value.strip().lower() or "fila"
        return value

    @field_validator("whatsapp_groups", mode="before")
    @classmethod
    def _parse_grupos(cls, value: Any) -> Any:
        return _parse_json_map(
            value, "WHATSAPP_GROUPS", '{"grupo_pet":"120363000000000000@g.us"}',
            "Troque pelos ids reais dos grupos. Rode: python scripts/waha_groups.py",
        )

    @field_validator("whatsapp_groups")
    @classmethod
    def _grupos_validos(cls, value: dict[str, str]) -> dict[str, str]:
        value = _by_group(value, "WHATSAPP_GROUPS")
        invalidos = sorted(k for k, v in value.items() if not _GROUP_JID.match(v))
        if invalidos:
            raise ValueError(
                f"WHATSAPP_GROUPS: id de grupo inválido em {invalidos}; "
                'o formato é "120363000000000000@g.us" (rode: python scripts/waha_groups.py)'
            )
        return value

    @field_validator("whatsapp_warmup_start", mode="before")
    @classmethod
    def _aquecimento_vazio(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("whatsapp_min_minutes_per_group", "whatsapp_min_seconds_between", "whatsapp_highlights_per_day")
    @classmethod
    def _intervalo_whatsapp(cls, value: int) -> int:
        if value < 0:
            raise ValueError("WHATSAPP_MIN_MINUTES_PER_GROUP, WHATSAPP_MIN_SECONDS_BETWEEN e "
                             "WHATSAPP_HIGHLIGHTS_PER_DAY não podem ser negativos")
        return value

    @field_validator("posting_hours_start", "posting_hours_end")
    @classmethod
    def _hora_valida(cls, value: int) -> int:
        if not 0 <= value <= 24:
            raise ValueError("horas de postagem devem estar entre 0 e 24")
        return value

    @field_validator("whatsapp_digest_hours", mode="before")
    @classmethod
    def _parse_horas(cls, value: Any) -> Any:
        if isinstance(value, str):
            parts = [p.strip() for p in value.replace(";", ",").split(",") if p.strip()]
            try:
                value = [int(p) for p in parts]
            except ValueError:
                raise ValueError('WHATSAPP_DIGEST_HOURS deve ser uma lista de horas, ex.: "9,13,19"') from None
        return value

    @field_validator("whatsapp_digest_hours")
    @classmethod
    def _horas_validas(cls, value: list[int]) -> list[int]:
        if not value or any(not 0 <= h <= 23 for h in value):
            raise ValueError("WHATSAPP_DIGEST_HOURS precisa de horas entre 0 e 23")
        return sorted(set(value))

    # Valor fora da faixa faria a regra de preço/dedup levantar exceção em toda
    # oferta (ou aceitar tudo): melhor falhar ao iniciar, com o nome da variável.
    @field_validator("real_promo_max_percentile")
    @classmethod
    def _percentil(cls, value: float) -> float:
        if not 0 < value <= 100:
            raise ValueError("REAL_PROMO_MAX_PERCENTILE deve estar entre 0 (exclusivo) e 100")
        return value

    @field_validator("real_promo_min_drop_pct", "repost_min_drop_pct")
    @classmethod
    def _percentual(cls, value: float) -> float:
        if not 0 <= value < 100:
            raise ValueError("REAL_PROMO_MIN_DROP_PCT e REPOST_MIN_DROP_PCT devem estar entre 0 e 100")
        return value

    @field_validator("shopee_min_discount_pct")
    @classmethod
    def _desconto_minimo(cls, value: float) -> float:
        if not 0 <= value < 100:
            raise ValueError("SHOPEE_MIN_DISCOUNT_PCT deve estar entre 0 e 100 (exclusive)")
        return value

    @field_validator("near_duplicate_threshold")
    @classmethod
    def _limiar(cls, value: float) -> float:
        if not 0 < value <= 1:
            raise ValueError("NEAR_DUPLICATE_THRESHOLD deve estar entre 0 (exclusivo) e 1")
        return value

    @field_validator("score_weight_sales", "score_weight_rating", "score_weight_discount", "score_weight_commission")
    @classmethod
    def _peso(cls, value: float) -> float:
        if value < 0:
            raise ValueError("os pesos do score (SCORE_WEIGHT_*) não podem ser negativos")
        return value

    @field_validator("watchlist_hour")
    @classmethod
    def _hora_watchlist(cls, value: int) -> int:
        if not 0 <= value <= 23:
            raise ValueError("WATCHLIST_HOUR deve estar entre 0 e 23")
        return value

    @field_validator(
        "price_history_min_points", "price_history_window_days", "price_ref_min_basis_points",
        "max_posts_per_cycle", "max_posts_per_channel_per_day", "pending_ttl_hours", "approval_ttl_hours",
        "repost_cooldown_days", "price_history_retention_days",
        "whatsapp_max_per_group_per_day", "whatsapp_max_per_day", "whatsapp_item_ttl_hours",
        "whatsapp_tick_seconds", "telegram_target_per_group_per_day", "searches_per_cycle",
        "max_searches_per_cycle", "search_results_per_query", "estoque_ttl_hours", "stock_tick_seconds",
        "whatsapp_batch_size", "group_max_hours_without_search",
    )
    @classmethod
    def _positivo(cls, value: int) -> int:
        if value < 1:
            raise ValueError("deve ser um inteiro maior que zero")
        return value

    @field_validator("discovery_sources", mode="before")
    @classmethod
    def _parse_fontes(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.split(",")
        if isinstance(value, list | tuple):
            value = [str(v).strip().lower() for v in value if str(v).strip()]
        return value

    @field_validator("discovery_sources")
    @classmethod
    def _fontes_validas(cls, value: list[str]) -> list[str]:
        permitidas = ("shopee", "mercadolivre")
        if not value:
            raise ValueError('DISCOVERY_SOURCES não pode ser vazio; ex.: "shopee" ou "shopee,mercadolivre"')
        desconhecidas = sorted(set(value) - set(permitidas))
        if desconhecidas:
            raise ValueError(f"DISCOVERY_SOURCES tem fontes desconhecidas {desconhecidas}; válidas: {list(permitidas)}")
        return list(dict.fromkeys(value))  # sem repetidas, na ordem dada

    @field_validator("ml_link_cache_hours")
    @classmethod
    def _cache_ml(cls, value: float) -> float:
        if value < 0:
            raise ValueError("ML_LINK_CACHE_HOURS não pode ser negativo")
        return value

    @field_validator("ml_error_alert_threshold")
    @classmethod
    def _limiar_ml(cls, value: int) -> int:
        if value < 1:
            raise ValueError("ML_ERROR_ALERT_THRESHOLD deve ser um inteiro maior que zero")
        return value

    @field_validator("ml_min_score", mode="before")
    @classmethod
    def _ml_min_score_vazio(cls, value: Any) -> Any:
        # ML_MIN_SCORE= (vazio no .env) é o mesmo que não definir.
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("ml_min_score")
    @classmethod
    def _ml_min_score_faixa(cls, value: int | None) -> int | None:
        if value is not None and not 0 <= value <= 100:
            raise ValueError("ML_MIN_SCORE deve estar entre 0 e 100")
        return value

    @field_validator("coupon_poll_minutes", "coupon_max_posts_per_coupon")
    @classmethod
    def _poll_cupons(cls, value: int) -> int:
        if value < 1:
            raise ValueError("COUPON_POLL_MINUTES e COUPON_MAX_POSTS_PER_COUPON devem ser inteiros maiores que zero")
        return value

    @field_validator("coupon_min_effective_discount")
    @classmethod
    def _desconto_cupom(cls, value: float) -> float:
        if not 0 <= value < 100:
            raise ValueError("COUPON_MIN_EFFECTIVE_DISCOUNT deve estar entre 0 e 100 (exclusive)")
        return value

    @field_validator("coupon_min_rating")
    @classmethod
    def _nota_cupom(cls, value: float) -> float:
        if not 0 <= value <= 5:
            raise ValueError("COUPON_MIN_RATING deve estar entre 0 e 5")
        return value

    @field_validator("whatsapp_digest_size")
    @classmethod
    def _tamanho_lote(cls, value: int) -> int:
        # Até 6 ofertas cabem numa mensagem do Telegram (4096) com folga.
        if not 1 <= value <= 6:
            raise ValueError("WHATSAPP_DIGEST_SIZE deve estar entre 1 e 6")
        return value


settings = Settings()

# --- Engine do banco ---
_IS_SQLITE = settings.database_url.startswith("sqlite")


def _sqlite_pragmas(dbapi_conn, _record) -> None:
    """WAL permite agent e dashboard lerem/escreverem o mesmo arquivo ao mesmo tempo."""
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def sync_database_url(url: str) -> str:
    """URL síncrona equivalente (dashboard): remove o driver async."""
    return url.replace("+aiosqlite", "").replace("+asyncpg", "+psycopg")


def create_sync_engine(url: str | None = None) -> Engine:
    """Engine síncrona com as mesmas configurações da async (usada pelo dashboard)."""
    url = sync_database_url(url or settings.database_url)
    if url.startswith("sqlite"):
        eng = create_engine(url, echo=False, poolclass=NullPool)
        event.listen(eng, "connect", _sqlite_pragmas)
        return eng
    return create_engine(url, echo=False, pool_pre_ping=True)


# NullPool no SQLite: conexões baratas e sem amarrar o pool a um event loop.
if _IS_SQLITE:
    engine = create_async_engine(settings.database_url, echo=False, poolclass=NullPool)
    event.listen(engine.sync_engine, "connect", _sqlite_pragmas)
else:
    engine = create_async_engine(settings.database_url, echo=False, pool_pre_ping=True)
