"""Dashboard web (FastAPI) protegido por HTTP Basic.

* ``/health`` é a única rota pública (healthcheck do container).
* ``/`` e ``/api/*`` exigem usuário/senha de ``DASHBOARD_USER`` /
  ``DASHBOARD_PASSWORD``. Sem senha configurada o app nem sobe.
* Rode atrás de um proxy reverso com HTTPS (ver docs/DEPLOY.md): HTTP Basic
  sem TLS manda a senha em texto claro.
"""
from __future__ import annotations

import secrets
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from jinja2 import Environment, select_autoescape
from loguru import logger
from sqlalchemy import func
from sqlmodel import Session, desc, select

from config.routing import group_label
from config.settings import create_sync_engine, settings
from core.operator import STOCK_SEARCH_PREFIX, stock_target, target_posts_since
from core.scheduler import window_start
from models.db import AppState, ProductPerformance, ScheduledPost, SentProduct, StockCandidate, WhatsAppBatch

if not settings.dashboard_password:
    raise RuntimeError("DASHBOARD_PASSWORD é obrigatório para subir o dashboard (veja .env.example).")

sync_engine = create_sync_engine()
app = FastAPI(title="Marketing Agent Dashboard", docs_url=None, redoc_url=None, openapi_url=None)


_SECURITY_HEADERS = {
    # Ninguém embute o dashboard num iframe (clickjacking).
    "X-Frame-Options": "DENY",
    "Content-Security-Policy": "frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


@app.middleware("http")
async def _security_headers(request, call_next):
    response = await call_next(request)
    for name, value in _SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    return response
_basic = HTTPBasic(realm="dashboard")


def require_auth(credentials: HTTPBasicCredentials = Depends(_basic)) -> str:
    user_ok = secrets.compare_digest(credentials.username.encode(), settings.dashboard_user.encode())
    pass_ok = secrets.compare_digest(credentials.password.encode(), settings.dashboard_password.encode())
    if not (user_ok and pass_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Credenciais inválidas",
            headers={"WWW-Authenticate": 'Basic realm="dashboard"'},
        )
    return credentials.username


def _channel_names() -> dict[str, str]:
    """chat_id (ou grupo do WhatsApp) → nicho, para exibir o canal de forma legível."""
    groups = {jid: f"wa:{niche}" for niche, jid in settings.whatsapp_groups.items()}
    return {**groups, **{chat_id: niche for niche, chat_id in settings.telegram_channels.items()}}


def _metrics_by(session: Session, column) -> list[dict]:
    rows = session.exec(
        select(
            column,
            func.count(ProductPerformance.id),
            func.coalesce(func.sum(ProductPerformance.clicks), 0),
            func.coalesce(func.sum(ProductPerformance.orders), 0),
            func.coalesce(func.sum(ProductPerformance.commission_earned), 0.0),
            func.coalesce(func.sum(ProductPerformance.commission_pending), 0.0),
        )
        .group_by(column)
        .order_by(desc(func.coalesce(func.sum(ProductPerformance.commission_earned), 0.0)))
    ).all()
    # "commission" = concluída (confirmada); "commission_pending" ainda pode ser
    # cancelada. Pedidos cancelados não entram em nenhuma das duas.
    return [
        {
            "key": key or "(sem)",
            "posts": posts,
            "clicks": clicks,
            "orders": orders,
            "commission": round(float(done), 2),
            "commission_pending": round(float(pending), 2),
        }
        for key, posts, clicks, orders, done, pending in rows
    ]


def _stock_by_group(session: Session, now: datetime) -> list[dict]:
    """Por grupo com canal: candidatas no estoque, publicadas hoje / meta e a última busca.

    "Hoje" é o dia do agente (``StockJob._today``): desde o início da janela de
    postagem, não da meia-noite. Numa janela que vira a noite, os posts de antes
    e de depois da meia-noite somam no mesmo dia.
    """
    # Datas com fuso (o sqlmodel novo recusa datas sem fuso nas consultas).
    day_start = window_start(now, settings.posting_hours_start, settings.posting_hours_end, settings.timezone)
    stock = dict(session.exec(
        select(StockCandidate.group, func.count(StockCandidate.id))
        .where(StockCandidate.status == "candidate", StockCandidate.expires_at > now.astimezone(UTC))
        .group_by(StockCandidate.group)
    ).all())
    published = dict(session.exec(
        select(ScheduledPost.channel_id, func.count(ScheduledPost.id))
        .where(*target_posts_since(day_start))
        .group_by(ScheduledPost.channel_id)
    ).all())
    searches = {
        row.key[len(STOCK_SEARCH_PREFIX):]: row.value
        for row in session.exec(select(AppState).where(AppState.key.startswith(STOCK_SEARCH_PREFIX))).all()
    }

    def when(value: str | None) -> str:
        try:
            at = datetime.fromisoformat(value or "")
        except ValueError:
            return "nunca"
        return at.astimezone(ZoneInfo(settings.timezone)).strftime("%d/%m %H:%M")

    return [
        {"group": group_label(group), "candidates": stock.get(group, 0), "published": published.get(channel, 0),
         "target": stock_target(group), "last_search": when(searches.get(group))}
        for group, channel in settings.telegram_channels.items()
    ]


def collect_stats() -> dict:
    with Session(sync_engine) as session:
        posts_by_status = dict(
            session.exec(select(ScheduledPost.status, func.count(ScheduledPost.id)).group_by(ScheduledPost.status))
            .all()
        )
        totals = session.exec(
            select(
                func.coalesce(func.sum(ProductPerformance.clicks), 0),
                func.coalesce(func.sum(ProductPerformance.orders), 0),
                func.coalesce(func.sum(ProductPerformance.commission_earned), 0.0),
                func.coalesce(func.sum(ProductPerformance.commission_pending), 0.0),
            )
        ).one()
        recent = session.exec(
            select(ScheduledPost).order_by(desc(ScheduledPost.created_at)).limit(30)
        ).all()
        names = _channel_names()
        by_channel = _metrics_by(session, ProductPerformance.channel_id)
        for row in by_channel:
            row["key"] = f"{names.get(row['key'], '?')} ({row['key']})"
        return {
            "stock_by_group": _stock_by_group(session, datetime.now(UTC)),
            "ciclo_modo": settings.ciclo_modo,
            "total_products": session.exec(select(func.count()).select_from(SentProduct)).one(),
            "posts_by_status": posts_by_status,
            "total_clicks": totals[0],
            "total_orders": totals[1],
            "total_commission": float(totals[2]),
            "total_commission_pending": float(totals[3]),
            "by_niche": _metrics_by(session, ProductPerformance.niche),
            "by_channel": by_channel,
            "wa_to_post": [
                {"id": b.id, "niche": b.niche, "items": b.item_count, "when": b.delivered_at or b.created_at}
                for b in session.exec(
                    select(WhatsAppBatch)
                    .where(WhatsAppBatch.status == "delivered_admin")
                    .order_by(WhatsAppBatch.id)
                ).all()
            ],
            "wa_waiting": session.exec(
                select(func.count()).select_from(ScheduledPost).where(ScheduledPost.status == "wa_queued")
            ).one(),
            "recent_posts": [
                {
                    "id": p.id,
                    "product_name": p.product_name,
                    "niche": p.niche or "",
                    "channel": names.get(p.channel_id or "", p.channel_id or ""),
                    "price": p.price,
                    "status": p.status,
                    "link": p.affiliate_link,
                    "when": (p.posted_at or p.created_at),
                }
                for p in recent
            ],
        }


_env = Environment(autoescape=select_autoescape(default=True, default_for_string=True))
TEMPLATE = _env.from_string("""<!DOCTYPE html>
<html lang="pt-br">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Dashboard | Agente de Afiliados</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: system-ui, 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0;
         margin: 0; padding: 1.5rem; }
  .container { max-width: 1200px; margin: 0 auto; }
  h1 { font-size: 1.6rem; border-left: 5px solid #3b82f6; padding-left: .75rem; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; margin: 1rem 0 2rem; }
  .card, .section { background: #1e293b; border: 1px solid #334155; border-radius: .75rem; padding: 1rem 1.25rem; }
  .card-title { font-size: .75rem; text-transform: uppercase; color: #94a3b8; letter-spacing: .05em; }
  .card-value { font-size: 1.8rem; font-weight: 700; margin-top: .25rem; font-variant-numeric: tabular-nums; }
  .section { margin-bottom: 1.5rem; overflow-x: auto; }
  h2 { font-size: 1.1rem; margin: 0 0 .75rem; }
  table { width: 100%; border-collapse: collapse; font-size: .9rem; }
  th, td { text-align: left; padding: .5rem; border-bottom: 1px solid #334155; white-space: nowrap; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  th { color: #94a3b8; font-weight: 600; }
  .badge { padding: .1rem .5rem; border-radius: 999px; font-size: .75rem; background: #334155; }
  .published { background: #14532d; } .pending { background: #713f12; }
  .failed, .unknown, .link_refused { background: #7f1d1d; }
  a { color: #60a5fa; }
  .note { color: #94a3b8; font-size: .8rem; }
</style>
</head>
<body><div class="container">
<h1>Agente de Afiliados</h1>
<div class="grid">
  <div class="card"><div class="card-title">Produtos enviados</div><div class="card-value">{{ total_products }}</div></div>
  <div class="card"><div class="card-title">Publicados</div><div class="card-value">{{ posts_by_status.get('published', 0) }}</div></div>
  <div class="card"><div class="card-title">Na fila</div><div class="card-value">{{ posts_by_status.get('pending', 0) }}</div></div>
  <div class="card"><div class="card-title">Pedidos</div><div class="card-value">{{ total_orders }}</div></div>
  <div class="card"><div class="card-title">Comissão concluída</div><div class="card-value">R$ {{ "%.2f"|format(total_commission) }}</div></div>
  <div class="card"><div class="card-title">Comissão pendente</div><div class="card-value">R$ {{ "%.2f"|format(total_commission_pending) }}</div></div>
  <div class="card"><div class="card-title">Cliques</div><div class="card-value">{{ total_clicks }}</div></div>
</div>
<div class="section"><h2>Estoque por grupo</h2>
{% if ciclo_modo != "estoque" %}<p class="note">CICLO_MODO={{ ciclo_modo }}: o estoque não é usado.</p>{% endif %}
<table><thead><tr><th>Grupo</th><th class="num">Candidatas no estoque</th><th class="num">Publicadas hoje / meta</th>
<th>Última busca</th></tr></thead><tbody>
{% for g in stock_by_group %}<tr><td>{{ g.group }}</td><td class="num">{{ g.candidates }}</td>
<td class="num">{{ g.published }} / {{ g.target }}</td><td>{{ g.last_search }}</td></tr>
{% else %}<tr><td colspan="4">Nenhum grupo com canal.</td></tr>{% endfor %}
</tbody></table></div>
{% for title, rows in [("Por nicho", by_niche), ("Por canal", by_channel)] %}
<div class="section"><h2>{{ title }}</h2>
<table><thead><tr><th></th><th class="num">Posts c/ conversão</th><th class="num">Cliques</th>
<th class="num">Pedidos</th><th class="num">Comissão concluída</th><th class="num">Comissão pendente</th></tr></thead><tbody>
{% for r in rows %}<tr><td>{{ r.key }}</td><td class="num">{{ r.posts }}</td><td class="num">{{ r.clicks }}</td>
<td class="num">{{ r.orders }}</td><td class="num">R$ {{ "%.2f"|format(r.commission) }}</td>
<td class="num">R$ {{ "%.2f"|format(r.commission_pending) }}</td></tr>
{% else %}<tr><td colspan="6">Sem conversões ainda.</td></tr>{% endfor %}
</tbody></table></div>
{% endfor %}
<p class="note">Comissão concluída: pedidos com status COMPLETED. Pendente: ainda pode ser confirmada ou cancelada (pedidos sem status informado pela Shopee também contam aqui). Pedidos cancelados não entram nos totais.</p>
<p class="note">Cliques: o relatório de conversões da Shopee não traz cliques; o valor fica 0 até haver fonte para eles.</p>
<div class="section"><h2>WhatsApp: lotes para postar</h2>
<p class="note">{{ wa_waiting }} oferta(s) na fila aguardando o próximo horário de fechamento. Depois de colar no Canal, responda <code>/feito &lt;lote&gt;</code> ao bot.</p>
<table><thead><tr><th>Lote</th><th>Nicho</th><th class="num">Ofertas</th><th>Entregue ao admin (UTC)</th></tr></thead><tbody>
{% for b in wa_to_post %}<tr><td>#{{ b.id }}</td><td>{{ b.niche }}</td><td class="num">{{ b.items }}</td>
<td>{{ b.when.strftime('%d/%m/%Y %H:%M') }}</td></tr>
{% else %}<tr><td colspan="4">Nada pendente.</td></tr>{% endfor %}
</tbody></table></div>
<div class="section"><h2>Posts recentes</h2>
<table><thead><tr><th>#</th><th>Produto</th><th>Nicho</th><th>Canal</th><th class="num">Preço</th>
<th>Status</th><th>Data (UTC)</th><th>Link</th></tr></thead><tbody>
{% for p in recent_posts %}<tr><td>{{ p.id }}</td><td>{{ p.product_name[:60] }}</td><td>{{ p.niche }}</td>
<td>{{ p.channel }}</td><td class="num">{% if p.price is not none %}R$ {{ "%.2f"|format(p.price) }}{% endif %}</td>
<td><span class="badge {{ p.status }}">{{ p.status }}</span></td><td>{{ p.when.strftime('%d/%m/%Y %H:%M') }}</td>
<td>{% if p.link.startswith('https://') %}<a href="{{ p.link }}" target="_blank" rel="noopener noreferrer">abrir</a>{% endif %}</td></tr>
{% else %}<tr><td colspan="8">Nenhum post.</td></tr>{% endfor %}
</tbody></table></div>
</div></body></html>
""")


@app.get("/health")
def health():
    """Healthcheck público: só confirma que o app e o banco respondem."""
    try:
        with Session(sync_engine) as session:
            session.exec(select(1)).one()
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=503, detail="banco indisponível") from None
    return {"status": "ok", "timestamp": datetime.now(UTC).isoformat()}


@app.get("/", response_class=HTMLResponse)
def dashboard(_user: str = Depends(require_auth)):
    try:
        stats = collect_stats()
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Dashboard: erro ao consultar o banco: {exc}")
        return HTMLResponse("<h1>Erro ao carregar o dashboard</h1><p>Veja os logs do container.</p>", 500)
    return HTMLResponse(TEMPLATE.render(**stats))


@app.get("/api/products")
def api_products(_user: str = Depends(require_auth)):
    """Performance por post (JSON)."""
    with Session(sync_engine) as session:
        rows = session.exec(select(ProductPerformance).order_by(desc(ProductPerformance.posted_at))).all()
        return [
            {
                "post_id": p.post_id,
                "name": p.product_name,
                "url": p.source_url,
                "niche": p.niche,
                "channel": p.channel_id,
                "posted": p.posted_at.isoformat(),
                "clicks": p.clicks,
                "orders": p.orders,
                "items_sold": p.items_sold,
                "commission": p.commission_earned,
                "commission_pending": p.commission_pending,
            }
            for p in rows
        ]


@app.get("/api/problems", response_class=PlainTextResponse)
async def api_problems(_user: str = Depends(require_auth)):
    """Problemas atuais, uma linha cada; corpo VAZIO quando está tudo bem.

    Feito para o cron do Hermes com --no-agent (saída vazia = nenhuma mensagem).
    """
    from core.health import problems

    found = await problems()
    return PlainTextResponse("\n".join(f"• {p}" for p in found))


@app.get("/api/metrics")
def api_metrics(_user: str = Depends(require_auth)):
    """Cliques, pedidos e comissão agregados por nicho e por canal."""
    with Session(sync_engine) as session:
        return {
            "by_niche": _metrics_by(session, ProductPerformance.niche),
            "by_channel": _metrics_by(session, ProductPerformance.channel_id),
        }
