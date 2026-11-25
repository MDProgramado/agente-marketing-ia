"""Dashboard web — FastAPI + Jinja2."""
from datetime import datetime

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from jinja2 import Template
from sqlmodel import create_engine, Session, select, desc, func

from config.settings import settings
from models.db import SentProduct, ProductPerformance, ScheduledPost

# Engine síncrona para o dashboard (separada da engine async do agente)
db_url = settings.database_url.replace("+aiosqlite", "")
sync_engine = create_engine(db_url, echo=False)

app = FastAPI(title="Marketing Agent Dashboard")


# --- Health Check ---
@app.get("/health")
async def health():
    """Health check para monitoramento externo (Railway, Render, etc.)."""
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


# --- Template HTML ---
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="pt-br">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dashboard | Marketing Agent</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Inter', 'Segoe UI', sans-serif;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            padding: 2rem;
            color: #e2e8f0;
            min-height: 100vh;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        h1 {
            font-size: 2rem;
            margin-bottom: 1.5rem;
            color: #f1f5f9;
            border-left: 6px solid #3b82f6;
            padding-left: 1rem;
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2rem;
        }
        .card {
            background: rgba(30, 41, 59, 0.8);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(59, 130, 246, 0.2);
            border-radius: 1rem;
            padding: 1.5rem;
            transition: all 0.3s ease;
        }
        .card:hover {
            transform: translateY(-4px);
            box-shadow: 0 12px 24px -8px rgba(59, 130, 246, 0.3);
            border-color: rgba(59, 130, 246, 0.5);
        }
        .card-title {
            font-size: 0.8rem;
            text-transform: uppercase;
            color: #94a3b8;
            margin-bottom: 0.5rem;
            letter-spacing: 0.05em;
        }
        .card-value {
            font-size: 2.5rem;
            font-weight: 700;
            background: linear-gradient(135deg, #3b82f6, #8b5cf6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .section {
            background: rgba(30, 41, 59, 0.6);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 1rem;
            padding: 1.5rem;
            margin-bottom: 2rem;
        }
        .section h2 {
            font-size: 1.25rem;
            margin-bottom: 1rem;
            border-bottom: 2px solid rgba(59, 130, 246, 0.3);
            padding-bottom: 0.5rem;
            color: #f1f5f9;
        }
        table { width: 100%; border-collapse: collapse; }
        th, td {
            text-align: left;
            padding: 0.75rem 0.5rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        }
        th { color: #94a3b8; font-weight: 600; font-size: 0.85rem; }
        tbody tr:hover { background-color: rgba(59, 130, 246, 0.1); }
        .badge {
            padding: 0.2rem 0.6rem;
            border-radius: 9999px;
            font-size: 0.7rem;
            font-weight: 600;
        }
        .badge-pending { background: rgba(251, 191, 36, 0.2); color: #fbbf24; }
        .badge-published { background: rgba(34, 197, 94, 0.2); color: #22c55e; }
        .badge-failed { background: rgba(239, 68, 68, 0.2); color: #ef4444; }
        a { color: #60a5fa; text-decoration: none; }
        a:hover { text-decoration: underline; }
        footer {
            text-align: center;
            margin-top: 2rem;
            color: #475569;
            font-size: 0.75rem;
        }
    </style>
</head>
<body>
<div class="container">
    <h1>Marketing Agent Dashboard</h1>

    <div class="stats-grid">
        <div class="card">
            <div class="card-title">Produtos Enviados</div>
            <div class="card-value">{{ total_products }}</div>
        </div>
        <div class="card">
            <div class="card-title">Produtos com Performance</div>
            <div class="card-value">{{ total_performances }}</div>
        </div>
        <div class="card">
            <div class="card-title">Cliques Totais</div>
            <div class="card-value">{{ total_clicks }}</div>
        </div>
        <div class="card">
            <div class="card-title">Comissao Estimada</div>
            <div class="card-value">R$ {{ "%.2f"|format(total_commission) }}</div>
        </div>
    </div>

    <div class="section">
        <h2>Produtos Recentes</h2>
        <table>
            <thead><tr><th>Produto</th><th>Link</th><th>Data de Postagem</th></tr></thead>
            <tbody>
                {% for p in recent_products %}
                <tr>
                    <td>{{ p.product_name }}</td>
                    <td><a href="{{ p.source_url }}" target="_blank">Ver na Shopee</a></td>
                    <td>{{ p.posted_at.strftime('%d/%m/%Y %H:%M') }}</td>
                </tr>
                {% endfor %}
                {% if recent_products|length == 0 %}
                <tr><td colspan="3">Nenhum produto encontrado.</td></tr>
                {% endif %}
            </tbody>
        </table>
    </div>

    <div class="section">
        <h2>Posts Agendados</h2>
        <table>
            <thead><tr><th>Produto</th><th>Horario</th><th>Status</th><th>Acao</th></tr></thead>
            <tbody>
                {% for post in scheduled_posts %}
                <tr>
                    <td>{{ post.product_name }}</td>
                    <td>{{ post.scheduled_time.strftime('%d/%m/%Y %H:%M') }}</td>
                    <td>
                        <span class="badge badge-{{ post.status }}">{{ post.status }}</span>
                    </td>
                    <td><a href="{{ post.affiliate_link }}" target="_blank">Ver link</a></td>
                </tr>
                {% endfor %}
                {% if scheduled_posts|length == 0 %}
                <tr><td colspan="4">Nenhum post agendado.</td></tr>
                {% endif %}
            </tbody>
        </table>
    </div>

    <footer>Agente de Marketing de Afiliados | v2.0</footer>
</div>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """Dashboard principal com metricas e listagens."""
    try:
        with Session(sync_engine) as session:
            total_products = session.exec(
                select(func.count()).select_from(SentProduct)
            ).one()
            total_performances = session.exec(
                select(func.count()).select_from(ProductPerformance)
            ).one()
            total_clicks = (
                session.exec(select(func.sum(ProductPerformance.clicks))).one() or 0
            )
            total_commission = (
                session.exec(
                    select(func.sum(ProductPerformance.commission_earned))
                ).one() or 0
            )
            recent_products = session.exec(
                select(ProductPerformance)
                .order_by(desc(ProductPerformance.posted_at))
                .limit(10)
            ).all()
            scheduled_posts = session.exec(
                select(ScheduledPost)
                .order_by(ScheduledPost.scheduled_time)
                .limit(20)
            ).all()

        template = Template(HTML_TEMPLATE)
        html = template.render(
            total_products=total_products,
            total_performances=total_performances,
            total_clicks=total_clicks,
            total_commission=total_commission,
            recent_products=recent_products,
            scheduled_posts=scheduled_posts,
        )
        return HTMLResponse(content=html)

    except Exception as e:
        return HTMLResponse(
            content=f"<h1>Erro</h1><pre>{str(e)}</pre>", status_code=500
        )


@app.get("/api/products")
async def api_products():
    """API JSON com lista de produtos e performance."""
    with Session(sync_engine) as session:
        products = session.exec(
            select(ProductPerformance)
            .order_by(desc(ProductPerformance.posted_at))
        ).all()
        return [
            {
                "name": p.product_name,
                "url": p.source_url,
                "posted": p.posted_at.isoformat(),
                "views": p.views,
                "clicks": p.clicks,
                "orders": p.orders,
                "commission": p.commission_earned,
            }
            for p in products
        ]
