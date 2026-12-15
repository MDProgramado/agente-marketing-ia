"""Servidor MCP (stdio) do agente de afiliados, para o Hermes operar.

Expõe SOMENTE seis ferramentas: get_stats, list_pending_posts, approve_post,
reject_post, add_coupon, pause_channel. A lógica, a validação e o log de
auditoria ficam em ``core/operator.py``; aqui só há o registro das ferramentas.

Não precisa de segredos: lê o banco (DATABASE_URL), TELEGRAM_CHANNELS e
TIMEZONE. Não recebe token do Telegram, chave da Shopee nem da OpenRouter.

Rodar: ``python -m mcp_server.server`` (transporte stdio).
SDK oficial: ``mcp`` 2.3.0 (``mcp.server.mcpserver.MCPServer``).
"""
from __future__ import annotations

import asyncio
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from config.settings import engine
from core import operator as op
from models.migrations import run_migrations

TOOLS = ("get_stats", "list_pending_posts", "approve_post", "reject_post", "add_coupon", "pause_channel")

async def _call(tool: str, args: dict[str, Any], fn) -> Any:
    """Audita e converte erro de validação em ToolError (a mensagem chega ao cliente)."""
    try:
        return await op.audited(tool, args, fn)
    except op.OperatorError as exc:
        raise ToolError(str(exc)) from None


server = MCPServer(
    name="agente-afiliados",
    instructions=(
        "Operação do agente de ofertas: consultar estatísticas, revisar posts pendentes, "
        "aprovar/rejeitar, cadastrar cupons e pausar canais. Toda ação fica no log de auditoria."
    ),
)


@server.tool(description="Resumo: posts por status, publicados em 24h, comissão, WhatsApp e problemas.")
async def get_stats() -> dict[str, Any]:
    return await _call("get_stats", {}, op.get_stats)


@server.tool(description="Lista posts do Telegram aguardando aprovação ou na fila (limit 1-100).")
async def list_pending_posts(limit: int = 20) -> list[dict[str, Any]]:
    return await _call("list_pending_posts", {"limit": limit}, lambda: op.list_pending_posts(limit))


@server.tool(description="Aprova um post em awaiting_approval (vai para a fila de publicação).")
async def approve_post(post_id: int) -> dict[str, Any]:
    return await _call("approve_post", {"post_id": post_id}, lambda: op.approve_post(post_id))


@server.tool(description="Rejeita um post aguardando aprovação ou na fila (não será publicado).")
async def reject_post(post_id: int, reason: str = "") -> dict[str, Any]:
    return await _call(
        "reject_post", {"post_id": post_id, "reason": reason}, lambda: op.reject_post(post_id, reason)
    )


@server.tool(
    description=(
        "Cadastra cupom PENDENTE DE REVISÃO: só vale nos posts depois que o admin aprovar no bot "
        "(/cupom_ok <id>). code: 3-30 caracteres A-Z0-9_-; valid_until: ISO 8601 com fuso "
        "(ex.: 2026-12-01T23:59:00-03:00), no futuro; source: shopee, mercadolivre ou amazon; "
        "niche (grupo de destino, ex.: grupo_pet) e item_id opcionais."
    )
)
async def add_coupon(
    code: str,
    valid_until: str,
    niche: str | None = None,
    item_id: str | None = None,
    min_value: float | None = None,
    description: str = "",
    source: str = "shopee",
) -> dict[str, Any]:
    args = {"code": code, "valid_until": valid_until, "niche": niche, "item_id": item_id,
            "min_value": min_value, "description": description, "source": source}
    return await _call(
        "add_coupon", args,
        lambda: op.add_coupon(code, valid_until, niche, item_id, min_value, description, source),
    )


@server.tool(description="Pausa o canal do Telegram de um grupo (ex.: grupo_pet) por N horas (0 = retomar; máx. 720).")
async def pause_channel(niche: str, hours: float, reason: str = "") -> dict[str, Any]:
    return await _call(
        "pause_channel", {"niche": niche, "hours": hours, "reason": reason},
        lambda: op.pause_channel(niche, hours, reason),
    )


async def _prepare_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(run_migrations)


def main() -> None:
    asyncio.run(_prepare_db())
    server.run("stdio")


if __name__ == "__main__":
    main()
