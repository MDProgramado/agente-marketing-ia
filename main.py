"""Agente de Marketing de Afiliados — Entrypoint."""
import asyncio
from core.agent import MarketingAgent


if __name__ == "__main__":
    asyncio.run(MarketingAgent().start())