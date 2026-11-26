"""Agente de Marketing de Afiliados — Entrypoint."""
import asyncio
import argparse

from core.agent import MarketingAgent


def main():
    parser = argparse.ArgumentParser(description="Agente de Marketing de Afiliados — Shopee")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Executa um ciclo simulado, imprimi o que postaria sem enviar nada.",
    )
    args = parser.parse_args()
    asyncio.run(MarketingAgent().start(dry_run=args.dry_run))


if __name__ == "__main__":
    main()
