"""Leitor do canal oficial de cupons de afiliados do ML (container próprio).

Conta SECUNDÁRIA do Telegram (Telethon, sessão em string). Só LÊ o canal
configurado e grava cada mensagem de texto em
``<COUPONS_DIR>/inbox/<msg_id>.json``; quem faz o parse e grava no banco é o
agente (``core/coupon_ingest.py``), pelo volume compartilhado.

Regras de isolamento:
  * nunca envia mensagem, nunca entra em chat, nunca loga a sessão;
  * não acessa o banco nem o token do bot; o agente nunca vê a sessão.

Comandos (ver docs/CUPONS.md):
  * ``python -m coupon_reader.login``         gera a TG_SESSION (uma vez);
  * ``python -m coupon_reader.list_channels`` mostra o id dos canais;
  * ``python -m coupon_reader``               escuta o canal.
"""
