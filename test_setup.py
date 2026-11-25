"""Verificação completa de todos os pontos de atenção pós-refatoração."""
import asyncio
import os
import sys
import subprocess
import importlib


def header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def check(label, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    icon = "+" if condition else "!"
    print(f"  [{icon}] {label}: {status}")
    if detail:
        print(f"      -> {detail}")
    return condition


async def run_all_checks():
    results = {"pass": 0, "fail": 0}

    def track(ok):
        results["pass" if ok else "fail"] += 1

    # ================================================================
    header("1. CONFLITO DE IMPORTS models.py vs models/")
    # ================================================================
    # Testa se 'from models import X' funciona (shim de compatibilidade)
    try:
        from models import SentProduct, ProductPerformance, ScheduledPost
        track(check("Import via models.py (compat)", True,
              f"SentProduct={SentProduct.__tablename__}"))
    except Exception as e:
        track(check("Import via models.py (compat)", False, str(e)))

    # Testa se 'from models.db import X' funciona (novo local)
    try:
        from models.db import SentProduct as SP2
        track(check("Import via models.db (novo)", True))
    except Exception as e:
        track(check("Import via models.db (novo)", False, str(e)))

    # Verifica se são a mesma classe
    try:
        track(check("Mesma classe em ambos imports",
                     SentProduct is SP2,
                     "Sem duplicação de tabelas SQLModel"))
    except:
        track(check("Mesma classe em ambos imports", False))

    # ================================================================
    header("2. CAMPO affiliate_link NO ScheduledPost")
    # ================================================================
    from models.db import ScheduledPost as SP_model
    has_field = hasattr(SP_model, "affiliate_link")
    track(check("ScheduledPost.affiliate_link existe", has_field))

    # Verifica valor default
    if has_field:
        field_info = SP_model.model_fields.get("affiliate_link")
        track(check("Default vazio (nao None)", 
                     field_info and field_info.default == "",
                     f"default='{field_info.default if field_info else 'N/A'}'"))

    # ================================================================
    header("3. SCHEDULER USA affiliate_link")
    # ================================================================
    import inspect
    from core.scheduler import SchedulerService
    source = inspect.getsource(SchedulerService.process_pending_posts)
    uses_link = "affiliate_link" in source
    track(check("Scheduler acessa post.affiliate_link", uses_link))
    uses_caption = "caption_file" in source
    track(check("Scheduler le caption_file", uses_caption))
    calls_telegram = "send_video" in source
    track(check("Scheduler chama telegram.send_video", calls_telegram))
    handles_fail = '"failed"' in source
    track(check("Scheduler trata status 'failed'", handles_fail))

    # ================================================================
    header("4. RETORNO DO VIDEO EDITOR (Optional[str] vs List[str])")
    # ================================================================
    from services.video_editor import VideoEditorService
    sig = inspect.signature(VideoEditorService.edit_video)
    ret = sig.return_annotation
    track(check("edit_video retorna Optional[str]",
                "Optional[str]" in str(ret) or "str | None" in str(ret),
                f"Return annotation: {ret}"))

    # Verificar integração no agent
    from core.agent import MarketingAgent
    agent_source = inspect.getsource(MarketingAgent._process_product)
    uses_editor = "edit_video" in agent_source
    track(check("Agent chama video_editor.edit_video", uses_editor))

    # Verifica se o agent trata o retorno corretamente (Optional[str], nao List)
    uses_or = "edited_path or video_path" in agent_source
    track(check("Agent usa 'edited_path or video_path' (fallback)",
                uses_or, "Se edição falha, usa vídeo original"))

    # ================================================================
    header("5. FFMPEG VIA SUBPROCESS (video_editor)")
    # ================================================================
    editor_source = inspect.getsource(VideoEditorService._cut_and_concat)

    # Verifica se usa subprocess.run (nao MoviePy)
    track(check("Usa subprocess.run (nao MoviePy)",
                "subprocess.run" in editor_source))

    # Verifica se tem timeout no subprocess
    track(check("subprocess com timeout",
                "timeout=" in editor_source))

    # Verifica se limpa arquivos temporários
    track(check("Limpeza de clips temporários (finally block)",
                "finally" in editor_source and "os.remove" in editor_source))

    # Verifica se o FFmpeg do imageio funciona com subprocess
    from config.settings import setup_ffmpeg, FFMPEG_EXECUTABLE
    setup_ffmpeg()
    from config.settings import FFMPEG_EXECUTABLE as FFMPEG_EXE  # re-import after setup

    result = subprocess.run(
        [FFMPEG_EXE, "-version"],
        capture_output=True, text=True, timeout=10
    )
    track(check("FFmpeg executavel via subprocess",
                result.returncode == 0,
                result.stdout.split('\n')[0][:60] if result.returncode == 0 else result.stderr[:60]))

    # ================================================================
    header("6. ENABLE_VIDEO_EDITING FLAG")
    # ================================================================
    from config.settings import settings
    track(check(f"ENABLE_VIDEO_EDITING = {settings.enable_video_editing}",
                True, "False = edição desativada (correto por padrão)"))

    # Verifica que edit_video retorna None quando desativado
    from core.agent import MarketingAgent
    agent = MarketingAgent()
    result_disabled = await agent.video_editor.edit_video("fake_path.mp4")
    track(check("edit_video retorna None quando desativado",
                result_disabled is None))

    # ================================================================
    header("7. WHISPER LAZY LOADING")
    # ================================================================
    # Whisper NÃO deve estar carregado se edição está desativada
    track(check("Whisper NÃO carregado (lazy)",
                agent.video_editor._whisper_model is None,
                "Modelo só carrega quando edit_video é chamado com flag=true"))

    # Verifica se whisper está instalado
    try:
        import whisper
        track(check("openai-whisper instalado", True,
                     f"Versão disponível"))
    except ImportError:
        track(check("openai-whisper instalado", False,
                     "Instale com: pip install openai-whisper"))

    # ================================================================
    header("8. DASHBOARD ROUTES")
    # ================================================================
    from dashboard.app import app
    routes = [r.path for r in app.routes]
    track(check("Rota / existe", "/" in routes))
    track(check("Rota /health existe", "/health" in routes))
    track(check("Rota /api/products existe", "/api/products" in routes))

    # Testa health check programaticamente
    from fastapi.testclient import TestClient
    client = TestClient(app)

    resp = client.get("/health")
    track(check("GET /health retorna 200", resp.status_code == 200,
                f"Body: {resp.json()}"))

    resp_dash = client.get("/")
    track(check("GET / retorna 200 (dashboard)", resp_dash.status_code == 200))
    track(check("Dashboard contém HTML", 
                "Marketing Agent Dashboard" in resp_dash.text))

    resp_api = client.get("/api/products")
    track(check("GET /api/products retorna 200", resp_api.status_code == 200,
                f"Tipo: {type(resp_api.json()).__name__}"))

    # ================================================================
    header("9. SHOPEE FALLBACK")
    # ================================================================
    from services.shopee import ShopeeService, SHOPEE_AVAILABLE
    track(check(f"SHOPEE_AVAILABLE = {SHOPEE_AVAILABLE}", True,
                "False é aceitável — agente funciona sem"))

    shopee = ShopeeService()
    # Testa que não crasheia sem o pacote
    result = await shopee.generate_affiliate_link("https://shopee.com.br/test")
    track(check("generate_affiliate_link retorna None (sem client)",
                result is None, "Fallback OK"))

    # Testa URL inválida
    result2 = await shopee.generate_affiliate_link("https://amazon.com.br/test")
    track(check("Rejeita URL não-Shopee", result2 is None))

    # ================================================================
    header("10. INTEGRIDADE GERAL DO AGENT")
    # ================================================================
    # Verifica que todos os serviços estão no agent
    services = [
        ("search", "SearchService"),
        ("analysis", "AnalysisService"),
        ("video", "VideoService"),
        ("video_editor", "VideoEditorService"),
        ("caption", "CaptionService"),
        ("telegram", "TelegramService"),
        ("shopee", "ShopeeService"),
        ("scheduler", "SchedulerService"),
    ]
    for attr, cls_name in services:
        obj = getattr(agent, attr, None)
        track(check(f"agent.{attr} = {cls_name}",
                     obj is not None and type(obj).__name__ == cls_name))

    # Verifica semáforo de concorrência
    track(check("Semáforo de concorrência configurado",
                hasattr(agent, "serper_semaphore"),
                f"max={settings.max_concurrent_serper}"))

    # Cleanup
    await agent.http_client.aclose()

    # ================================================================
    header("RESULTADO FINAL")
    # ================================================================
    total = results["pass"] + results["fail"]
    print(f"\n  Total: {total} verificacoes")
    print(f"  PASS:  {results['pass']}")
    print(f"  FAIL:  {results['fail']}")

    if results["fail"] == 0:
        print(f"\n  >>> TODOS OS TESTES PASSARAM <<<")
    else:
        print(f"\n  >>> {results['fail']} FALHA(S) ENCONTRADA(S) <<<")

    return results["fail"]


if __name__ == "__main__":
    failures = asyncio.run(run_all_checks())
    sys.exit(1 if failures > 0 else 0)
