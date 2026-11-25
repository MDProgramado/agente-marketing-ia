"""Edição automática de vídeos com IA — v2 (Simplificada).

Abordagem v2 (substitui o pipeline LangChain + Chroma + MoviePy):
1. Transcreve áudio com Whisper (tiny) — em thread executor
2. Envia transcrição completa ao LLM para identificar momentos virais — async
3. Corta e concatena com FFmpeg via subprocess — em thread executor

Elimina: LangChain, Chroma, HuggingFace Embeddings, MoviePy.
Ganha: simplicidade, confiabilidade, menos dependências.
"""
import asyncio
import os
import subprocess
from typing import List, Optional

from loguru import logger

from config.settings import settings, FFMPEG_EXECUTABLE
from models.schemas import ViralMoment, ViralMomentsResult


class VideoEditorService:
    """Edita vídeos automaticamente identificando momentos virais."""

    def __init__(self, reasoning_client, model: str = "openai/gpt-4o-mini"):
        self.reasoning_client = reasoning_client
        self.model = model
        self._whisper_model = None

    def _get_whisper_model(self):
        """Carrega o modelo Whisper sob demanda (lazy loading)."""
        if self._whisper_model is None:
            try:
                import whisper
                logger.info(f"Carregando modelo Whisper '{settings.whisper_model}'...")
                self._whisper_model = whisper.load_model(settings.whisper_model)
                logger.success("✅ Modelo Whisper carregado.")
            except ImportError:
                logger.error(
                    "Pacote 'openai-whisper' não instalado. "
                    "Instale com: pip install openai-whisper"
                )
                raise
        return self._whisper_model

    async def edit_video(self, video_path: str) -> Optional[str]:
        """Pipeline completo de edição: transcreve → identifica → corta.

        Args:
            video_path: Caminho absoluto do vídeo original.

        Returns:
            Caminho do vídeo editado ou None se falhar.
        """
        if not settings.enable_video_editing:
            logger.debug("Edição de vídeo desativada (ENABLE_VIDEO_EDITING=false).")
            return None

        loop = asyncio.get_running_loop()

        # --- Step 1: Transcrição (CPU-bound, executor) ---
        logger.info(f"🎙️ [EDIÇÃO] Transcrevendo: {os.path.basename(video_path)}")
        try:
            segments = await loop.run_in_executor(None, self._transcribe, video_path)
        except Exception as e:
            logger.error(f"Falha na transcrição: {e}")
            return None

        if not segments:
            logger.warning("Nenhum segmento de áudio detectado. Pulando edição.")
            return None

        logger.info(f"📝 {len(segments)} segmentos transcritos.")

        # --- Step 2: Identificar momentos virais (I/O-bound, async) ---
        moments = await self._identify_viral_moments(segments)
        if not moments:
            logger.warning("Nenhum momento viral identificado pelo LLM.")
            return None

        logger.info(f"🎯 {len(moments)} momentos virais identificados.")

        # --- Step 3: Cortar e concatenar (CPU-bound, executor) ---
        output_path = await loop.run_in_executor(
            None, self._cut_and_concat, video_path, moments
        )

        if output_path:
            size_mb = os.path.getsize(output_path) / (1024 * 1024)
            logger.success(f"✅ Vídeo editado: {output_path} ({size_mb:.1f}MB)")
        else:
            logger.error("Falha ao cortar/concatenar vídeo.")

        return output_path

    def _transcribe(self, video_path: str) -> List[dict]:
        """Transcreve o áudio do vídeo com Whisper."""
        model = self._get_whisper_model()
        result = model.transcribe(video_path)
        return result.get("segments", [])

    async def _identify_viral_moments(self, segments: List[dict]) -> List[ViralMoment]:
        """Envia transcrição ao LLM para identificar trechos virais."""
        transcript = "\n".join([
            f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text']}"
            for s in segments
        ])

        total_duration = segments[-1]["end"] if segments else 0

        try:
            result = await self.reasoning_client.chat.completions.create(
                model=self.model,
                response_model=ViralMomentsResult,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Você é um editor de vídeo viral especializado em conteúdo "
                            "para TikTok, Reels e Shopee Video. Seu trabalho é identificar "
                            "os momentos mais impactantes de uma transcrição de vídeo."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Transcrição do vídeo (duração total: {total_duration:.0f}s):\n\n"
                            f"{transcript}\n\n"
                            "Identifique os momentos mais virais. Critérios:\n"
                            "- Picos de dopamina (surpresas, revelações)\n"
                            "- Ganchos fortes (hooks nos primeiros 5-10s)\n"
                            "- Gatilhos de curiosidade\n"
                            "- Emoção positiva (humor, inspiração)\n"
                            "- Demonstrações do produto (unboxing, before/after)\n\n"
                            "Regras:\n"
                            "- Cada trecho deve ter entre 5 e 30 segundos\n"
                            "- Retorne no máximo 5 trechos\n"
                            "- Ordene do mais impactante ao menos\n"
                            "- Use os timestamps exatos da transcrição"
                        ),
                    },
                ],
            )

            # Filtra momentos inválidos
            valid = [
                m for m in result.moments
                if m.end > m.start and (m.end - m.start) >= 3
            ]
            return valid

        except Exception as e:
            logger.error(f"Falha ao identificar momentos virais: {e}")
            return []

    def _cut_and_concat(self, video_path: str, moments: List[ViralMoment]) -> Optional[str]:
        """Corta e concatena clipes com FFmpeg (sem MoviePy)."""
        clip_paths = []
        base_dir = os.path.dirname(video_path)
        base_name = os.path.splitext(os.path.basename(video_path))[0]

        try:
            # Cortar cada momento em um clipe separado
            for i, moment in enumerate(moments):
                clip_path = os.path.join(base_dir, f"{base_name}_clip{i}.mp4")
                cmd = [
                    FFMPEG_EXECUTABLE, "-y",
                    "-i", video_path,
                    "-ss", f"{max(0, moment.start - 0.5):.2f}",
                    "-to", f"{moment.end + 0.5:.2f}",
                    "-c:v", "libx264",
                    "-c:a", "aac",
                    "-preset", "fast",
                    "-movflags", "+faststart",
                    clip_path,
                ]
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=120
                )
                if result.returncode == 0 and os.path.exists(clip_path):
                    clip_paths.append(clip_path)
                    logger.debug(f"Clipe {i} cortado: {moment.start:.1f}s - {moment.end:.1f}s")
                else:
                    logger.warning(f"Falha ao cortar clipe {i}: {result.stderr[:200]}")

            if not clip_paths:
                return None

            # Concatenar todos os clipes
            output_path = os.path.join(base_dir, f"{base_name}_edited.mp4")
            list_file = os.path.join(base_dir, f"{base_name}_concat_list.txt")

            with open(list_file, "w", encoding="utf-8") as f:
                for p in clip_paths:
                    f.write(f"file '{os.path.abspath(p)}'\n")

            concat_cmd = [
                FFMPEG_EXECUTABLE, "-y",
                "-f", "concat", "-safe", "0",
                "-i", list_file,
                "-c", "copy",
                "-movflags", "+faststart",
                output_path,
            ]
            result = subprocess.run(
                concat_cmd, capture_output=True, text=True, timeout=120
            )

            if result.returncode != 0:
                logger.error(f"Falha na concatenação: {result.stderr[:200]}")
                return None

            return output_path if os.path.exists(output_path) else None

        finally:
            # Limpeza de arquivos temporários
            for p in clip_paths:
                try:
                    os.remove(p)
                except OSError:
                    pass
            list_file_path = os.path.join(base_dir, f"{base_name}_concat_list.txt")
            try:
                os.remove(list_file_path)
            except OSError:
                pass
