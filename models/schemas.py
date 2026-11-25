"""Schemas Pydantic para respostas da LLM e dados intermediários."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ProductOpportunity(BaseModel):
    """Oportunidade de produto identificada pela LLM."""
    product_name: str = Field(..., description="Nome curto do produto.")
    virality_score: int = Field(..., ge=0, le=100)
    target_audience: str
    marketing_hook: str
    visual_prompt: str = Field(..., description="Prompt visual em INGLÊS. Detalhado, cinematic, 8k.")
    hashtags: List[str]
    source_url: Optional[str] = Field(None, description="URL do produto se encontrada.")


class MarketAnalysisResult(BaseModel):
    """Resultado da análise de mercado feita pela LLM."""
    top_opportunities: List[ProductOpportunity]
    market_mood: Literal["Alta Demanda", "Saturado", "Emergente", "Estável"]
    strategy_advice: str


class ViralMoment(BaseModel):
    """Momento viral identificado na transcrição do vídeo."""
    start: float = Field(..., description="Tempo de início em segundos.")
    end: float = Field(..., description="Tempo de fim em segundos.")
    reason: str = Field(..., description="Justificativa para o corte.")


class ViralMomentsResult(BaseModel):
    """Lista de momentos virais para edição de vídeo."""
    moments: List[ViralMoment] = Field(
        ..., description="Lista de intervalos virais, ordenados por impacto."
    )
