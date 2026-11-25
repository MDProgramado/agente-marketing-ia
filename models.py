"""Compatibilidade — re-exporta modelos do novo local.

Este arquivo mantém imports existentes funcionando:
    from models import SentProduct, ProductPerformance, ScheduledPost
"""
from models.db import SentProduct, ProductPerformance, ScheduledPost

__all__ = ["SentProduct", "ProductPerformance", "ScheduledPost"]