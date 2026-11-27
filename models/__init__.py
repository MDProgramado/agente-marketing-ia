"""Models package — re-exports para conveniência."""
from models.db import PriceHistory, ProductPerformance, ScheduledPost, SentProduct
from models.schemas import ProductOpportunity

__all__ = ["PriceHistory", "ProductPerformance", "ScheduledPost", "SentProduct", "ProductOpportunity"]
