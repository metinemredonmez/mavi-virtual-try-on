"""
API Router - Virtual Try-On Platform
"""

from fastapi import APIRouter

from .tryon import router as tryon_router
from .garments import router as garments_router
from .health import router as health_router
from .demo import router as demo_router
from .voice import router as voice_router
from .analytics import router as analytics_router
from .tenants import router as tenants_router

api_router = APIRouter()

# Core endpoints
api_router.include_router(tryon_router, prefix="/tryon", tags=["Try-On"])
api_router.include_router(garments_router, prefix="/garments", tags=["Garments"])
api_router.include_router(voice_router, prefix="/voice", tags=["Voice AI"])

# Business endpoints
api_router.include_router(demo_router, prefix="/demo", tags=["Book Demo"])
api_router.include_router(tenants_router, prefix="/tenants", tags=["Tenants"])
api_router.include_router(analytics_router, prefix="/analytics", tags=["Analytics"])

# System endpoints
api_router.include_router(health_router, prefix="/health", tags=["Health"])
