"""Health Check Endpoints"""
from fastapi import APIRouter
router = APIRouter()

@router.get("/")
async def health():
    return {"status": "healthy"}

@router.get("/ready")
async def readiness():
    return {"ready": True, "services": {"database": True, "redis": True, "ml": True}}

@router.get("/live")
async def liveness():
    return {"alive": True}
