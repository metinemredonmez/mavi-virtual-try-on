"""
Garments API - Product Catalog Management
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import Optional, List
from enum import Enum

router = APIRouter()


class GarmentCategory(str, Enum):
    JEANS = "jeans"
    PANTS = "pants"
    SHORTS = "shorts"
    SKIRT = "skirt"
    TSHIRT = "tshirt"
    SHIRT = "shirt"
    JACKET = "jacket"
    DRESS = "dress"


class Garment(BaseModel):
    id: str
    sku: str
    name: str
    category: GarmentCategory
    brand: str
    sizes: List[str]
    colors: List[str]
    price: float
    currency: str = "TRY"
    image_url: str
    thumbnail_url: str
    tryon_enabled: bool = True


class GarmentList(BaseModel):
    items: List[Garment]
    total: int
    page: int
    pages: int


@router.get("/", response_model=GarmentList)
async def list_garments(
    category: Optional[GarmentCategory] = None,
    brand: Optional[str] = None,
    size: Optional[str] = None,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
    search: Optional[str] = None,
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100)
):
    """List garments with filters"""
    # TODO: Database query
    return GarmentList(items=[], total=0, page=page, pages=0)


@router.get("/{garment_id}", response_model=Garment)
async def get_garment(garment_id: str):
    """Get single garment by ID"""
    # TODO: Database query
    raise HTTPException(404, "Garment not found")


@router.post("/")
async def create_garment(garment: Garment):
    """Create new garment (admin only)"""
    return {"id": garment.id, "created": True}


@router.put("/{garment_id}")
async def update_garment(garment_id: str, garment: Garment):
    """Update garment (admin only)"""
    return {"id": garment_id, "updated": True}


@router.delete("/{garment_id}")
async def delete_garment(garment_id: str):
    """Delete garment (admin only)"""
    return {"id": garment_id, "deleted": True}


@router.post("/{garment_id}/upload-image")
async def upload_garment_image(garment_id: str):
    """Upload garment image for try-on processing"""
    return {"garment_id": garment_id, "image_processed": True}
