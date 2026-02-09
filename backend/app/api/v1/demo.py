"""
Book Demo Endpoints - B2B Sales
Tekstil firmaları için demo talep sistemi
"""

from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, EmailStr, Field
from typing import Optional, List
from datetime import datetime, date
from enum import Enum
import uuid

router = APIRouter()


class CompanySize(str, Enum):
    STARTUP = "1-10"
    SMALL = "11-50"
    MEDIUM = "51-200"
    LARGE = "201-1000"
    ENTERPRISE = "1000+"


class Industry(str, Enum):
    FASHION = "fashion"
    DENIM = "denim"
    SPORTSWEAR = "sportswear"
    LUXURY = "luxury"
    FAST_FASHION = "fast_fashion"
    ECOMMERCE = "ecommerce"
    MARKETPLACE = "marketplace"
    OTHER = "other"


class DemoRequest(BaseModel):
    """Demo request from potential client"""
    # Contact Info
    first_name: str = Field(..., min_length=2, max_length=50)
    last_name: str = Field(..., min_length=2, max_length=50)
    email: EmailStr
    phone: str = Field(..., min_length=10, max_length=20)
    job_title: str

    # Company Info
    company_name: str
    company_website: Optional[str] = None
    company_size: CompanySize
    industry: Industry
    country: str = "Turkey"

    # Requirements
    monthly_orders: Optional[int] = None  # Aylık sipariş sayısı
    categories: List[str] = ["jeans"]  # İlgilenilen kategoriler
    current_solution: Optional[str] = None  # Mevcut çözüm varsa
    integration_type: Optional[str] = None  # API, Widget, SDK

    # Preferences
    preferred_date: Optional[date] = None
    preferred_time: Optional[str] = None  # "morning", "afternoon"
    timezone: str = "Europe/Istanbul"
    message: Optional[str] = None

    # Marketing
    how_did_you_hear: Optional[str] = None
    referral_code: Optional[str] = None


class DemoResponse(BaseModel):
    """Response after demo request"""
    request_id: str
    status: str
    message: str
    calendar_link: Optional[str] = None
    next_steps: List[str]


class DemoSlot(BaseModel):
    """Available demo slot"""
    date: date
    time: str
    timezone: str
    available: bool
    sales_rep: Optional[str] = None


class PricingTier(BaseModel):
    """Pricing information"""
    name: str
    price: str
    period: str
    features: List[str]
    api_calls: str
    support: str
    highlighted: bool = False


# ============ Demo Booking Endpoints ============

@router.post("/request", response_model=DemoResponse)
async def request_demo(
    demo: DemoRequest,
    background_tasks: BackgroundTasks
):
    """
    Request a product demo

    This will:
    1. Create a demo request in CRM
    2. Send confirmation email
    3. Notify sales team
    4. Schedule follow-up

    For textile/fashion companies interested in Virtual Try-On platform.
    """
    request_id = str(uuid.uuid4())[:8].upper()

    # TODO: Save to database/CRM
    # TODO: Send to Salesforce/HubSpot

    # Send emails in background
    background_tasks.add_task(
        send_demo_confirmation_email,
        demo.email,
        demo.first_name,
        request_id
    )

    background_tasks.add_task(
        notify_sales_team,
        demo
    )

    # Generate calendar link
    calendar_link = f"https://calendly.com/virtualtryon/demo?name={demo.first_name}&email={demo.email}"

    return DemoResponse(
        request_id=request_id,
        status="received",
        message=f"Teşekkürler {demo.first_name}! Demo talebiniz alındı.",
        calendar_link=calendar_link,
        next_steps=[
            "Talebiniz satış ekibimize iletildi",
            "24 saat içinde sizinle iletişime geçeceğiz",
            "Demo öncesi hazırlık dökümanı email ile gönderilecek",
            "İsterseniz hemen calendly linkinden randevu alabilirsiniz"
        ]
    )


@router.get("/slots", response_model=List[DemoSlot])
async def get_available_slots(
    start_date: date = None,
    end_date: date = None,
    timezone: str = "Europe/Istanbul"
):
    """
    Get available demo slots for next 2 weeks
    """
    # TODO: Integrate with calendar API
    # Mock data
    return [
        DemoSlot(
            date=date(2024, 1, 20),
            time="10:00",
            timezone=timezone,
            available=True,
            sales_rep="Ahmet Yılmaz"
        ),
        DemoSlot(
            date=date(2024, 1, 20),
            time="14:00",
            timezone=timezone,
            available=True,
            sales_rep="Elif Demir"
        ),
        DemoSlot(
            date=date(2024, 1, 21),
            time="11:00",
            timezone=timezone,
            available=True,
            sales_rep="Ahmet Yılmaz"
        ),
    ]


@router.post("/schedule")
async def schedule_demo(
    request_id: str,
    slot_date: date,
    slot_time: str,
    background_tasks: BackgroundTasks
):
    """
    Schedule a specific demo slot
    """
    # TODO: Implement scheduling
    return {
        "success": True,
        "message": "Demo randevunuz oluşturuldu!",
        "meeting_link": "https://meet.google.com/xxx-xxxx-xxx",
        "calendar_event": "demo_event.ics"
    }


# ============ Pricing Endpoints ============

@router.get("/pricing", response_model=List[PricingTier])
async def get_pricing():
    """
    Get pricing information for different tiers
    """
    return [
        PricingTier(
            name="Starter",
            price="$499",
            period="/ay",
            features=[
                "5,000 API çağrısı/ay",
                "1 kategori (jeans veya üst)",
                "Standart kalite",
                "Email destek",
                "Temel analitik"
            ],
            api_calls="5,000/ay",
            support="Email"
        ),
        PricingTier(
            name="Professional",
            price="$1,499",
            period="/ay",
            features=[
                "25,000 API çağrısı/ay",
                "Tüm kategoriler",
                "Yüksek kalite (HD)",
                "Öncelikli destek",
                "Gelişmiş analitik",
                "SDK erişimi",
                "White-label widget"
            ],
            api_calls="25,000/ay",
            support="Öncelikli",
            highlighted=True
        ),
        PricingTier(
            name="Enterprise",
            price="Özel",
            period="",
            features=[
                "Sınırsız API çağrısı",
                "Tüm kategoriler + özel",
                "En yüksek kalite (4K)",
                "7/24 destek",
                "Özel analitik dashboard",
                "Özel model eğitimi",
                "On-premise kurulum",
                "SLA garantisi",
                "Dedicated account manager"
            ],
            api_calls="Sınırsız",
            support="7/24 Dedicated"
        )
    ]


@router.post("/quote")
async def request_quote(
    company_name: str,
    email: EmailStr,
    monthly_volume: int,
    requirements: Optional[str] = None
):
    """
    Request custom quote for enterprise clients
    """
    # TODO: Generate custom quote
    return {
        "success": True,
        "message": "Özel teklifiniz hazırlanıyor. 48 saat içinde size ulaşacağız.",
        "quote_id": str(uuid.uuid4())[:8].upper()
    }


# ============ Lead Tracking ============

@router.post("/track")
async def track_lead_activity(
    email: str,
    action: str,  # "viewed_pricing", "started_trial", "watched_demo_video"
    metadata: Optional[dict] = None
):
    """
    Track lead activity for sales pipeline
    """
    # TODO: Send to analytics/CRM
    return {"tracked": True}


# ============ Helper Functions ============

async def send_demo_confirmation_email(email: str, name: str, request_id: str):
    """Send confirmation email to prospect"""
    # TODO: Implement email sending
    # Use SendGrid, AWS SES, or similar
    print(f"Sending confirmation email to {email}")


async def notify_sales_team(demo: DemoRequest):
    """Notify sales team about new demo request"""
    # TODO: Send Slack notification, email to sales
    print(f"New demo request from {demo.company_name}")
