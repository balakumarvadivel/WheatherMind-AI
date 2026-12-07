"""Location management and geocoding endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ..core.security import require_roles
from ..database import Location, get_db
from ..ml.data_ingestion.open_meteo import geocode_location
from ..schemas.weather import LocationCreate

router = APIRouter(prefix="/locations", tags=["locations"])


@router.get("")
def list_locations(scope: str | None = None, db: Session = Depends(get_db)):
    q = db.query(Location).filter(Location.is_active == True)  # noqa: E712
    if scope:
        q = q.filter(Location.scope == scope)
    rows = q.order_by(Location.scope, Location.name).all()
    return {
        "count": len(rows),
        "locations": [
            {
                "id": r.id,
                "code": r.code,
                "name": r.name,
                "region": r.region,
                "country": r.country,
                "scope": r.scope,
                "latitude": r.latitude,
                "longitude": r.longitude,
                "elevation_m": r.elevation_m,
                "terrain_type": r.terrain_type,
                "heatwave_threshold_c": r.heatwave_threshold_c,
                "timezone": r.timezone_name,
            }
            for r in rows
        ],
    }


@router.post("", status_code=201)
def add_location(req: LocationCreate, db: Session = Depends(get_db), _user=Depends(require_roles("admin", "analyst"))):
    if db.query(Location).filter(Location.code == req.code).first():
        raise HTTPException(409, f"Location code '{req.code}' already exists")
    loc = Location(
        code=req.code.upper(),
        name=req.name,
        region=req.region,
        country=req.country,
        scope=req.scope,
        latitude=req.latitude,
        longitude=req.longitude,
        elevation_m=req.elevation_m,
        terrain_type=req.terrain_type,
        heatwave_threshold_c=req.heatwave_threshold_c,
    )
    db.add(loc)
    db.commit()
    db.refresh(loc)
    return {"id": loc.id, "code": loc.code, "name": loc.name}


@router.get("/geocode")
def search_geocode(q: str = Query(..., min_length=2)):
    try:
        results = geocode_location(q, count=6)
        return {"query": q, "results": results}
    except Exception as exc:
        return {"query": q, "results": [], "error": str(exc)}
