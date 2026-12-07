"""Default geographical stations: Tamil Nadu priority, India, and international."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class StationMeta:
    code: str
    name: str
    region: str
    country: str
    scope: str  # "tamil_nadu" | "india" | "international"
    latitude: float
    longitude: float
    elevation_m: float
    terrain_type: str  # "coastal" | "plains" | "hills"
    heatwave_threshold_c: float
    timezone: str = "Asia/Kolkata"


# IMD-aligned regional heatwave thresholds:
# Coastal stations: >= 37.0 C; Plains: >= 40.0 C; Hills: >= 30.0 C
DEFAULT_STATIONS: List[StationMeta] = [
    # Tamil Nadu
    StationMeta("TN-CHN", "Chennai", "Tamil Nadu", "India", "tamil_nadu", 13.0827, 80.2707, 6.0, "coastal", 37.0),
    StationMeta("TN-CBE", "Coimbatore", "Tamil Nadu", "India", "tamil_nadu", 11.0168, 76.9558, 411.0, "plains", 40.0),
    StationMeta("TN-MDU", "Madurai", "Tamil Nadu", "India", "tamil_nadu", 9.9252, 78.1198, 134.0, "plains", 40.0),
    StationMeta("TN-TRZ", "Tiruchirappalli", "Tamil Nadu", "India", "tamil_nadu", 10.7905, 78.7047, 85.0, "plains", 40.0),
    StationMeta("TN-SLM", "Salem", "Tamil Nadu", "India", "tamil_nadu", 11.6643, 78.1460, 278.0, "plains", 40.0),
    StationMeta("TN-TEN", "Tirunelveli", "Tamil Nadu", "India", "tamil_nadu", 8.7139, 77.7567, 47.0, "plains", 40.0),
    StationMeta("TN-TUT", "Thoothukudi", "Tamil Nadu", "India", "tamil_nadu", 8.7642, 78.1348, 4.0, "coastal", 37.0),
    StationMeta("TN-OOT", "Udhagamandalam (Ooty)", "Tamil Nadu", "India", "tamil_nadu", 11.4102, 76.6950, 2240.0, "hills", 30.0),
    # Other Major Indian Cities
    StationMeta("IN-BLR", "Bengaluru", "Karnataka", "India", "india", 12.9716, 77.5946, 920.0, "plains", 40.0),
    StationMeta("IN-BOM", "Mumbai", "Maharashtra", "India", "india", 19.0760, 72.8777, 14.0, "coastal", 37.0),
    StationMeta("IN-DEL", "New Delhi", "Delhi", "India", "india", 28.6139, 77.2090, 216.0, "plains", 40.0),
    # International Reference Cities
    StationMeta("INT-SIN", "Singapore", "Singapore", "Singapore", "international", 1.3521, 103.8198, 15.0, "coastal", 36.0, "Asia/Singapore"),
    StationMeta("INT-LON", "London", "Greater London", "United Kingdom", "international", 51.5072, -0.1276, 11.0, "plains", 30.0, "Europe/London"),
]

STATION_BY_CODE: Dict[str, StationMeta] = {s.code: s for s in DEFAULT_STATIONS}
STATION_BY_NAME: Dict[str, StationMeta] = {s.name.lower(): s for s in DEFAULT_STATIONS}


# IMD 24h rainfall classification thresholds (mm) and hourly equivalents
METEOROLOGICAL_THRESHOLDS = {
    "rain_event_mm_1h": 0.1,
    "heavy_rain_mm_1h": 7.5,          # IMD heavy rainfall hourly intensity proxy
    "heavy_rain_mm_24h": 64.5,        # IMD Heavy Rainfall
    "very_heavy_rain_mm_24h": 115.6,  # IMD Very Heavy Rainfall
    "extreme_rain_mm_24h": 204.5,     # IMD Extremely Heavy Rainfall
    "extreme_rain_mm_1h": 20.0,       # Intense short-duration cloudburst/convective threshold
    "strong_wind_kmh": 45.0,          # Gale/squall warning level
    "unusual_temp_zscore": 2.5,
    "unusual_wind_zscore": 2.5,
}
