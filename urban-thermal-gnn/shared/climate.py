"""
_shared.py
════════════════════════════════════════════════════════════════
[REMOVED_ZH:2] scripts [REMOVED_ZH:7]and[REMOVED_ZH:4]。
[REMOVED_ZH:3]Run，[REMOVED_ZH:1] 01–05 [REMOVED_ZH:1] script import。
════════════════════════════════════════════════════════════════
"""
import csv
import json
import math
from pathlib import Path
from dataclasses import dataclass, field, replace
from typing import List, Dict, Optional
import numpy as np


@dataclass
class HourlyClimate:
    month:      int
    day:        int
    hour:       int
    ta:         float
    rh:         float
    wind_speed: float
    wind_dir:   float
    ghi:        float
    dni:        float
    dhi:        float
    dew_point:  float = 0.0
    horizontal_ir: float = 0.0   # W/m2 from the sky; 0 = unknown


def mean_direction(degrees) -> float:
    """Vector mean of compass directions (the mean of 350 and 10 is 0, not 180)."""
    r = np.radians(np.asarray(degrees, dtype=float))
    return float(np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360.0)


_DESIGN_CLIMATE = Path(__file__).with_name("design_climate.json")


def load_design_day(month: int) -> List["HourlyClimate"]:
    """Hourly weather of the simulated design day (hours 0-23, `hour` = start of the hour).

    Same construction as the V5 training runs: measured CWB monthly means for air temperature,
    humidity and wind in June-August, sun and sky radiation from the 15th of the month in the
    regional EPW. Built by 01_data_generation/scripts/17_build_design_climate.py.
    """
    rows = json.loads(_DESIGN_CLIMATE.read_text(encoding="utf-8"))["months"][str(int(month))]["hours"]
    return [HourlyClimate(month=int(month), day=15, **r) for r in rows]


def weather_sequence(month: int, hours, ta, rh, wind_speed, wind_from, ghi,
                     lat: float, lon: float, tz: float = 8.0):
    """Global model input of feature version 6, one row per hour: (T, 7) weather and (T, 2) time.

    Built from the weather of the scene itself, with the sun at mid-hour as in the simulations.
    Training (dataset.py) and the tool (geometry_converter.py) both call this function.
    """
    env, clock = np.zeros((len(hours), 7), np.float32), np.zeros((len(hours), 2), np.float32)
    for i, h in enumerate(hours):
        alt, _ = solar_position(lat, lon, tz, int(month), 15, h + 1)
        w, c = math.radians(float(wind_from[i])), 2 * math.pi * h / 24
        env[i] = [ta[i] / 35, rh[i] / 100, wind_speed[i] / 8, math.sin(w), math.cos(w), ghi[i] / 1000, max(0.0, alt) / 90]
        clock[i] = [math.sin(c), math.cos(c)]
    return env, clock


# Physically-grounded slider bounds for the "what-if" wind override (see
# 06_deployment app.py / frontend wind sliders): 0-8 m/s matches BOTH the
# real CWB Jun/Jul/Aug climatology at this site (raw obs range 0-7.9 m/s,
# p99=6.2) AND the model's own wind_speed/8.0 normalisation constant
# (04_training/train.py build_env_time_seq) — i.e. it's the range the
# architecture itself was normalised against, not an arbitrary UI choice.
WIND_SPEED_MIN = 0.0
WIND_SPEED_MAX = 8.0


def apply_wind_override(typical_day: List["HourlyClimate"],
                         wind_speed: Optional[float] = None,
                         wind_dir: Optional[float] = None) -> List["HourlyClimate"]:
    """
    Return a copy of `typical_day` (one HourlyClimate per hour) with
    wind_speed and/or wind_dir replaced for every hour when given (None =
    leave that field as the real EPW/CWB value for that hour). Ta/RH/GHI
    are always left untouched — this is a deliberate "what-if wind"
    exploration knob, not a full alternate-climate simulation; the rest of
    the day's real climate co-occurrence is preserved.
    """
    if wind_speed is None and wind_dir is None:
        return typical_day
    kwargs = {}
    if wind_speed is not None:
        kwargs["wind_speed"] = max(WIND_SPEED_MIN, min(WIND_SPEED_MAX, float(wind_speed)))
    if wind_dir is not None:
        kwargs["wind_dir"] = float(wind_dir) % 360.0
    return [replace(h, **kwargs) for h in typical_day]


@dataclass
class EPWData:
    city:      str   = ""
    country:   str   = ""
    latitude:  float = 0.0
    longitude: float = 0.0
    timezone:  float = 0.0
    elevation: float = 0.0
    hours: List[HourlyClimate] = field(default_factory=list)

    def get_month(self, month: int) -> List[HourlyClimate]:
        return [h for h in self.hours if h.month == month]

    def get_typical_day(self, month: int, stat: str = "hottest") -> List[HourlyClimate]:
        month_data = self.get_month(month)
        if not month_data:
            raise ValueError(f"No data for month {month}")
        if stat == "hottest":
            days: Dict[int, List] = {}
            for h in month_data:
                days.setdefault(h.day, []).append(h)
            best = max(days, key=lambda d: float(np.mean([h.ta for h in days[d]])))
            return sorted(days[best], key=lambda h: h.hour)
        # mean
        by_hour: Dict[int, List] = {}
        for h in month_data:
            by_hour.setdefault(h.hour, []).append(h)
        result = []
        for hr in sorted(by_hour):
            hs = by_hour[hr]
            avg = lambda attr: float(np.mean([getattr(h, attr) for h in hs]))
            result.append(HourlyClimate(
                month=month, day=0, hour=hr,
                ta=avg("ta"), rh=avg("rh"),
                wind_speed=avg("wind_speed"), wind_dir=mean_direction([h.wind_dir for h in hs]),
                ghi=avg("ghi"), dni=avg("dni"), dhi=avg("dhi"),
                dew_point=avg("dew_point"),
            ))
        return result


def solar_position(lat: float, lon: float, tz: float,
                   month: int, day: int, hour: int) -> tuple:
    """[REMOVED_ZH:2] (altitude_deg, azimuth_deg)。"""
    doy = sum([31,28,31,30,31,30,31,31,30,31,30,31][:month-1]) + day
    B   = math.radians(360/365*(doy-81))
    dec = math.radians(23.45*math.sin(B))
    eot = 9.87*math.sin(2*B) - 7.53*math.cos(B) - 1.5*math.sin(B)
    lst = hour - 0.5 + (lon - tz*15)/15 + eot/60
    ha  = math.radians(15*(lst-12))
    lat_r = math.radians(lat)
    sin_alt = (math.sin(lat_r)*math.sin(dec) +
               math.cos(lat_r)*math.cos(dec)*math.cos(ha))
    alt_r = math.asin(max(-1.0, min(1.0, sin_alt)))
    alt   = math.degrees(alt_r)
    cos_az = ((math.sin(dec) - math.sin(lat_r)*math.sin(alt_r)) /
              (math.cos(lat_r)*max(math.cos(alt_r), 1e-9)))
    az = math.degrees(math.acos(max(-1.0, min(1.0, cos_az))))
    if lst > 12:
        az = 360 - az
    return float(alt), float(az)


def solar_altitude_deg(lat, lon, month, day, hour, tz) -> float:
    return solar_position(lat, lon, tz, month, day, hour)[0]