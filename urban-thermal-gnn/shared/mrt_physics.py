"""
shared/mrt_physics.py
Physically based outdoor mean radiant temperature (MRT) for a standing person at 1.5 m.

Every term is a named radiation flux; nothing is a black-box regression.

Short wave (ASHRAE 55 "SolarCal", Arens et al. 2015)
    direct    : fp(altitude) * DNI,             only where the ray to the sun is clear
    diffuse   : 0.5 f_eff * DHI * (sky + tau * canopy + rho_wall * wall)
    reflected : 0.5 f_eff * rho_ground * global irradiance on the local ground
    dMRT      = (alpha / eps) * flux / (f_eff * h_r)

Long wave (Stefan-Boltzmann, view-factor weighted)
    T_lw^4 = 0.5 (F_sky T_sky^4 + F_canopy T_canopy^4 + F_wall T_wall^4) + 0.5 T_ground^4
    F_sky + F_canopy + F_wall = 1
    sunlit surfaces follow a sol-air rise:  T_surface = Ta + r * absorbed-side irradiance

Shade is directional: from each point a ray is cast towards the sun (azimuth, altitude).
A building blocks it if its wall is higher than the ray; a canopy, a disc at tree height,
blocks it where the ray crosses the disc. A tree's shade therefore falls on the side away
from the sun and lengthens as the sun gets lower.

Free parameters are material properties, bounded to physical ranges and calibrated on the
training split of the Radiance/EnergyPlus runs (04_training/fit_mrt_physics.py).
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np

SIGMA = 5.670374e-8
F_EFF, ALPHA, EPS, H_R = 0.725, 0.70, 0.95, 6.012   # ASHRAE 55 standing person
SENSOR_Z = 1.5

# name: (default, lower, upper)
PARAMS = {
    "rho_ground":  (0.20, 0.05, 0.40),    # ground albedo
    "rho_wall":    (0.30, 0.05, 0.60),    # wall reflectance for diffuse light
    "tau_diffuse": (0.40, 0.05, 0.60),    # canopy transmittance, light scattered downwards
    "tau_direct":  (0.05, 0.00, 0.40),    # canopy transmittance, unscattered sunlight
    "r_ground":    (0.02, 0.00, 0.06),    # K per W/m2, absorptance / surface heat transfer coefficient
    "r_wall":      (0.01, 0.00, 0.06),
    "r_canopy":    (0.005, 0.00, 0.02),   # small: leaves are cooled by transpiration
}
_JSON = Path(__file__).with_name("mrt_params.json")


def load_params() -> dict:
    if _JSON.exists():
        return json.loads(_JSON.read_text(encoding="utf-8"))["params"]
    return {k: v[0] for k, v in PARAMS.items()}


def sky_temperature(ta, rh, horizontal_ir=0.0):
    """Sky temperature (K): measured horizontal infrared if given, else Prata (1996) clear sky."""
    if horizontal_ir and horizontal_ir > 0:
        return (horizontal_ir / SIGMA) ** 0.25
    tk = np.asarray(ta, float) + 273.15
    e = np.asarray(rh, float) / 100 * 6.112 * np.exp(17.62 * (tk - 273.15) / (tk - 30.03))   # hPa
    w = 46.5 * e / tk
    return (1 - (1 + w) * np.exp(-np.sqrt(1.2 + 3 * w))) ** 0.25 * tk


def projected_area_factor(alt_deg):
    """Projected area factor of a standing person, averaged over body azimuth (VDI 3787)."""
    a = np.clip(alt_deg, 0, 90)
    return 0.308 * np.cos(np.radians(a * (1 - a ** 2 / 48402)))


# ── geometry ────────────────────────────────────────────────────
def _edges(buildings):
    E, H = [], []
    for b in buildings:
        fp = np.asarray(b["footprint"], float)[:, :2]
        if len(fp) > 1 and np.allclose(fp[0], fp[-1]):
            fp = fp[:-1]
        h = float(b.get("height", 10.0))
        for i in range(len(fp)):
            E.append((fp[i], fp[(i + 1) % len(fp)])); H.append(h)
    return np.array(E, float).reshape(-1, 2, 2), np.array(H, float)


def _tree_array(trees):
    return np.array([(t["x"], t["y"], t.get("radius", t.get("height", 5.0) * 0.4), t.get("height", 5.0))
                     if "x" in t else (*t["pos"][:2], t.get("radius", t["height"] * 0.4), t["height"])
                     for t in trees], float).reshape(-1, 4)


def _horizon_tan(pts, azimuth, E, H):
    """Tangent of the building skyline elevation seen from each point towards a compass azimuth (rad)."""
    if not len(H):
        return np.zeros(len(pts))
    d = np.array([math.sin(azimuth), math.cos(azimuth)])
    a, e = E[:, 0], E[:, 1] - E[:, 0]
    den = d[0] * e[:, 1] - d[1] * e[:, 0]
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    r = a[None] - pts[:, None]
    dist = (r[..., 0] * e[:, 1] - r[..., 1] * e[:, 0]) / den
    u = (r[..., 0] * d[1] - r[..., 1] * d[0]) / den
    ok = (dist > 0.01) & (u >= 0) & (u <= 1)
    return np.where(ok, np.maximum(H - SENSOR_Z, 0) / np.maximum(dist, 0.05), 0.0).max(1)


def _through_canopy(pts, azimuth, tan_alt, T):
    """True where the ray (azimuth, altitude) from a point crosses a canopy disc."""
    if not len(T):
        return np.zeros(len(pts), bool)
    d = np.array([math.sin(azimuth), math.cos(azimuth)])
    q = pts[:, None] + (np.maximum(T[:, 3] - SENSOR_Z, 0) / tan_alt)[None, :, None] * d
    return (np.hypot(q[..., 0] - T[None, :, 0], q[..., 1] - T[None, :, 1]) <= T[:, 2]).any(1)


def view_factors(pts, buildings, trees, n_az=36):
    """Cosine-weighted shares (sky, canopy, wall) of the upper hemisphere; they sum to 1."""
    pts = np.asarray(pts, float)[:, :2]
    E, H = _edges(buildings); T = _tree_array(trees)
    az = (np.arange(n_az) + 0.5) * 2 * np.pi / n_az
    tan = np.stack([_horizon_tan(pts, a, E, H) for a in az], 1)
    wall = (tan ** 2 / (1 + tan ** 2)).mean(1)
    canopy = np.zeros(len(pts))
    if len(T):
        n_el = 9
        edge = np.linspace(0, np.pi / 2, n_el + 1)
        for lo, hi in zip(edge[:-1], edge[1:]):
            w, tm = math.sin(hi) ** 2 - math.sin(lo) ** 2, math.tan((lo + hi) / 2)
            for k, a in enumerate(az):
                canopy += w / n_az * (_through_canopy(pts, a, tm, T) & (tan[:, k] < tm))
    canopy = np.minimum(canopy, 1 - wall)
    return 1 - wall - canopy, canopy, wall


def sun_exposure(pts, buildings, trees, alt_deg, az_deg):
    """(clear of buildings, through a canopy) as booleans for one sun position."""
    pts = np.asarray(pts, float)[:, :2]
    if alt_deg <= 0.5:
        return np.zeros(len(pts), bool), np.zeros(len(pts), bool)
    E, H = _edges(buildings)
    t, a = math.tan(math.radians(alt_deg)), math.radians(az_deg)
    return _horizon_tan(pts, a, E, H) < t, _through_canopy(pts, a, t, _tree_array(trees))


def beam_blocked(clear, canopy_hit):
    """Shade flag of feature version 6: 1 where a building or a canopy stands between the point and the sun."""
    return 1.0 - (np.asarray(clear, bool) & ~np.asarray(canopy_hit, bool)).astype(np.float32)


# ── radiation balance ───────────────────────────────────────────
def mrt(ta, rh, dni, dhi, alt_deg, views, clear, canopy_hit, params=None, horizontal_ir=0.0):
    """Returns (MRT, short-wave part of MRT), both in degC / K, per point."""
    p = params or load_params()
    sky, can, wall = views
    beam = np.where(clear, np.where(canopy_hit, p["tau_direct"], 1.0), 0.0)          # unscattered sunlight
    scattered = np.where(clear & canopy_hit, p["tau_diffuse"], 0.0)                  # sunlight spread by leaves
    s = max(math.sin(math.radians(alt_deg)), 0.0)
    dome = sky + p["tau_diffuse"] * can + p["rho_wall"] * wall
    diffuse = dhi * dome + dni * s * scattered
    ground = diffuse + dni * s * beam
    flux = (projected_area_factor(alt_deg) * F_EFF * dni * beam
            + 0.5 * F_EFF * diffuse + 0.5 * F_EFF * p["rho_ground"] * ground)
    sw = ALPHA / EPS * flux / (F_EFF * H_R)

    k = np.asarray(ta, float) + 273.15
    glob = dhi + dni * s
    up = (sky * sky_temperature(ta, rh, horizontal_ir) ** 4
          + can * (k + p["r_canopy"] * glob) ** 4
          + wall * (k + p["r_wall"] * glob) ** 4)
    lw = (0.5 * up + 0.5 * (k + p["r_ground"] * ground) ** 4) ** 0.25 - 273.15
    return lw + sw, sw
