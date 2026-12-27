"""Physical checks of shared/mrt_physics.py.   python -m pytest shared/test_mrt_physics.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import mrt_physics as P, mean_direction

TREE = [dict(x=0.0, y=0.0, radius=3.0, height=8.0)]
BOX = lambda h, x=0.0: [dict(footprint=[[x - 5, -5], [x + 5, -5], [x + 5, 5], [x - 5, 5]], height=h)]
GRID = np.stack(np.meshgrid(np.arange(-40, 41, 1.0), np.arange(-40, 41, 1.0)), -1).reshape(-1, 2)
DAY = dict(ta=30.0, rh=70.0, dni=700.0, dhi=250.0)


def run(pts, b, t, alt=50, az=250, **k):
    return P.mrt(**{**DAY, **k}, alt_deg=alt, views=P.view_factors(pts, b, t), clear=(s := P.sun_exposure(pts, b, t, alt, az))[0], canopy_hit=s[1])


def shade_centre(alt, az):
    return GRID[P.sun_exposure(GRID, [], TREE, alt, az)[1]].mean(0)


def test_tree_shade_falls_away_from_the_sun():
    for az in (90, 135, 180, 270):
        c = shade_centre(45, az); d = np.array([np.sin(np.radians(az)), np.cos(np.radians(az))])
        assert np.allclose(c, -d * (8 - 1.5) / np.tan(np.radians(45)), atol=0.6)


def test_tree_shade_lengthens_as_the_sun_sinks():
    r = [np.hypot(*shade_centre(a, 270)) for a in (80, 60, 40, 20)]
    assert all(np.diff(r) > 0) and r[0] < 1.6


def test_no_direct_sun_below_the_horizon():
    clear, _ = P.sun_exposure(GRID, [], [], -3, 280); assert not clear.any()


def test_view_factors_sum_to_one_and_open_field_sees_only_sky():
    v = P.view_factors(GRID[::50], BOX(20, 20), TREE); assert np.allclose(sum(v), 1) and min(x.min() for x in v) >= 0
    assert np.allclose(P.view_factors(GRID[:3], [], [])[0], 1)


def test_wall_view_factor_matches_the_analytic_long_wall():
    # infinitely long wall of height H at distance d: F_wall = (1 - cos(elevation)) / 2
    wall = [dict(footprint=[[-5000, 10], [5000, 10], [5000, 12], [-5000, 12]], height=11.5)]
    assert abs(P.view_factors(np.zeros((1, 2)), wall, [], n_az=360)[2][0] - (1 - np.cos(np.arctan(1.0))) / 2) < 0.005


def test_shade_and_sun_order():
    p = np.array([[0.0, 0.0]])
    sunny, tree = run(p, [], [], alt=85)[0][0], run(p, [], TREE, alt=85)[0][0]
    assert 5 < sunny - tree < 40


def test_mrt_rises_with_sun_and_equals_surroundings_without_radiation_exchange():
    p = np.array([[0.0, 0.0]]); m = [run(p, [], [], dni=d)[0][0] for d in (0, 200, 400, 800)]
    assert all(np.diff(m) > 0)
    ir = P.SIGMA * 303.15 ** 4                                  # sky as warm as the air, no sun
    assert abs(run(p, [], [], dni=0.0, dhi=0.0, horizontal_ir=ir)[0][0] - 30) < 1e-6


def test_clear_night_sky_cools():
    assert run(np.zeros((1, 2)), [], [], dni=0.0, dhi=0.0, alt=-10)[0][0] < 30


def test_taller_building_never_adds_sunlit_points():
    n = [P.sun_exposure(GRID, BOX(h), [], 35, 250)[0].sum() for h in (3, 9, 18, 36)]; assert all(np.diff(n) <= 0)


def test_parameters_within_physical_bounds():
    assert all(P.PARAMS[k][1] <= v <= P.PARAMS[k][2] for k, v in P.load_params().items())


def test_mean_direction_wraps():
    assert abs((mean_direction([350, 10]) + 180) % 360 - 180) < 1e-6
