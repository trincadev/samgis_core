import json
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st

from samgis_core.geo.coordinates import (
    _get_latlng2pixel_projection,
    _get_point_latlng_to_pixel_coordinates,
    get_latlng_to_pixel_coordinates,
    _from4326_to3857,
    _deg2num,
    EARTH_EQUATORIAL_RADIUS,
)
from samgis_core.geo.types import LatLng, ImagePixelCoordinates
from tests import TEST_EVENTS_FOLDER

_mercator_lat = st.floats(min_value=-85, max_value=85, allow_nan=False)
_mercator_lng = st.floats(min_value=-180, max_value=180, allow_nan=False)


def test_get_latlng2pixel_projection_invalid_input():
    with pytest.raises(TypeError):
        _get_latlng2pixel_projection(LatLng(lat=None, lng=0.0))  # type: ignore[arg-type]


def test_get_point_latlng_to_pixel_coordinates_invalid_input():
    with pytest.raises(TypeError):
        _get_point_latlng_to_pixel_coordinates(LatLng(lat=None, lng=0.0), zoom=10)  # type: ignore[arg-type]


def test_get_latlng2pixel_projection_europe():
    result = _get_latlng2pixel_projection(LatLng(lat=38.489, lng=14.937))
    assert isinstance(result, ImagePixelCoordinates)
    assert result.x == pytest.approx(138.6, abs=1)
    assert result.y == pytest.approx(98.3, abs=1)


def test_get_latlng2pixel_projection_equator():
    result = _get_latlng2pixel_projection(LatLng(lat=0, lng=0))
    assert result.x == pytest.approx(128, abs=0.1)
    assert result.y == pytest.approx(128, abs=0.1)


def test_get_latlng2pixel_projection_prime_meridian():
    result = _get_latlng2pixel_projection(LatLng(lat=45, lng=0))
    assert result.x == pytest.approx(128, abs=0.1)


def test_get_latlng2pixel_projection_antimeridian_east():
    result = _get_latlng2pixel_projection(LatLng(lat=0, lng=180))
    assert result.x == pytest.approx(256, abs=0.1)


def test_get_latlng2pixel_projection_antimeridian_west():
    result = _get_latlng2pixel_projection(LatLng(lat=0, lng=-180))
    assert result.x == pytest.approx(0, abs=0.1)


def test_get_latlng2pixel_projection_sin_y_clamping_north_pole():
    result = _get_latlng2pixel_projection(LatLng(lat=89.9, lng=0))
    assert isinstance(result, ImagePixelCoordinates)


def test_get_latlng2pixel_projection_sin_y_clamping_south_pole():
    result = _get_latlng2pixel_projection(LatLng(lat=-89.9, lng=0))
    assert isinstance(result, ImagePixelCoordinates)


def test_get_point_latlng_to_pixel_coordinates_zoom_0():
    result = _get_point_latlng_to_pixel_coordinates(LatLng(lat=0, lng=0), zoom=0)
    projection = _get_latlng2pixel_projection(LatLng(lat=0, lng=0))
    assert result.x == int(projection.x)
    assert result.y == int(projection.y)


def test_get_point_latlng_to_pixel_coordinates_zoom_10():
    result = _get_point_latlng_to_pixel_coordinates(LatLng(lat=0, lng=0), zoom=10)
    projection = _get_latlng2pixel_projection(LatLng(lat=0, lng=0))
    scale = 1024
    assert result.x == int(projection.x * scale)
    assert result.y == int(projection.y * scale)


@pytest.mark.parametrize(
    "region", ["europe", "north_america", "south_america", "oceania"]
)
def test_get_latlng_to_pixel_coordinates_fixture(region):
    fixture_path = TEST_EVENTS_FOLDER / "get_latlng_to_pixel_coordinates.json"
    with open(fixture_path) as f:
        data = json.load(f)

    test_case = data[region]
    input_data = test_case["input"]
    expected = test_case["output"]

    latlng_origin_ne = LatLng(**input_data["latlng_origin_ne"])
    latlng_origin_sw = LatLng(**input_data["latlng_origin_sw"])
    latlng_current_point = LatLng(**input_data["latlng_current_point"])

    result = get_latlng_to_pixel_coordinates(
        latlng_origin_ne=latlng_origin_ne,
        latlng_origin_sw=latlng_origin_sw,
        latlng_current_point=latlng_current_point,
        zoom=input_data["zoom"],
        k=input_data["k"],
    )

    assert result.x == expected["x"]
    assert result.y == expected["y"]


def test_get_latlng_to_pixel_coordinates_negative_coords():
    fixture_path = TEST_EVENTS_FOLDER / "get_latlng_to_pixel_coordinates.json"
    with open(fixture_path) as f:
        data = json.load(f)

    test_case = data["south_america"]
    input_data = test_case["input"]

    latlng_origin_ne = LatLng(**input_data["latlng_origin_ne"])
    latlng_origin_sw = LatLng(**input_data["latlng_origin_sw"])
    latlng_current_point = LatLng(**input_data["latlng_current_point"])

    result = get_latlng_to_pixel_coordinates(
        latlng_origin_ne=latlng_origin_ne,
        latlng_origin_sw=latlng_origin_sw,
        latlng_current_point=latlng_current_point,
        zoom=input_data["zoom"],
        k=input_data["k"],
    )

    assert isinstance(result, ImagePixelCoordinates)
    assert result.x >= 0
    assert result.y >= 0


def test_from4326_to3857_origin():
    x, y = _from4326_to3857(lat=0, lon=0)
    assert x == pytest.approx(0.0, abs=0.1)
    assert y == pytest.approx(0.0, abs=0.1)


def test_from4326_to3857_known_coords():
    x, y = _from4326_to3857(lat=45, lon=90)
    from math import radians, log, tan

    expected_x = radians(90) * EARTH_EQUATORIAL_RADIUS
    expected_y = log(tan(radians(45 + 45 / 2))) * EARTH_EQUATORIAL_RADIUS
    assert x == pytest.approx(expected_x, rel=1e-5)
    assert y == pytest.approx(expected_y, rel=1e-5)


def test_deg2num_zoom_0():
    x, y = _deg2num(lat=0, lon=0, zoom=0)
    assert x == pytest.approx(0.5, abs=0.01)
    assert y == pytest.approx(0.5, abs=0.01)


def test_deg2num_zoom_10():
    x, y = _deg2num(lat=0, lon=0, zoom=10)
    assert x == pytest.approx(512, abs=0.1)
    assert y == pytest.approx(512, abs=0.1)


def test_deg2num_nonzero_lat_lon():
    """Non-origin coords: lat=45, lon=90, zoom=2 — verifies both x and y formulas."""
    from math import asinh, radians, tan, pi

    lat, lon, zoom = 45.0, 90.0, 2
    n = 2**zoom
    expected_x = (lon + 180) / 360 * n
    expected_y = (1 - asinh(tan(radians(lat))) / pi) * n / 2
    x, y = _deg2num(lat=lat, lon=lon, zoom=zoom)
    assert x == pytest.approx(expected_x, rel=1e-9)
    assert y == pytest.approx(expected_y, rel=1e-9)


def test_deg2num_negative_lat_lon():
    """Negative coords to exercise sign handling."""
    from math import asinh, radians, tan, pi

    lat, lon, zoom = -30.0, -60.0, 3
    n = 2**zoom
    expected_x = (lon + 180) / 360 * n
    expected_y = (1 - asinh(tan(radians(lat))) / pi) * n / 2
    x, y = _deg2num(lat=lat, lon=lon, zoom=zoom)
    assert x == pytest.approx(expected_x, rel=1e-9)
    assert y == pytest.approx(expected_y, rel=1e-9)


# --- Hypothesis property tests ---


@example(lat=0.0, lng1=-180.0, lng2=180.0)
@example(lat=45.0, lng1=0.0, lng2=1.0)
@given(lat=_mercator_lat, lng1=_mercator_lng, lng2=_mercator_lng)
def test_mercator_projection_x_monotonic_in_lng(lat, lng1, lng2):
    assume(lng1 < lng2)
    x1 = _get_latlng2pixel_projection(LatLng(lat=lat, lng=lng1)).x
    x2 = _get_latlng2pixel_projection(LatLng(lat=lat, lng=lng2)).x
    assert x1 <= x2


@example(
    ne=LatLng(lat=0.0, lng=0.0),
    sw=LatLng(lat=0.0, lng=0.0),
    current=LatLng(lat=0.0, lng=0.0),
    zoom=0,
)
@given(
    ne=st.builds(LatLng, lat=_mercator_lat, lng=_mercator_lng),
    sw=st.builds(LatLng, lat=_mercator_lat, lng=_mercator_lng),
    current=st.builds(LatLng, lat=_mercator_lat, lng=_mercator_lng),
    zoom=st.integers(min_value=0, max_value=20),
)
def test_pixel_coords_always_nonneg(ne, sw, current, zoom):
    result = get_latlng_to_pixel_coordinates(ne, sw, current, zoom, k="test")
    assert result.x >= 0
    assert result.y >= 0


@example(lat=0.0, lon=0.0)
@example(lat=45.0, lon=90.0)
@given(lat=_mercator_lat, lon=_mercator_lng)
def test_from4326_to3857_antisymmetry(lat, lon):
    x, y = _from4326_to3857(lat, lon)
    x_neg, y_neg = _from4326_to3857(-lat, -lon)
    assert x_neg == pytest.approx(-x, abs=1e-6)
    assert y_neg == pytest.approx(-y, abs=1e-6)


# --- Counter-input tests: out-of-bounds lat/lng ---


@pytest.mark.parametrize(
    "lat,lng",
    [
        (91, 0),
        (-91, 0),
        (0, 181),
        (0, -181),
        (float("inf"), 0),
        (0, float("inf")),
        (float("nan"), 0),
    ],
)
def test_get_latlng2pixel_projection_rejects_oob(lat, lng):
    with pytest.raises(ValueError):
        _get_latlng2pixel_projection(LatLng(lat=lat, lng=lng))


@pytest.mark.parametrize(
    "lat,lon",
    [
        (85.06, 0),
        (-85.06, 0),
        (90, 0),
        (-90, 0),
        (0, 181),
        (0, -181),
    ],
)
def test_from4326_to3857_rejects_oob(lat, lon):
    with pytest.raises(ValueError):
        _from4326_to3857(lat, lon)


@pytest.mark.parametrize(
    "lat,lon,zoom",
    [
        (85.06, 0, 5),
        (0, 0, -1),
    ],
)
def test_deg2num_rejects_oob(lat, lon, zoom):
    with pytest.raises(ValueError):
        _deg2num(lat, lon, zoom)
