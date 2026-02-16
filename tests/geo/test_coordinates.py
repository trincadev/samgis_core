# TODO: add input validation tests once coordinates.py validates lat/lng bounds (see geo module roadmap)
# TODO: add exception tests for _get_latlng2pixel_projection, _get_point_latlng_to_pixel_coordinates
import json
import pytest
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


@pytest.mark.parametrize("region", ["europe", "north_america", "south_america", "oceania"])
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
        k=input_data["k"]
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
        k=input_data["k"]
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
    expected_y = log(tan(radians(45 + 45/2))) * EARTH_EQUATORIAL_RADIUS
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
