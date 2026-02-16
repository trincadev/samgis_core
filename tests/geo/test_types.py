from samgis_core.geo.types import ImagePixelCoordinates, LatLng, AffineTransform


def test_image_pixel_coordinates_construction():
    p = ImagePixelCoordinates(x=10, y=20.5)
    assert p.x == 10
    assert p.y == 20.5


def test_latlng_construction():
    latlong = LatLng(lat=45.0, lng=9.0)
    assert latlong.lat == 45.0
    assert latlong.lng == 9.0


def test_affine_transform_alias():
    t: AffineTransform = (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
    assert len(t) == 6
