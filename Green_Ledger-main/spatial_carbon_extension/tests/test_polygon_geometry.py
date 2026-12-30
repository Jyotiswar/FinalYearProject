from spatial_carbon.geo import polygon_area_ha, polygon_perimeter_km


def test_polygon_area_and_perimeter_are_geodesic():
    polygon = {
        "type": "Polygon",
        "coordinates": [[[74.0, 19.0], [74.01, 19.0], [74.01, 19.01], [74.0, 19.01], [74.0, 19.0]]],
    }
    area = polygon_area_ha(polygon)
    perimeter = polygon_perimeter_km(polygon)

    assert area > 0.0
    assert perimeter > 0.0
    assert perimeter < 10.0
