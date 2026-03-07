import pytest
import numpy as np
from samgis_core.geo.ports import VectorizerPort


def test_vectorizer_port_cannot_instantiate():
    with pytest.raises(TypeError):
        VectorizerPort()  # type: ignore[abstract]


def test_vectorizer_port_concrete_subclass_works():
    class DummyVectorizer(VectorizerPort):
        def vectorize(
            self, mask, transform, source_crs="EPSG:3857", target_crs="EPSG:4326"
        ):
            return '{"type": "FeatureCollection", "features": []}'

    v = DummyVectorizer()
    result = v.vectorize(np.zeros((2, 2), dtype=np.uint8), (0, 1, 0, 0, 0, -1))
    assert '"FeatureCollection"' in result


def test_vectorizer_port_missing_method_raises():
    class IncompleteVectorizer(VectorizerPort):
        pass

    with pytest.raises(TypeError):
        IncompleteVectorizer()  # type: ignore[abstract]
