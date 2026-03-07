"""Hypothesis profiles: 50 examples locally, 200 in CI."""

from hypothesis import HealthCheck, settings

settings.register_profile("default", max_examples=50)
settings.register_profile(
    "ci", max_examples=200, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile("default")
