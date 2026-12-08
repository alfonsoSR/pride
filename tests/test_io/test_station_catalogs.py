from pride import io
import pytest
import numpy as np
from astropy import time

TOL = 1e-15


@pytest.mark.parametrize(
    ["station", "expected_coordinates", "fails"],
    [
        (
            "YAMAGU32",
            np.array([-3502544.2588, 3950966.3969, 3566381.1649]),
            False,
        ),  # YAMAGUCHI
        (
            "INVALID",
            np.array([0.0, 0.0, 0.0]),
            True,
        ),  # Fails: Invalid station name
    ],
    ids=[
        "Yamaguchi",
        "Invalid station name",
    ],
)
def test_get_station_coordinates(
    station: str, expected_coordinates: np.ndarray, fails: bool
) -> None:

    if fails:
        with pytest.raises(SystemExit):
            _ = io.load_station_coordinates_from_catalog(station)
        return None

    coords = io.load_station_coordinates_from_catalog(station)
    assert np.allclose(coords, expected_coordinates, atol=TOL)

    return None


@pytest.mark.parametrize(
    ["station", "expected_velocity", "fails"],
    [
        (
            "EFLSBERG",
            np.array([-0.01431, 0.01675, 0.01077]),
            False,
        ),  # EFLSBERG
        (
            "INVALID",
            np.array([0.0, 0.0, 0.0]),
            True,
        ),  # Fails: Invalid station name
    ],
    ids=[
        "EFLSBERG",
        "Invalid station name",
    ],
)
def test_get_station_velocity(
    station: str, expected_velocity: np.ndarray, fails: bool
) -> None:

    if fails:
        with pytest.raises(SystemExit):
            _ = io.load_station_velocity_from_catalog(station)
        return None

    v = io.load_station_velocity_from_catalog(station)
    assert np.allclose(v, expected_velocity, atol=TOL)

    return None


def test_get_reference_epoch() -> None:

    expected_epoch = time.Time(54660, format="mjd", scale="utc")
    reference_epoch = io.load_reference_epoch_for_station_catalog("YAMAGU32")
    difference = (reference_epoch - expected_epoch).to_value("s")
    assert isinstance(difference, float)
    assert abs(difference) == 0

    return None
