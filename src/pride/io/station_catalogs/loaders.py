from ..resources import internal_catalog_path, load_catalog
import numpy as np
from pathlib import Path
from ...logger import log
from astropy import time
import re

# Paths to relevant internal catalogs
ALTERNATIVE_STATION_NAMES = load_catalog("alternative_station_names")
STATION_COORDINATES: Path = internal_catalog_path("station_positions")
STATION_VELOCITIES: Path = internal_catalog_path("station_velocities")

# Key = value pairs in a locations.dat entry (values may be quoted)
_KEY_VALUE = re.compile(r"(\w+)\s*=\s*('[^']*'|\"[^\"]*\"|[^\s]+)")


def _load_station_entry_from_locations(station_name: str) -> dict[str, str]:
    """Entry for a station in the station catalogue (SCHED locations file)

    The catalogue is a SCHED `locations.dat` file: one entry per station,
    starting at a line with DBNAME (and optionally DBCODE) and ending at a
    line with "/". Coordinates (X, Y, Z, m), velocities (DXDT, DYDT, DZDT,
    m/yr) and the reference epoch (EPOCH, MJD) are given per entry, so
    different stations can have different reference epochs. Stations with
    episodic motion can have several entries (valid between BEGIN and END);
    the one with the latest EPOCH is used. Lines starting with "!" are
    comments (including whole commented-out entries).

    :param station_name: Name of the station
    :return entry: Dictionary with the fields of the matching entry
    """

    # Define list of possible names for the station
    possible_names: list[str] = [station_name]
    if station_name in ALTERNATIVE_STATION_NAMES:
        possible_names += ALTERNATIVE_STATION_NAMES[station_name]

    # Parse all entries in the locations file
    entries: list[dict[str, str]] = []
    entry: dict[str, str] | None = None
    with STATION_COORDINATES.open("r") as file:
        for line in file:

            # Remove leading and trailing whitespace
            line = line.strip()

            # Skip empty lines and comments
            if len(line) == 0 or line[0] == "!":
                continue

            # An entry starts at a line with DBNAME and ends at "/"
            if entry is None:
                if "DBNAME=" in line:
                    entry = {}
                    entry.update(
                        (k, v.strip("'\""))
                        for k, v in _KEY_VALUE.findall(line)
                    )
                continue
            if line == "/":
                entries.append(entry)
                entry = None
                continue
            entry.update(
                (k, v.strip("'\"")) for k, v in _KEY_VALUE.findall(line)
            )
    if entry is not None:
        entries.append(entry)

    # Select entries matching any of the possible names (DBNAME or DBCODE)
    matches: list[dict[str, str]] = [
        e
        for e in entries
        if e.get("DBNAME", "") in possible_names
        or e.get("DBCODE", "") in possible_names
    ]

    # If no matching entry was found, raise an error
    if len(matches) == 0:
        log.error(
            f"Failed to load location for station {station_name}: "
            f"Station not found in {STATION_COORDINATES}"
        )
        exit(1)

    # If several entries match (episodic motion), use the latest EPOCH
    return max(matches, key=lambda e: float(e.get("EPOCH", "0")))


def load_reference_epoch_for_station_catalog(
    station_name: str,
) -> "time.Time":
    """Reference epoch of the station coordinates in the catalog

    :param station_name: Name of the station
    :return reference_epoch: Epoch of the station coordinates (UTC)
    """

    entry = _load_station_entry_from_locations(station_name)
    return time.Time(float(entry["EPOCH"]), format="mjd", scale="utc")


def load_station_coordinates_from_catalog(station_name: str) -> np.ndarray:
    """ITRF coordinates of a station at its reference epoch in the catalog

    Parses the catalog of station locations, and returns the cartesian components of the ITRF position vector of the station at the entry's reference epoch. The function also uses the internal catalog of alternative station names in case the given name is not the one used in the catalog.

    :param station_name: Name of the station
    :return reference_position: ITRF coordinates of the station at the entry's reference epoch
    """

    entry = _load_station_entry_from_locations(station_name)
    reference_position: np.ndarray = np.array(
        [entry["X"], entry["Y"], entry["Z"]], dtype=float
    )
    return reference_position


def load_station_velocity_from_catalog(station_name: str) -> np.ndarray:
    """ITRF velocity of a station from the catalog

    Parses the catalog of station locations, and returns the cartesian components of the ITRF velocity vector of the station (m/yr). The function also uses the internal catalog of alternative station names in case the given name is not the one used in the catalog.

    :param station_name: Name of the station
    :return reference_velocity: ITRF velocity of the station
    """

    entry = _load_station_entry_from_locations(station_name)
    reference_velocity: np.ndarray = np.array(
        [entry["DXDT"], entry["DYDT"], entry["DZDT"]], dtype=float
    )
    return reference_velocity
