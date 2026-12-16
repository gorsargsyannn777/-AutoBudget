"""Look up AutoBudget shipping quotes and bundled CarMark estimates."""
import csv
import re
from collections import defaultdict
from functools import lru_cache
from decimal import Decimal, InvalidOperation


VEHICLE_TYPES = {"sedan", "suv", "big_suv", "pickup", "van", "motorcycle"}
AUCTIONS = {"copart", "iaa"}
CARMARK_SUFFIX = re.compile(r" \(carmark #\d+\)$")


def normalized(value):
    return " ".join(str(value or "").casefold().split())


def route_from(payload, valid_states):
    auction = normalized(payload.get("shipping_auction"))
    state = normalized(payload.get("shipping_state")).upper()
    location = normalized(payload.get("shipping_location"))
    if "auction_location" in payload:
        state, _, location = normalized(payload["auction_location"]).partition("-")
        state = state.strip().upper()
        location = location.strip()
    vehicle = normalized(payload.get("shipping_vehicle"))
    if state not in valid_states or auction not in AUCTIONS or vehicle not in VEHICLE_TYPES:
        raise ValueError("Select an auction and vehicle type, and enter the location as TX-HOUSTON or TX.")
    if len(location) > 100:
        raise ValueError("Enter a shorter pickup location.")
    return auction, state, location, vehicle


def shipping_rows(path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = (
                normalized(row.get("auction")),
                normalized(row.get("state")).upper(),
                normalized(row.get("location")),
                normalized(row.get("vehicle_type")),
            )
            try:
                rate = Decimal(str(row.get("shipping_usd")))
            except InvalidOperation:
                continue
            if rate.is_finite() and 0 < rate <= 100_000:
                yield key, rate, (row.get("carmark_location_id") or "").strip()


def shipping_locations(routes, valid_states):
    locations = {auction: set() for auction in AUCTIONS}
    for auction, state, location, vehicle in routes:
        if auction in locations and state in valid_states and vehicle in VEHICLE_TYPES:
            label = location.upper().replace("(CARMARK #", "(CarMark #")
            locations[auction].add(f"{state}-{label}" if location else state)
    return {auction: sorted(yards) for auction, yards in locations.items()}


def lookup_shipping(path, route):
    auction, state, location, vehicle = route
    base = (auction, state, CARMARK_SUFFIX.sub("", location), vehicle)
    statewide = (auction, state, "", vehicle)
    matches = {key: rate for key, rate, _ in shipping_rows(path) if key in (route, base, statewide)}
    for key, source in ((route, "location_rate"), (base, "location_rate"), (statewide, "state_rate")):
        if key in matches:
            return matches[key], source if key[2] else "state_rate"
    return None, None


@lru_cache(maxsize=1)
def reference_catalog(path):
    # The packaged table is fixed for the life of the server process.
    yards = defaultdict(dict)
    for (auction, state, location, vehicle), rate, yard_id in shipping_rows(path):
        vehicles = yards[auction, state, location].setdefault(yard_id, {})
        vehicles[vehicle] = rate

    selected_routes = {}
    unqualified_routes = {}
    for (auction, state, location), entries in yards.items():
        for yard_id, vehicles in entries.items():
            name = f"{location} (carmark #{yard_id})" if len(entries) > 1 else location
            for vehicle, rate in vehicles.items():
                selected_routes[auction, state, name, vehicle] = rate
        if len(entries) > 1:
            for vehicle in VEHICLE_TYPES:
                values = {vehicles.get(vehicle) for vehicles in entries.values()}
                if len(values) == 1 and None not in values:
                    unqualified_routes[auction, state, location, vehicle] = values.pop()
    return selected_routes.keys(), selected_routes | unqualified_routes
