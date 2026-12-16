from pathlib import Path
import csv
import io
import math
import os
import uuid

import joblib
import pandas as pd
import requests
from flask import Flask, jsonify, request
from PIL import Image, ImageOps

from exchange_rates import latest_rates
from import_calculator import estimate_import
from train import FEATURES, US_STATES, normalize
from shipping import lookup_shipping, reference_catalog, route_from, shipping_locations, shipping_rows
import roboflow_damage

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("AUTOBUDGET_DATA", ROOT / "data"))
REFERENCE_SHIPPING = ROOT / "data" / "shipping_rates.reference.csv"
app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 22_000_000


from functools import lru_cache

def canonical(field, value):
    key = normalize(value)
    return "iaa" if field == "auction" and key == "iaai" else key

@lru_cache(maxsize=1)
def artifact():
    path = DATA / "auction.joblib"
    if not path.is_file():
        return None
    data = joblib.load(path)
    data["labels"] = {field: {canonical(field, label):label for label in labels}
                      for field, labels in data["choices"].items()}
    data["support"] = {(normalize(m), normalize(v), int(y), canonical("auction",a)):int(n)
                       for (m,v,y,a),n in data["support"].items()}
    return data


def parts_catalog():
    path = DATA / "parts_prices.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def failure(message, status):
    return jsonify(error=message), status


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/api/status")
def status():
    model = artifact()
    catalog = {}
    if model:
        for make, variant, year, auction in model["support"]:
            catalog.setdefault(make, {}).setdefault(variant, {}).setdefault(auction, []).append(int(year))
    return jsonify(auction=bool(model), parts=bool(parts_catalog()),
                   damage=bool(os.environ.get("ROBOFLOW_API_KEY") or os.environ.get("DAMAGE_SERVICE_URL")),
                   damage_provider="roboflow" if os.environ.get("ROBOFLOW_API_KEY") else "rfdetr",
                   choices=model.get("choices", {}) if model else {}, vehicles=catalog, report=model["report"] if model else None)


@app.post("/api/auction")
def auction():
    payload = request.get_json(silent=True) or {}
    try:
        make, variant, venue = [normalize(payload[field]) for field in ("make", "model", "auction")]
        year = int(payload["year"])
        if not make or not variant or venue not in {"copart", "iaa"} or not 1950 <= year <= 2100:
            raise ValueError()
    except (KeyError, TypeError, ValueError, OverflowError):
        return failure("Enter a make, model, valid year and auction.", 400)
    model = artifact()
    if not model:
        return failure("Auction model unavailable. Train it using your confirmed CarBids sales CSV.", 503)
    matching = {key: count for key, count in model["support"].items() if key[:2] == (make, variant) and key[3] == venue}
    if not matching:
        return failure("No training sales for this make, model and auction.", 422)
    years = [key[2] for key in matching]
    if year < min(years) or year > max(years):
        return failure(f"Supported model years for this vehicle are {min(years)}–{max(years)}.", 422)
    extras = [normalize(payload.get(k,"")) for k in FEATURES[4:]]
    if not model.get("choices"):
        return failure("Retrain with damage and location.",503)
    if any(v not in model["labels"][k] for k,v in zip(FEATURES[4:],extras)):
        return failure("Choose damage and location from the lists.",400)
    values = dict(zip(FEATURES, [make, variant, year, venue, *extras]))
    for field, labels in model["labels"].items():
        if field in values:
            values[field] = labels[values[field]]
    frame = pd.DataFrame([values], columns=model.get("features", FEATURES))
    price = float(model["pipeline"].predict(frame)[0])
    price = max(0,price)
    radius = model["report"]["radius"]
    return jsonify(low=round(max(0,price-radius)), high=round(price+radius), price_usd=round(max(0, price)), matching_sales=sum(matching.values()),
                   exact_year_sales=matching.get((make, variant, year, venue), 0), report=model["report"])


def shipping_rate(route):
    rate, source = lookup_shipping(DATA / "shipping_rates.csv", route)
    if rate is not None:
        return rate, source
    _, rates = reference_catalog(REFERENCE_SHIPPING)
    rate = rates.get(route)
    return rate, "carmark_reference" if rate is not None else None


@app.get("/api/shipping/locations")
def available_shipping_locations():
    own_routes = (key for key, _, _ in shipping_rows(DATA / "shipping_rates.csv"))
    reference_routes, _ = reference_catalog(REFERENCE_SHIPPING)
    return jsonify(shipping_locations((*reference_routes, *own_routes), US_STATES))


@app.post("/api/shipping/quote")
def shipping_quote():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return failure("Select an auction location and vehicle type.", 400)
    try:
        route = route_from(data, US_STATES)
        rate, source = shipping_rate(route)
        return jsonify(shipping_usd=str(rate) if rate is not None else None, shipping_source=source)
    except ValueError as error:
        return failure(str(error), 400)


@app.post("/api/import")
def import_cost():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return failure("Enter the vehicle and import costs.", 400)
    try:
        route = route_from(data, US_STATES)
        source = "manual" if data.get("shipping") not in (None, "") else None
        if not source:
            rate, source = shipping_rate(route)
            if rate is not None:
                data = {**data, "shipping": str(rate)}
        rates = {}
        if data.get("rate") in (None, "") and data.get("eur_rate") in (None, ""):
            rates = latest_rates()
        result = estimate_import({**data, **rates, "shipping_vehicle": route[3]})
        return jsonify(**result, shipping_source=source, pickup_state=route[1],
                       exchange_date=rates.get("exchange_date"))
    except ValueError as error:
        return failure(str(error), 400)
    except RuntimeError as error:
        return failure(str(error), 503)


def part_key(value):
    tokens = normalize(str(value).replace("_", " ").replace("-", " "))
    synonyms = {"bonnet": "hood", "wing": "fender", "head light": "headlight"}
    for original, replacement in synonyms.items():
        tokens = tokens.replace(original, replacement)
    words = tokens.split()
    return " ".join(sorted(set(words)))


def offers_for(rows, make, model, year, part):
    offers = []
    for row in rows:
        try:
            if (normalize(row["make"]), normalize(row["model"]), part_key(row["part"])) != (make, model, part_key(part)):
                continue
            if not int(row["year_from"]) <= year <= int(row["year_to"]):
                continue
            amount = float(row["price_amd"])
            if not math.isfinite(amount) or amount <= 0:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        offers.append({"price_amd": amount, "condition": row.get("condition", ""),
                       "image_url": row.get("image_url", ""), "source_url": row.get("source_url", "")})
    return sorted(offers, key=lambda item: item["price_amd"])


@app.post("/api/damage")
def damage():
    service = os.environ.get("DAMAGE_SERVICE_URL")
    roboflow_key = os.environ.get("ROBOFLOW_API_KEY")
    if not service and not roboflow_key:
        return failure("Damage model is not connected. Set ROBOFLOW_API_KEY or DAMAGE_SERVICE_URL.", 503)
    file = request.files.get("image")
    side = request.form.get("car_side")
    if not file or side not in {"front", "rear", "left", "right", "front_left", "front_right", "rear_left", "rear_right"}:
        return failure("Choose an image and the visible side.", 400)
    try:
        make, model = [normalize(request.form[key]) for key in ("make", "model")]
        year = int(request.form["year"])
        if not make or not model or not 1950 <= year <= 2100:
            raise ValueError()
        with Image.open(file.stream) as original:
            if original.format not in {"JPEG", "PNG", "WEBP"} or original.width * original.height > 22_000_000:
                raise ValueError()
            picture = ImageOps.exif_transpose(original).convert("RGB")
            picture.thumbnail((1920, 1920))
            buffer = io.BytesIO()
            picture.save(buffer, "JPEG", quality=88)
    except (ValueError, OSError, KeyError, Image.DecompressionBombError):
        return failure("Enter vehicle details and upload a valid JPEG, PNG or WebP image.", 400)
    if roboflow_key:
        try:
            result = roboflow_damage.call_model(buffer.getvalue(), roboflow_key)
            items, annotated_image, warning = roboflow_damage.normalize_predictions(result, picture)
        except ImportError:
            return failure("Install the Roboflow inference SDK on the Flask server.", 503)
        except Exception:
            # Upstream errors may contain request details. Keep them out of the browser response.
            return failure("Roboflow did not return a usable response. Check the API key and model access.", 502)
    else:
        try:
            result = requests.post(service.rstrip("/") + "/analysis/upload",
                                   files={"image": (f"{uuid.uuid4().hex}.jpg", buffer.getvalue(), "image/jpeg")},
                                   data={"car_side": side}, timeout=(5, 150), allow_redirects=False)
            payload = result.json()
        except (requests.RequestException, ValueError):
            return failure("The damage service did not return a usable response.", 502)
        if not result.ok or not payload.get("success"):
            return failure(payload.get("error", "The model could not analyze this photo."), 422)
        analysis = payload.get("analytics") or {}
        items = analysis.get("parts") if "parts" in analysis else analysis.get("per_part")
        if not isinstance(items, (dict, list)):
            return failure("The model response does not match the expected analytics format.", 502)
        if isinstance(items, dict):
            items = [{"part": name, **details} for name, details in items.items() if isinstance(details, dict)]
        annotated_image = payload.get("annotated_image")
        warning = payload.get("parts_warning", "")
    rows = parts_catalog()
    parts = {}
    for item in items:
        name = item.get("part") or item.get("part_name") or item.get("name")
        if name and not str(name).casefold().startswith("unknown"):
            key = part_key(name)
            if key not in parts:
                parts[key] = {"part": name, "damage": [],
                              "offers": offers_for(rows, make, model, year, name)}
            description = " · ".join(str(item[field]) for field in ("damage_type", "severity") if item.get(field))
            if description and description not in parts[key]["damage"]:
                parts[key]["damage"].append(description)
    return jsonify(parts=list(parts.values()), annotated_image=annotated_image, warning=warning)


@app.errorhandler(413)
def oversized(_error):
    return failure("Choose an image smaller than 10 MB.", 413)


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", "8000")))
