"""Map the Skillfactory detector's part labels to AutoBudget's catalog."""
import base64
import io
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import ImageDraw

LABELS = {
    "damaged-front-bumper": "Front Bumper",
    "front-bumper-dent": "Front Bumper",
    "damaged-rear-bumper": "Rear Bumper",
    "rear-bumper-dent": "Rear Bumper",
    "major-rear-bumper-dent": "Rear Bumper",
    "damaged-hood": "Hood",
    "bonnet-dent": "Hood",
    "damaged-head-light": "Headlight",
    "headlight-damage": "Headlight",
    "damaged-tail-light": "Tail Light",
    "taillight-damage": "Tail Light",
    "fender-dent": "Fender",
    "damaged-door": "Door",
    "doorouter-dent": "Door",
    "damaged-trunk": "Trunk",
    "damaged-windscreen": "Windshield",
    "front-windscreen-damage": "Windshield",
    "damaged-rear-window": "Rear Window",
    "rear-windscreen-damage": "Rear Window",
    "damaged-window": "Window",
    "sidemirror-damage": "Side Mirror",
    "roof-dent": "Roof",
    "quaterpanel-dent": "Quarter Panel",
    "runningboard-dent": "Running Board",
    "pillar-dent": "Pillar",
    "signlight-damage": "Signal Light",
}


def call_model(image_bytes, api_key):
    from inference_sdk import InferenceConfiguration, InferenceHTTPClient

    client = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com", api_key=api_key
    ).configure(InferenceConfiguration(api_key_transport="header"))
    with TemporaryDirectory() as directory:
        path = Path(directory) / "vehicle.jpg"
        path.write_bytes(image_bytes)
        return client.infer(
            str(path), model_id=os.environ.get("ROBOFLOW_MODEL_ID", "car-damage-c1f0i/1")
        )


def normalize_predictions(result, picture):
    predictions = result.get("predictions")
    if not isinstance(predictions, list):
        raise ValueError("Invalid prediction response")
    image = picture.copy()
    draw = ImageDraw.Draw(image)
    items = []
    unmatched = False

    for prediction in predictions:
        label = str(prediction.get("class", "")).casefold()
        part = LABELS.get(label)
        color = "#cbfa69" if part else "#ffb482"
        try:
            confidence = float(prediction["confidence"])
            x, y, width, height = [
                float(prediction[key]) for key in ("x", "y", "width", "height")
            ]
        except (KeyError, ValueError, TypeError):
            continue
        if not all(map(math.isfinite, (confidence, x, y, width, height))) or width <= 0 or height <= 0:
            continue
        draw.rectangle((x-width/2, y-height/2, x+width/2, y+height/2), outline=color, width=4)
        draw.text((max(0, x-width/2), max(0, y-height/2-16)),
                  f"{part or label} {confidence:.0%}", fill=color, stroke_width=1, stroke_fill="black")
        if part:
            items.append({"part_name": part, "damage_type": label.replace("-", " ")})
        else:
            unmatched = True

    warning = ""
    if unmatched:
        warning = "Some detections could not be matched to a specific part. Review the marked photo."
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=87)
    return items, base64.b64encode(buffer.getvalue()).decode("ascii"), warning
