"""Optional entry point beside the original app.py: gunicorn AutoBudgetApibara:app.

Set APIBARA_API_KEY on the server. Only enable APIBARA_IMAGE_ANALYSIS=1
if the provider's terms/your permission allow use and transfer of auction
images to Roboflow. ROBOFLOW_API_KEY and inference-sdk are also required.
No API keys are sent to the browser. The original manual forms are unchanged.
"""
import base64
import io
import math
import os
import re
import time
from collections import OrderedDict, deque
from threading import Lock
from urllib.parse import urlsplit

import requests
from flask import Response, jsonify, request
from PIL import Image, ImageOps, ImageDraw
from app import app
import roboflow_damage

ENDPOINT = "https://apibara.tech/api/v1/vehicle-auction/vehicles/urltodetails"
STATES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split())
CACHE = OrderedDict()
LOCK = Lock()
LOOKUPS = deque()
SCANS = deque()
PREVIEWS = deque()
PARTS_MODEL = "car-part-detection-with-damage-part/1"
PART_LABELS = {
    "hood":"Hood", "trunk":"Trunk", "mirror":"Side mirror", "roof":"Roof",
    "backbumper":"Rear bumper", "backdoor":"Rear door", "backwheel":"Rear wheel",
    "backwindow":"Rear side window", "backwindshield":"Rear windshield", "fender":"Fender",
    "frontbumper":"Front bumper", "frontdoor":"Front door", "frontwheel":"Front wheel",
    "frontwindow":"Front side window", "grille":"Grille", "headlight":"Headlight",
    "licenseplate":"License plate", "quarterpanel":"Quarter panel", "rockerpanel":"Rocker panel",
    "taillight":"Tail light", "windshield":"Windshield",
}
TTL = 600


def lot_from_url(value):
    if not isinstance(value, str) or len(value) > 1800:
        raise ValueError("Paste a full Copart US lot URL.")
    u = urlsplit(value.strip())
    if u.scheme != "https" or u.netloc.lower() not in {"www.copart.com", "copart.com"}:
        raise ValueError("Paste a full Copart US lot URL.")
    match = re.fullmatch(r"/lot/([0-9]{6,10})(?:/[^/]+)?/?", u.path)
    if not match:
        raise ValueError("Paste a full Copart US lot URL.")
    return match[1]


def obj(value):
    return value if isinstance(value, dict) else {}


def label(value):
    if isinstance(value, dict):
        value = value.get("label") or value.get("value") or value.get("name") or value.get("raw")
    return str(value).strip()[:200] if isinstance(value, (str, int, float)) else ""


def key(value):
    return re.sub(r"[^a-z0-9]", "", label(value).lower())


def seq(value):
    return value if isinstance(value, list) else []


def media_urls(media):
    items = seq(media.get("items"))
    urls = []
    for item in items:
        if not isinstance(item, dict) or key(item.get("type")) not in {"", "image", "photo"}:
            continue
        url = next((item[k] for k in ("full", "large", "url", "thumb") if isinstance(item.get(k), str) and item[k]), None)
        if url:
            urls.append(url)
    if not urls:
        urls = [v for v in seq(media.get("photos")) + seq(media.get("thumbs")) if isinstance(v, str)]
    return list(dict.fromkeys(urls))[:30]


def safe_photo(url):
    try:
        u = urlsplit(url)
        allowed = {"cs.copart.com", "images.copart.com"}
        allowed.update(h.strip().lower() for h in os.getenv("APIBARA_IMAGE_HOSTS", "").split(",") if h.strip())
        return u.scheme == "https" and u.netloc.lower() in allowed
    except (TypeError, ValueError):
        return False


def normalize_vehicle(data, lot):
    d = obj(data)
    if key(d.get("platform")) != "copart" or label(d.get("lot_number")) != lot:
        raise ValueError("The provider did not return the requested Copart lot.")
    specs = obj(d.get("vehicle_specs")) or obj(d.get("specifications"))
    location = obj(d.get("location"))
    condition = obj(d.get("condition"))
    facility = obj(d.get("facility"))
    display = label(location.get("display"))
    city = label(location.get("city")) or label(facility.get("city"))
    state = label(location.get("state")).upper() or label(facility.get("state")).upper()
    match = re.fullmatch(r"(.+?)\s*\(([A-Za-z]{2})\)", display)
    if match:
        city, state = match[1].strip(), match[2].upper()
    if state not in STATES:
        state = ""
    engine = specs.get("engine")
    raw_engine = label(engine)
    engine_info = obj(engine)
    engine_cc = None
    try:
        liters = float(engine_info.get("size_l"))
        if math.isfinite(liters) and 0 < liters <= 20:
            engine_cc = round(liters * 1000)
    except (TypeError, ValueError, OverflowError):
        pass
    if not engine_cc:
        match = re.search(r"(\d+(?:\.\d+)?)\s*(l|cc|cm³)\b", raw_engine, re.I)
        if match:
            size = float(match[1]) * (1000 if match[2].lower() == "l" else 1)
            if 1 <= size <= 20000:
                engine_cc = round(size)
    fuel_raw = label(specs.get("fuel_type") or specs.get("fuel"))
    fuel = {"gasoline": "gasoline", "gas": "gasoline", "petrol": "gasoline", "diesel": "diesel"}.get(key(fuel_raw))
    body = label(specs.get("body_style") or specs.get("body"))
    vehicle_type = {"sedan":"sedan", "saloon":"sedan", "4dsedan":"sedan",
                    "suv":"suv", "sportutility":"suv", "sportutilityvehicle":"suv",
                    "largesuv":"big_suv", "pickup":"pickup", "pickuptruck":"pickup",
                    "minivan":"van", "van":"van", "motorcycle":"motorcycle"}.get(key(body))
    # Never infer a missing vehicle category, fuel, or engine size.
    urls = media_urls(obj(d.get("media")))
    safe_urls = [u for u in urls if safe_photo(u)]
    hosts = sorted({urlsplit(u).hostname for u in urls if safe_photo(u)})
    try:
        year = int(d.get("year"))
        if not 1950 <= year <= 2100:
            year = None
    except (ValueError, TypeError, OverflowError):
        year = None
    return {
        "lot": lot, "make": label(d.get("make")), "model": label(d.get("model")), "year": year,
        "damage": label(condition.get("primary_damage")), "location": display or ", ".join(filter(None, [city,state])),
        "city": city, "state": state, "body": body, "vehicle_type": vehicle_type,
        "fuel_raw": fuel_raw, "fuel": fuel, "engine_cc": engine_cc, "engine": raw_engine,
        "photo_count": len(urls), "approved_photo_hosts": hosts,
    }, safe_urls


def image_enabled():
    return (os.getenv("APIBARA_IMAGE_ANALYSIS") == "1" and bool(os.getenv("ROBOFLOW_API_KEY")))


def cached(lot):
    with LOCK:
        entry = CACHE.get(lot)
        if entry and time.monotonic() - entry[0] < TTL:
            return entry[1:]
    return None


def permit(queue, count, seconds):
    now = time.monotonic()
    with LOCK:
        while queue and queue[0] <= now-seconds:
            queue.popleft()
        if len(queue) >= count:
            return False
        queue.append(now)
        return True


def json_error(message, status):
    return jsonify(error=message), status


@app.post("/api/apibara/lookup")
def apibara_lookup():
    try:
        lot = lot_from_url(obj(request.get_json(silent=True)).get("url"))
    except ValueError as error:
        return json_error(str(error), 400)
    stored = cached(lot)
    if stored:
        data, photos = stored
    else:
        api_key = os.getenv("APIBARA_API_KEY")
        if not api_key:
            return json_error("The link API is not configured. Use manual calculation below.", 503)
        if not permit(LOOKUPS, 5, 60):
            return json_error("Too many lookups. Try again shortly.", 429)
        try:
            response = requests.get(ENDPOINT, params={"url": "https://www.copart.com" + urlsplit(obj(request.get_json(silent=True))["url"].strip()).path},
                                    headers={"Accept":"application/json", "X-API-Key":api_key},
                                    timeout=(5, 25), allow_redirects=False)
            if response.status_code == 404:
                return json_error("Lot not found in Apibara. Try another lot or use manual calculation.", 404)
            if response.status_code in {401, 403, 429}:
                return json_error("Apibara access or request allowance is unavailable. Check the API dashboard.", 503)
            if not 200 <= response.status_code < 300:
                return json_error("Apibara is temporarily unavailable.", 502)
            data, photos = normalize_vehicle(response.json().get("data"), lot)
        except (requests.RequestException, ValueError, AttributeError, TypeError):
            return json_error("Unable to read the vehicle details from Apibara.", 502)
        with LOCK:
            CACHE[lot] = (time.monotonic(), data, photos)
            CACHE.move_to_end(lot)
            while len(CACHE) > 128:
                CACHE.popitem(last=False)
    return jsonify(**data,
                   scan_count=len(photos) if image_enabled() else 0,
                   photo_status=("enabled" if image_enabled() and photos else
                                 "no_approved_source" if image_enabled() else "disabled"))


def download_picture(url, max_side=1920):
    # Only authenticated lookup results from approved sources are accepted.
    if not safe_photo(url):
        raise ValueError("Photo source not approved")
    with requests.get(url, timeout=(5, 20), stream=True, allow_redirects=False) as result:
        if result.status_code != 200:
            raise ValueError("Photo unavailable")
        raw = io.BytesIO()
        for chunk in result.iter_content(65536):
            raw.write(chunk)
            if raw.tell() > 10*1024*1024:
                raise ValueError("Photo too large")
    raw.seek(0)
    with Image.open(raw) as original:
        if original.format not in {"JPEG", "PNG", "WEBP"} or original.width * original.height > 22_000_000:
            raise ValueError("Invalid image")
        picture = ImageOps.exif_transpose(original).convert("RGB")
        picture.thumbnail((max_side, max_side))
    return picture


def jpeg_bytes(picture, quality=88):
    buf = io.BytesIO()
    picture.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def prediction_box(p, size):
    """Reject invalid or out-of-frame boxes rather than inventing a match."""
    try:
        confidence, x, y, w, h = [float(p[k]) for k in ("confidence", "x", "y", "width", "height")]
        if not all(map(math.isfinite, (confidence,x,y,w,h))) or not 0 <= confidence <= 1 or w <= 0 or h <= 0:
            return None
        box = (max(0, math.floor(x-w/2)), max(0, math.floor(y-h/2)),
               min(size[0], math.ceil(x+w/2)), min(size[1], math.ceil(y+h/2)))
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        return box, confidence
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def mask_fraction(box, points):
    """Fraction of the damage bounding box covered by the part polygon.
    This is geometric overlap, not a probability or severity estimate.
    """
    if not isinstance(points, list) or not 3 <= len(points) <= 10000:
        return 0.0
    left, top, right, bottom = box
    coords = []
    try:
        for pt in points:
            x, y = float(pt["x"]), float(pt["y"])
            if not math.isfinite(x) or not math.isfinite(y) or max(abs(x),abs(y)) > 100000:
                return 0.0
            coords.append((x-left,y-top))
    except (TypeError, KeyError, ValueError, OverflowError):
        return 0.0
    mask = Image.new("L", (right-left,bottom-top), 0)
    ImageDraw.Draw(mask).polygon(coords, fill=255)
    return mask.histogram()[255] / ((right-left)*(bottom-top))


def identify_part(box, part_preds):
    """Conservative spatial association of generic damage with segmented parts."""
    ranked = {}
    for part in part_preds:
        try:
            name = PART_LABELS.get(key(part.get("class")))
            confidence = float(part["confidence"])
            if not name or not .50 <= confidence <= 1:
                continue
            overlap = mask_fraction(box, part.get("points"))
            previous = ranked.get(name)
            if previous is None or overlap > previous[0]:
                ranked[name] = (overlap, confidence)
        except (TypeError, KeyError, ValueError, AttributeError):
            continue
    ordered = sorted(ranked.items(), key=lambda row: row[1][0], reverse=True)
    if not ordered:
        return None, None, None, []
    name,(overlap,confidence) = ordered[0]
    others = [n for n,(o,c) in ordered if o >= .25]
    if overlap < .40 or (len(ordered)>1 and overlap-ordered[1][1][0]<.15):
        return None, None, None, others
    return name, confidence, overlap, others


def run_part_model(image_bytes, api_key):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from inference_sdk import InferenceConfiguration, InferenceHTTPClient
    client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=api_key).configure(
        InferenceConfiguration(api_key_transport="header"))
    with TemporaryDirectory() as folder:
        path = Path(folder)/"vehicle.jpg"
        path.write_bytes(image_bytes)
        return client.infer(str(path), model_id=os.getenv("ROBOFLOW_PARTS_MODEL_ID", PARTS_MODEL))


def damage_results(picture, damage_prediction, part_prediction):
    annotations = picture.copy()
    draw = ImageDraw.Draw(annotations)
    detections = []
    part_preds = seq(obj(part_prediction).get("predictions"))
    for pred in seq(obj(damage_prediction).get("predictions")):
        parsed = prediction_box(pred, picture.size)
        if not parsed:
            continue
        box, confidence = parsed
        raw = label(pred.get("class"))
        name = roboflow_damage.LABELS.get(raw.casefold())
        method = "damage model class" if name else "unknown"
        part_conf, overlap, candidates = None, None, []
        if not name:
            name, part_conf, overlap, candidates = identify_part(box, part_preds)
            if name:
                method = "estimated from part-mask overlap"
        title = name if name else "Part uncertain"
        color = "#ff616f" if name else "#ffb482"
        draw.rectangle(box, outline=color, width=max(3, picture.width//250))
        draw.text((box[0]+2, max(0,box[1]-16)), f"{title} | {confidence:.0%}",
                  fill=color, stroke_width=2, stroke_fill="black")
        detections.append({
            "class": raw, "confidence": round(confidence*100,2),
            "part": name, "method": method, "candidates": candidates,
            "part_confidence": round(part_conf*100,2) if part_conf is not None else None,
            "overlap": round(overlap*100,1) if overlap is not None else None,
        })
    return detections, base64.b64encode(jpeg_bytes(annotations,87)).decode("ascii")


@app.get("/api/apibara/photo/<lot>/<int:index>")
def apibara_photo(lot,index):
    if not image_enabled() or not re.fullmatch(r"[0-9]{6,10}",lot):
        return json_error("Preview unavailable.",404)
    stored = cached(lot)
    if not stored or not 0 <= index < len(stored[1]):
        return json_error("Look up this lot again.",404)
    if not permit(PREVIEWS,45,60):
        return json_error("Too many previews. Try again shortly.",429)
    try:
        return Response(jpeg_bytes(download_picture(stored[1][index], max_side=540),78),mimetype="image/jpeg")
    except Exception:
        return json_error("Unable to load preview.",502)


@app.post("/api/apibara/scan")
def apibara_scan():
    if not image_enabled():
        return json_error("Automatic photo analysis is not enabled. Use manual photo upload.", 503)
    data = obj(request.get_json(silent=True))
    if data.get("consent") is not True:
        return json_error("Confirm that the photo may be sent to Roboflow.", 400)
    lot = data.get("lot")
    index = data.get("index")
    if not isinstance(lot, str) or not re.fullmatch(r"[0-9]{6,10}", lot) or type(index) is not int:
        return json_error("Select an available auction photo.", 400)
    stored = cached(lot)
    if not stored or not 0 <= index < len(stored[1]):
        return json_error("Photo unavailable. Look up the lot again.", 404)
    url = stored[1][index]
    if not safe_photo(url):
        return json_error("This source is not approved for image analysis.", 422)
    if not permit(SCANS, 5, 60):
        return json_error("Too many image scans. Try again shortly.", 429)
    try:
        picture = download_picture(url)
        image_bytes = jpeg_bytes(picture)
        prediction = roboflow_damage.call_model(image_bytes, os.environ["ROBOFLOW_API_KEY"])
        if not isinstance(obj(prediction).get("predictions"), list):
            raise ValueError("Invalid prediction response")
        generic = any(prediction_box(p,picture.size) and not roboflow_damage.LABELS.get(label(p.get("class")).casefold())
                      for p in prediction["predictions"] if isinstance(p,dict))
        part_prediction = {}
        warning = ""
        if generic:
            try:
                part_prediction = run_part_model(image_bytes, os.environ["ROBOFLOW_API_KEY"])
                if not isinstance(obj(part_prediction).get("predictions"),list):
                    raise ValueError("Invalid segmentation response")
            except Exception:
                warning = "Part segmentation unavailable. Generic damage regions are still displayed."
        detections, annotated = damage_results(picture,prediction,part_prediction)
        if any(not item["part"] for item in detections):
            warning = (warning+" Some damaged parts could not be identified reliably.").strip()
        return jsonify(annotated_image=annotated,detections=detections,warning=warning)
    except ImportError:
        return json_error("Install inference-sdk on the server.", 503)
    except Exception:
        return json_error("Unable to download or analyze this photo. Try manual upload.", 502)


@app.after_request
def add_link_ui(response):
    if request.path == "/" and request.method == "GET" and response.status_code == 200 and response.mimetype == "text/html":
        response.direct_passthrough = False
        response.set_data(response.get_data().replace(b"</head>", b'<script defer src="/apibara-link.js?v=2"></script></head>', 1))
        response.headers.pop("ETag", None)
        response.cache_control.no_store = True
    if request.path.startswith("/api/apibara/"):
        response.cache_control.no_store = True
    return response


@app.get("/apibara-link.js")
def apibara_script():
    return Response(JS, mimetype="application/javascript")


JS = r"""
(()=>{
  const tabs = document.querySelector('.tabs');
  if (!tabs || document.getElementById('apibara-link-form')) return;
  const panel = document.createElement('section');
  panel.className = 'panel';
  panel.style.marginBottom = '26px';
  panel.innerHTML = `<h3>Calculate from a Copart link</h3>
  <p>Paste a Copart USA lot URL. AutoBudget will fetch its details and calculate available estimates.</p>
  <form id="apibara-link-form">
    <div class="fields" style="grid-template-columns:minmax(0,1fr)">
      <label>Copart URL<input name="url" type="url" maxlength="1800" required placeholder="https://www.copart.com/lot/…"></label>
    </div>
    <button type="submit" class="button primary">Calculate from link</button>
  </form>
  <p role="status" style="margin-top:14px;white-space:pre-line"></p>
  <div id="apibara-result" hidden>
    <h3 id="apibara-vehicle"></h3><dl id="apibara-details"></dl>
    <div class="work" style="margin:18px 0">
      <div class="panel result"><h3>Estimated auction price</h3><strong class="amount" id="apibara-price">—</strong><p id="apibara-auction-note"></p></div>
      <div class="panel result"><h3>Known import costs</h3><strong class="amount" id="apibara-total">—</strong><dl id="apibara-costs"></dl><p id="apibara-import-note"></p></div>
    </div>
    <div id="apibara-photo-panel" hidden>
      <h3>Auction photos &amp; damage analysis</h3>
      <p>Choose an exterior photo to find visible damage and the likely damaged components.</p>
      <div id="apibara-gallery" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin:16px 0"></div>
      <div class="fields"><label>Auction photo<select id="apibara-photo"></select></label></div>
      <label style="display:block;margin-bottom:12px"><input type="checkbox" id="apibara-consent"> I confirm this image may be sent to Roboflow for analysis.</label>
      <button type="button" class="button secondary" id="apibara-scan">Analyze selected photo</button>
      <p role="status" id="apibara-scan-note" style="margin-top:12px"></p>
      <img id="apibara-annotated" hidden alt="Auction photo with detected damage" style="width:100%;max-height:500px;object-fit:contain;border-radius:8px">
      <div id="apibara-detections"></div>
      <p style="font-size:13px;margin:12px 0 0">Damage detector: Skillfactory / car-damage (CC BY 4.0). Part segmentation: Car Damaged Detection / Car-Part-Detection-with-Damage-Part (CC BY 4.0). Estimates require visual verification.</p>
    </div>
    <p id="apibara-photo-note"></p>
  </div>`;
  tabs.before(panel);
  const heading = document.createElement('div');
  heading.className = 'section-heading';
  heading.innerHTML = '<div><h2>Manual calculation</h2></div>';
  tabs.before(heading);
  const $ = id => document.getElementById(id);
  const form = $('apibara-link-form'), note = panel.querySelector('[role=status]'), submit = form.querySelector('button');
  const money = v => v == null ? 'Unavailable' : Number(v).toLocaleString('en-US',{style:'currency',currency:'USD'});
  const norm = v => String(v??'').toLowerCase().replace(/[^a-z0-9]/g,'');
  const match = (choices, values) => {
    for (const v of values.filter(Boolean)) {
      const found = (choices||[]).filter(c => norm(c)===norm(v));
      if(found.length===1)return found[0];
    }
    return '';
  };
  const addRows = (id, items) => {
    $(id).replaceChildren(...items.map(([k,v]) => {
      const row=document.createElement('div'), dt=document.createElement('dt'), dd=document.createElement('dd');
      dt.textContent=k; dd.textContent=v==null||v===''?'Unavailable':String(v); row.append(dt,dd); return row;
    }));
  };
  async function apiCall(path,payload){
    const res=await fetch('/api/'+path,payload?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}:{});
    const data=await res.json();if(!res.ok)throw Error(data.error||'Request failed');return data;
  }
  let active=null, generation=0;
  const scans = new Map();
  const photoSelect = $('apibara-photo');
  function renderScan(index){
    const r=scans.get(index), img=$('apibara-annotated'), result=$('apibara-detections');
    img.hidden=true; result.replaceChildren();
    if(!r){$('apibara-scan-note').textContent='Choose Analyze selected photo to run the detector.';return;}
    if(r.annotated_image&&/^[A-Za-z0-9+/=]+$/.test(r.annotated_image)){img.src='data:image/jpeg;base64,'+r.annotated_image;img.hidden=false;}
    for(const p of r.detections){
      const box=document.createElement('div');box.className='part';
      const title=document.createElement('strong');title.textContent=p.part?(p.method==='estimated from part-mask overlap'?'Likely damaged: ':'Detected damaged part: ')+p.part:'Damaged part uncertain';
      const detail=document.createElement('p');
      detail.style.margin='6px 0 0';
      detail.textContent='Damage class: '+p.class+' · '+p.confidence+'% detection confidence'+(p.part_confidence!=null?' · Part detection '+p.part_confidence+'% · Damage-box coverage '+p.overlap+'%':'')+(!p.part&&p.candidates?.length?' · Possible parts: '+p.candidates.join(', '):'');
      box.append(title,detail);result.append(box);
    }
    $('apibara-scan-note').textContent=(r.detections.length?r.detections.length+' visible damage detection(s).':'No damage detected by this model. This does not mean the car is undamaged.')+' '+(r.warning||'')+' Confirm findings visually; no repair cost is estimated.';
  }
  function selectPhoto(i){
    photoSelect.value=String(i);
    for(const b of $('apibara-gallery').querySelectorAll('button')) {
      const selected=Number(b.dataset.index)===i;
      b.setAttribute('aria-pressed',String(selected));
      b.style.borderColor=selected?'#ff616f':'var(--line)';
    }
    renderScan(i);
  }
  photoSelect.addEventListener('change',()=>selectPhoto(Number(photoSelect.value)));
  function renderGallery(d){
    const gallery=$('apibara-gallery');
    gallery.replaceChildren();
    for(let i=0;i<d.scan_count;i++){
      const button=document.createElement('button');
      button.type='button';button.dataset.index=String(i);button.setAttribute('aria-pressed','false');
      button.style.cssText='display:grid;gap:6px;text-align:left;padding:5px;border:2px solid var(--line);border-radius:9px;background:var(--card);color:inherit;cursor:pointer;min-width:0';
      const img=document.createElement('img');
      img.alt='Auction photo '+(i+1);img.loading='lazy';img.decoding='async';
      img.style.cssText='width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:5px;background:#24262b';
      img.src='/api/apibara/photo/'+encodeURIComponent(d.lot)+'/'+i;
      const caption=document.createElement('span');caption.textContent='Photo '+(i+1);
      img.addEventListener('error',()=>{img.hidden=true;caption.textContent='Photo '+(i+1)+' · Preview unavailable';});
      button.append(img,caption);button.addEventListener('click',()=>selectPhoto(i));gallery.append(button);
    }
    if(d.scan_count)selectPhoto(0);
  }
  function reset(){
    generation++; active=null; scans.clear(); $('apibara-gallery').replaceChildren(); $('apibara-detections').replaceChildren(); $('apibara-result').hidden=true;
    $('apibara-photo-panel').hidden=true; $('apibara-annotated').hidden=true;
    $('apibara-consent').checked=false; $('apibara-scan-note').textContent='';
    $('apibara-photo-note').textContent=''; note.textContent='';
    $('apibara-price').textContent=$('apibara-total').textContent='—';
    $('apibara-auction-note').textContent=$('apibara-import-note').textContent='';
    addRows('apibara-costs',[]);
  }
  form.elements.url.addEventListener('input',reset);
  form.addEventListener('submit',async e=>{
    e.preventDefault(); reset(); const id=generation; submit.disabled=true; note.textContent='Looking up vehicle…';
    try{
      const d=await apiCall('apibara/lookup',{url:form.elements.url.value.trim()});
      if(id!==generation)return;active=d;
      $('apibara-vehicle').textContent=[d.year,d.make,d.model].filter(Boolean).join(' ')||'Copart lot '+d.lot;
      addRows('apibara-details', [['Lot',d.lot],['Primary damage',d.damage],['Auction yard',d.location],['Fuel',d.fuel_raw],['Engine',d.engine_cc?d.engine_cc+' cm³':d.engine],['Body type',d.body],['Returned photos',d.photo_count]]);
      $('apibara-result').hidden=false;
      $('apibara-photo-panel').hidden=!d.scan_count;
      $('apibara-photo').replaceChildren(...Array.from({length:d.scan_count},(_,i)=>new Option('Photo '+(i+1),String(i))));
      renderGallery(d);
      $('apibara-photo-note').textContent=d.scan_count?(d.scan_count<d.photo_count?'Some returned photos are from unapproved sources.':''):d.photo_status==='no_approved_source'?'Images returned, but no approved photo host matched. Check the image source configuration.':'Auction image analysis is disabled. Enable it on the server if you have permission to use the photos.';
      note.textContent='Vehicle found. Calculating available estimates…';
      let estimate;
      try{
        const status=await apiCall('status');
        const damage=match(status.choices?.damage,[d.damage]);
        const location=match(status.choices?.location,[d.location,d.city&&d.state?d.city+', '+d.state:'',d.state&&d.city?d.state+' - '+d.city:'']);
        if(!damage||!location)throw Error('Damage or location is not represented in the training data. Use manual calculation if you can verify a valid category.');
        if(!d.make||!d.model||!d.year)throw Error('Incomplete vehicle details.');
        estimate=await apiCall('auction',{make:d.make,model:d.model,year:d.year,auction:'copart',damage,location});
        if(id!==generation)return;
        $('apibara-price').textContent=money(estimate.price_usd);
        $('apibara-auction-note').textContent='Estimated range '+money(estimate.low)+' – '+money(estimate.high)+'. '+estimate.matching_sales+' training sales; '+estimate.exact_year_sales+' match the model year. Auction fees excluded.';
      }catch(err){if(id!==generation)return;$('apibara-auction-note').textContent=err.message;}
      const route={shipping_auction:'copart',auction_location:d.state&&d.city?d.state+'-'+d.city:'',shipping_vehicle:d.vehicle_type};
      let shipping=null, shippingSource=null;
      if(route.auction_location&&route.shipping_vehicle){
        try{const quote=await apiCall('shipping/quote',route);shipping=quote.shipping_usd;shippingSource=quote.shipping_source;}catch{}
      }
      if(id!==generation)return;
      const rows=[['Estimated winning bid',money(estimate?.price_usd)],['Shipping',money(shipping)],['Auction fees','Not included']];
      addRows('apibara-costs',rows);
      const subtotal=()=>{if(estimate||shipping!=null)$('apibara-total').textContent=money(Number(estimate?.price_usd||0)+Number(shipping||0));};
      if(!estimate||!route.auction_location||!route.shipping_vehicle||!d.fuel||!d.engine_cc||!d.year){
        subtotal();
        $('apibara-import-note').textContent='Customs not calculated: '+(!d.fuel?'fuel is unknown or unsupported (electric/hybrid vehicles are not supported by the existing calculator).':!estimate?'auction estimate unavailable.':'required engine, year, body type or US yard is missing.')+' Known costs only; shipping may also be unavailable. Repair and auction fees are not included.';
      }else{
        try{
          const costs=await apiCall('import',{...route,bid:estimate.price_usd,fuel:d.fuel,engine_cc:d.engine_cc,production_date:String(d.year)});
          if(id!==generation)return;
          addRows('apibara-costs',[['Estimated winning bid',money(costs.bid_usd)],['Shipping',money(costs.shipping_usd)],['Customs duty',money(costs.duty_usd)],['Environmental tax',money(costs.environmental_usd)],['Auction fees','Not included']]);
          $('apibara-total').textContent=money(costs.total_usd);
          $('apibara-import-note').textContent='Known costs only. Production date estimated from model year; verify the actual date. Repair and auction fees excluded. '+(costs.shipping_source==='carmark_reference'?'Shipping: saved CarMark reference.':costs.shipping_usd==null?'Shipping unavailable.':'Shipping: saved rate.');
        }catch(err){if(id!==generation)return;subtotal();$('apibara-import-note').textContent='Customs not calculated: '+err.message+' Known costs only.';}
      }
      if(id===generation)note.textContent='Calculation complete. Unavailable amounts are marked separately.';
    }catch(err){if(id===generation)note.textContent=err.message;}
    finally{submit.disabled=false;}
  });
  $('apibara-scan').addEventListener('click',async()=>{
    if(!active)return;
    const id=generation, msg=$('apibara-scan-note'), button=$('apibara-scan');
    if(!$('apibara-consent').checked){msg.textContent='Please confirm permission before sending the image.';return;}
    const index=Number(photoSelect.value);
    button.disabled=true;photoSelect.disabled=true;
    for(const b of $('apibara-gallery').querySelectorAll('button'))b.disabled=true;
    $('apibara-annotated').hidden=true;$('apibara-detections').replaceChildren();msg.textContent='Analyzing image and identifying parts…';
    try{
      const r=await apiCall('apibara/scan',{lot:active.lot,index,consent:true});
      if(id!==generation)return;
      scans.set(index,r);
      const thumb=$('apibara-gallery').querySelector('button[data-index="'+index+'"] span');
      if(thumb)thumb.textContent='Photo '+(index+1)+' · '+r.detections.length+' detections';
      renderScan(index);
    }catch(err){if(id===generation)msg.textContent=err.message;}
    finally{button.disabled=false;photoSelect.disabled=false;for(const b of $('apibara-gallery').querySelectorAll('button'))b.disabled=false;}
  });
})();
"""

if __name__ == "__main__":
    app.run(port=int(os.getenv("PORT", "8000")))
