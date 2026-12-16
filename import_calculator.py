"""Estimate personal imports of conventional 8703 passenger cars to Armenia."""
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from zoneinfo import ZoneInfo

D = Decimal
# EEC Council Decision 107, Annex 2, Table 2, item 3.
VALUE_BRACKETS = (
    (8500, D(".54"), D("2.5")),
    (16700, D(".48"), D("3.5")),
    (42300, D(".48"), D("5.5")),
    (84500, D(".48"), D("7.5")),
    (169000, D(".48"), D("15")),
    (None, D(".48"), D("20")),
)
ENGINE_LIMITS = (1000, 1500, 1800, 2300, 3000)
ENGINE_RATES = {
    "three_to_five": tuple(map(D, ("1.5", "1.7", "2.5", "2.7", "3", "3.6"))),
    "over_five": tuple(map(D, ("3", "3.2", "3.5", "4.8", "5", "5.7"))),
}
ENVIRONMENTAL_RATES = tuple(zip((3, 5, 10, 15, 200), map(D, (".02", ".04", ".06", ".12", ".24"))))


def anniversary(day, years):
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, month=2, day=28)


def manufacture_date(value):
    # SRC convention when only the production year or month is known.
    if isinstance(value, str) and value.isascii():
        if len(value) == 4 and value.isdigit():
            return date(int(value), 7, 1)
        if len(value) == 7:
            return date.fromisoformat(value + "-15")
        if len(value) == 10:
            return date.fromisoformat(value)
    raise ValueError("Enter production date as YYYY, YYYY-MM or YYYY-MM-DD.")


def amount(payload, key, label, *, optional=False, positive=False, limit=100_000_000):
    raw = payload.get(key)
    if optional and raw in (None, ""):
        return None
    try:
        result = D(str(raw))
        if result.is_finite() and 0 <= result <= limit and (not positive or result > 0):
            return result
    except (InvalidOperation, ValueError):
        pass
    raise ValueError(f"Enter a valid amount for {label}.")


def customs_charges(produced, today, engine_cc, customs_value_amd, eur_amd):
    if today <= anniversary(produced, 3):
        value_eur = customs_value_amd / eur_amd
        _, share, minimum = next(
            row for row in VALUE_BRACKETS if row[0] is None or value_eur <= row[0]
        )
        unified = max(value_eur * share, engine_cc * minimum) * eur_amd
    else:
        bracket = "three_to_five" if today <= anniversary(produced, 5) else "over_five"
        band = sum(engine_cc > limit for limit in ENGINE_LIMITS)
        unified = engine_cc * ENGINE_RATES[bracket][band] * eur_amd
    # Armenian Tax Code, articles 165, 171 and 179.
    env_rate = next(rate for years, rate in ENVIRONMENTAL_RATES if today <= anniversary(produced, years))
    return unified, customs_value_amd * env_rate


def estimate_import(payload, *, today=None):
    if not isinstance(payload, dict):
        raise ValueError("Enter the vehicle and import costs.")
    today = today or datetime.now(ZoneInfo("Asia/Yerevan")).date()
    usd_rate = amount(payload, "rate", "AMD per USD", positive=True, limit=10_000)
    eur_rate = amount(payload, "eur_rate", "AMD per EUR", positive=True, limit=10_000)
    bid = amount(payload, "bid", "purchase price", positive=True)
    valuation = amount(payload, "customs_value", "estimated customs valuation", optional=True, positive=True)
    fees = amount(payload, "fees", "auction fees", optional=True)
    shipping = amount(payload, "shipping", "shipping", optional=True)
    broker = amount(payload, "broker", "broker fees", optional=True)
    other = amount(payload, "other_amd", "other known AMD fees", optional=True)
    insurance_included = payload.get("include_insurance") == "1"
    insurance = amount(payload, "insurance", "insurance quote") if insurance_included else D("0")
    unified = environmental = None
    if payload.get("shipping_vehicle") != "motorcycle":
        if payload.get("fuel") not in {"gasoline", "diesel"}:
            raise ValueError("This estimate supports gasoline and diesel passenger cars for personal use.")
        produced = manufacture_date(payload.get("production_date"))
        if produced.year < 1950 or produced > today:
            raise ValueError("Enter a valid production date up to today.")
        cc = amount(payload, "engine_cc", "engine displacement", positive=True, limit=20_000)
        if cc != cc.to_integral_value():
            raise ValueError("Enter engine displacement in whole cubic centimeters.")
        unified, environmental = customs_charges(produced, today, cc, (valuation or bid) * usd_rate, eur_rate)
    components = {
        "bid": bid * usd_rate,
        "fees": None if fees is None else fees * usd_rate,
        "shipping": None if shipping is None else shipping * usd_rate,
        "broker": None if broker is None else broker * usd_rate,
        "insurance": insurance * usd_rate,
        "duty": unified,
        "environmental": environmental,
        "other": other,
    }
    rounded = {f"{key}_amd": None if value is None else int(value.quantize(D("1"), rounding=ROUND_HALF_UP))
               for key, value in components.items()}
    usd_components = {key: None if value is None else (value / usd_rate).quantize(D(".01"), rounding=ROUND_HALF_UP)
                      for key, value in components.items()}
    before_customs = ("bid", "fees", "shipping", "broker", "insurance", "other")
    return {
        **rounded,
        **{f"{key}_usd": None if value is None else float(value) for key, value in usd_components.items()},
        "pre_customs_usd": float(sum(usd_components[key] or 0 for key in before_customs)),
        "total_usd": float(sum(value for value in usd_components.values() if value is not None)),
        "pre_customs_amd": sum(rounded[f"{key}_amd"] or 0 for key in before_customs),
        "insurance_included": insurance_included,
        "total_amd": sum(value for value in rounded.values() if value is not None),
        "valuation_from_bid": valuation is None,
        "calculation_date": today.isoformat(),
    }
