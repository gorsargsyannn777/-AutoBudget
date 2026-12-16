"""Fetch the latest published AMD rates from the Central Bank of Armenia."""
from decimal import Decimal, DecimalException
from time import monotonic
from xml.etree import ElementTree

import requests

CBA_URL = "https://api.cba.am/exchangerates.asmx"
NS = {"cba": "http://www.cba.am/"}
SOAP_REQUEST = """<soap:Envelope xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/">
<soap:Body><ExchangeRatesLatest xmlns="http://www.cba.am/"/></soap:Body>
</soap:Envelope>"""
_cached_rates = None
_cache_until = 0


def latest_rates():
    global _cached_rates, _cache_until
    if _cached_rates is not None and monotonic() < _cache_until:
        return _cached_rates

    try:
        response = requests.post(
            CBA_URL,
            data=SOAP_REQUEST.encode(),
            headers={
                "Content-Type": "text/xml; charset=utf-8",
                "SOAPAction": '"http://www.cba.am/ExchangeRatesLatest"',
            },
            timeout=(3, 5),
        )
        response.raise_for_status()
        root = ElementTree.fromstring(response.content)
        rates = {}
        for row in root.findall(".//cba:ExchangeRate", NS):
            currency = row.findtext("cba:ISO", namespaces=NS)
            if currency in {"USD", "EUR"}:
                units = Decimal(row.findtext("cba:Amount", "", NS))
                value = Decimal(row.findtext("cba:Rate", "", NS)) / units
                if value.is_finite() and 0 < value <= 10_000:
                    rates[currency] = str(value)
        published = root.findtext(".//cba:CurrentDate", "", NS)
        if len(rates) != 2 or not published:
            raise ValueError("Incomplete CBA response")
    except (requests.RequestException, ElementTree.ParseError, DecimalException, ValueError) as error:
        raise RuntimeError("Central Bank exchange rates are temporarily unavailable. Try again shortly.") from error

    _cached_rates = {"rate": rates["USD"], "eur_rate": rates["EUR"], "exchange_date": published[:10]}
    _cache_until = monotonic() + 900
    return _cached_rates
