"""
Live external health-data integration.

This is the piece that turns the prototype from "static JSON files I wrote
by hand" into "pulling from real, external, authoritative health data
sources via API" per the problem statement's technical feasibility ask.

Two real government sources are wired in here:

1. CoWIN Public API (api Setu / cdn-api.co-vin.in)
   - Official, public, requires NO API key or signup.
   - Used here for live vaccination CENTER lookup by pincode: which
     centers near the user currently have sessions, which vaccine, how
     many doses are free right now. This is genuinely live, changing
     data — not something that could be hand-written into a JSON file.
   - Docs / index: https://apisetu.gov.in/public/api/cowin
   - NOTE: geo-fenced to Indian IPs, and rate-limited to ~100 calls per
     5 minutes per IP by CoWIN itself. We cache responses briefly to stay
     well under that limit and to avoid hammering a government API from
     a chat bot that might get bursts of repeated questions.

2. data.gov.in / Open Government Data (OGD) Platform India
   - Official platform for Indian government open datasets, including
     Health & Family Welfare sector datasets (some published specifically
     by Odisha's state government via odisha.data.gov.in).
   - Requires a free API key (register at data.gov.in -> My Account ->
     Generate API Key) and the resource_id of a specific dataset.
   - Because the exact dataset most relevant to your bot may change over
     time (health datasets get added/retired), the resource_id is left
     configurable via an environment variable rather than hard-coded, so
     you can swap in whichever Odisha health dataset you pick without
     touching code.

Both integrations fail SAFE: if the API is unreachable, rate-limited, not
configured, or geo-blocked (e.g. when testing from outside India), every
function here returns None, and callers should fall back to the local
JSON files in data/. That fallback path is intentional — a hackathon demo
should never go blank because a third-party government server is slow or
down mid-pitch.
"""
import os
import time

import requests

COWIN_BASE = "https://cdn-api.co-vin.in/api/v2"
COWIN_HEADERS = {
    # CoWIN blocks requests without a browser-like User-Agent.
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/json",
}
COWIN_TIMEOUT = 6  # seconds — fail fast so the chatbot never hangs on a slow govt API

DATA_GOV_BASE = "https://api.data.gov.in/resource"
DATA_GOV_API_KEY = os.environ.get("DATA_GOV_API_KEY")
DATA_GOV_RESOURCE_ID = os.environ.get("DATA_GOV_HEALTH_RESOURCE_ID")

_CACHE_TTL_SECONDS = 300  # 5 minutes — keeps us well under CoWIN's rate limit
_cache = {}  # key -> (expires_at, value)


def _cache_get(key):
    entry = _cache.get(key)
    if entry and entry[0] > time.time():
        return entry[1]
    return None


def _cache_set(key, value):
    _cache[key] = (time.time() + _CACHE_TTL_SECONDS, value)


def is_cowin_reachable_hint() -> bool:
    """CoWIN doesn't need a key, so there's nothing to 'configure' — this
    just documents that the integration exists, for status/debug endpoints."""
    return True


def is_data_gov_configured() -> bool:
    return bool(DATA_GOV_API_KEY and DATA_GOV_RESOURCE_ID)


def get_vaccination_centers_by_pincode(pincode: str, date: str = None):
    """Live lookup of vaccination centers + open sessions near a pincode,
    straight from CoWIN's public API. Returns a list of dicts, or None if
    the live call failed for any reason (caller should fall back to the
    local vaccination_schedule.json in that case).

    date must be DD-MM-YYYY (CoWIN's expected format); defaults to today.
    """
    if not pincode or not pincode.isdigit() or len(pincode) != 6:
        return None

    date = date or time.strftime("%d-%m-%Y")
    cache_key = f"cowin:{pincode}:{date}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        resp = requests.get(
            f"{COWIN_BASE}/appointment/sessions/public/calendarByPin",
            params={"pincode": pincode, "date": date},
            headers=COWIN_HEADERS,
            timeout=COWIN_TIMEOUT,
        )
        if not resp.ok:
            return None
        centers = resp.json().get("centers", [])
    except (requests.RequestException, ValueError):
        return None

    parsed = []
    for c in centers:
        for session in c.get("sessions", []):
            if session.get("available_capacity", 0) <= 0:
                continue
            parsed.append(
                {
                    "center_name": c.get("name"),
                    "address": c.get("address"),
                    "block": c.get("block_name"),
                    "district": c.get("district_name"),
                    "pincode": c.get("pincode"),
                    "fee_type": c.get("fee_type"),
                    "date": session.get("date"),
                    "vaccine": session.get("vaccine"),
                    "available_capacity": session.get("available_capacity"),
                    "min_age_limit": session.get("min_age_limit"),
                }
            )

    _cache_set(cache_key, parsed)
    return parsed


def get_data_gov_health_records(filters: dict = None, limit: int = 20):
    """Generic fetch against a configured data.gov.in / OGD Platform India
    health dataset. Returns a list of raw record dicts (schema depends on
    whichever dataset's resource_id you configure), or None if not
    configured / the call failed.

    Set these two environment variables to activate this integration:
        DATA_GOV_API_KEY            (free — register at data.gov.in)
        DATA_GOV_HEALTH_RESOURCE_ID (the resource_id of the specific
                                      dataset, e.g. an Odisha HMIS/health
                                      indicators dataset — copy it from
                                      the dataset's "API" tab on
                                      data.gov.in or odisha.data.gov.in)
    """
    if not is_data_gov_configured():
        return None

    cache_key = f"datagov:{DATA_GOV_RESOURCE_ID}:{filters}:{limit}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    params = {"api-key": DATA_GOV_API_KEY, "format": "json", "limit": limit}
    for field, value in (filters or {}).items():
        params[f"filters[{field}]"] = value

    try:
        resp = requests.get(f"{DATA_GOV_BASE}/{DATA_GOV_RESOURCE_ID}", params=params, timeout=8)
        if not resp.ok:
            return None
        records = resp.json().get("records", [])
    except (requests.RequestException, ValueError):
        return None

    _cache_set(cache_key, records)
    return records
