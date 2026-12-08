"""Price observations for the API: collected file or URL merged over the curated table.

The engine does no I/O, so loading happens here and the result is passed in.

- `COMPUTEQUOTE_PRICES_PATH`: collected price file (default `data/prices.json`).
- `COMPUTEQUOTE_PRICES_URL`: optional URL serving the same JSON. When set it is tried
  first and re-read every `REFRESH_INTERVAL_S`, so a deployed API follows the nightly
  collector commit without a redeploy. Any failure falls back to the file.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from engine.models import PriceObservation
from engine.prices import CURATED_PRICES, merge_prices

DEFAULT_PRICES_PATH = Path(__file__).resolve().parent.parent / "data" / "prices.json"
REFRESH_INTERVAL_S = 3600.0
FETCH_TIMEOUT_S = 5.0

_OBSERVATIONS = TypeAdapter(list[PriceObservation])
_cache: tuple[float, tuple[PriceObservation, ...]] | None = None


def parse_collected(body: Any) -> list[PriceObservation]:
    return _OBSERVATIONS.validate_python(body["observations"])


def load_collected_file(path: Path) -> list[PriceObservation]:
    """Collected observations from disk; empty if the file does not exist."""
    if not path.exists():
        return []
    return parse_collected(json.loads(path.read_text()))


def load_collected_url(url: str) -> list[PriceObservation]:
    with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_S) as resp:  # noqa: S310
        return parse_collected(json.load(resp))


def _load_collected() -> list[PriceObservation]:
    url = os.environ.get("COMPUTEQUOTE_PRICES_URL")
    if url:
        try:
            return load_collected_url(url)
        except Exception:  # noqa: BLE001 - network or schema failure: use the bundled file
            pass
    path = Path(os.environ.get("COMPUTEQUOTE_PRICES_PATH", str(DEFAULT_PRICES_PATH)))
    return load_collected_file(path)


def current_prices() -> tuple[PriceObservation, ...]:
    """Collected prices merged over the curated table, cached for REFRESH_INTERVAL_S."""
    global _cache
    now_s = time.monotonic()
    if _cache is None or now_s - _cache[0] > REFRESH_INTERVAL_S:
        _cache = (now_s, merge_prices(CURATED_PRICES, _load_collected()))
    return _cache[1]


def reset_cache() -> None:
    global _cache
    _cache = None
