"""Run every price collector and write data/prices.json.

Run: uv run python -m collectors.run [--out data/prices.json]

A provider that fails keeps its previous observations (which then age into "stale")
instead of disappearing. Exit status is non-zero only if every provider failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

from pydantic import TypeAdapter

from collectors import runpod, vastai
from engine.models import PriceObservation

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "data" / "prices.json"
COLLECTORS: dict[str, Callable[[date], list[PriceObservation]]] = {
    runpod.PROVIDER: runpod.fetch,
    vastai.PROVIDER: vastai.fetch,
}
_OBSERVATIONS = TypeAdapter(list[PriceObservation])


def read_observations(path: Path) -> list[PriceObservation]:
    if not path.exists():
        return []
    return _OBSERVATIONS.validate_python(json.loads(path.read_text())["observations"])


def collect(
    previous: list[PriceObservation],
    observed_date: date,
    collectors: dict[str, Callable[[date], list[PriceObservation]]],
) -> tuple[list[PriceObservation], list[str]]:
    """Fresh observations per provider, falling back to `previous` for providers that fail."""
    merged: list[PriceObservation] = []
    failed: list[str] = []
    for provider, fetch in collectors.items():
        try:
            fresh = fetch(observed_date)
            if not fresh:
                raise RuntimeError("collector returned no observations")
        except Exception as exc:  # noqa: BLE001 - one provider must not sink the others
            print(f"{provider}: FAILED ({exc!r}); keeping previous observations", file=sys.stderr)
            failed.append(provider)
            fresh = [o for o in previous if o.provider == provider]
        merged.extend(fresh)
    merged.sort(key=lambda o: (o.gpu_slug, o.price_usd_per_gpu_hour, o.provider, o.billing))
    return merged, failed


def write_observations(path: Path, observations: list[PriceObservation], now: datetime) -> None:
    body = {
        "collected_at": now.isoformat(timespec="seconds"),
        "observations": _OBSERVATIONS.dump_python(observations, mode="json"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    now = datetime.now(UTC)
    observations, failed = collect(read_observations(args.out), now.date(), COLLECTORS)
    if len(failed) == len(COLLECTORS):
        print("every collector failed; leaving the price file untouched", file=sys.stderr)
        return 1
    write_observations(args.out, observations, now)
    print(f"wrote {len(observations)} observations to {args.out} (failed: {failed or 'none'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
