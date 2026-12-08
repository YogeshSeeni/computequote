"""The figures stated in docs/final-report.md must match what the engine computes."""

from pathlib import Path

from engine.presets import GPU_PRESETS, MODEL_PRESETS
from engine.validation import validate_all

REPORT = Path("docs/final-report.md").read_text(encoding="utf-8")


def test_report_accuracy_claim_matches_validation() -> None:
    rows = validate_all()
    n_within = sum(r.within_tolerance for r in rows)
    assert f"**{n_within} of {len(rows)} runs** within ±25%" in REPORT
    assert f"Done: {len(rows)} runs" in REPORT


def test_report_miss_ratios_match_validation() -> None:
    misses = [r for r in validate_all() if not r.within_tolerance]
    assert len(misses) == 3
    for row in misses:
        assert f"{row.ratio:.2f}" in REPORT


def test_report_preset_counts_match_presets() -> None:
    assert f"{len(MODEL_PRESETS)} model presets, {len(GPU_PRESETS)} GPUs" in REPORT
