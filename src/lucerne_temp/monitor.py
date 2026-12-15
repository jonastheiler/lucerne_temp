"""Score the live forecasts against what was measured, and fail if the model degrades.

    python -m lucerne_temp.monitor

Writes reports/monitoring.md. A failure triggers a retrain in the daily workflow.
While the model is degraded, the forecast falls back to raw ECMWF (see fallback()).
"""

import json
import sys
from pathlib import Path

import pandas as pd

from lucerne_temp.config import DATA_DIR, MODEL_DIR, REPORT_DIR
from lucerne_temp.data import load
from lucerne_temp.model import COLUMNS, score

WINDOW = pd.Timedelta(days=28)
MIN_HOURS = 7 * 24  # don't judge the model on a handful of days
MAE_TOLERANCE = 0.1  # °C; a few weeks of hours can't tell a near-tie from a real loss
COVERAGE_RANGE = (0.65, 0.92)  # the 10-90% interval should hold about 80% of hours
COVERAGE_MIN_HOURS = 21 * 24  # a calm or a stormy week alone pushes coverage out of range


def scored(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    if not (data_dir / "forecasts").exists():
        return pd.DataFrame()
    forecasts = load("forecasts", data_dir)
    return forecasts.merge(load("observations", data_dir), on="timestamp")


def check(model: dict[str, float], raw: dict[str, float]) -> list[str]:
    """Reasons to retrain. Empty means healthy."""
    if model["n"] < MIN_HOURS:
        return []
    problems = []
    if model["mae"] > raw["mae"] + MAE_TOLERANCE:
        problems.append(f"MAE {model['mae']:.2f} worse than raw ECMWF ({raw['mae']:.2f})")
    low, high = COVERAGE_RANGE
    if model["n"] >= COVERAGE_MIN_HOURS and not low <= model["coverage_80"] <= high:
        coverage = model["coverage_80"]
        problems.append(f"interval coverage {coverage:.0%} outside [{low:.0%}, {high:.0%}]")
    return problems


def recent_scores(df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    """Scores of the corrected and the raw forecast over the last WINDOW."""
    recent = df[df["timestamp"] > df["timestamp"].max() - WINDOW]
    model = score(recent["temperature"], recent[COLUMNS])
    raw = score(recent["temperature"], pd.DataFrame({c: recent["temperature_2m"] for c in COLUMNS}))
    return model, raw


def health(df: pd.DataFrame) -> list[str]:
    """Reasons the live model is degraded. Empty means healthy or not judged yet."""
    return check(*recent_scores(df)) if not df.empty else []


def fallback(df: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Raw ECMWF as the median, with the 10-90% range of its errors over the last WINDOW.

    Published instead of the model's forecast while the model is degraded. The model keeps
    forecasting in the background, and monitoring scores it, so it returns once it recovers.
    """
    recent = history[history["timestamp"] > history["timestamp"].max() - WINDOW]
    low, high = (recent["temperature"] - recent["temperature_2m"]).quantile([0.1, 0.9])
    raw = df["temperature_2m"]
    return df.assign(q10=raw + min(low, 0), q50=raw, q90=raw + max(high, 0))


def needs_retrain(problems: list[str], trained_at: pd.Timestamp, now: pd.Timestamp) -> bool:
    """A retrain can't change forecasts already made. So after one, the model gets a full
    WINDOW of its own forecasts before a degraded score starts another."""
    return bool(problems) and now - trained_at > WINDOW


def daily(df: pd.DataFrame, days: int = 14) -> pd.DataFrame:
    """Mean absolute errors and interval coverage per UTC day, newest first."""
    return (
        df.assign(
            day=df["timestamp"].dt.strftime("%Y-%m-%d"),
            model=(df["temperature"] - df["q50"]).abs(),
            raw=(df["temperature"] - df["temperature_2m"]).abs(),
            inside=df["temperature"].between(df["q10"], df["q90"]),
        )
        .groupby("day")[["model", "raw", "inside"]]
        .mean()
        .tail(days)
        .iloc[::-1]
    )


def monitor(data_dir: Path = DATA_DIR, report_dir: Path = REPORT_DIR) -> list[str]:
    df = scored(data_dir)
    if df.empty:
        print("no forecasts to score yet")
        return []
    model, raw = recent_scores(df)
    problems = check(model, raw)

    days = "\n".join(
        f"| {day} | {r.model:.2f} | {r.raw:.2f} | {r.inside:.0%} |"
        for day, r in daily(df).iterrows()
    )
    if model["n"] < MIN_HOURS:
        status = f"not judged yet ({model['n']} of {MIN_HOURS} hours needed)"
        print(status)
        status = f"- ⏳ {status}"
    else:
        print(*problems or ["healthy"], sep="\n")
        status = "\n".join(f"- ⚠️ {p}" for p in problems) or "- ✅ healthy"
        if model["n"] < COVERAGE_MIN_HOURS:
            pending = f"coverage not judged yet ({model['n']} of {COVERAGE_MIN_HOURS} hours needed)"
            print(pending)
            status += f"\n- ⏳ {pending}"
    report_dir.mkdir(exist_ok=True)
    (report_dir / "monitoring.md").write_text(
        f"""# Live monitoring

Last {WINDOW.days} days, {model["n"]} scored hours.

{status}

| | MAE (°C) | Pinball loss | 10-90% interval coverage |
|---|---|---|---|
| Corrected forecast | {model["mae"]:.2f} | {model["pinball"]:.3f} | {model["coverage_80"]:.0%} |
| Raw ECMWF | {raw["mae"]:.2f} | {raw["pinball"]:.3f} | n/a |

## Last 14 days

| Day | MAE corrected | MAE raw | Coverage |
|---|---|---|---|
{days}
""",
        encoding="utf-8",
    )
    return problems


def main() -> None:
    problems = monitor()
    card = json.loads((MODEL_DIR / "card.json").read_text())
    trained_at = pd.Timestamp(card["trained_at"])
    if needs_retrain(problems, trained_at, pd.Timestamp.now(tz="UTC")):
        sys.exit(1)
    if problems:
        print(
            f"no retrain: the model was trained on {trained_at:%Y-%m-%d}, less than "
            f"{WINDOW.days} days ago, so most scored forecasts are from older models"
        )


if __name__ == "__main__":
    main()
