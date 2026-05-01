"""
MLOps Signal Pipeline
Loads OHLCV data, computes rolling mean on close, generates binary signal,
writes structured metrics JSON and detailed logs.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps batch signal pipeline — rolling mean crossover"
    )
    parser.add_argument("--input",    required=True, help="Path to input CSV file")
    parser.add_argument("--config",   required=True, help="Path to config YAML file")
    parser.add_argument("--output",   required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(log_file: str) -> None:
    fmt     = "%(asctime)s [%(levelname)-8s] %(message)s"
    datefmt = "%Y-%m-%dT%H:%M:%S"
    handlers = [
        logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, datefmt=datefmt, handlers=handlers)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    """Parse and validate config YAML. Raises on any missing/invalid field."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError("Config file must be a YAML mapping (key: value pairs)")

    required = {"seed": int, "window": int, "version": str}
    for field, expected_type in required.items():
        if field not in config:
            raise ValueError(f"Missing required config field: '{field}'")
        if not isinstance(config[field], expected_type):
            raise ValueError(
                f"Config field '{field}' must be {expected_type.__name__}, "
                f"got {type(config[field]).__name__}"
            )

    if config["window"] < 1:
        raise ValueError(f"Config 'window' must be >= 1, got {config['window']}")

    return config


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(input_path: str) -> pd.DataFrame:
    """Load and validate input CSV. Raises descriptive errors on any problem."""
    path = Path(input_path)

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if path.stat().st_size == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV file '{input_path}': {exc}") from exc

    if df.empty:
        raise ValueError("CSV parsed successfully but contains no data rows")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. "
            f"Available columns: {list(df.columns)}"
        )

    if df["close"].isnull().all():
        raise ValueError("Column 'close' contains only null values — nothing to process")

    non_numeric = pd.to_numeric(df["close"], errors="coerce").isnull().sum()
    if non_numeric > 0:
        raise ValueError(
            f"Column 'close' has {non_numeric} non-numeric value(s) — "
            "cannot compute rolling mean"
        )

    return df


# ---------------------------------------------------------------------------
# Signal computation
# ---------------------------------------------------------------------------

def compute_signal(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    Compute rolling mean on 'close' and generate binary signal.

    Strategy for the first (window - 1) rows:
      Rolling mean is undefined (NaN) until we have 'window' data points.
      These rows are EXCLUDED from signal computation and signal_rate.
      They receive signal = NaN in the output DataFrame.
      'rows_processed' reports the total rows loaded (not the valid subset),
      while 'signal_rate' is computed only over valid (non-NaN) rows.
    """
    df = df.copy()
    df["rolling_mean"] = df["close"].rolling(window=window, min_periods=window).mean()

    valid_mask = df["rolling_mean"].notna()
    df["signal"] = np.nan
    df.loc[valid_mask, "signal"] = (
        df.loc[valid_mask, "close"] > df.loc[valid_mask, "rolling_mean"]
    ).astype(int)

    return df


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def build_success_metrics(
    config: dict,
    df: pd.DataFrame,
    start_time: float,
) -> dict:
    signal_series = df["signal"].dropna()
    signal_rate   = round(float(signal_series.mean()), 4)
    latency_ms    = int((time.time() - start_time) * 1000)

    return {
        "version":        config["version"],
        "rows_processed": len(df),
        "metric":         "signal_rate",
        "value":          signal_rate,
        "latency_ms":     latency_ms,
        "seed":           config["seed"],
        "status":         "success",
    }


def build_error_metrics(version: str, error: Exception, start_time: float) -> dict:
    return {
        "version":       version,
        "status":        "error",
        "error_message": str(error),
        "latency_ms":    int((time.time() - start_time) * 1000),
    }


def write_metrics(metrics: dict, output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args       = parse_args()
    setup_logging(args.log_file)
    log        = logging.getLogger(__name__)
    start_time = time.time()
    version    = "unknown"   # filled once config loads

    log.info("=" * 60)
    log.info("Job started")
    log.info("=" * 60)
    log.info(f"  --input    : {args.input}")
    log.info(f"  --config   : {args.config}")
    log.info(f"  --output   : {args.output}")
    log.info(f"  --log-file : {args.log_file}")

    try:
        # ── 1. Config ──────────────────────────────────────────────────────
        log.info("[1/4] Loading config ...")
        config  = load_config(args.config)
        version = config["version"]
        seed    = config["seed"]
        window  = config["window"]
        log.info(f"      Config loaded  — version={version!r}, seed={seed}, window={window}")

        # ── 2. Seed ────────────────────────────────────────────────────────
        np.random.seed(seed)
        log.info(f"      Random seed set to {seed} (numpy)")

        # ── 3. Data ────────────────────────────────────────────────────────
        log.info("[2/4] Loading dataset ...")
        df          = load_data(args.input)
        total_rows  = len(df)
        log.info(f"      Rows loaded    : {total_rows}")
        log.info(f"      Columns        : {list(df.columns)}")
        log.info(f"      close — min={df['close'].min():.4f}, "
                 f"max={df['close'].max():.4f}, "
                 f"mean={df['close'].mean():.4f}")

        # ── 4. Rolling mean ────────────────────────────────────────────────
        log.info(f"[3/4] Computing rolling mean (window={window}) ...")
        df          = compute_signal(df, window)
        valid_rows  = int(df["signal"].notna().sum())
        skipped     = total_rows - valid_rows
        log.info(f"      Rolling mean computed")
        log.info(f"      Warm-up rows skipped (NaN)  : {skipped}")
        log.info(f"      Rows used for signal        : {valid_rows}")

        # ── 5. Signal summary ──────────────────────────────────────────────
        signal_series = df["signal"].dropna()
        ones          = int(signal_series.sum())
        zeros         = valid_rows - ones
        signal_rate   = round(float(signal_series.mean()), 4)
        log.info("[4/4] Signal generation complete")
        log.info(f"      signal=1 (close > mean) : {ones:,}")
        log.info(f"      signal=0 (close ≤ mean) : {zeros:,}")
        log.info(f"      signal_rate             : {signal_rate}")

        # ── 6. Metrics ─────────────────────────────────────────────────────
        metrics = build_success_metrics(config, df, start_time)
        write_metrics(metrics, args.output)
        log.info("=" * 60)
        log.info("Metrics written to: %s", args.output)
        log.info("Metrics summary   : %s", json.dumps(metrics))
        log.info("=" * 60)
        log.info(f"Job completed successfully — latency={metrics['latency_ms']} ms")
        log.info("=" * 60)

        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:  # noqa: BLE001
        log.error("Job failed: %s", exc, exc_info=True)
        log.info("=" * 60)
        log.info("Job ended with ERROR")
        log.info("=" * 60)

        error_metrics = build_error_metrics(version, exc, start_time)
        try:
            write_metrics(error_metrics, args.output)
            log.info("Error metrics written to: %s", args.output)
        except Exception as write_exc:
            log.error("Could not write error metrics: %s", write_exc)

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()