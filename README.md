# MLOps Signal Pipeline — Task 0

A minimal MLOps-style batch job that loads OHLCV data, computes a rolling mean
on the `close` column, generates a binary signal, and outputs structured metrics.

---

## Project Structure

```
.
├── run.py            # Main pipeline
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # Input OHLCV dataset (10,000 rows)
├── requirements.txt  # Python dependencies (pinned)
├── Dockerfile        # Container definition
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md
```

---

## Local Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

### 3. Inspect outputs

```bash
cat metrics.json   # structured metrics
cat run.log        # detailed step-by-step log
```

---

## Docker Build & Run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container:
- Includes `data.csv` and `config.yaml` baked in
- Prints `metrics.json` to stdout on completion
- Exits with code `0` on success, `1` on any error

---

## Configuration (`config.yaml`)

| Key       | Type   | Description                          |
|-----------|--------|--------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility |
| `window`  | int    | Rolling mean window size             |
| `version` | string | Pipeline version tag                 |

---

## Signal Logic

1. Compute `rolling_mean = close.rolling(window=5).mean()`
2. The first `window - 1` rows produce NaN — these are **excluded** from signal
   computation and `signal_rate`, but counted in `rows_processed`
3. For all valid rows:
   - `signal = 1` if `close > rolling_mean`
   - `signal = 0` otherwise

---

## Example Output (`metrics.json`)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 31,
  "seed": 42,
  "status": "success"
}
```

### Error output format

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Available columns: [...]",
  "latency_ms": 5
}
```

> `metrics.json` is always written — on both success and error.

---

## Validation & Error Handling

The pipeline validates and raises clear errors for:

- Missing or unreadable config file
- Missing required config fields (`seed`, `window`, `version`)
- Wrong config field types
- Missing or empty input CSV
- Unparseable CSV format
- Missing `close` column
- Non-numeric values in `close`

---

## Reproducibility

Results are fully deterministic:
- `numpy.random.seed(seed)` is set from config before any processing
- No random operations affect the rolling mean or signal logic
- Re-running with the same `config.yaml` and `data.csv` always produces identical output