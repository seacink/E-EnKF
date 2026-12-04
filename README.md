# E-EnKF

An ensemble runoff forecasting model coupling ESMD decomposition and EnKF updating for monthly and ten-day runoff forecasting.

## Installation

Python 3.10 or later. Install the required packages:

```bash
python -m pip install -r requirements.txt
```

## Input data

Place the input CSV files in `private_data/`. Use the file naming format `Station_resolution.csv`, for example `Maqu_monthly.csv`.

- Stations: Maqu, Tangnaihai, Hongqi, Xiangtang.
- Resolutions: `monthly`, `ten_day`.
- Columns: `date,runoff` (YYYY-MM-DD, m³/s).
- Dates: day 1 for monthly records; days 1, 11 and 21 for ten-day records.
- Records end in 2022. Start years: Maqu 1959, Tangnaihai 1956, Hongqi 1955, Xiangtang 1950.

## Usage

Run from the project directory:

```bash
python main.py --data private_data --out results/run --config config/default.json
```

For a single station and resolution, add `--station Maqu --resolution monthly`.

Generate figures:

```bash
python plot_results.py --results results/run --out results/figures
```

## Output

Forecasts and evaluation metrics are saved in `results/run/`. Model settings are stored in `config/default.json`; see `docs/method_mapping.md` for implementation details. Use a new output directory for each run. Keep input and output data local.

## Contact

jqli668825@126.com
