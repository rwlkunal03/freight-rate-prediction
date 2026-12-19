# Freight Rate Prediction Challenge

Predicts `posted_rate` for 12,000 loads (Nov-Dec 2025) with gradient-boosted trees on rate-per-mile.

## Setup (Python 3.10+)
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```
Place the data in `data/`: `train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`.

## Run
```bash
python src/run.py          # time-based CV, trains final model, writes validation_predictions.csv + december_chart_predictions.csv
python score.py --predictions validation_predictions.csv --december-predictions december_chart_predictions.csv
```
Outputs: `validation_predictions.csv`, `december_chart_predictions.csv`, `outputs/cv_metrics.json`, `scorer_results/candidate_december.png`.
(`src/experiment.py` reproduces the model comparison; `node build_report.js` rebuilds the report.)

## Approach
- Time-ordered validation (rolling-origin folds), because the final set is strictly later than the training data.
- Cleaning: negative weights -> absolute value; missing weight/market_index flagged and handled; no city IDs used (8 unseen cities in final set).
- Features: distance, haversine, coordinates, weight, equipment, market_index, quote_signal, quote x distance, day-of-week.
- Model: HistGradientBoostingRegressor on rate/distance, scaled back by distance.
- December chart: market_index and quote_signal for each date come from the daily mean in `validation.csv`.
