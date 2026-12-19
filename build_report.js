const fs = require("fs");
const D = require("docx");
const { Document, Packer, Paragraph, TextRun, HeadingLevel, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType, LevelFormat, BorderStyle } = D;
const cv = JSON.parse(fs.readFileSync("outputs/cv_metrics.json"));
const P = (t, o = {}) => new Paragraph({ spacing: { after: 120 }, ...o, children: [new TextRun(t)] });
const B = (t) => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 60 }, children: [new TextRun(t)] });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const border = { style: BorderStyle.SINGLE, size: 4, color: "BBBBBB" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(widths, rows) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, i) => new TableRow({ children: r.map((c, j) => new TableCell({
      borders, width: { size: widths[j], type: WidthType.DXA },
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      shading: i === 0 ? { fill: "064A56", type: ShadingType.CLEAR, color: "auto" } : undefined,
      children: [new Paragraph({ children: [new TextRun({ text: String(c), bold: i === 0, color: i === 0 ? "FFFFFF" : "000000", size: 20 })] })] })) })) });
}
const f = (x, n = 0) => Number(x).toFixed(n);
const cvRows = [["Test window", "Train rows", "Test rows", "MAE ($)", "MAPE %", "R²", "Baseline MAE ($)"]]
  .concat(cv.folds.map(r => [r.test_period.replace(" to ", " → "), r.train_rows, r.test_rows, f(r.MAE, 1), f(r.MAPE_pct, 2), f(r.R2, 3), f(r.baseline_quote_x_distance_MAE, 1)]));
const cmp = [["Model (avg of 3 time folds)", "MAE ($)", "RMSE ($)", "MAPE %"],
  ["Baseline: quote_signal × distance", "286.2", "726.4", "13.96"],
  ["GBM on rate", "137.7", "638.1", "6.29"],
  ["GBM on log(rate)", "133.6", "637.9", "5.72"],
  ["GBM on log(rate), absolute-error loss", "126.4", "635.6", "5.37"],
  ["GBM on rate-per-mile, absolute-error loss", "124.3", "634.3", "5.40"],
  ["GBM on rate-per-mile (chosen)", "123.4", "633.8", "5.49"]];
const img = fs.readFileSync("scorer_results/candidate_december.png");
const doc = new Document({
  styles: { default: { document: { run: { font: "Arial", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: "Arial", size: 30, bold: true, color: "064A56" }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: "Arial", size: 40, bold: true, color: "064A56" }, paragraph: { spacing: { before: 0, after: 120 } } }] },
  numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1260, bottom: 1260, left: 1260, right: 1260 } } },
    children: [
      new Paragraph({ style: "Title", children: [new TextRun("Freight Rate Prediction – Validation & Split Report")] }),
      P("Machine Learning Engineer assessment. Model: gradient-boosted trees predicting rate per mile."),
      H1("1. Data and key findings"),
      B("Development data: 48,000 labeled loads, 2025-01-01 → 2025-10-31. Final-prediction set: 12,000 unlabeled loads, 2025-11-01 → 2025-12-31."),
      B("The two files are separated by time, so the real task is forecasting the future. Market conditions drift (monthly mean market_index ranged 0.89–1.30 in development; 0.92–0.93 in Nov–Dec)."),
      B("The validation file has 8 cities never seen in training (Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego) and 4,214 lanes vs 4,014 in training. City names are therefore NOT used as features; coordinates, distance and derived geometry are used instead."),
      B("Rate scales almost linearly with distance (corr 0.91), but rate-per-mile falls with distance (about $2.87/mi under 150 mi vs $1.95/mi above 1,500 mi) and differs by equipment (Dry Van ≈ $2.12, Flatbed ≈ $2.29, Reefer ≈ $2.38 per mile)."),
      B("quote_signal is a strong but noisy hint (≈ rate per mile; median ratio 1.0). Using quote_signal × distance alone gives MAE ≈ $286."),
      H1("2. Data-quality issues and fixes"),
      table([3000, 2000, 4720], [["Issue", "Rows (train)", "Handling"],
        ["Negative weight (sign error, −5,000 to −47,500)", "292", "Took absolute value; magnitudes match the valid 5,000–47,500 lb range."],
        ["Missing weight", "300 train / 165 val", "Left as NaN (model handles natively) plus a missing-flag."],
        ["Missing market_index", "374 train / 249 val", "Filled with that date's average market_index (computed from features only, no labels) plus a flag."],
        ["Distance noise / floor (min 70 mi; dist ÷ great-circle up to 9.6×)", "~500", "Kept; added haversine distance and distance ratio as features so the model can discount bad values."],
        ["Rate-per-mile spikes (> $6/mi, mostly short hauls)", "270", "Kept – they are real-looking, unpredictable surcharges; MAE-friendly modelling limits their influence."],
        ["Duplicates / bad load_ids / non-positive rates", "0", "None found."]]),
      P("", {}),
      H1("3. Validation and split approach"),
      P("Because the final test (Nov–Dec) lies strictly after all training data, a random K-fold split would leak future market conditions into training and give over-optimistic scores. I used time-ordered validation only:"),
      B("Rolling-origin (expanding-window) folds: train on everything before a cut-off, test on the following two months – cut-offs 1 May, 1 Jul and 1 Sep 2025. The last fold (train Jan–Aug, test Sep–Oct) is the closest analogue of the real task."),
      B("No fitting on the test window: all encoders/imputation use only features; no city or lane target-encoding (unseen cities in the final set)."),
      B("Month / day-of-year features were deliberately excluded, since Nov–Dec never appears in training and trees cannot extrapolate seasonality. Day-of-week was kept."),
      B("The final model is retrained on all 48,000 labeled loads before predicting the 12,000 final loads."),
      table([1900, 1050, 1050, 1250, 1200, 1100, 1700], cvRows),
      P("", {}),
      table([4800, 1500, 1500, 1500], cmp),
      P("", {}),
      P("Chosen model: scikit-learn HistGradientBoostingRegressor on rate-per-mile (multiplied back by distance). It handles missing values natively, models nonlinear distance/equipment/quote interactions, and gave the lowest MAE and RMSE across folds. RMSE stays near $635 for every model because roughly 0.6% of loads are extreme, unpredictable rate spikes; MAE/MAPE are the more representative scores.", {}),
      H1("4. Fixed December prediction chart"),
      P("The chart inputs (Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb) contain no market_index or quote_signal. I supplied them from the average market_index and quote_signal of the validation-file loads on each date (features only, no labels), and took city coordinates from the data. Only the date therefore changes. The predicted rate is ≈ $803 (about $2.23/mi) with minor day-to-day movement: in the training data the date-driven market signal explains little of the rate once distance and equipment are known, so a flat line is the honest expectation."),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new ImageRun({ type: "png", data: img, transformation: { width: 600, height: 194 }, altText: { title: "December chart", description: "December 2025 predicted load rate", name: "chart" } })] }),
      P("Figure: output of the provided score.py (scorer_results/candidate_december.png).", { alignment: AlignmentType.CENTER }),
      H1("5. Limitations"),
      B("Nov–Dec holidays are outside the training range, so any seasonal premium is not captured."),
      B("Extreme rate spikes are treated as noise; a dedicated outlier/quantile model could be explored with more time."),
    ] }] });
Packer.toBuffer(doc).then(b => fs.writeFileSync("outputs/Freight_Rate_Report.docx", b));
