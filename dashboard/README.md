# NovaCorp attrition-risk dashboard

## Quick start

```bash
# 1. Create a virtual environment (recommended)
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies (exact pins — no surprises on demo day)
pip install -r requirements.txt

# 3. Run from inside the dashboard directory
cd NovaCorp/dashboard
streamlit run app.py
```

Opens at `localhost:8501`. No hosting, API keys or paid services — it reads the four
CSVs in `0_case/Accenture_Case_Comp_Data` directly.

### Expected first-load behavior

On the first request after a cold start the app shows a spinner while it:

1. Validates all four source CSVs (columns and readability).
2. Loads and parses the CSVs into memory (~55 k engagement rows, ~35 k performance rows).
3. Computes the four exposure buckets, including a Poisson GLM for the FAR/R&C estimate.
4. Scores every department × entity cohort on four signals.

This takes roughly **2–3 seconds** on a modern laptop. Every interaction after that —
page switches, slider drags, filter changes — reads from `st.cache_data` and is
effectively instant (<0.5 s). If the source data has not changed, refreshing the
browser does *not* re-read the CSVs.

---

## What it is

Four pages over one scoring engine. Every number is recomputed from the raw CSVs using
the frozen spec in `experiments.ipynb`; nothing is a stored constant, so if the data
changes the dashboard changes with it.

| Page | What it answers |
|---|---|
| **Overview** | What is the exposure, how much do the three recommendations address, and which department × entity cells carry the risk — with a trend arrow per cell. |
| **Risk radar** | Every cohort the engine scores, filterable, each row explainable on open. Plus the divergence cohort, at cohort level only. |
| **Simulator** | The Solutions-slide arithmetic made movable, with the formula and the assumption visible beside every slider. |
| **Migration tracker** | Does a new cohort's first survey wave match the Entity_B signature, and how does its post-migration loss curve compare? |

## The two rules the product holds

**No demographic field.** `gender`, `age_band` and `cultural_background` are dropped in
`data_loader.load_raw()` before anything else sees the frame. They appear nowhere as a
model input, filter, sort or column. `employee_id`-adjacent identifiers go the same way:
`name` is dropped too, because no page ever shows an individual. The analysis audited
those fields for disparity and found none; they were never used to predict or target,
and they are not used here.

To verify:

```bash
# PowerShell
Select-String -Path "*.py","app_pages\*.py" -Pattern "gender|age_band|cultural_background"

# bash / macOS
grep -rn "gender\|age_band\|cultural_background" --include="*.py" .
```

All hits are either the drop-list constant in `data_loader.py`, a docstring describing
the exclusion, or the sidebar caption that states the rule. None is a filter, a column,
or a scoring input. A runtime check:

```bash
python -c "import data_loader as d; print(d.load_raw()['employees'].columns.tolist())"
```

**No individual view.** The divergence flag is reported at cohort level only — no
per-employee list, no export of flagged individuals. Recommendation 2 routes it through
the Talent Review Panel as a quarterly case review rather than to general manager
access, precisely so it cannot become a de facto managed-exit list. Manager rollups are
withheld below eight direct reports (the median manager has two), and cells with fewer
than three flagged employees are suppressed in the location breakdown.

---

## The scoring engine

`risk_engine.py` holds all four signals. Every page reads from it; no page invents its
own logic.

| Signal | Evidence | Fires when |
|---|---|---|
| `survey_response_trend` | 1 | Two consecutive waves below Recommendation 3's 75% floor. Reports the gap against the 84.1% mature benchmark. |
| `engagement_gap` | 2 / 4 | Senior-leadership trust *or* purpose falls below the settled-cohort range. Never an overall engagement average — the other six dimensions sit within 0.05 of benchmark, so averaging washes the signal out. |
| `non_response_risk` | 3 | The cohort's silence implies more excess 180-day exits per 100 observations than the company-wide rate. |
| `hipo_divergence_flag` | 5 | HiPo employees in the bottom 40% of their role level on performance measured ≥180 days before the endpoint. |
| `composite_risk_tier` | — | Each signal scores 0/1/2. High ≥ 4, Watch 2–3, Low 0–1. Two or more signals without data returns **Insufficient data**, never Low — an unscored cohort is not a safe one. |

Every tier on screen ships with its full breakdown. The score never travels alone.

### Where the thresholds come from

Each threshold carries a `source` string that the UI renders next to the number.

- **75% response floor and the two-consecutive-miss rule** — Recommendation 3, verbatim.
  It separates cleanly: all 35 cell-waves below the floor are Entity_B or Entity_C, and
  no mature cell falls below it.
- **84.1% mature benchmark** — mean response across Entity_A and NovaCorp-Origin
  (`experiments.ipynb` cell 80).
- **Sentiment watch and high lines** — derived at run time from the mature department ×
  entity cells' own spread, on a *department-adjusted* gap. A cell's raw gap mixes the
  entity effect with its department's level (Corporate Operations scores low in every
  entity), so each cell is compared to its own department's mature mean. Watch = worse
  than 90% of settled cells; High = worse than every settled cell on record. The deck's
  headline gaps against the company-wide benchmark are shown alongside, so the numbers
  reconcile with Evidence 2's −0.33 / −0.32 directly.
- **Trend arrows** — one standard deviation of the wave-over-wave movement observed in
  settled cohorts. Anything smaller reads as stable, because at these cell sizes it is
  survey noise.
- **Divergence cut (40th percentile, 180-day lag)** — Evidence 5's exact population
  definition, reused rather than re-derived.

Note that Entity_A sits inside the "mature" benchmark by the deck's own definition, so
it partly benchmarks against itself. One or two mature cells landing at Watch is the
percentile threshold behaving as designed, not a fault.

---

## Reconciliation against the deck

Every figure was checked against `reports/SOURCE_MAP_and_RECONCILIATION.md` §4.

| Bucket | This app | Deck |
|---|---|---|
| Regrettable attrition | $29,955,300 | $30.0M ✓ |
| Disengagement (threshold 2.3) | $14,747,190 / 734 people | $14.7M / 734 ✓ |
| Hiring inefficiency | $4,565,174 / 274 agency hires | $4.57M ✓ |
| FAR / R&C | $3,063,180 / 14.56 excess exits | ~$3.1M ✓ |
| Divergence cohort | 110 flagged, 19 departed (17.3%) vs 6.1% baseline | ✓ |
| Rec 3 agency cap at 30% | $1,369,552 | $1.37M ✓ |
| Rec 1 Entity_C containment at 70% | $10.05M | inside the $5–15M band ✓ |
| Rec 2 divergence conversion | **$2.38M** | ~$2.8M — see below |

**Two deliberate departures from the deck.**

1. **Recommendation 2 returns $2.38M, not $2.8M.** The slide used an illustrative salary
   and its own footnote asks for the real one. This uses the flagged cohort's actual mean
   of $129,005. The lower figure is the correct one.

2. **The three additive buckets total $49.27M, above Finance's ~$42M midpoint.** That is
   a property of the reconstruction, not an error — the regrettable bucket lands above
   Finance's $22–25M range. It is reported as a reconstruction, not a correction, and the
   gap is stated on the page rather than smoothed away. The FAR/R&C bucket overlaps the
   regrettable bucket, so it sits beside the total and is never added into it.

**The response-rate KPI is priced but excluded from the portfolio total** — on purpose.
The non-response/exit link is an association, not a mechanism, and for Entity_B and
Entity_C the same people are already counted under Recommendation 1. Adding it would be
double-counting something that was never a saving. It is reported as *exposure brought
into view*, which is what the KPI actually buys.

---

## Files

```
app.py                        entry point and navigation
risk_engine.py                the four signals, thresholds and cohort scoring
cost_model.py                 exposure buckets, retention curves, recommendation arithmetic
data_loader.py                CSV loading, demographic exclusion, find_data_dir()
ui.py                         palette, stat tiles, signal explainers
app_pages/
  1_executive_overview.py
  2_risk_radar.py
  3_financial_simulator.py
  4_migration_tracker.py
.streamlit/config.toml        pins the light surface the chart palette was validated on
requirements.txt              exact version pins for reproducibility
```

## Performance

Cold start is roughly two seconds, including CSV load and the Poisson fit behind the FAR
bucket. Cached interactions are under half a second. Everything expensive — retention
curves, cohort scores, the FAR model — sits behind `st.cache_data`.

One developer note: `st.cache_data` hashes only the decorated function's own code, not
its callees. Editing a helper that a cached function calls will *not* invalidate the
cache — restart the server after such an edit.

## Caveats carried from the analysis

- Entity_C has a single survey wave, so it cannot be scored on disengagement (which needs
  two responses) and has no trend. The engine says so rather than scoring it zero.
- Entity_A's first six months sit before the observation window, so its early loss curve
  is unobserved rather than quiet. The line is broken, not drawn through the gap.
- `regrettable_flag`, `performance_band_at_exit`, `stated_exit_reason` and `pathway` are
  all retrospective HR judgement fields recorded after departure. They are used for
  costing and description, never for prediction.
- The push/pull classification is internally inconsistent in the source data — the raw
  `pathway` field and the notebook's semantic taxonomy invert each other on the same 1,400
  departures. Neither appears on any headline in this product. See
  `reports/SOURCE_MAP_and_RECONCILIATION.md` §1.
- No causal claims. Every integration finding is an association; there is no
  pre-acquisition baseline for any entity.

---

## Troubleshooting

### "Could not find the case data folder"

The app locates its CSVs by walking up from `dashboard/` looking for
`0_case/Accenture_Case_Comp_Data/`. This means the folder structure must look like:

```
NovaCorp/                         ← repo root
  0_case/
    Accenture_Case_Comp_Data/
      employees.csv
      attrition_log.csv
      engagement.csv
      performance.csv
  dashboard/                      ← run from here
    app.py
    ...
```

**Common causes:**
- Running `streamlit run app.py` from a directory other than `dashboard/`.
- The `0_case/` folder was moved, renamed, or not unzipped.
- The app was copied out of the repo without the data folder above it.

**Fix:** `cd` into the `dashboard/` directory and run `streamlit run app.py`.

### "Source files are missing required columns"

The CSVs were re-exported (e.g. from Excel) with renamed or dropped columns. Restore the
original case-pack files — the app checks columns at startup and names exactly which
ones are missing.

### App shows stale numbers after editing a helper function

`st.cache_data` hashes the decorated function's source code, not its callees. If you
edit a function that a cached function calls, the cache will not invalidate
automatically. **Fix:** restart the Streamlit server (`Ctrl+C`, then `streamlit run
app.py`), or add `st.cache_data.clear()` during development.

### Page takes longer than expected

The cold start includes a Poisson GLM fit (the FAR/R&C bucket) and a full cohort scoring
pass. After that, every page reads from cache. If a specific interaction feels slow,
check whether the slider or filter triggers a re-score at a finer grain (e.g. the Role
Level filter on the Risk Radar page re-scores cohorts at a three-key grain, which is
inherently slower than the default two-key grain).
