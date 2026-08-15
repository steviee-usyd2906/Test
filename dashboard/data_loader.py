"""CSV loading, schema validation and the demographic exclusion boundary.

Locates ``0_case/Accenture_Case_Comp_Data`` the same way the notebooks do
(``find_data_dir()`` in ``notebooks/01_eda_extended.ipynb``) by walking up from
this file, so the app runs from any working directory and from any machine that
has the same folder structure. There is no absolute path anywhere in this app.

This is the only module allowed to touch the demographic columns, and it only
touches them to drop them: ``gender``, ``age_band`` and ``cultural_background``
are removed from the employee frame at load time so no downstream page, filter
or scoring function can reference them even by accident. The deck audited those
fields for disparity and found none; it never used them to predict or target,
and neither does this product.

Everything is loaded exactly once per server process. ``load_raw()`` is cached,
so the four CSVs are read from disk on the first request and never again — every
page, filter and slider afterwards reads the same in-memory frames.
"""
from __future__ import annotations

import pathlib

import pandas as pd
import streamlit as st

# --------------------------------------------------------------------- window
# Observation window and FAR date, frozen in experiments.ipynb (cells 145, 229).
WINDOW_START = pd.Timestamp("2024-01-01")
WINDOW_END = pd.Timestamp("2025-12-31")
FAR_DATE = pd.Timestamp("2024-03-01")

# Entities whose integration is complete enough to serve as the comparison base.
MATURE_ENTITIES = ("Entity_A", "NovaCorp-Origin")

ENGAGEMENT_DIMENSIONS = (
    "manager_effectiveness",
    "psychological_safety",
    "recognition",
    "career_development",
    "senior_leadership_trust",
    "purpose_meaning",
    "wellbeing",
    "confidence_in_role_future",
)

# The three dimensions that make up the disengagement score (cell 132).
ORG_SENTIMENT_DIMENSIONS = (
    "senior_leadership_trust",
    "purpose_meaning",
    "confidence_in_role_future",
)

RATING_MAP = {
    "Unsatisfactory": 1,
    "Below Expectations": 2,
    "Meets Expectations": 3,
    "High Performer": 4,
    "Outstanding": 5,
}

# Fields this product is forbidden from using anywhere above the loading layer.
EXCLUDED_DEMOGRAPHIC_FIELDS = ("gender", "age_band", "cultural_background")

# ------------------------------------------------------------------ contracts
#: What each source file must contain for the engine to run, and how many rows
#: the notebooks recorded. The row counts are advisory — a swapped or re-cut CSV
#: still loads, but the sidebar's data-health panel calls it out immediately
#: rather than letting a wrong number reach a slide.
SOURCE_CONTRACTS: dict[str, dict] = {
    "employees.csv": {
        "key": "employees",
        "expected_rows": 13_403,
        "date_columns": ["hire_date", "exit_date"],
        "required": [
            "employee_id", "hire_date", "exit_date", "status", "department",
            "role_level", "salary", "compa_ratio", "hipo_flag", "manager_id",
            "hire_source", "legacy_entity_code", "days_to_fill", "tenure_months",
        ],
    },
    "attrition_log.csv": {
        "key": "attrition",
        "expected_rows": 1_400,
        "date_columns": ["exit_date"],
        "required": [
            "employee_id", "exit_date", "stated_exit_reason", "regrettable_flag",
            "salary_at_exit", "pathway",
        ],
    },
    "engagement.csv": {
        "key": "engagement",
        "expected_rows": 55_971,
        "date_columns": ["survey_date"],
        "required": ["employee_id", "wave_number", "survey_date", "response_flag",
                     *ENGAGEMENT_DIMENSIONS],
    },
    "performance.csv": {
        "key": "performance",
        "expected_rows": 34_979,
        "date_columns": ["review_date"],
        "required": [
            "employee_id", "review_date", "performance_rating",
            "goal_achievement_score", "reviewer_id",
        ],
    },
}


class DataSourceError(RuntimeError):
    """A source file is missing, unreadable or the wrong shape.

    Raised with a message written for whoever is running the app, not for a
    stack trace: what is wrong, where the app looked, and what to do about it.
    ``app.py`` catches this before any page renders.
    """


def find_data_dir() -> pathlib.Path:
    """Walk up from this file looking for the case data folder.

    Relative, never absolute — the app moves between machines with the repo.
    """
    here = pathlib.Path(__file__).resolve().parent
    searched = []
    for base in [here, *here.parents]:
        hit = base / "0_case" / "Accenture_Case_Comp_Data"
        searched.append(str(hit))
        if hit.is_dir():
            return hit
    raise DataSourceError(
        "Could not find the case data folder `0_case/Accenture_Case_Comp_Data`.\n\n"
        "The dashboard looks for it by walking up from `dashboard/`, so it must sit "
        "somewhere above this app inside the NovaCorp repo. Either the app was copied "
        "out of the repo, or the data folder was moved or renamed.\n\n"
        "**Fix:** run the app from inside the repo — `cd NovaCorp/dashboard` then "
        "`streamlit run app.py` — with `0_case/Accenture_Case_Comp_Data/` present at "
        "the repo root.\n\n"
        f"Looked in {len(searched)} locations, the first being `{searched[0]}`."
    )


@st.cache_data(show_spinner=False)
def validate_sources() -> dict:
    """Check all four files exist and carry the columns the engine needs.

    Runs once at startup, before any page renders, so a missing column surfaces
    as one clear sentence instead of a ``KeyError`` six calls deep inside a
    scoring function during a presentation.
    """
    data_dir = find_data_dir()

    missing_files = [n for n in SOURCE_CONTRACTS if not (data_dir / n).is_file()]
    if missing_files:
        raise DataSourceError(
            f"{len(missing_files)} of the 4 source files are missing from "
            f"`{data_dir}`:\n\n"
            + "\n".join(f"- `{n}`" for n in missing_files)
            + "\n\n**Fix:** restore the missing file(s) from the case pack. The four "
            "required files are `employees.csv`, `attrition_log.csv`, "
            "`engagement.csv` and `performance.csv`."
        )

    report = {}
    problems = []
    for name, spec in SOURCE_CONTRACTS.items():
        path = data_dir / name
        try:
            header = pd.read_csv(path, nrows=0)
        except Exception as exc:  # unreadable, wrong encoding, not a CSV
            problems.append(f"- `{name}` could not be read as a CSV ({type(exc).__name__}).")
            continue
        absent = [c for c in spec["required"] if c not in header.columns]
        if absent:
            problems.append(
                f"- `{name}` is missing {len(absent)} required column(s): "
                + ", ".join(f"`{c}`" for c in absent)
            )
        report[name] = {"columns": list(header.columns), "path": path}

    if problems:
        raise DataSourceError(
            "The source files were found but do not have the expected shape:\n\n"
            + "\n".join(problems)
            + "\n\n**Fix:** this usually means a CSV has been re-exported with "
            "renamed columns, or a different dataset has been dropped in under the "
            "same filename. Restore the original case-pack files."
        )
    return {"data_dir": str(data_dir), "files": report}


@st.cache_data(show_spinner="Loading NovaCorp source data…")
def load_raw() -> dict[str, pd.DataFrame]:
    """Load the four source CSVs once, parse dates, drop demographic columns.

    Cached for the life of the server process: the disk read happens on the
    first request and every page afterwards shares these frames. Returns a dict
    rather than a tuple so callers name what they use.
    """
    validate_sources()
    data = find_data_dir()

    frames: dict[str, pd.DataFrame] = {}
    for name, spec in SOURCE_CONTRACTS.items():
        try:
            frames[spec["key"]] = pd.read_csv(
                data / name, parse_dates=spec["date_columns"]
            )
        except Exception as exc:
            raise DataSourceError(
                f"`{name}` exists but could not be parsed: {type(exc).__name__} — {exc}\n\n"
                "**Fix:** check the file is not open in Excel (which can hold a lock or "
                "rewrite the date columns), and that it is a comma-separated UTF-8 CSV."
            ) from exc

    employees = frames["employees"]

    # Demographic exclusion, enforced at the boundary. Nothing above this line
    # can reference these fields, because they no longer exist on the frame.
    employees = employees.drop(columns=list(EXCLUDED_DEMOGRAPHIC_FIELDS), errors="ignore")

    # ``name`` is personally identifying and this product never displays an
    # individual, so it goes the same way as the demographics.
    employees = employees.drop(columns=["name"], errors="ignore")
    frames["employees"] = employees

    perf = frames["performance"]
    perf["rating_numeric"] = perf["performance_rating"].map(RATING_MAP)

    return frames


@st.cache_data(show_spinner=False)
def data_health() -> list[dict]:
    """Row counts per source file against what the notebooks recorded.

    Feeds the sidebar's data-health panel. A stale or swapped CSV changes a
    headline silently; this makes it visible before the headline is quoted.
    """
    raw = load_raw()
    rows = []
    for name, spec in SOURCE_CONTRACTS.items():
        actual = int(len(raw[spec["key"]]))
        expected = int(spec["expected_rows"])
        rows.append(
            {
                "file": name,
                "rows": actual,
                "expected": expected,
                "delta": actual - expected,
                "ok": actual == expected,
            }
        )
    return rows


@st.cache_data(show_spinner=False)
def demographic_exclusion_holds() -> dict:
    """Runtime proof that the excluded fields are absent from the loaded frame.

    A grep proves the source has no reference; this proves the *object* the
    pages hold has no such column, which is the claim the sidebar makes.
    """
    cols = set(load_raw()["employees"].columns)
    present = sorted(cols & set(EXCLUDED_DEMOGRAPHIC_FIELDS))
    return {
        "holds": not present,
        "present": present,
        "checked": list(EXCLUDED_DEMOGRAPHIC_FIELDS),
        "name_dropped": "name" not in cols,
    }


@st.cache_data(show_spinner=False)
def employee_survey_frame() -> pd.DataFrame:
    """Engagement rows joined to the employee attributes the pages segment on.

    One row per survey *issued* (responded or not) — non-response is a signal in
    this product, not missing data, so the frame deliberately keeps the
    unanswered rows.
    """
    raw = load_raw()
    keep = [
        "employee_id",
        "legacy_entity_code",
        "department",
        "role_level",
        "manager_id",
        "exit_date",
        "salary",
        "hipo_flag",
        "status",
    ]
    return raw["engagement"].merge(raw["employees"][keep], on="employee_id", how="left")


@st.cache_data(show_spinner=False)
def wave_calendar() -> pd.DataFrame:
    """Wave number -> date range and size, used for ordering and trend arrows."""
    eng = load_raw()["engagement"]
    cal = (
        eng.groupby("wave_number")
        .agg(
            first_survey=("survey_date", "min"),
            last_survey=("survey_date", "max"),
            surveys_issued=("employee_id", "size"),
        )
        .reset_index()
        .sort_values("wave_number")
    )
    return cal


def data_footer() -> str:
    """One-line provenance string shown at the bottom of every page."""
    raw = load_raw()
    return (
        f"{len(raw['employees']):,} employees · {len(raw['attrition']):,} departures · "
        f"{len(raw['engagement']):,} surveys issued across "
        f"{raw['engagement']['wave_number'].nunique()} waves · "
        f"window {WINDOW_START:%d %b %Y} – {WINDOW_END:%d %b %Y}. "
        f"Source: 0_case/Accenture_Case_Comp_Data, via experiments.ipynb's frozen spec."
    )
