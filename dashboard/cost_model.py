"""Cost buckets and intervention arithmetic, reproduced from the deck.

Every number here is recomputed from the raw CSVs using the formula the Cost and
Solutions slides actually used — nothing is a stored constant. The values each
function is expected to return are recorded in the docstrings so a drift in the
data shows up immediately rather than silently.

Reconciliation against the deck (reports/SOURCE_MAP_and_RECONCILIATION.md §4):

    Regrettable attrition   $29,955,300   153 departures x 1.5 x salary_at_exit
    Disengagement           $14,747,190   734 employees x 15% of salary
    Hiring inefficiency      $4,565,174   274 agency hires x 18% salary - $5,500
    FAR / R&C                $3,063,180   14.56 modelled excess exits x $140,215 x 1.5

Finance's own three ranges are $22-25M, $12-15M and $4-6M, whose midpoint is the
~$42M the deck's Complication slide quotes. This module reconstructs
independently rather than validating Finance's figures, and lands above them on
regrettable attrition. That gap is reported, not smoothed away.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import streamlit as st

from data_loader import (
    FAR_DATE,
    ORG_SENTIMENT_DIMENSIONS,
    WINDOW_END,
    WINDOW_START,
    load_raw,
)
from risk_engine import divergence_reference

# --------------------------------------------------------------- assumptions
#: Finance's replacement multiplier for a regrettable departure.
REPLACEMENT_MULTIPLIER = 1.5
#: Finance's productivity-loss assumption for a persistently disengaged employee.
DISENGAGEMENT_SALARY_SHARE = 0.15
#: Agency fee as a share of first-year salary.
AGENCY_FEE_RATE = 0.18
#: Cost of filling the same role directly.
DIRECT_HIRE_BENCHMARK = 5_500
#: Organisational-sentiment score at or below which a response counts as low.
DISENGAGEMENT_THRESHOLD = 2.3
#: An employee is persistently disengaged with >=2 responses, >=half of them low.
DISENGAGEMENT_MIN_RESPONSES = 2
DISENGAGEMENT_MIN_LOW_FRACTION = 0.5

ASSUMPTIONS = {
    "REPLACEMENT_MULTIPLIER": (
        REPLACEMENT_MULTIPLIER,
        "Finance's replacement-cost rule for a regrettable departure. Assumed, not "
        "derived from the data, and applied with no backfill rate.",
    ),
    "DISENGAGEMENT_SALARY_SHARE": (
        DISENGAGEMENT_SALARY_SHARE,
        "Finance's productivity-loss assumption for a persistently disengaged employee.",
    ),
    "AGENCY_FEE_RATE": (
        AGENCY_FEE_RATE,
        "Agency fee as a share of first-year salary. An assumption, not a recorded field.",
    ),
    "DIRECT_HIRE_BENCHMARK": (
        DIRECT_HIRE_BENCHMARK,
        "Cost of filling the same role directly. An assumption, not a recorded field.",
    ),
    "DISENGAGEMENT_THRESHOLD": (
        DISENGAGEMENT_THRESHOLD,
        "Analyst-defined cut on the mean of leadership trust, purpose and role-future "
        "confidence. Moving it to 2.2 or 2.4 gives $10.8M or $19.7M.",
    ),
}


# ==========================================================================
# The four exposure buckets
# ==========================================================================


@st.cache_data(show_spinner=False)
def regrettable_cost() -> dict:
    """153 regrettable departures x 1.5 x salary at exit -> $29,955,300."""
    attrition = load_raw()["attrition"]
    regret = attrition[attrition["regrettable_flag"] == True].copy()  # noqa: E712
    regret["replacement_cost"] = REPLACEMENT_MULTIPLIER * regret["salary_at_exit"]
    return {
        "total": float(regret["replacement_cost"].sum()),
        "n": int(len(regret)),
        "mean_salary": float(regret["salary_at_exit"].mean()),
        "formula": "1.5 x salary_at_exit, summed over departures flagged regrettable",
        "caveat": (
            "regrettable_flag is a retrospective HR judgement recorded after "
            "departure, and HiPo status carries roughly 11x the adjusted odds of "
            "attracting it. The bucket values losses; it does not predict them."
        ),
        "tier": "Model",
    }


@st.cache_data(show_spinner=False)
def disengagement_cost(threshold: float = DISENGAGEMENT_THRESHOLD) -> dict:
    """734 persistently disengaged employees x 15% of salary -> $14,747,190 at 2.3."""
    raw = load_raw()
    employees, engagement = raw["employees"], raw["engagement"]

    resp = engagement[engagement["response_flag"] == True].copy()  # noqa: E712
    resp["org_score"] = resp[list(ORG_SENTIMENT_DIMENSIONS)].mean(axis=1)
    resp["low"] = resp["org_score"] <= threshold

    per_person = resp.groupby("employee_id").agg(
        responses=("low", "size"), low_fraction=("low", "mean")
    )
    persistent = per_person[
        (per_person["responses"] >= DISENGAGEMENT_MIN_RESPONSES)
        & (per_person["low_fraction"] >= DISENGAGEMENT_MIN_LOW_FRACTION)
    ]
    affected = employees[employees["employee_id"].isin(persistent.index)]

    eligible = set(per_person.index[per_person["responses"] >= DISENGAGEMENT_MIN_RESPONSES])
    by_entity = (
        employees.assign(
            disengaged=employees["employee_id"].isin(persistent.index),
            eligible=employees["employee_id"].isin(eligible),
        )
        .groupby("legacy_entity_code")
        .agg(headcount=("employee_id", "size"), eligible=("eligible", "sum"),
             disengaged=("disengaged", "sum"))
    )
    by_entity["rate_of_eligible"] = by_entity["disengaged"] / by_entity["eligible"].replace(0, np.nan)

    return {
        "total": float((affected["salary"] * DISENGAGEMENT_SALARY_SHARE).sum()),
        "n": int(len(affected)),
        "threshold": threshold,
        "by_entity": by_entity,
        "formula": (
            "15% of salary for every employee with >=2 survey responses, at least "
            "half of them averaging <=2.3 across leadership trust, purpose and "
            "role-future confidence"
        ),
        "caveat": (
            "The 2.3 cut is analyst-defined; 2.2 gives $10.8M and 2.4 gives $19.7M. "
            "Entity_C cannot appear at all — it has one survey wave, so no one there "
            "can meet the two-response rule."
        ),
        "tier": "Model",
    }


@st.cache_data(show_spinner=False)
def hiring_cost() -> dict:
    """274 agency hires, $6.07M fees against a $1.51M benchmark -> $4,565,174 premium."""
    employees = load_raw()["employees"]
    window = employees[employees["hire_date"].between(WINDOW_START, WINDOW_END)]
    recruited = window[window["hire_source"].isin(["agency", "direct", "referral", "graduate"])]
    agency = window[window["hire_source"] == "agency"]

    fees = float((agency["salary"] * AGENCY_FEE_RATE).sum())
    benchmark = float(DIRECT_HIRE_BENCHMARK * len(agency))
    return {
        "total": fees - benchmark,
        "n": int(len(agency)),
        "fees": fees,
        "benchmark": benchmark,
        "recruited": int(len(recruited)),
        # A window with no recruited hires at all would otherwise divide by zero.
        "agency_share": (len(agency) / len(recruited)) if len(recruited) else float("nan"),
        "days_to_fill": recruited.groupby("hire_source")["days_to_fill"].median().to_dict(),
        "formula": "274 agency hires x (18% of salary) - $5,500 each",
        "caveat": (
            "The cleanest bucket, and it sits inside Finance's $4-6M range. Agency "
            "hires do not demonstrably churn faster (p=.54) — the measurable problem "
            "is the price, not the quality."
        ),
        "tier": "Strong",
    }


@st.cache_data(show_spinner=False)
def far_cost() -> dict:
    """Poisson counterfactual: 14.56 excess R&C pull exits x $140,215 x 1.5 -> $3,063,180.

    Restricted to NovaCorp-Origin so the acquisition cohorts cannot contaminate
    the estimate, with person-time exposure from the FAR date so someone employed
    for two months is not treated like someone exposed for the whole period.
    """
    raw = load_raw()
    employees, attrition, performance = raw["employees"], raw["attrition"], raw["performance"]

    perf = (
        performance.groupby("employee_id")
        .agg(mean_rating=("rating_numeric", "mean"), mean_goal=("goal_achievement_score", "mean"))
        .reset_index()
    )
    emp = employees.merge(perf, on="employee_id", how="left")
    emp["rating_percentile"] = emp.groupby("role_level")["mean_rating"].rank(pct=True)
    emp["goal_percentile"] = emp.groupby("role_level")["mean_goal"].rank(pct=True)

    nova = emp[emp["legacy_entity_code"] == "NovaCorp-Origin"].copy()
    nova["is_rc"] = (nova["department"] == "Risk & Compliance").astype(int)
    nova["exposure_start"] = nova["hire_date"].clip(lower=FAR_DATE)
    nova["exposure_end"] = nova["exit_date"].fillna(WINDOW_END).clip(upper=WINDOW_END)
    exposure_days = (nova["exposure_end"] - nova["exposure_start"]).dt.days
    nova["exposure_years"] = exposure_days.clip(lower=0) / 365.25
    nova = nova[exposure_days > 0].copy()

    mech = attrition[["employee_id", "exit_date", "pathway", "stated_exit_reason",
                      "regrettable_flag", "salary_at_exit"]].copy()
    mech["departure_mechanism"] = mech["stated_exit_reason"].apply(classify_departure)
    nova = nova.merge(mech, on="employee_id", how="left", suffixes=("_emp", "_dep"))
    nova["post_far_pull_exit"] = (
        (nova["departure_mechanism"] == "Voluntary pull")
        & (nova["exit_date_dep"] >= FAR_DATE)
        & (nova["exit_date_dep"] <= WINDOW_END)
    ).astype(int)

    raw_rates = nova.groupby("is_rc").agg(
        employees=("employee_id", "size"),
        exposure_years=("exposure_years", "sum"),
        pull_exits=("post_far_pull_exit", "sum"),
    )
    raw_rates["per_100_person_years"] = (
        raw_rates["pull_exits"] / raw_rates["exposure_years"] * 100
    )
    raw_rates.index = ["Non-R&C", "R&C"]

    model_df = nova.dropna(
        subset=["exposure_years", "role_level", "hipo_flag", "rating_percentile",
                "goal_percentile", "compa_ratio", "tenure_months"]
    ).copy()
    model_df = model_df[model_df["exposure_years"] > 0]
    model_df["hipo"] = model_df["hipo_flag"].astype(int)

    model = smf.glm(
        "post_far_pull_exit ~ is_rc + role_level + hipo + rating_percentile"
        " + goal_percentile + compa_ratio + tenure_months",
        data=model_df,
        family=sm.families.Poisson(),
        offset=np.log(model_df["exposure_years"]),
    ).fit(cov_type="HC0")

    rc_people = model_df[model_df["is_rc"] == 1].copy()
    counterfactual = rc_people.copy()
    counterfactual["is_rc"] = 0
    excess = float(
        (
            model.predict(rc_people, offset=np.log(rc_people["exposure_years"]))
            - model.predict(counterfactual, offset=np.log(counterfactual["exposure_years"]))
        ).sum()
    )
    mean_salary = float(
        nova[(nova["is_rc"] == 1) & (nova["post_far_pull_exit"] == 1)]["salary_at_exit"].mean()
    )

    return {
        "total": excess * mean_salary * REPLACEMENT_MULTIPLIER,
        "excess_exits": excess,
        "mean_salary": mean_salary,
        "rate_ratio": float(np.exp(model.params["is_rc"])),
        "p_value": float(model.pvalues["is_rc"]),
        "raw_rates": raw_rates,
        "formula": "modelled excess R&C pull exits x mean R&C pull-exit salary x 1.5",
        "caveat": (
            "Not a causal FAR estimate — there is not enough pre-FAR history to make "
            "one. The overall R&C rate ratio is only suggestive (1.19, p=.136); the "
            "effect strengthens with seniority (interaction p=.052). Overlaps the "
            "regrettable bucket, so it is not added to the total."
        ),
        "tier": "Moderate",
    }


def classify_departure(reason: str) -> str:
    """The frozen exit-mechanism taxonomy (experiments.ipynb cell 229 §1).

    Note that this disagrees with the raw ``pathway`` field, which labels 428 of
    the 649 'Career advancement' exits as push and dumps every involuntary and
    ambiguous reason into push as well. Neither classification appears on any
    headline in this product; both are retrospective HR judgement fields recorded
    after departure, so neither is prospectively usable. See
    reports/SOURCE_MAP_and_RECONCILIATION.md §1.
    """
    if reason in {"Involuntary - performance", "Involuntary - conduct", "Involuntary - restructure"}:
        return "Employer-initiated"
    if reason in {"Compensation", "Work-life balance", "Role uncertainty / unclear future"}:
        return "Voluntary push"
    if reason in {"Better opportunity", "Career advancement"}:
        return "Voluntary pull"
    return "Other / ambiguous"


@st.cache_data(show_spinner="Computing exposure buckets...")
def exposure_summary() -> dict:
    """The four buckets, plus the additive total the headline uses."""
    reg, dis, hire, far = regrettable_cost(), disengagement_cost(), hiring_cost(), far_cost()
    # FAR overlaps the regrettable bucket (an excess R&C pull exit may already be
    # counted there), so it is reported beside the total, never inside it.
    additive = reg["total"] + dis["total"] + hire["total"]
    return {
        "regrettable": reg,
        "disengagement": dis,
        "hiring": hire,
        "far": far,
        "additive_total": additive,
        "finance_midpoint": 42_000_000,
        "finance_ranges": {
            "Regrettable attrition": (22_000_000, 25_000_000),
            "Disengagement": (12_000_000, 15_000_000),
            "Hiring inefficiency": (4_000_000, 6_000_000),
        },
    }


# ==========================================================================
# Retention curves — the integration clock (notebook 09's episode-split hazard)
# ==========================================================================


@st.cache_data(show_spinner=False)
def exposure_spine() -> pd.DataFrame:
    """Each person's in-window interval, expressed in tenure-months.

    For acquired staff ``hire_date`` is the system-migration date, not a hiring
    date — their entire entity carries hire dates inside a single few-month
    burst. So recorded tenure for them is literally months since integration, and
    the first-12-months curve below is a post-migration curve.
    """
    employees = load_raw()["employees"]
    days_to_months = 1 / 30.0
    spine = employees.copy()
    spine["entry"] = spine["hire_date"].clip(lower=WINDOW_START)
    spine["end"] = spine["exit_date"].fillna(WINDOW_END)
    spine = spine[spine["end"] > spine["entry"]].copy()
    spine["t0"] = (spine["entry"] - spine["hire_date"]).dt.days * days_to_months
    spine["t1"] = (spine["end"] - spine["hire_date"]).dt.days * days_to_months
    spine["event"] = spine["exit_date"].notna()
    return spine


def band_table(d: pd.DataFrame, edges: list[float], labels: list[str]) -> pd.DataFrame:
    """Episode-split hazard by tenure band.

    Splits each person's observed window exposure across the bands it actually
    covers and credits the exit to the band containing tenure-at-exit. This
    handles delayed entry: a band only accrues the exposure genuinely observed
    inside it, so Entity_A's unobserved first months contribute nothing rather
    than looking like a quiet period.
    """
    from scipy import stats

    e = list(edges) + [np.inf]
    rows = []
    for i, lab in enumerate(labels):
        lo, hi = e[i], e[i + 1]
        overlap = (d["t1"].clip(upper=hi) - d["t0"].clip(lower=lo)).clip(lower=0)
        person_years = overlap.sum() / 12
        events = int((d["event"] & (d["t1"] >= lo) & (d["t1"] < hi)).sum())
        if person_years > 0:
            rate = 100 * events / person_years
            lo_ci = 100 * (stats.chi2.ppf(0.025, 2 * events) / 2) / person_years if events else 0.0
            hi_ci = 100 * (stats.chi2.ppf(0.975, 2 * (events + 1)) / 2) / person_years
        else:
            rate = lo_ci = hi_ci = np.nan
        rows.append((lab, lo, hi, person_years, events, rate, lo_ci, hi_ci))
    return pd.DataFrame(
        rows,
        columns=["band", "from_month", "to_month", "person_years", "events", "rate", "lo", "hi"],
    )


@st.cache_data(show_spinner=False)
def integration_curves(min_person_years: float = 15.0) -> dict:
    """First-12-months cumulative loss for every entity, on aligned clocks.

    Cumulative loss is built from the episode-split hazard rather than counted
    head-on, because the cohorts are censored at different points: Entity_C has
    no exposure at all beyond month 9, and Entity_A's first six months sit before
    the observation window opens. Bands with negligible exposure are returned as
    NaN so the pages can break the line instead of drawing through a gap.
    """
    spine = exposure_spine()
    bins = [0, 3, 6, 9, 12]
    labels = ["0-3m", "3-6m", "6-9m", "9-12m"]

    cohorts = {
        "Entity_A": spine[spine["legacy_entity_code"] == "Entity_A"],
        "Entity_B": spine[spine["legacy_entity_code"] == "Entity_B"],
        "Entity_C": spine[spine["legacy_entity_code"] == "Entity_C"],
        "NovaCorp new hires": spine[
            (spine["legacy_entity_code"] == "NovaCorp-Origin")
            & (spine["hire_date"] >= WINDOW_START)
            & (spine["hire_source"] != "acquisition")
        ],
    }

    out = {}
    for name, sub in cohorts.items():
        tbl = band_table(sub, bins, labels)
        tbl["observed"] = tbl["person_years"] >= min_person_years
        # Cumulative loss = 1 - exp(-sum of h*dt) over observed bands only.
        hazard = np.where(tbl["observed"], tbl["rate"].fillna(0) / 100, np.nan)
        cum = []
        running = 0.0
        for i, h in enumerate(hazard):
            if np.isnan(h):
                cum.append(np.nan)
            else:
                running += h * 0.25  # each band is three months = 0.25 years
                cum.append(1 - np.exp(-running))
        tbl["cumulative_loss"] = cum
        tbl["cohort"] = name
        tbl["n"] = len(sub)
        out[name] = tbl

    # Baseline hazard beyond six months — what a settled year at NovaCorp costs.
    beyond6 = (spine["t1"] - spine["t0"].clip(lower=6)).clip(lower=0).sum() / 12
    events6 = int((spine["event"] & (spine["t1"] >= 6)).sum())
    baseline_rate = 100 * events6 / beyond6

    migration_dates = (
        load_raw()["employees"].groupby("legacy_entity_code")["hire_date"].median().to_dict()
    )
    return {
        "curves": out,
        "baseline_rate_per_100py": baseline_rate,
        "baseline_12m_loss": 1 - np.exp(-baseline_rate / 100),
        "migration_dates": migration_dates,
        "min_person_years": min_person_years,
    }


# ==========================================================================
# The three recommendations — the Solutions-slide arithmetic
# ==========================================================================


def entity_c_containment(
    at_risk_share: float = 0.70,
    entity: str = "Entity_C",
    mirror: str = "Entity_B",
) -> dict:
    """Recommendation 1 — what containing Entity_C's trajectory is worth.

    Two components, both stated in full:

      attrition  = headcount x at-risk share x (mirror's 12-month cumulative loss
                   - the settled baseline) x mean salary x 1.5
      sentiment  = headcount x (mirror's persistent-disengagement rate - the
                   mature rate) x mean salary x 15%

    The at-risk share is the deck's own soft assumption — the fraction of the
    cohort's forward tenure still exposed to the migration shock. It is not a
    measured quantity, which is why it is a slider and not a constant. At the
    deck's 70% default this lands inside the $5-15M band the Solutions slide
    quotes; the band itself corresponds to roughly 40%-100%.
    """
    employees = load_raw()["employees"]
    curves = integration_curves()

    cohort = employees[employees["legacy_entity_code"] == entity]
    headcount = int(len(cohort))
    mean_salary = float(cohort["salary"].mean())

    mirror_tbl = curves["curves"][mirror]
    observed_loss = mirror_tbl["cumulative_loss"].dropna()
    if observed_loss.empty:
        # Every band of the mirror cohort fell below the exposure floor, so there
        # is no curve to mirror. Report the gap rather than inventing a number.
        raise ValueError(
            f"{mirror} has no tenure band with enough observed exposure to build a "
            f"12-month loss curve, so Recommendation 1 cannot be priced from it."
        )
    mirror_12m = float(observed_loss.iloc[-1])
    baseline_12m = float(curves["baseline_12m_loss"])
    excess_rate = mirror_12m - baseline_12m

    at_risk = headcount * at_risk_share
    avoided_exits = at_risk * excess_rate
    attrition_benefit = avoided_exits * mean_salary * REPLACEMENT_MULTIPLIER

    dis = disengagement_cost()
    by_entity = dis["by_entity"]
    mirror_rate = float(by_entity.loc[mirror, "rate_of_eligible"])
    mature_rate = float(
        by_entity.loc[["Entity_A", "NovaCorp-Origin"], "disengaged"].sum()
        / by_entity.loc[["Entity_A", "NovaCorp-Origin"], "eligible"].sum()
    )
    sentiment_benefit = (
        headcount * (mirror_rate - mature_rate) * mean_salary * DISENGAGEMENT_SALARY_SHARE
    )

    return {
        "total": attrition_benefit + sentiment_benefit,
        "attrition_benefit": attrition_benefit,
        "sentiment_benefit": sentiment_benefit,
        "headcount": headcount,
        "at_risk": at_risk,
        "at_risk_share": at_risk_share,
        "avoided_exits": avoided_exits,
        "mean_salary": mean_salary,
        "mirror_12m_loss": mirror_12m,
        "baseline_12m_loss": baseline_12m,
        "excess_rate": excess_rate,
        "mirror_disengagement": mirror_rate,
        "mature_disengagement": mature_rate,
        "deck_range": (5_000_000, 15_000_000),
        "formula": (
            f"{headcount:,} x {at_risk_share:.0%} at risk x "
            f"({mirror_12m:.1%} {mirror} 12-month loss - {baseline_12m:.1%} settled baseline) "
            f"x ${mean_salary:,.0f} x 1.5, plus the disengagement differential"
        ),
        "caveat": (
            "The at-risk share is an illustrative assumption, not a measurement. "
            "There is no pre-acquisition baseline for Entity_C, so this is an "
            "association-based projection of what not repeating Entity_B is worth — "
            "it is not a causal estimate, and Entity_C might not have repeated it."
        ),
    }


def divergence_conversion(target_rate: float | None = None) -> dict:
    """Recommendation 2 — the divergence cohort converging on its own baseline.

    110 flagged employees currently depart at 17.3%. The comparison is the 6.1%
    departure rate of the non-HiPo employees sitting in the same bottom-40%
    performance band — same performance, no HiPo designation.

    The deck quotes ~$2.8M using an illustrative salary and its own footnote asks
    for the real one. This uses the flagged cohort's actual mean salary, which
    gives a smaller figure. The lower number is the correct one.
    """
    ref = divergence_reference()
    if target_rate is None:
        target_rate = ref["baseline_rate"]

    avoided = ref["flagged_n"] * (ref["flagged_rate"] - target_rate)
    benefit = avoided * ref["flagged_mean_salary"] * REPLACEMENT_MULTIPLIER
    return {
        "total": benefit,
        "n": ref["flagged_n"],
        "current_rate": ref["flagged_rate"],
        "target_rate": target_rate,
        "baseline_rate": ref["baseline_rate"],
        "avoided_exits": avoided,
        "mean_salary": ref["flagged_mean_salary"],
        "deck_figure": 2_800_000,
        "formula": (
            f"{ref['flagged_n']} flagged x ({ref['flagged_rate']:.1%} - {target_rate:.1%}) "
            f"x ${ref['flagged_mean_salary']:,.0f} x 1.5"
        ),
        "caveat": (
            "A small subgroup — 110 people, 19 departures — and the mechanism behind "
            "those departures is unknown. Only 2 of the 19 were formally "
            "performance-managed, so treating the flag as underperformance would push "
            "out the people it is meant to keep. Convergence is a target, not a "
            "forecast; nothing here establishes that a conversation causes it."
        ),
    }


def agency_shift(shift_share: float = 0.30) -> dict:
    """Recommendation 3 — capping discretionary agency hiring.

    Straight proportion of the measured premium. At the deck's 30% default this
    returns $1.37M, matching the Solutions slide exactly.
    """
    hire = hiring_cost()
    saving = hire["total"] * shift_share
    return {
        "total": saving,
        "shift_share": shift_share,
        "premium": hire["total"],
        "n_agency": hire["n"],
        "days_to_fill": hire["days_to_fill"],
        "formula": f"${hire['total']:,.0f} measured premium x {shift_share:.0%} shifted",
        "caveat": (
            "The cleanest arithmetic in the portfolio — the premium is measured, not "
            "modelled, and median days-to-fill is effectively identical across "
            "sources, so the premium is not buying speed. What is assumed is that a "
            "given share of agency hiring is genuinely discretionary."
        ),
    }


@st.cache_data(show_spinner=False)
def _censored_cohort_response() -> pd.DataFrame:
    """Response rate per department × entity on the censored survey observations.

    Split out and cached because it does not depend on the recovery target: the
    groupby runs once, and dragging the response-target slider then only filters
    an already-aggregated 30-row frame. Without this the simulator re-aggregated
    ~50k rows on every pixel of slider movement.
    """
    from risk_engine import _censored_survey_observations

    cens = _censored_survey_observations()
    by_cohort = cens.groupby(["department", "legacy_entity_code"]).agg(
        observations=("response_flag", "size"),
        answered=("response_flag", "sum"),
    )
    by_cohort["rate"] = by_cohort["answered"] / by_cohort["observations"].replace(0, np.nan)
    return by_cohort


def response_recovery(target_rate: float = 0.75) -> dict:
    """Recommendation 3's response-rate KPI — reported as visibility, not savings.

    Lifting a cohort above the floor converts silent survey observations into
    answered ones. Evidence 3 says silent observations carry roughly twice the
    180-day exit rate, so the conversion has an exit exposure attached to it.

    That exposure is reported here as *exposure brought into view*, and its dollar
    translation is shown but deliberately excluded from the portfolio total. Two
    reasons: the association is not causal — nothing suggests answering a survey
    keeps anyone — and for Entity_B and Entity_C the same employees are already
    counted under Recommendation 1. Adding it would be double-counting a number
    that was never a saving in the first place.
    """
    from risk_engine import benchmarks

    bm = benchmarks()
    by_cohort = _censored_cohort_response()
    below = by_cohort[by_cohort["rate"] < target_rate].copy()
    below["converted"] = (target_rate - below["rate"]) * below["observations"]

    converted = float(below["converted"].sum())
    rate_gap = bm["nonresp_exit_rate"] - bm["resp_exit_rate"]
    exits_brought_into_view = converted * rate_gap

    employees = load_raw()["employees"]
    mean_salary = float(employees["salary"].mean())

    return {
        "target_rate": target_rate,
        "cohorts_below": int(len(below)),
        "converted_observations": converted,
        "exits_brought_into_view": exits_brought_into_view,
        "illustrative_value": exits_brought_into_view * mean_salary * REPLACEMENT_MULTIPLIER,
        "rate_gap": rate_gap,
        "below_table": below,
        "formula": (
            f"({target_rate:.0%} - cohort rate) x censored observations, summed over "
            f"cohorts below the target, x the {rate_gap:.1%} silent-vs-responding "
            f"180-day exit gap"
        ),
        "caveat": (
            "Excluded from the portfolio total on purpose. The non-response/exit link "
            "is an association, not a mechanism, and for Entity_B and Entity_C these "
            "are the same people Recommendation 1 already counts. What the KPI buys is "
            "time-to-notice, which is real and is not a dollar figure."
        ),
    }


def portfolio(
    at_risk_share: float = 0.70,
    divergence_target: float | None = None,
    shift_share: float = 0.30,
    response_target: float = 0.75,
) -> dict:
    """The three active recommendations, priced together."""
    rec1 = entity_c_containment(at_risk_share=at_risk_share)
    rec2 = divergence_conversion(target_rate=divergence_target)
    rec3 = agency_shift(shift_share=shift_share)
    kpi = response_recovery(target_rate=response_target)
    exposure = exposure_summary()

    addressed = rec1["total"] + rec2["total"] + rec3["total"]
    return {
        "rec1": rec1,
        "rec2": rec2,
        "rec3": rec3,
        "kpi": kpi,
        "addressed": addressed,
        "exposure_total": exposure["additive_total"],
        "unaddressed": exposure["additive_total"] - addressed,
        "exposure": exposure,
    }


DECK_DEFAULTS = {
    "at_risk_share": 0.70,
    "divergence_target": None,  # converge to the 6.1% non-HiPo baseline
    "shift_share": 0.30,
    "response_target": 0.75,
    "disengagement_threshold": DISENGAGEMENT_THRESHOLD,
}

#: The slider settings the deck itself used, as ``portfolio()`` keyword arguments.
DECK_PORTFOLIO_KWARGS = {
    k: v for k, v in DECK_DEFAULTS.items() if k != "disengagement_threshold"
}


@st.cache_data(show_spinner=False)
def deck_baseline_total() -> float:
    """Portfolio value at the deck's own default assumptions.

    Cached, so the simulator can show every moved slider as a delta against the
    deck without re-running the whole portfolio a second time on each rerun.
    """
    return float(portfolio(**DECK_PORTFOLIO_KWARGS)["addressed"])
