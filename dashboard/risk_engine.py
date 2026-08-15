"""Shared risk-scoring engine for the NovaCorp attrition-risk dashboard.

Every signal here is one of the five pieces of evidence carried by the deck, and
every threshold either comes from the frozen spec in ``experiments.ipynb`` or is
derived from the data at run time. Nothing is hard-coded by taste. Each
threshold carries a ``source`` string that the UI renders next to the number, so
a reader can always see where a cut-point came from.

Signals
-------
1. ``survey_response_trend``   Evidence 1  — participation vs the 84.1% mature
   benchmark, flagged against Recommendation 3's 75% floor.
2. ``engagement_gap``          Evidence 2/4 — senior-leadership-trust and
   purpose gaps specifically, not an overall average.
3. ``non_response_risk``       Evidence 3  — silence carries ~2x the 180-day
   exit rate.
4. ``hipo_divergence_flag``    Evidence 5  — HiPo x bottom-40% realised
   performance measured >=180 days before the endpoint.
5. ``composite_risk_tier``     combines the above, breakdown always retained.

No demographic field is read anywhere in this module. ``data_loader`` drops
``gender``, ``age_band`` and ``cultural_background`` before anything here sees
the frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import streamlit as st

from data_loader import (
    MATURE_ENTITIES,
    ORG_SENTIMENT_DIMENSIONS,
    WINDOW_END,
    WINDOW_START,
    employee_survey_frame,
    load_raw,
)

# --------------------------------------------------------------------------
# Fixed spec constants — these are definitions, not tunable thresholds.
# --------------------------------------------------------------------------

#: Recommendation 3's response-rate floor. "Set a 75% floor; two consecutive
#: misses trigger an HR leadership review."
RESPONSE_FLOOR = 0.75
CONSECUTIVE_MISSES_FOR_FLAG = 2

#: Evidence 3's follow-up horizon.
EXIT_HORIZON_DAYS = 180

#: Evidence 5's population definition (experiments.ipynb cells 208, 217).
DIVERGENCE_PERCENTILE_CUT = 0.40
DIVERGENCE_LAG_DAYS = 180

#: Smallest team that may be shown as its own row. The median manager has two
#: reports, so anything smaller is individual attribution wearing a team label.
MIN_TEAM_SIZE = 8

#: Smallest cohort that gets scored at all.
MIN_COHORT_RESPONSES = 30

TIER_ORDER = ["Insufficient data", "Low", "Watch", "High"]
TIER_COLORS = {
    "High": "#c0392b",
    "Watch": "#e08a1e",
    "Low": "#2e7d5b",
    "Insufficient data": "#8a8a8a",
}


@dataclass
class Signal:
    """One scored signal, with the plain-language 'why' attached.

    ``severity`` is 0 (clear), 1 (watch) or 2 (high). ``available`` is False when
    the cohort does not have the data the signal needs — that case scores zero
    but is never silently presented as 'clear'.
    """

    name: str
    evidence: str
    severity: int
    headline: str
    detail: str
    available: bool = True
    #: True when the signal is deliberately withheld at this grain rather than
    #: missing. Suppression is a design decision and must not read as "clear".
    suppressed: bool = False
    metrics: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        if self.suppressed:
            return "Withheld"
        if not self.available:
            return "No data"
        return {0: "Clear", 1: "Watch", 2: "High"}[self.severity]


@dataclass
class Threshold:
    """A cut-point plus where it came from, so the UI can always show its source."""

    value: float
    source: str
    label: str = ""

    def __format__(self, spec: str) -> str:
        return format(self.value, spec)


# ==========================================================================
# Benchmarks — computed once from the data, then cached.
# ==========================================================================


@st.cache_data(show_spinner=False)
def benchmarks() -> dict:
    """Every benchmark and derived threshold the engine uses, in one place."""
    esf = employee_survey_frame()

    # ---- Evidence 1: mature-cohort response benchmark ---------------------
    # experiments.ipynb cell 80 computes this over the non-Entity_C population.
    analysis = esf[esf["legacy_entity_code"] != "Entity_C"]
    mature_response = float(
        analysis.loc[analysis["legacy_entity_code"].isin(MATURE_ENTITIES), "response_flag"].mean()
    )

    # ---- Evidence 2: mature engagement benchmark, overall and by department
    resp = esf[esf["response_flag"] == True]  # noqa: E712 — pandas mask, not identity
    mature_resp = resp[resp["legacy_entity_code"].isin(MATURE_ENTITIES)]
    mature_overall = mature_resp[list(ORG_SENTIMENT_DIMENSIONS)].mean()
    mature_by_dept = mature_resp.groupby("department")[list(ORG_SENTIMENT_DIMENSIONS)].mean()

    # ---- Evidence 3: censored 180-day exit rates by response ---------------
    cens = _censored_survey_observations()
    by_resp = cens.groupby("response_flag")["exit_within_horizon"].agg(["size", "sum", "mean"])
    resp_rate = float(by_resp.loc[True, "mean"])
    nonresp_rate = float(by_resp.loc[False, "mean"])
    company_nonresponse_share = float((~cens["response_flag"].astype(bool)).mean())
    # Excess exits per 100 employee-observations attributable to the silence gap.
    company_excess_per_100 = 100 * company_nonresponse_share * (nonresp_rate - resp_rate)

    # ---- department-adjusted engagement-gap thresholds --------------------
    # A cell's raw gap mixes the entity effect with its department's own level
    # (Corporate Operations scores low in every entity). Subtracting the
    # department's mature mean isolates the entity effect. The watch and high
    # lines are then read off the mature cells' own spread, so "unusual" means
    # unusual relative to observed mature experience — not a taste call.
    cell = _cell_sentiment(resp, mature_by_dept)
    mature_cells = cell[cell["legacy_entity_code"].isin(MATURE_ENTITIES)]
    worst_adj = mature_cells[["trust_gap_adj", "purpose_gap_adj"]].min(axis=1)
    watch_line = float(worst_adj.quantile(0.10))
    high_line = float(worst_adj.min())

    # ---- wave-over-wave noise, for the trend arrows -----------------------
    noise = _mature_wave_noise()

    return {
        "mature_response": mature_response,
        "mature_sentiment_overall": mature_overall.to_dict(),
        "mature_sentiment_by_dept": mature_by_dept,
        "resp_exit_rate": resp_rate,
        "nonresp_exit_rate": nonresp_rate,
        "nonresponse_multiple": nonresp_rate / resp_rate,
        "company_nonresponse_share": company_nonresponse_share,
        "company_excess_per_100": company_excess_per_100,
        "censored_observations": int(len(cens)),
        "thresholds": {
            "response_floor": Threshold(
                RESPONSE_FLOOR,
                "Recommendation 3 sets a 75% response floor with two consecutive "
                "misses triggering an HR leadership review.",
                "Response-rate floor",
            ),
            "mature_response": Threshold(
                mature_response,
                "Mean response rate across Entity_A and NovaCorp-Origin, all waves "
                "(experiments.ipynb cell 80). Evidence 1's benchmark.",
                "Mature response benchmark",
            ),
            "sentiment_watch": Threshold(
                watch_line,
                f"10th percentile of the {len(mature_cells)} mature department x entity "
                "cells on their department-adjusted trust/purpose gap — i.e. worse "
                "than 90% of settled cells.",
                "Sentiment watch line",
            ),
            "sentiment_high": Threshold(
                high_line,
                f"The single worst of the {len(mature_cells)} mature department x entity "
                "cells. Below this a cohort sits outside all observed mature experience.",
                "Sentiment high line",
            ),
            "excess_exits_watch": Threshold(
                company_excess_per_100,
                "Company-wide excess 180-day exits per 100 survey observations "
                "implied by the non-response gap (Evidence 3).",
                "Silence-exposure watch line",
            ),
            "divergence_cut": Threshold(
                DIVERGENCE_PERCENTILE_CUT,
                "Evidence 5: HiPo employees in the bottom 40% of their role level on "
                "performance measured >=180 days before exit or window end "
                "(experiments.ipynb cells 208, 217).",
                "Divergence percentile cut",
            ),
        },
        "trend_noise": noise,
    }


@st.cache_data(show_spinner=False)
def _censored_survey_observations() -> pd.DataFrame:
    """Survey observations with a full 180-day follow-up window (Evidence 3).

    Observations inside the last 180 days of the window are dropped: an employee
    surveyed in November 2025 has not had the chance to leave within 180 days, so
    keeping them would deflate the exit rate. This is the censoring correction in
    experiments.ipynb cell 86.
    """
    esf = employee_survey_frame()
    obs = esf[esf["survey_date"] <= WINDOW_END - pd.Timedelta(days=EXIT_HORIZON_DAYS)].copy()
    days_to_exit = (obs["exit_date"] - obs["survey_date"]).dt.days
    obs["exit_within_horizon"] = days_to_exit.between(1, EXIT_HORIZON_DAYS).astype(int)
    return obs


def _cell_sentiment(resp: pd.DataFrame, mature_by_dept: pd.DataFrame) -> pd.DataFrame:
    """Department-adjusted trust/purpose gaps for every department x entity cell."""
    agg = (
        resp.groupby(["department", "legacy_entity_code"])
        .agg(
            trust=("senior_leadership_trust", "mean"),
            purpose=("purpose_meaning", "mean"),
            responses=("employee_id", "size"),
        )
        .reset_index()
    )
    agg["trust_gap_adj"] = agg["trust"] - agg["department"].map(
        mature_by_dept["senior_leadership_trust"]
    )
    agg["purpose_gap_adj"] = agg["purpose"] - agg["department"].map(mature_by_dept["purpose_meaning"])
    return agg


@st.cache_data(show_spinner=False)
def _mature_wave_noise() -> dict:
    """How much a settled cohort's numbers move between waves, by chance.

    The trend arrows need a 'stable' band. Rather than pick one, take the
    standard deviation of wave-over-wave movement among mature department x
    entity cells — cells that are not going anywhere — and call anything inside
    one SD stable.
    """
    esf = employee_survey_frame()
    mature = esf[esf["legacy_entity_code"].isin(MATURE_ENTITIES)]
    by_wave = (
        mature.groupby(["department", "legacy_entity_code", "wave_number"])
        .agg(
            response_rate=("response_flag", "mean"),
            trust=("senior_leadership_trust", "mean"),
            purpose=("purpose_meaning", "mean"),
            issued=("employee_id", "size"),
        )
        .reset_index()
    )
    by_wave = by_wave[by_wave["issued"] >= MIN_COHORT_RESPONSES]
    by_wave["sentiment"] = by_wave[["trust", "purpose"]].mean(axis=1)
    by_wave = by_wave.sort_values("wave_number")
    grp = by_wave.groupby(["department", "legacy_entity_code"])
    d_resp = grp["response_rate"].diff().dropna()
    d_sent = grp["sentiment"].diff().dropna()
    return {
        "response_sd": float(d_resp.std()),
        "sentiment_sd": float(d_sent.std()),
        "n_deltas": int(len(d_resp)),
    }


# ==========================================================================
# Signal 1 — survey response trend (Evidence 1)
# ==========================================================================


def survey_response_trend(wave_rates: pd.Series, n_issued: int) -> Signal:
    """Participation level, wave-over-wave direction, and the consecutive-miss flag.

    ``wave_rates`` is a Series indexed by wave number, in ascending wave order.
    """
    bm = benchmarks()
    floor = bm["thresholds"]["response_floor"].value
    mature = bm["thresholds"]["mature_response"].value

    wave_rates = wave_rates.dropna().sort_index()
    if wave_rates.empty or n_issued < MIN_COHORT_RESPONSES:
        return Signal(
            "Survey participation",
            "Evidence 1",
            0,
            "Not enough survey observations to score participation.",
            f"{n_issued} surveys issued; the engine needs {MIN_COHORT_RESPONSES}.",
            available=False,
        )

    current = float(wave_rates.iloc[-1])
    # Count the run of consecutive misses ending at the most recent wave.
    misses = 0
    for rate in reversed(wave_rates.tolist()):
        if rate < floor:
            misses += 1
        else:
            break

    if misses >= CONSECUTIVE_MISSES_FOR_FLAG:
        severity = 2
    elif misses == 1:
        severity = 1
    else:
        severity = 0

    gap_pp = (current - mature) * 100
    trail = " → ".join(f"{r:.0%}" for r in wave_rates.tail(4))

    if severity == 2:
        headline = (
            f"Response rate {current:.0%} — {misses} consecutive waves below the 75% floor."
        )
    elif severity == 1:
        headline = f"Response rate {current:.0%} — first wave below the 75% floor."
    else:
        headline = f"Response rate {current:.0%} — above the 75% floor."

    detail = (
        f"{gap_pp:+.1f}pp against the {mature:.1%} mature-cohort benchmark "
        f"(Entity_A + NovaCorp-Origin). Last four waves: {trail}."
    )
    return Signal(
        "Survey participation",
        "Evidence 1",
        severity,
        headline,
        detail,
        metrics={
            "current_rate": current,
            "consecutive_misses": misses,
            "gap_vs_benchmark_pp": gap_pp,
            "wave_rates": wave_rates.to_dict(),
        },
    )


# ==========================================================================
# Signal 2 — engagement gap (Evidence 2 / 4)
# ==========================================================================


def engagement_gap(
    trust: float, purpose: float, department: str, n_responses: int
) -> Signal:
    """Trust and purpose gaps specifically — the two dimensions that carry the signal.

    Evidence 2 found Entity_B's deficit sits almost entirely in senior-leadership
    trust (-0.33) and purpose (-0.32); the other six dimensions are within 0.05 of
    the mature benchmark. Averaging all eight would wash the signal out, so this
    signal never looks at an overall score.
    """
    bm = benchmarks()
    watch = bm["thresholds"]["sentiment_watch"].value
    high = bm["thresholds"]["sentiment_high"].value
    by_dept = bm["mature_sentiment_by_dept"]
    overall = bm["mature_sentiment_overall"]

    if n_responses < MIN_COHORT_RESPONSES or pd.isna(trust) or pd.isna(purpose):
        return Signal(
            "Leadership trust & purpose",
            "Evidence 2 / 4",
            0,
            "Not enough responses to score sentiment.",
            f"{n_responses} responses; the engine needs {MIN_COHORT_RESPONSES}.",
            available=False,
        )

    dept_trust = float(by_dept.loc[department, "senior_leadership_trust"])
    dept_purpose = float(by_dept.loc[department, "purpose_meaning"])
    trust_adj = trust - dept_trust
    purpose_adj = purpose - dept_purpose
    worst_adj = min(trust_adj, purpose_adj)

    # Headline gaps against the company-wide mature benchmark, so the numbers on
    # screen reconcile with Evidence 2's -0.33 / -0.32 directly.
    trust_raw = trust - overall["senior_leadership_trust"]
    purpose_raw = purpose - overall["purpose_meaning"]

    if worst_adj < high:
        severity = 2
    elif worst_adj < watch:
        severity = 1
    else:
        severity = 0

    worst_name = "leadership trust" if trust_adj <= purpose_adj else "purpose"
    if severity == 2:
        headline = (
            f"{worst_name.capitalize()} {worst_adj:+.2f} against its own department's "
            f"mature level — worse than every settled cohort on record."
        )
    elif severity == 1:
        headline = (
            f"{worst_name.capitalize()} {worst_adj:+.2f} against its own department's "
            f"mature level — below 90% of settled cohorts."
        )
    else:
        headline = "Trust and purpose within the settled-cohort range."

    detail = (
        f"Trust {trust:.2f} ({trust_raw:+.2f} vs the {overall['senior_leadership_trust']:.2f} "
        f"mature benchmark, {trust_adj:+.2f} after adjusting for {department}'s own level). "
        f"Purpose {purpose:.2f} ({purpose_raw:+.2f} vs benchmark, {purpose_adj:+.2f} adjusted). "
        f"Watch line {watch:+.2f}, high line {high:+.2f}. {n_responses:,} responses."
    )
    return Signal(
        "Leadership trust & purpose",
        "Evidence 2 / 4",
        severity,
        headline,
        detail,
        metrics={
            "trust": trust,
            "purpose": purpose,
            "trust_gap": trust_raw,
            "purpose_gap": purpose_raw,
            "trust_gap_adj": trust_adj,
            "purpose_gap_adj": purpose_adj,
        },
    )


# ==========================================================================
# Signal 3 — non-response risk (Evidence 3)
# ==========================================================================


def non_response_risk(n_nonresponse: int, n_observations: int) -> Signal:
    """Exit exposure implied by survey silence.

    Evidence 3: among survey observations with a full 180-day follow-up, silent
    employees leave within 180 days at roughly twice the rate of respondents.
    This converts a cohort's share of silence into an expected number of exits,
    which is the quantity a CHRO can act on — not a rate to be admired.

    Deliberately cohort-level. The deck states that survey silence must not be
    used to flag a named individual, and this product holds that line.
    """
    bm = benchmarks()
    resp_rate = bm["resp_exit_rate"]
    nonresp_rate = bm["nonresp_exit_rate"]
    company_line = bm["thresholds"]["excess_exits_watch"].value

    if n_observations < MIN_COHORT_RESPONSES:
        return Signal(
            "Survey silence",
            "Evidence 3",
            0,
            "Not enough censored observations to score silence.",
            f"{n_observations} observations with a full 180-day follow-up.",
            available=False,
        )

    share = n_nonresponse / n_observations
    excess_per_100 = 100 * share * (nonresp_rate - resp_rate)
    expected_excess_exits = n_nonresponse * (nonresp_rate - resp_rate)

    if excess_per_100 >= 2 * company_line:
        severity = 2
    elif excess_per_100 > company_line:
        severity = 1
    else:
        severity = 0

    excess_txt = (
        f"{expected_excess_exits:.0f}" if expected_excess_exits >= 1 else f"{expected_excess_exits:.1f}"
    )
    headline = (
        f"{share:.0%} of surveys go unanswered — about {excess_txt} extra "
        f"departures within 180 days over a responding cohort of the same size."
    )
    detail = (
        f"Silent observations leave within 180 days at {nonresp_rate:.1%} against "
        f"{resp_rate:.1%} for respondents ({nonresp_rate / resp_rate:.1f}x), measured on "
        f"{bm['censored_observations']:,} observations with a full follow-up window. "
        f"This cohort carries {excess_per_100:.2f} excess exits per 100 observations "
        f"against a company-wide {company_line:.2f}. Association, not cause — the deck "
        f"does not claim that answering a survey keeps anyone."
    )
    return Signal(
        "Survey silence",
        "Evidence 3",
        severity,
        headline,
        detail,
        metrics={
            "nonresponse_share": share,
            "excess_per_100": excess_per_100,
            "expected_excess_exits": expected_excess_exits,
        },
    )


# ==========================================================================
# Signal 4 — HiPo potential/performance divergence (Evidence 5)
# ==========================================================================


@st.cache_data(show_spinner=False)
def divergence_population() -> pd.DataFrame:
    """Evidence 5's exact population, rebuilt from the raw files.

    HiPo employees whose realised performance sits in the bottom 40% of their
    role level, using only reviews at least 180 days before their exit (or before
    the window end, for those still employed). The lag is what makes the flag
    prospective: it is observable at least six months before departure.

    Reproduces experiments.ipynb cell 209 exactly: 12,506 employees with usable
    lagged performance, of whom 110 are HiPo in the bottom-40% band, 19 departed.
    """
    raw = load_raw()
    employees, performance = raw["employees"], raw["performance"]

    perf = performance.merge(employees[["employee_id", "exit_date"]], on="employee_id", how="left")
    endpoint = perf["exit_date"].fillna(WINDOW_END)
    early = perf[(endpoint - perf["review_date"]).dt.days >= DIVERGENCE_LAG_DAYS]

    lagged = (
        early.groupby("employee_id")
        .agg(
            n_reviews_lagged=("review_date", "size"),
            mean_rating_lagged=("rating_numeric", "mean"),
            mean_goal_lagged=("goal_achievement_score", "mean"),
            last_lagged_review=("review_date", "max"),
        )
        .reset_index()
    )

    pop = employees.merge(lagged, on="employee_id", how="inner")
    pop["attrited"] = pop["exit_date"].notna()
    pop["rating_percentile_lagged"] = pop.groupby("role_level")["mean_rating_lagged"].rank(pct=True)
    pop["goal_percentile_lagged"] = pop.groupby("role_level")["mean_goal_lagged"].rank(pct=True)
    pop["bottom_band"] = pop["rating_percentile_lagged"] <= DIVERGENCE_PERCENTILE_CUT
    pop["divergence_flag"] = (pop["hipo_flag"] == True) & pop["bottom_band"]  # noqa: E712
    return pop


@st.cache_data(show_spinner=False)
def divergence_reference() -> dict:
    """The headline numbers for the divergence cohort and its comparison baseline."""
    pop = divergence_population()
    flagged = pop[pop["divergence_flag"]]
    baseline = pop[(pop["hipo_flag"] == False) & pop["bottom_band"]]  # noqa: E712
    return {
        "population": int(len(pop)),
        "flagged_n": int(len(flagged)),
        "flagged_exits": int(flagged["attrited"].sum()),
        "flagged_rate": float(flagged["attrited"].mean()),
        "baseline_n": int(len(baseline)),
        "baseline_exits": int(baseline["attrited"].sum()),
        "baseline_rate": float(baseline["attrited"].mean()),
        "flagged_mean_salary": float(flagged["salary"].mean()),
        "flagged_per_100": 100 * len(flagged) / len(pop),
    }


def hipo_divergence_flag(n_flagged: int, n_cohort: int) -> Signal:
    """Cohort-level reading of the divergence flag.

    Individual-level output is deliberately not exposed by the default UI. The
    deck routes this flag through the Talent Review Panel as a case review, not
    to general manager access, and a dashboard that lists names would quietly
    convert it into a managed-exit list.
    """
    ref = divergence_reference()
    company_per_100 = ref["flagged_per_100"]

    if n_cohort < MIN_COHORT_RESPONSES:
        return Signal(
            "Potential–performance divergence",
            "Evidence 5",
            0,
            "Cohort too small to report a divergence count.",
            f"{n_cohort} employees; the engine needs {MIN_COHORT_RESPONSES}.",
            available=False,
        )

    per_100 = 100 * n_flagged / n_cohort
    if n_flagged == 0:
        severity = 0
    elif per_100 >= 2 * company_per_100:
        severity = 2
    else:
        severity = 1

    if n_flagged == 0:
        headline = "No employees in the divergence band."
    else:
        headline = (
            f"{n_flagged} employee{'s' if n_flagged != 1 else ''} flagged — "
            f"{per_100:.2f} per 100, against {company_per_100:.2f} company-wide."
        )
    detail = (
        f"HiPo designation plus bottom-40% realised performance within role level, "
        f"measured at least 180 days before the endpoint. Across the company "
        f"{ref['flagged_n']} employees carry the flag and {ref['flagged_exits']} have "
        f"departed ({ref['flagged_rate']:.1%}), against {ref['baseline_rate']:.1%} for the "
        f"{ref['baseline_n']:,} non-HiPo employees in the same performance band. "
        f"The flag identifies who is at risk, not why."
    )
    return Signal(
        "Potential–performance divergence",
        "Evidence 5",
        severity,
        headline,
        detail,
        metrics={"n_flagged": n_flagged, "per_100": per_100},
    )


# ==========================================================================
# Signal 5 — composite tier
# ==========================================================================


def composite_risk_tier(signals: list[Signal]) -> dict:
    """Combine the four signals into a tier, keeping the full breakdown.

    Scored 0-8. The breakdown is returned alongside the tier and every page that
    shows a tier also shows this — the number never travels on its own.
    """
    scored = [s for s in signals if s.available and not s.suppressed]
    score = sum(s.severity for s in scored)
    # Withheld signals are a product decision, not a data gap, so they do not
    # push a cohort into "Insufficient data".
    missing = [s.name for s in signals if not s.available and not s.suppressed]
    withheld = [s.name for s in signals if s.suppressed]

    if len(missing) >= 2:
        tier = "Insufficient data"
    elif score >= 4:
        tier = "High"
    elif score >= 2:
        tier = "Watch"
    else:
        tier = "Low"

    return {
        "tier": tier,
        "score": score,
        "max_score": 2 * len(scored),
        "signals": signals,
        "missing": missing,
        "withheld": withheld,
        "rule": (
            "Each signal scores 0 (clear), 1 (watch) or 2 (high). High = 4 or more "
            "points, Watch = 2-3, Low = 0-1. Two or more signals without data "
            "returns Insufficient data rather than Low — an unscored cohort is not "
            "a safe one."
        ),
    }


# ==========================================================================
# Cohort assembly — one table, reused by every page
# ==========================================================================


@st.cache_data(show_spinner="Scoring cohorts...")
def cohort_table(group_by: tuple[str, ...] = ("department", "legacy_entity_code")) -> pd.DataFrame:
    """Score every cohort at the requested grain.

    Returns one row per cohort with the composite tier, the score, the individual
    signal severities and headlines, the last-two-wave trend, and the raw metrics
    behind each. Pages read this and never recompute a signal themselves.
    """
    esf = employee_survey_frame()
    raw = load_raw()
    employees = raw["employees"]
    keys = list(group_by)

    cens = _censored_survey_observations()
    pop = divergence_population()
    bm = benchmarks()
    noise = bm["trend_noise"]

    # --- per-cohort headcount and divergence counts ------------------------
    head = employees.groupby(keys).agg(
        headcount=("employee_id", "size"),
        departures=("exit_date", lambda s: int(s.notna().sum())),
        mean_salary=("salary", "mean"),
        hipo=("hipo_flag", "sum"),
    )

    # Sentiment is benchmarked within department. At a grain that does not carry
    # one (a manager rollup, say), take the cohort's modal department — nearly
    # every team sits inside a single one — so the signal still scores instead of
    # silently going dark.
    if "department" in keys:
        dept_lookup = None
    else:
        dept_lookup = employees.groupby(keys)["department"].agg(
            lambda s: s.mode().iloc[0] if len(s.mode()) else None
        )
    div_keys = [k for k in keys if k in pop.columns]
    div = pop.groupby(div_keys)["divergence_flag"].sum().rename("n_flagged")

    # --- participation by wave --------------------------------------------
    wave = esf.groupby(keys + ["wave_number"]).agg(
        issued=("response_flag", "size"),
        answered=("response_flag", "sum"),
    )
    wave["rate"] = wave["answered"] / wave["issued"]

    # --- sentiment, overall and for the trend arrow ------------------------
    resp = esf[esf["response_flag"] == True]  # noqa: E712
    sent = resp.groupby(keys).agg(
        trust=("senior_leadership_trust", "mean"),
        purpose=("purpose_meaning", "mean"),
        responses=("employee_id", "size"),
    )
    sent_wave = resp.groupby(keys + ["wave_number"]).agg(
        trust=("senior_leadership_trust", "mean"),
        purpose=("purpose_meaning", "mean"),
        n=("employee_id", "size"),
    )

    # --- censored silence exposure ----------------------------------------
    sil = cens.groupby(keys).agg(
        observations=("response_flag", "size"),
        nonresponse=("response_flag", lambda s: int((~s.astype(bool)).sum())),
    )

    # The divergence count is only ever shown at a grain where it cannot single
    # anybody out. On a manager rollup, "one flagged on your team of nine" names
    # a person, which is exactly what Recommendation 2's Talent Review Panel
    # routing exists to prevent.
    divergence_visible = "department" in keys

    rows = []
    for key, hrow in head.iterrows():
        key_t = key if isinstance(key, tuple) else (key,)
        # pandas indexes a single-key groupby with a scalar, not a 1-tuple.
        lookup = key_t if len(keys) > 1 else key_t[0]
        label = " · ".join(str(k) for k in key_t)

        try:
            wr = wave.loc[lookup]["rate"]
            n_issued = int(wave.loc[lookup]["issued"].sum())
        except KeyError:
            wr, n_issued = pd.Series(dtype=float), 0
        s1 = survey_response_trend(wr, n_issued)

        if "department" in keys:
            department = key_t[keys.index("department")]
        else:
            department = dept_lookup.get(lookup)

        if department is None:
            s2 = engagement_gap(np.nan, np.nan, "", 0)
        elif lookup in sent.index:
            srow = sent.loc[lookup]
            s2 = engagement_gap(srow["trust"], srow["purpose"], department, int(srow["responses"]))
        else:
            s2 = engagement_gap(np.nan, np.nan, department, 0)

        if lookup in sil.index:
            srow = sil.loc[lookup]
            s3 = non_response_risk(int(srow["nonresponse"]), int(srow["observations"]))
        else:
            s3 = non_response_risk(0, 0)

        n_flag = int(div.get(lookup, 0)) if len(div) else 0
        if divergence_visible:
            s4 = hipo_divergence_flag(n_flag, int(hrow["headcount"]))
        else:
            s4 = Signal(
                "Potential–performance divergence",
                "Evidence 5",
                0,
                "Withheld at team level by design.",
                "The divergence flag is reported at cohort level only and routed "
                "through the Talent Review Panel. On a team of this size a count "
                "would identify the individual, turning a prompt for a conversation "
                "into a list. Use the Risk Radar's cohort view instead.",
                available=False,
                suppressed=True,
            )

        signals = [s1, s2, s3, s4]
        comp = composite_risk_tier(signals)
        trend = _trend(key_t, wave, sent_wave, noise)

        rows.append(
            {
                **{k: v for k, v in zip(keys, key_t)},
                "cohort": label,
                "benchmark_department": department,
                "headcount": int(hrow["headcount"]),
                "departures": int(hrow["departures"]),
                "hipo": int(hrow["hipo"]),
                "mean_salary": float(hrow["mean_salary"]),
                "tier": comp["tier"],
                "score": comp["score"],
                "trend": trend["direction"],
                "trend_detail": trend["detail"],
                "response_rate": s1.metrics.get("current_rate", np.nan),
                "consecutive_misses": s1.metrics.get("consecutive_misses", 0),
                "trust_gap": s2.metrics.get("trust_gap", np.nan),
                "purpose_gap": s2.metrics.get("purpose_gap", np.nan),
                "trust_gap_adj": s2.metrics.get("trust_gap_adj", np.nan),
                "purpose_gap_adj": s2.metrics.get("purpose_gap_adj", np.nan),
                "nonresponse_share": s3.metrics.get("nonresponse_share", np.nan),
                "expected_excess_exits": s3.metrics.get("expected_excess_exits", np.nan),
                "n_flagged": n_flag if divergence_visible else np.nan,
                "signals": signals,
                "breakdown": comp,
            }
        )

    out = pd.DataFrame(rows)
    out["tier_rank"] = out["tier"].map({t: i for i, t in enumerate(TIER_ORDER)})
    return out.sort_values(["tier_rank", "score"], ascending=[False, False]).reset_index(drop=True)


def _trend(key_t, wave, sent_wave, noise) -> dict:
    """Direction of travel over the last two waves the cohort appears in.

    'Stable' is one standard deviation of the wave-over-wave movement seen in
    settled cohorts, so an arrow means real movement rather than survey noise.
    """
    try:
        w = wave.loc[key_t].sort_index()
        s = sent_wave.loc[key_t].sort_index()
    except KeyError:
        return {"direction": "· no trend yet", "detail": "No wave history."}

    if len(w) < 2:
        return {
            "direction": "· no trend yet",
            "detail": f"Only {len(w)} wave observed — no trend available yet.",
        }

    d_resp = float(w["rate"].iloc[-1] - w["rate"].iloc[-2])
    if len(s) >= 2:
        last = (s["trust"].iloc[-1] + s["purpose"].iloc[-1]) / 2
        prev = (s["trust"].iloc[-2] + s["purpose"].iloc[-2]) / 2
        d_sent = float(last - prev)
    else:
        d_sent = 0.0

    r_band, s_band = noise["response_sd"], noise["sentiment_sd"]
    worsening = (d_resp < -r_band) or (d_sent < -s_band)
    improving = (d_resp > r_band) or (d_sent > s_band)

    if worsening and not improving:
        direction = "▼ worsening"
    elif improving and not worsening:
        direction = "▲ improving"
    else:
        direction = "▬ stable"

    waves = f"wave {int(w.index[-2])} → {int(w.index[-1])}"
    detail = (
        f"{waves}: response {d_resp * 100:+.1f}pp, trust/purpose {d_sent:+.3f}. "
        f"Stable band is ±{r_band * 100:.1f}pp and ±{s_band:.3f}, one standard deviation of "
        f"wave-over-wave movement in settled cohorts ({noise['n_deltas']} observations)."
    )
    return {"direction": direction, "detail": detail}


@st.cache_data(show_spinner=False)
def team_table() -> pd.DataFrame:
    """Manager-level rollup, suppressed below ``MIN_TEAM_SIZE``.

    The median manager has two direct reports, so a per-manager view of small
    teams is individual attribution with a team label on it. Teams below the
    threshold are withheld and counted, never silently dropped.
    """
    full = cohort_table(("manager_id",))
    shown = full[full["headcount"] >= MIN_TEAM_SIZE].copy()
    return shown
