"""Risk radar — every cohort the engine scores, each row explainable on open."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import data_loader as dl
import risk_engine as re
import ui

ui.page_shell(
    "Risk radar",
    "Every cohort the engine scores, filterable and sortable. Open any row to see which "
    "signals fired, in the same terms the evidence slides use — never a bare number.",
    "Which groups to look at first, and exactly why each one is on the list.",
)

cohorts = re.cohort_table()
raw = dl.load_raw()
employees = raw["employees"]

# --------------------------------------------------------------- filter row
grain = st.segmented_control(
    "Grain",
    ["Department × entity", "Manager teams"],
    default="Department × entity",
    help=(
        "Manager teams roll a manager's direct reports into one row. The divergence flag "
        "is withheld at that grain and teams below eight reports are not shown."
    ),
)
# A segmented control can be cleared to None by clicking the active option.
grain = grain or "Department × entity"

view = pd.DataFrame()
empty_hint = "Clear one filter to widen the view."

if grain == "Department × entity":
    with ui.guard("The cohort filters"):
        f1, f2, f3, f4 = st.columns([1.4, 1.2, 1.2, 1.0], gap="small")
        depts = f1.multiselect("Department", sorted(cohorts["department"].dropna().unique()))
        ents = f2.multiselect("Entity", sorted(cohorts["legacy_entity_code"].dropna().unique()))
        tiers = f3.multiselect("Tier", [t for t in re.TIER_ORDER if t in set(cohorts["tier"])])
        levels = f4.multiselect("Role level", sorted(employees["role_level"].dropna().unique()))

        if levels:
            # Role level is an employee attribute, so it re-scores the cohorts rather
            # than filtering the existing rows — otherwise the tier on screen would
            # describe a population the filter has already excluded.
            view = re.cohort_table(("department", "legacy_entity_code", "role_level"))
            view = view[view["role_level"].isin(levels)]
        else:
            view = cohorts.copy()
        if depts:
            view = view[view["department"].isin(depts)]
        if ents:
            view = view[view["legacy_entity_code"].isin(ents)]
        if tiers:
            view = view[view["tier"].isin(tiers)]

        if levels:
            st.caption(
                "Filtering by role level re-scores each cohort *within* that level rather "
                "than subsetting rows already scored, so the tiers describe the population "
                "on screen. Cells get small fast at this grain — check the response counts "
                "before acting."
            )
    id_col, id_label = "cohort", "Cohort"
    unit = "cohorts"
else:
    with ui.guard("The team filters"):
        teams = re.team_table()
        f1, f2, f3 = st.columns([1.4, 1.2, 1.2], gap="small")
        tdepts = f1.multiselect(
            "Benchmark department", sorted(teams["benchmark_department"].dropna().unique())
        )
        ttiers = f2.multiselect("Tier", [t for t in re.TIER_ORDER if t in set(teams["tier"])])
        max_team = int(max(teams["headcount"].max(), re.MIN_TEAM_SIZE + 1)) if len(teams) else 40
        min_size = f3.slider(
            "Minimum team size",
            re.MIN_TEAM_SIZE,
            max_team,
            re.MIN_TEAM_SIZE,
            help=f"Teams below {re.MIN_TEAM_SIZE} reports are never shown, at any setting.",
        )

        view = teams.copy()
        if tdepts:
            view = view[view["benchmark_department"].isin(tdepts)]
        if ttiers:
            view = view[view["tier"].isin(ttiers)]
        view = view[view["headcount"] >= min_size]

        total_managers = employees["manager_id"].nunique()
        ui.assumption(
            f"{len(teams)} of {total_managers:,} managers have at least {re.MIN_TEAM_SIZE} "
            f"direct reports and are shown here, covering {teams['headcount'].sum():,} "
            f"employees. The median manager has two reports, so smaller teams are withheld "
            f"rather than displayed: a two-person 'team risk score' is individual "
            f"attribution wearing a team label. Sentiment for a team is benchmarked against "
            f"its modal department."
        )
    id_col, id_label = "manager_id", "Team"
    unit = "teams"
    empty_hint = f"Lower the minimum team size, or clear a filter. The floor of {re.MIN_TEAM_SIZE} is fixed."

# ------------------------------------------------------------------- table
ui.section(
    f"{len(view)} {unit} after filtering",
    "Sorted worst-first. Response rate and silence share are in percentage points; trust "
    "and purpose gaps are adjusted for the department's own mature level, so a department "
    "that scores low everywhere is not read as an entity problem.",
    tooltip=(
        "What this shows: each cohort's composite score and the raw readings behind it. "
        "What it does not show: individuals. Nothing below eight people is ever a row."
    ),
)

if view.empty:
    ui.empty_state(
        "No data for this filter combination",
        "Nothing on the radar matches every filter you have selected at once — for "
        "example, a department that has no cohort in the chosen entity, or no cell at the "
        "chosen tier.",
        empty_hint,
    )
else:
    with ui.guard("The radar table"):
        display_cols = {
            id_col: id_label,
            "headcount": "People",
            "tier": "Tier",
            "score": "Score",
            "trend": "Trend",
            "response_rate": "Response rate",
            "consecutive_misses": "Waves below floor",
            "trust_gap_adj": "Trust (dept-adj)",
            "purpose_gap_adj": "Purpose (dept-adj)",
            "nonresponse_share": "Silence share",
            "expected_excess_exits": "Excess 180d exits",
        }
        if grain.startswith("Department"):
            display_cols["n_flagged"] = "Divergence flagged"

        table = view[[c for c in display_cols if c in view.columns]].rename(columns=display_cols)
        # Streamlit's number format does not rescale a 0-1 proportion, so convert to
        # percentage points here rather than shipping a column that reads "0.6%".
        for col in ["Response rate", "Silence share"]:
            if col in table.columns:
                table[col] = table[col] * 100

        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Tier": st.column_config.TextColumn(
                    help="High = act now. Watch = keep under review. Insufficient data is "
                    "not the same as safe."
                ),
                "Response rate": st.column_config.NumberColumn(
                    format="%.1f%%", help="Most recent wave. 75% is the recommended floor."
                ),
                "Silence share": st.column_config.NumberColumn(
                    format="%.1f%%",
                    help="Share of survey observations left unanswered, among those with a "
                    "full 180-day follow-up window.",
                ),
                "Trust (dept-adj)": st.column_config.NumberColumn(
                    format="%.2f",
                    help="Leadership-trust score minus this department's own mature level. "
                    "Negative is worse.",
                ),
                "Purpose (dept-adj)": st.column_config.NumberColumn(format="%.2f"),
                "Excess 180d exits": st.column_config.NumberColumn(
                    format="%.1f",
                    help="Departures within 180 days implied by this cohort's silence, over "
                    "a responding cohort of the same size. An association, not a cause.",
                ),
                "Score": st.column_config.ProgressColumn(
                    min_value=0, max_value=8, format="%d",
                    help="Four signals, 0–2 points each.",
                ),
            },
        )
        ui.download_table(table, "novacorp_risk_radar.csv")

# -------------------------------------------------------------- why it fired
ui.section("Why a row fired", "Open any cohort to see all four signals and their evidence.")

if view.empty:
    st.caption("Nothing selected — adjust the filters above to open a row.")
else:
    with ui.guard("The row explainer"):
        options = view[id_col].astype(str).tolist()
        pick = st.selectbox(id_label, options=options, index=0)
        matches = view[view[id_col].astype(str) == pick]
        if matches.empty:
            ui.empty_state("That row is no longer in the table", "Pick another row.")
        else:
            rec = matches.iloc[0]
            st.html(
                f"<div style='margin:.3rem 0 .1rem;'>{ui.tier_chip(rec['tier'])}"
                f"<span style='margin-left:.6rem;font-weight:650;color:{ui.NAVY};'>{pick}</span>"
                f"<span style='color:{ui.INK_2};'> — {rec['headcount']:,} employees, "
                f"{rec['departures']} departures on file. </span>"
                f"{ui.trend_badge(rec['trend'])}</div>"
            )
            st.caption(rec["trend_detail"])
            ui.explain_signals(rec["breakdown"])

# ---------------------------------------------------- divergence cohort block
ui.section(
    "Potential–performance divergence cohort",
    "High-potential employees whose realised performance sits in the bottom band of their "
    "own role level — visible at least six months before departure.",
    tooltip=(
        "What this shows: how many people carry the flag and how often they leave. What it "
        "does not show: who they are. This section is cohort-level by design."
    ),
)

with ui.guard("The divergence cohort"):
    ref = re.divergence_reference()
    lift = ui.safe_div(ref["flagged_rate"], ref["baseline_rate"])

    d1, d2, d3 = st.columns(3, gap="medium")
    with d1:
        ui.stat_tile(
            "Flagged population",
            f"{ref['flagged_n']}",
            f"HiPo employees in the bottom {re.DIVERGENCE_PERCENTILE_CUT:.0%} of their role "
            f"level on performance measured at least {re.DIVERGENCE_LAG_DAYS} days before "
            f"the endpoint.",
            ui.BLUE,
            tooltip=(
                "What this shows: the size of the group Recommendation 2 is about. What it "
                "does not show: underperformance. Only 2 of the departures were formally "
                "performance-managed."
            ),
        )
    with d2:
        ui.stat_tile(
            "Their departure rate",
            f"{ref['flagged_rate']:.1%}",
            f"{ref['flagged_exits']} of {ref['flagged_n']} have departed.",
            ui.CORAL,
            delta=f"{lift:.1f}× the comparison baseline" if pd.notna(lift) else None,
            delta_color=ui.CORAL,
        )
    with d3:
        ui.stat_tile(
            "Comparison baseline",
            f"{ref['baseline_rate']:.1%}",
            f"The {ref['baseline_n']:,} non-HiPo employees sitting in the same bottom-40% "
            f"performance band. Same performance, no HiPo designation.",
            ui.TEAL,
            tooltip=(
                "What this shows: the cleanest available comparison — identical measured "
                "performance, different designation. What it does not show: that removing "
                "the designation would change anything."
            ),
        )

    st.markdown(
        "**This section is deliberately cohort-level only.** There is no per-employee list, "
        "no name column and no export of flagged individuals. Recommendation 2 routes this "
        "flag through the Talent Review Panel as a quarterly case review rather than to "
        "general manager access, precisely so it cannot become a de facto managed-exit "
        "list — and a dashboard that listed the people would undo that in one click."
    )

    ui.caveat(
        f"A small subgroup: {ref['flagged_n']} people and {ref['flagged_exits']} departures. "
        f"Only 2 of the {ref['flagged_exits']} were formally performance-managed, so this is "
        f"not performance-management attrition, and treating the flag as underperformance "
        f"would push out the people it exists to keep. The flag says who is at risk. It does "
        f"not say why, and the mechanism is unconfirmed."
    )

    pop = re.divergence_population()
    flagged = pop[pop["divergence_flag"]]
    by_cell = (
        flagged.groupby(["department", "legacy_entity_code"])
        .agg(flagged=("employee_id", "size"), departed=("attrited", "sum"))
        .reset_index()
        .rename(columns={"department": "Department", "legacy_entity_code": "Entity",
                         "flagged": "Flagged", "departed": "Departed"})
        .sort_values("Flagged", ascending=False)
    )
    by_cell = by_cell[by_cell["Flagged"] >= 3]
    st.markdown(
        "**Where the flagged cohort sits** — cells with fewer than three flagged employees "
        "are withheld, so no cell can identify a person."
    )
    if by_cell.empty:
        ui.empty_state(
            "No cell reaches the reporting threshold",
            "Every department × entity cell holds fewer than three flagged employees, so "
            "all of them are withheld.",
            "This is the suppression rule working, not missing data.",
        )
    else:
        st.dataframe(by_cell, hide_index=True, width="stretch")

    with st.expander(
        "The full divergence table — attrition by lagged performance band and HiPo status",
        icon=":material/analytics:",
    ):
        band = pd.cut(
            pop["rating_percentile_lagged"],
            [0, 0.2, 0.4, 0.6, 0.8, 1.0],
            labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"],
            include_lowest=True,
        )
        tbl = (
            pop.assign(band=band)
            .groupby(["band", "hipo_flag"], observed=True)
            .agg(employees=("employee_id", "size"), departed=("attrited", "sum"),
                 rate=("attrited", "mean"))
            .reset_index()
        )
        tbl["rate"] = tbl["rate"].map("{:.1%}".format)
        tbl = tbl.rename(
            columns={"band": "Lagged performance band", "hipo_flag": "HiPo",
                     "employees": "Employees", "departed": "Departed", "rate": "Departure rate"}
        )
        st.dataframe(tbl, hide_index=True, width="stretch")
        st.caption(
            f"Reproduces experiments.ipynb cell 209 on {ref['population']:,} employees with "
            f"usable lagged performance. Cell sizes are printed rather than hidden behind "
            f"percentages — the 0-20% HiPo band holds 23 people."
        )

ui.ethics_note()
ui.footer(dl.data_footer())
