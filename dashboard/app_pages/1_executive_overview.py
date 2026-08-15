"""Overview — what the exposure is, and which cells carry the risk."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import cost_model as cm
import data_loader as dl
import risk_engine as re
import ui

ui.page_shell(
    "Overview",
    "NovaCorp's people cost is not one attrition problem. Four buckets, three of them "
    "additive — and a department × entity grid showing where the risk is concentrated "
    "today and which way each cell is moving.",
    "The size of the problem, how much of it the three recommendations reach, and the "
    "handful of cells the rest of this dashboard is about.",
)

exposure = cm.exposure_summary()
plan = cm.portfolio(**{k: v for k, v in cm.DECK_DEFAULTS.items() if k != "disengagement_threshold"})

# ------------------------------------------------------------- headline row
with ui.guard("The exposure headline"):
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        ui.stat_tile(
            "Total annual exposure",
            ui.money(exposure["additive_total"]),
            f"Regrettable attrition {ui.money(exposure['regrettable']['total'])} + "
            f"disengagement {ui.money(exposure['disengagement']['total'])} + hiring "
            f"premium {ui.money(exposure['hiring']['total'])}.",
            ui.NAVY,
            tooltip=(
                "What this shows: the three cost buckets that can be added together, each "
                "rebuilt from the raw CSVs. What it does not show: the FAR / Risk & "
                "Compliance bucket, which overlaps regrettable attrition and so sits "
                "beside this figure rather than inside it."
            ),
        )
    with c2:
        ui.stat_tile(
            "Reachable by the three recommendations",
            ui.money(plan["addressed"]),
            f"Entity_C containment {ui.money(plan['rec1']['total'])} · divergence flag "
            f"{ui.money(plan['rec2']['total'])} · agency cap {ui.money(plan['rec3']['total'])}.",
            ui.TEAL,
            delta=f"{ui.safe_div(plan['addressed'], exposure['additive_total']):.0%} of the total",
            delta_color=ui.TEAL,
            tooltip=(
                "What this shows: the value of the three recommendations at the deck's own "
                "default assumptions. What it does not show: certainty — two of the three "
                "rest on assumptions you can move yourself on the Simulator page."
            ),
        )
    with c3:
        share = ui.safe_div(plan["unaddressed"], exposure["additive_total"])
        ui.stat_tile(
            "Not reachable",
            ui.money(plan["unaddressed"]),
            "Mostly regrettable attrition that has already happened — no forward "
            "intervention recovers it — plus disengagement outside Entity_C.",
            ui.GREY,
            delta=f"{share:.0%} of the total" if pd.notna(share) else None,
            tooltip=(
                "What this shows: exposure the three recommendations do not touch. What it "
                "does not show: a failure of the recommendations. Money already spent on "
                "departures that have happened cannot be recovered by anything."
            ),
        )

st.caption(
    ui.md(
        "Finance's own three ranges are $22–25M, $12–15M and $4–6M, whose midpoint is the "
        "~$42M quoted internally. These figures are an independent reconstruction, not a "
        "validation of Finance's — and the regrettable bucket lands above their range."
    )
)

# ------------------------------------------------------------ bucket detail
with st.expander("Where each bucket comes from", icon=":material/receipt_long:"):
    with ui.guard("The bucket breakdown"):
        names = [
            ("regrettable", "Regrettable attrition"),
            ("disengagement", "Disengagement"),
            ("hiring", "Hiring inefficiency"),
            ("far", "FAR / Risk & Compliance"),
        ]
        finance_key = {
            "regrettable": "Regrettable attrition",
            "disengagement": "Disengagement",
            "hiring": "Hiring inefficiency",
        }
        rows = []
        for key, name in names:
            b = exposure[key]
            lo_hi = exposure["finance_ranges"].get(finance_key.get(key, ""))
            rows.append(
                {
                    "Bucket": name,
                    "This app": ui.money(b["total"]),
                    "Finance's range": (
                        f"{ui.money(lo_hi[0], 0)}–{ui.money(lo_hi[1], 0)}" if lo_hi else "not quoted"
                    ),
                    "Evidence": b["tier"],
                    "How it is calculated": b["formula"],
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Evidence": st.column_config.TextColumn(
                    help="Strong = measured from recorded fields. Model = measured counts "
                    "times an assumed multiplier. Moderate = a fitted counterfactual."
                )
            },
        )
        for key, name in names:
            st.markdown(ui.md(f"**{name}.** {exposure[key]['caveat']}"))

# ------------------------------------------------------- department × entity
ui.section(
    "Where the risk sits",
    "Each cell carries its composite tier and its direction of travel over the last two "
    "waves. Colour is never the only channel — the tier is written out, and the arrow is "
    "computed from movement rather than from the current level.",
    tooltip=(
        "What this shows: every department × entity cell, scored on the same four signals. "
        "What it does not show: causation. A High cell is a cell where several signals are "
        "firing at once, not a proven cause of departure."
    ),
)

with ui.guard("The risk grid"):
    cohorts = re.cohort_table()
    bm = re.benchmarks()

    departments = sorted(cohorts["department"].dropna().unique())
    entity_order = ["NovaCorp-Origin", "Entity_A", "Entity_B", "Entity_C"]
    present = set(cohorts["legacy_entity_code"].dropna())
    entities = [e for e in entity_order if e in present] + sorted(present - set(entity_order))

    if not departments or not entities:
        ui.empty_state(
            "The grid could not be drawn",
            "No department × entity cells were returned by the scoring engine.",
            "Check the data-health panel in the sidebar.",
        )
    else:
        lookup = {(r["department"], r["legacy_entity_code"]): r for _, r in cohorts.iterrows()}

        widths = [2.0] + [1.25] * len(entities)
        header = st.columns(widths, gap="small")
        header[0].html(
            f"<div style='font-size:.7rem;letter-spacing:.09em;text-transform:uppercase;"
            f"color:{ui.GREY};padding-top:.55rem;'>Department</div>"
        )
        for col, ent in zip(header[1:], entities):
            col.html(
                f"<div style='font-size:.7rem;letter-spacing:.09em;text-transform:uppercase;"
                f"color:{ui.ENTITY_COLOR.get(ent, ui.GREY)};padding-top:.55rem;"
                f"font-weight:650;'>{ent}</div>"
            )

        for dept in departments:
            row = st.columns(widths, gap="small")
            row[0].html(
                f"<div style='font-size:.88rem;color:{ui.INK};padding-top:.8rem;"
                f"font-weight:550;'>{dept}</div>"
            )
            for col, ent in zip(row[1:], entities):
                rec = lookup.get((dept, ent))
                if rec is None:
                    col.html(
                        f"<div style='background:{ui.LIGHT};border-radius:6px;padding:.55rem;"
                        f"text-align:center;color:{ui.GREY};font-size:.8rem;'>not present</div>"
                    )
                    continue
                tier = rec["tier"]
                col.html(
                    f"<div class='nc-cell' style='background:{ui.TIER_FILL[tier]};"
                    f"--nc-edge:{ui.TIER_EDGE[tier]};'>"
                    f"<div style='font-size:.85rem;font-weight:650;color:{ui.TIER_INK[tier]};'>"
                    f"{ui.TIER_ICON[tier]} {tier}</div>"
                    f"<div style='font-size:.74rem;'>{ui.trend_badge(rec['trend'])}</div>"
                    f"<div style='font-size:.71rem;color:{ui.GREY};'>"
                    f"{rec['headcount']:,} people · {rec['score']} pts</div></div>"
                )

        st.html("<div style='height:.6rem;'></div>")
        ui.tier_legend()

        noise = bm["trend_noise"]
        ui.assumption(
            f"An arrow means movement larger than one standard deviation of the wave-over-wave "
            f"movement seen in settled cohorts — ±{noise['response_sd'] * 100:.1f}pp on response "
            f"rate and ±{noise['sentiment_sd']:.3f} on the trust/purpose pair, from "
            f"{noise['n_deltas']} observations. Anything smaller reads as stable, because at "
            f"these cell sizes it is survey noise."
        )

        high = cohorts[cohorts["tier"] == "High"]
        if len(high):
            entities_in_high = ", ".join(sorted(high["legacy_entity_code"].unique()))
            st.markdown(
                f"**{len(high)} of {len(cohorts)} cells score High**, covering "
                f"{high['headcount'].sum():,} employees — and every one of them sits in "
                f"{entities_in_high}. No mature cell reaches High. That is the integration "
                f"story stated as a grid."
            )
        else:
            st.markdown(
                f"**No cell currently scores High** across the {len(cohorts)} scored cells. "
                f"The grid is worth reading for the Watch cells and the direction arrows."
            )

# ---------------------------------------------------------------- read-outs
ui.section(
    "Open a cell",
    "Every tier ships with the four signals behind it, in the same words the evidence "
    "slides use. The score never travels on its own.",
)

with ui.guard("The cell explainer"):
    options = cohorts["cohort"].tolist()
    if not options:
        ui.empty_state(
            "No cell to open",
            "The engine returned no scored cohorts.",
            "Check the data-health panel in the sidebar.",
        )
    else:
        pick = st.selectbox(
            "Cell",
            options=options,
            index=0,
            help="Ordered worst-first: High tiers at the top, then by signal points.",
        )
        matches = cohorts[cohorts["cohort"] == pick]
        if matches.empty:
            ui.empty_state("That cell is no longer in the table", "Pick another cell.")
        else:
            rec = matches.iloc[0]
            st.html(
                f"<div style='margin:.3rem 0 .1rem;'>{ui.tier_chip(rec['tier'])}"
                f"<span style='margin-left:.6rem;font-weight:650;color:{ui.NAVY};'>"
                f"{rec['cohort']}</span>"
                f"<span style='color:{ui.INK_2};'> — {rec['headcount']:,} employees, "
                f"{rec['departures']} departures on file. </span>"
                f"{ui.trend_badge(rec['trend'])}</div>"
            )
            st.caption(rec["trend_detail"])
            ui.explain_signals(rec["breakdown"])

with st.expander("The grid as a table", icon=":material/table_chart:"):
    with ui.guard("The grid table"):
        table = (
            cohorts[
                ["department", "legacy_entity_code", "headcount", "tier", "score", "trend",
                 "response_rate", "trust_gap", "purpose_gap", "nonresponse_share", "n_flagged"]
            ]
            .rename(
                columns={
                    "department": "Department",
                    "legacy_entity_code": "Entity",
                    "headcount": "People",
                    "tier": "Tier",
                    "score": "Score",
                    "trend": "Trend",
                    "response_rate": "Latest response rate",
                    "trust_gap": "Trust vs mature",
                    "purpose_gap": "Purpose vs mature",
                    "nonresponse_share": "Non-response share",
                    "n_flagged": "Divergence flagged",
                }
            )
            .copy()
        )
        # Percentage points — Streamlit's number format does not rescale a proportion.
        for col in ["Latest response rate", "Non-response share"]:
            table[col] = table[col] * 100
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Latest response rate": st.column_config.NumberColumn(
                    format="%.1f%%", help="Most recent wave. 75% is the recommended floor."
                ),
                "Non-response share": st.column_config.NumberColumn(format="%.1f%%"),
                "Trust vs mature": st.column_config.NumberColumn(format="%.2f"),
                "Purpose vs mature": st.column_config.NumberColumn(format="%.2f"),
                "Score": st.column_config.ProgressColumn(
                    min_value=0, max_value=8, format="%d",
                    help="Four signals, 0–2 points each. High ≥ 4, Watch 2–3, Low 0–1.",
                ),
            },
        )
        ui.download_table(table, "novacorp_risk_grid.csv")

ui.ethics_note()
ui.footer(dl.data_footer())
