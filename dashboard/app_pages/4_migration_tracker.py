"""Migration tracker — does a new cohort match the Entity_B signature?"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cost_model as cm
import data_loader as dl
import risk_engine as re
import ui

ui.page_shell(
    "Migration tracker",
    "Entity_B took four waves and a departure wave to prove it was in trouble. Its first "
    "survey already said so. This page scores a cohort's first wave against that "
    "signature, and puts every entity's post-migration loss curve on one axis so a new "
    "curve can be read against them as it accrues.",
    "Whether the next acquisition is heading the way Entity_B did — early enough to do "
    "something about it.",
)


@st.cache_data(show_spinner=False)
def first_wave_signatures() -> dict:
    """Each entity's first-wave participation and trust/purpose gaps.

    Cached: it depends only on the source data, never on anything the page's
    controls change, so it is built once rather than on every radio click.
    """
    bm = re.benchmarks()
    esf = dl.employee_survey_frame()
    mature_trust = bm["mature_sentiment_overall"]["senior_leadership_trust"]
    mature_purpose = bm["mature_sentiment_overall"]["purpose_meaning"]

    out = {}
    for ent, wave in esf.groupby("legacy_entity_code")["wave_number"].min().items():
        sub = esf[(esf["legacy_entity_code"] == ent) & (esf["wave_number"] == wave)]
        answered = sub[sub["response_flag"] == True]  # noqa: E712
        out[ent] = {
            "wave": int(wave),
            "response_rate": float(sub["response_flag"].mean()) if len(sub) else float("nan"),
            "trust_gap": (
                float(answered["senior_leadership_trust"].mean() - mature_trust)
                if len(answered) else float("nan")
            ),
            "purpose_gap": (
                float(answered["purpose_meaning"].mean() - mature_purpose)
                if len(answered) else float("nan")
            ),
            "n": int(len(sub)),
        }
    return out


bm = re.benchmarks()
curves = cm.integration_curves()
signatures = first_wave_signatures()

# =========================================================== the signature
ui.section(
    "First-wave signature check",
    "Three readings from a cohort's first survey wave: participation, senior-leadership "
    "trust and purpose. These are the dimensions that separated Entity_B from the mature "
    "cohorts — the other five were within 0.05 of benchmark, so an overall engagement "
    "average would have shown almost nothing.",
    tooltip=(
        "What this shows: how closely a cohort's first survey resembles the one entity "
        "that went wrong. What it does not show: a probability. Entity_B is a single "
        "precedent, not a base rate."
    ),
)

if "Entity_B" not in signatures:
    ui.empty_state(
        "No Entity_B reference signature",
        "The comparison this page is built on needs Entity_B's first survey wave, and it "
        "is not present in the loaded data.",
        "Check the data-health panel in the sidebar.",
    )
    st.stop()

b_sig = signatures["Entity_B"]
mature_response = bm["mature_response"]

real_modes = {
    f"{ent} (real, wave {sig['wave']})": ent
    for ent, sig in signatures.items()
    if ent not in dl.MATURE_ENTITIES
}
mode_options = list(real_modes) + ["Next acquisition (simulated)"]
default_mode = next(
    (m for m in mode_options if m.startswith("Entity_C")), mode_options[0]
)

mode = st.segmented_control(
    "Cohort to score",
    mode_options,
    default=default_mode,
    help="The two acquired entities are real readings from the survey file. The third is "
         "yours to set — nothing in this dataset describes a future cohort.",
)
mode = mode or default_mode

if mode == "Next acquisition (simulated)":
    st.html(
        f"<div style='display:inline-block;background:{ui.SIM};color:white;"
        f"border-radius:4px;padding:.18rem .6rem;font-size:.72rem;font-weight:700;"
        f"letter-spacing:.07em;'>SIMULATED</div>"
    )
    st.caption(
        "No future cohort exists in this dataset. The readings below are yours to set — "
        "they are illustrative and are drawn dashed and labelled everywhere they appear, "
        "never blended with the real Entity_A/B/C series."
    )
    sc1, sc2, sc3 = st.columns(3, gap="medium")
    # Integer percent scale — a format string does not rescale a 0-1 float.
    sim_response = sc1.slider(
        "First-wave response rate", 40, 100, 70, 1, format="%d%%",
        help="100% means everyone answered — the participation signal then reads clear.",
    ) / 100
    sim_trust = sc2.slider(
        "Leadership trust gap vs mature", -0.80, 0.40, -0.15, 0.01, format="%.2f",
        help="Negative is worse than the mature benchmark. Entity_B's first wave was "
             f"{b_sig['trust_gap']:+.2f}.",
    )
    sim_purpose = sc3.slider(
        "Purpose gap vs mature", -0.80, 0.40, -0.18, 0.01, format="%.2f",
        help=f"Entity_B's first wave was {b_sig['purpose_gap']:+.2f}.",
    )
    reading = {
        "label": "Next acquisition (SIMULATED)",
        "response_rate": sim_response,
        "trust_gap": sim_trust,
        "purpose_gap": sim_purpose,
        "simulated": True,
    }
else:
    ent = real_modes[mode]
    s = signatures[ent]
    reading = {
        "label": f"{ent} (wave {s['wave']}, {s['n']:,} surveyed)",
        "response_rate": s["response_rate"],
        "trust_gap": s["trust_gap"],
        "purpose_gap": s["purpose_gap"],
        "simulated": False,
    }


def _score(value: float, healthy: float, warning: float) -> float:
    """0 at the mature benchmark, 1 at the Entity_B signature, linear between."""
    if pd.isna(value) or pd.isna(healthy) or pd.isna(warning) or healthy == warning:
        return float("nan")
    return float(np.clip((healthy - value) / (healthy - warning), 0, 1.4))


parts = {
    "Participation": _score(reading["response_rate"], mature_response, b_sig["response_rate"]),
    "Leadership trust": _score(reading["trust_gap"], 0.0, b_sig["trust_gap"]),
    "Purpose": _score(reading["purpose_gap"], 0.0, b_sig["purpose_gap"]),
}
scored = [v for v in parts.values() if not pd.isna(v)]
match = float(np.mean(scored)) if scored else float("nan")

with ui.guard("The signature gauge"):
    g1, g2 = st.columns([1, 1.5], gap="medium")
    with g1:
        st.markdown("###### Match to the Entity_B signature")
        if pd.isna(match):
            ui.empty_state(
                "Not enough of the signature is readable",
                "None of the three readings could be compared against the benchmark for "
                "this cohort.",
                "Pick another cohort.",
            )
        else:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=match * 100,
                    number={"suffix": "%", "font": {"size": 40, "color": ui.NAVY}},
                    gauge={
                        "axis": {
                            "range": [0, 140],
                            "tickvals": [0, 50, 100],
                            "ticktext": ["mature", "half", "Entity_B"],
                            "tickfont": {"size": 11, "color": ui.MUTED},
                        },
                        "bar": {
                            "color": ui.SIM if reading["simulated"] else ui.MID,
                            "thickness": 0.7,
                        },
                        "bgcolor": ui.LIGHT,
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 50], "color": ui.TIER_FILL["Low"]},
                            {"range": [50, 100], "color": ui.TIER_FILL["Watch"]},
                            {"range": [100, 140], "color": ui.TIER_FILL["High"]},
                        ],
                        "threshold": {
                            "line": {"color": ui.CORAL, "width": 3},
                            "value": 100,
                        },
                    },
                )
            )
            gauge_layout = {
                k: v for k, v in ui.PLOTLY_LAYOUT.items() if k not in ("xaxis", "yaxis", "legend")
            }
            # The outer tick labels sit beyond the arc, so the gauge needs its own margins.
            gauge_layout["margin"] = dict(l=60, r=60, t=20, b=10)
            gauge.update_layout(**gauge_layout, height=240)
            st.plotly_chart(gauge, config=ui.PLOTLY_CONFIG)

    with g2:
        def _fmt(part: str) -> str:
            v = parts[part]
            return "—" if pd.isna(v) else f"{v * 100:.0f}%"

        rows = [
            {
                "Reading": "Response rate",
                "This cohort": ui.pct(reading["response_rate"]),
                "Mature benchmark": ui.pct(mature_response),
                "Entity_B first wave": ui.pct(b_sig["response_rate"]),
                "Match": _fmt("Participation"),
            },
            {
                "Reading": "Leadership trust gap",
                "This cohort": f"{reading['trust_gap']:+.3f}",
                "Mature benchmark": "0.000",
                "Entity_B first wave": f"{b_sig['trust_gap']:+.3f}",
                "Match": _fmt("Leadership trust"),
            },
            {
                "Reading": "Purpose gap",
                "This cohort": f"{reading['purpose_gap']:+.3f}",
                "Mature benchmark": "0.000",
                "Entity_B first wave": f"{b_sig['purpose_gap']:+.3f}",
                "Match": _fmt("Purpose"),
            },
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if not pd.isna(match):
            band = "High" if match >= 1.0 else "Watch" if match >= 0.6 else "Low"
            st.html(
                f"<div style='margin-top:.35rem;'>{ui.tier_chip(band)}"
                f"<span style='margin-left:.6rem;color:{ui.INK_2};'>"
                f"<b style='color:{ui.NAVY};'>{reading['label']}</b> — composite match "
                f"<b>{match:.0%}</b> of the Entity_B signature.</span></div>"
            )

ui.assumption(
    "The gauge is a distance measure, not a probability. Each reading is scored 0 at the "
    "mature benchmark and 100% at Entity_B's own first-wave value, linearly, and the three "
    "are averaged equally. It says how closely a cohort resembles the one entity that went "
    "wrong. It does not say the cohort will follow — Entity_B is a single precedent, and "
    "there is no pre-acquisition baseline for any of these entities."
)

if not pd.isna(match) and match >= 0.6:
    ui.caveat(
        "On the Entity_B precedent this is the point to act, not the point to wait. "
        "Non-response led departures by roughly six months, and attrition was the last "
        "thing to move — by the time the loss curve confirms the pattern, the cohort has "
        "already been lost."
    )

# ===================================================== cumulative loss curves
ui.section(
    "First 12 months after migration",
    "For acquired staff, `hire_date` is the system-migration date — each entity's whole "
    "workforce carries hire dates inside a single few-month burst — so recorded tenure is "
    "months since integration and these are post-migration curves on aligned clocks.",
    tooltip=(
        "What this shows: the share of each cohort lost by each month after its migration, "
        "built from observed exposure. What it does not show: Entity_A's first six months, "
        "which sit before the observation window — that line is broken, not flat."
    ),
)

with ui.guard("The loss curves"):
    entity_b_loss = curves["curves"]["Entity_B"]["cumulative_loss"].dropna()
    default_sim = round(float(entity_b_loss.iloc[-1]) * 100, 1) if len(entity_b_loss) else 10.0

    show_sim = st.checkbox(
        "Overlay a simulated cohort",
        value=reading["simulated"],
        key="show_sim_curve",
        help="Dashed and labelled SIMULATED. Never blended with the real series.",
    )
    sim_12m = None
    if show_sim:
        sim_12m = st.slider(
            "Simulated 12-month cumulative loss",
            0.0,
            25.0,
            min(default_sim, 25.0),
            0.5,
            format="%.1f%%",
        ) / 100

    fig = go.Figure()
    months = [3, 6, 9, 12]

    for name, tbl in curves["curves"].items():
        color = ui.ENTITY_COLOR.get(name, ui.GREY)
        y = [v * 100 if not pd.isna(v) else None for v in tbl["cumulative_loss"]]
        fig.add_trace(
            go.Scatter(
                x=months,
                y=y,
                name=f"{name} (n={tbl['n'].iloc[0]:,})",
                mode="lines+markers",
                line=dict(color=color, width=2.4),
                marker=dict(size=8, line=dict(color=ui.SURFACE, width=2)),
                connectgaps=False,
                hovertemplate=f"<b>{name}</b><br>month %{{x}}: %{{y:.1f}}% cumulative loss"
                              f"<extra></extra>",
            )
        )
        # Direct-label the last observed point — the palette's contrast relief rule.
        obs = [(m, v) for m, v in zip(months, y) if v is not None]
        if obs:
            m, v = obs[-1]
            fig.add_annotation(
                x=m, y=v, text=f"  {name} {v:.1f}%", showarrow=False,
                xanchor="left", font=dict(size=11, color=color),
            )

    if show_sim and sim_12m is not None:
        fig.add_trace(
            go.Scatter(
                x=months,
                y=[sim_12m * 100 * f for f in (0.5, 0.72, 0.88, 1.0)],
                name="SIMULATED next acquisition",
                mode="lines+markers",
                line=dict(color=ui.SIM, width=2.4, dash="dash"),
                marker=dict(size=8, symbol="diamond", line=dict(color=ui.SURFACE, width=2)),
                hovertemplate="<b>SIMULATED</b><br>month %{x}: %{y:.1f}%<extra></extra>",
            )
        )

    baseline = curves["baseline_12m_loss"] * 100
    fig.add_hline(
        y=baseline,
        line=dict(color=ui.MUTED, width=1, dash="dot"),
        annotation_text=f"settled baseline {baseline:.1f}%",
        annotation_position="bottom right",
        annotation_font=dict(size=11, color=ui.MUTED),
    )
    st.markdown("##### Cumulative loss by month since migration")
    fig.update_layout(**ui.PLOTLY_LAYOUT, height=440)
    fig.update_xaxes(title="months since migration", tickvals=months,
                     ticktext=["3", "6", "9", "12"])
    fig.update_yaxes(title="cumulative % of cohort departed", ticksuffix="%")
    st.plotly_chart(fig, config=ui.PLOTLY_CONFIG)

    a_curve = curves["curves"]["Entity_A"]
    ui.assumption(
        f"Curves are built from an episode-split hazard rather than a headcount ratio, "
        f"because the cohorts are censored at different points. Entity_A migrated "
        f"{curves['migration_dates']['Entity_A']:%b %Y}, before the observation window "
        f"opens, so its first months accrue only {a_curve['person_years'].iloc[0]:.1f} "
        f"person-years against Entity_B's "
        f"{curves['curves']['Entity_B']['person_years'].iloc[0]:.0f} — its early curve is "
        f"unobserved, not quiet, and the line is broken rather than drawn through the gap. "
        f"Entity_C migrated {curves['migration_dates']['Entity_C']:%b %Y} and has no "
        f"exposure beyond month 9. Bands below {curves['min_person_years']:.0f} person-years "
        f"are dropped."
    )

    c_first = curves["curves"]["Entity_C"].iloc[0]
    b_first = curves["curves"]["Entity_B"].iloc[0]
    st.markdown(
        f"**Entity_C's first three months are running hotter than Entity_B's were** — "
        f"{c_first['rate']:.1f} exits per 100 person-years "
        f"[{c_first['lo']:.1f}, {c_first['hi']:.1f}] against Entity_B's {b_first['rate']:.1f} "
        f"[{b_first['lo']:.1f}, {b_first['hi']:.1f}], and against a settled baseline of "
        f"{curves['baseline_rate_per_100py']:.1f}. The confidence intervals overlap, so this "
        f"is not proof that Entity_C is worse — but it is not the reassurance that Entity_C's "
        f"low headline attrition rate looks like either, and its headline is low mainly "
        f"because it has been on the books for nine months."
    )

    with st.expander("Curve data — hazard, exposure and events by band",
                     icon=":material/table_chart:"):
        tbl = pd.concat(curves["curves"].values())
        out = tbl[
            ["cohort", "band", "person_years", "events", "rate", "lo", "hi",
             "cumulative_loss", "observed"]
        ].rename(
            columns={
                "cohort": "Cohort", "band": "Band", "person_years": "Person-years",
                "events": "Departures", "rate": "Per 100py", "lo": "95% low",
                "hi": "95% high", "cumulative_loss": "Cumulative loss",
                "observed": "Enough exposure",
            }
        )
        st.dataframe(out.round(3), hide_index=True, width="stretch")
        ui.download_table(out, "novacorp_migration_curves.csv")

# ------------------------------------------------------------- the playbook
ui.section(
    "The playbook this page is meant to trigger",
    "What to do when a first wave scores above half-way — and what this page still cannot "
    "tell you.",
)

p1, p2 = st.columns(2, gap="large")
with p1:
    with st.container(border=True):
        st.markdown(
            "**Within 30 days of a first wave scoring above half-way**\n\n"
            "1. Executive communication on the integration roadmap and role security, "
            "delivered by senior leadership directly — the deficit is at organisation "
            "level, and manager effectiveness already sits at or above benchmark in both "
            "acquired entities, so manager training would miss it.\n"
            "2. Monthly role-future briefing for the cohort.\n"
            "3. Accelerate the next survey wave to a 60-day cycle to confirm or disconfirm "
            "the pattern.\n"
            "4. Log the trigger and the response, so the next acquisition inherits a "
            "playbook rather than a memory."
        )
with p2:
    with st.container(border=True):
        st.markdown(
            "**What this page cannot tell you**\n\n"
            "Whether Entity_C would in fact have repeated Entity_B. One precedent is not a "
            "base rate, and there is no pre-acquisition baseline for any entity — anything "
            "that happened to these workforces between the deal and the migration is "
            "invisible to this dataset. Acting before the next wave lands is a deliberate "
            "choice made because the signal leads the cost, not because the outcome is "
            "established."
        )

ui.ethics_note()
ui.footer(dl.data_footer())
