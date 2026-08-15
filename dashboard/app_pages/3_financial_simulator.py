"""Simulator — the Solutions-slide arithmetic, made movable."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cost_model as cm
import data_loader as dl
import risk_engine as re
import ui

ui.page_shell(
    "Simulator",
    "The three recommendations priced with the same arithmetic the Solutions slides used. "
    "Every slider shows the formula it feeds and what is assumed rather than measured — a "
    "page of sliders with no visible arithmetic behind them is not a model.",
    "What the plan is worth, and how much of that depends on assumptions you are free to "
    "disagree with.",
)

DEFAULTS = {
    "at_risk_share": 0.70,
    "shift_share": 0.30,
    "response_target": 0.75,
    "converge": True,
}
SLIDER_KEYS = ["s_at_risk", "s_shift", "s_response", "s_converge", "s_div_target"]

ref = re.divergence_reference()

# ------------------------------------------------------------------ controls
ui.section(
    "Assumptions",
    "Four dials. Two of them are measured quantities you can stress; two are soft "
    "assumptions the deck made and labelled as such.",
    tooltip=(
        "What this shows: how the plan's value responds to the assumptions behind it. "
        "What it does not show: a forecast. Every setting is a scenario, not a prediction."
    ),
)

reset_col, _ = st.columns([1, 3])
if reset_col.button(
    "Reset to deck defaults",
    icon=":material/restart_alt:",
    help="Puts all four dials back to the settings the Solutions slides used.",
):
    for k in SLIDER_KEYS:
        st.session_state.pop(k, None)
    st.rerun()

with st.container(border=True):
    s1, s2 = st.columns(2, gap="large")

    with s1:
        st.markdown("**Recommendation 1 — Entity_C containment**")
        # Sliders run on an integer percent scale: Streamlit's format string does
        # not rescale a 0-1 float, so a 0.70 value would render as "1%".
        at_risk = st.slider(
            "Entity_B forward-tenure-at-risk assumption",
            min_value=0,
            max_value=100,
            value=int(round(DEFAULTS["at_risk_share"] * 100)),
            step=5,
            format="%d%%",
            key="s_at_risk",
            help="Share of Entity_C's forward tenure still exposed to the migration shock. "
                 "At 0% only the disengagement differential remains; at 100% the whole "
                 "cohort is treated as exposed.",
        ) / 100
        ui.assumption(
            "<b>Illustrative, not measured.</b> Nothing in the data measures how much of a "
            "migrated cohort's forward tenure remains at risk. Formula: headcount × this "
            "share × (Entity_B's 12-month cumulative loss − the settled 6-month-plus "
            "baseline) × mean salary × 1.5, plus the disengagement differential between "
            "Entity_B and the mature cohorts at 15% of salary."
        )

        st.markdown("**Recommendation 3 — survey-response KPI**")
        response_target = st.slider(
            "Survey-response recovery target",
            min_value=50,
            max_value=95,
            value=int(round(DEFAULTS["response_target"] * 100)),
            step=1,
            format="%d%%",
            key="s_response",
            help="Recommendation 3 sets a 75% floor with two consecutive misses triggering "
                 "review. Below about 60% almost no cohort is under the target, so the "
                 "read-out empties out — which is the honest answer, not a bug.",
        ) / 100
        ui.assumption(
            "Reported as <b>exposure brought into view</b>, and deliberately excluded from "
            "the portfolio total. Lifting a cohort to the target converts silent survey "
            "observations into answered ones; silence carries roughly twice the 180-day exit "
            "rate, so the conversion has exit exposure attached. But the link is an "
            "association, not a mechanism — nothing suggests answering a survey keeps anyone "
            "— and for Entity_B and Entity_C these are the same people Recommendation 1 "
            "already counts."
        )

    with s2:
        st.markdown("**Recommendation 2 — divergence flag**")
        converge = st.checkbox(
            f"Converge to the {ref['baseline_rate']:.1%} non-HiPo baseline (deck default)",
            value=DEFAULTS["converge"],
            key="s_converge",
        )
        if converge:
            divergence_target = None
            st.caption(
                f"Target = the departure rate of the {ref['baseline_n']:,} non-HiPo employees "
                f"in the same bottom-40% performance band."
            )
        else:
            ceiling = round(ref["flagged_rate"] * 100, 1)
            divergence_target = st.slider(
                "Target departure rate for the flagged cohort",
                min_value=0.0,
                max_value=ceiling,
                value=min(round(ref["baseline_rate"] * 100, 1), ceiling),
                step=0.5,
                format="%.1f%%",
                key="s_div_target",
                help=f"Capped at the cohort's current {ceiling:.1f}% — a target above the "
                     f"current rate would price a worsening as a saving.",
            ) / 100
        ui.assumption(
            f"Formula: {ref['flagged_n']} flagged × (current {ref['flagged_rate']:.1%} − "
            f"target) × the cohort's actual mean salary × 1.5. The Solutions slide quotes "
            f"~$2.8M using an illustrative salary and its own footnote asks for the real one; "
            f"this uses the flagged cohort's actual mean of "
            f"${ref['flagged_mean_salary']:,.0f}, which gives a smaller and more defensible "
            f"figure."
        )

        st.markdown("**Recommendation 3 — agency discipline**")
        shift_share = st.slider(
            "Agency-hire shift",
            min_value=0,
            max_value=100,
            value=int(round(DEFAULTS["shift_share"] * 100)),
            step=5,
            format="%d%%",
            key="s_shift",
            help="Share of agency hiring redirected to direct or referral sourcing. At 0% "
                 "this recommendation contributes nothing; at 100% it assumes every agency "
                 "hire was discretionary, which it was not.",
        ) / 100
        ui.assumption(
            "Straight proportion of the measured premium — the cleanest arithmetic in the "
            "portfolio, because the premium is measured rather than modelled. What is "
            "assumed is that this share of agency hiring is genuinely discretionary."
        )

# ------------------------------------------------------------------ results
plan = None
with ui.guard("The portfolio calculation"):
    plan = cm.portfolio(
        at_risk_share=at_risk,
        divergence_target=divergence_target,
        shift_share=shift_share,
        response_target=response_target,
    )

if plan is None:
    ui.empty_state(
        "The portfolio could not be priced at these settings",
        "One of the inputs left a component of the plan without a population to price.",
        "Press “Reset to deck defaults” to return to a known-good scenario.",
    )
    st.stop()

exposure = plan["exposure"]
addressed = plan["addressed"]
unaddressed = plan["unaddressed"]
total_exposure = exposure["additive_total"]
baseline = cm.deck_baseline_total()
at_deck = (
    at_risk == DEFAULTS["at_risk_share"]
    and shift_share == DEFAULTS["shift_share"]
    and response_target == DEFAULTS["response_target"]
    and converge
)

ui.section("What the plan is worth")

h1, h2 = st.columns([1.35, 1], gap="medium")
with h1:
    diff = addressed - baseline
    if at_deck:
        delta = "At the deck's default assumptions"
        delta_colour = ui.GREY
    else:
        delta = (
            f"{'▲' if diff >= 0 else '▼'} {ui.money(abs(diff))} "
            f"{'above' if diff >= 0 else 'below'} the deck's "
            f"{ui.money(baseline)} at default assumptions"
        )
        delta_colour = ui.TEAL if diff >= 0 else ui.CORAL
    ui.hero_tile(
        "Value of the three recommendations",
        ui.money(addressed),
        f"Against {ui.money(total_exposure)} of reconstructed annual exposure — "
        f"{ui.safe_div(addressed, total_exposure):.0%} of it.",
        delta=delta,
        delta_color=delta_colour,
        tooltip=(
            "What this shows: the three active recommendations summed at the current "
            "settings. What it does not show: the survey-response KPI, which is priced "
            "below but deliberately kept out of this total."
        ),
    )
with h2:
    r1, r2 = st.columns(2, gap="small")
    with r1:
        ui.stat_tile(
            "Rec 1 · Entity_C containment",
            ui.money(plan["rec1"]["total"]),
            f"{plan['rec1']['avoided_exits']:.0f} avoided departures. Deck band "
            f"{ui.money(plan['rec1']['deck_range'][0], 0)}–"
            f"{ui.money(plan['rec1']['deck_range'][1], 0)}.",
            ui.AMBER,
            tooltip="What this shows: what not repeating Entity_B is worth in Entity_C. "
                    "What it does not show: that Entity_C would have repeated it.",
        )
        ui.stat_tile(
            "Rec 3 · Agency cap",
            ui.money(plan["rec3"]["total"]),
            f"{shift_share:.0%} of the {ui.money(plan['rec3']['premium'])} measured premium.",
            ui.TEAL,
            tooltip="What this shows: a share of a premium measured from recorded salaries "
                    "and hire sources. What it does not show: which agency hires were "
                    "genuinely discretionary.",
        )
    with r2:
        ui.stat_tile(
            "Rec 2 · Divergence flag",
            ui.money(plan["rec2"]["total"]),
            f"{plan['rec2']['avoided_exits']:.1f} avoided departures across "
            f"{plan['rec2']['n']} flagged people.",
            ui.BLUE,
            tooltip="What this shows: the flagged cohort converging on its own comparison "
                    "baseline. What it does not show: that a conversation causes that "
                    "convergence.",
        )
        ui.stat_tile(
            "Not reached by the plan",
            ui.money(unaddressed),
            f"{ui.safe_div(unaddressed, total_exposure):.0%} of the reconstructed total.",
            ui.GREY,
            tooltip="What this shows: exposure no forward intervention in this plan touches "
                    "— mostly departures that have already happened.",
        )

# --------------------------------------------------------------- the picture
with ui.guard("The exposure bar"):
    segments = [
        ("Rec 1 · Entity_C containment", plan["rec1"]["total"], ui.AMBER),
        ("Rec 2 · Divergence flag", plan["rec2"]["total"], ui.BLUE),
        ("Rec 3 · Agency cap", plan["rec3"]["total"], ui.TEAL),
        ("Not reached by the plan", unaddressed, "#D9E2EC"),
    ]
    span = max(addressed + unaddressed, 1.0)
    fig = go.Figure()
    for name, value, color in segments:
        fig.add_trace(
            go.Bar(
                x=[max(value, 0) / 1e6],
                y=["Exposure"],
                name=name,
                orientation="h",
                marker=dict(color=color, line=dict(color=ui.SURFACE, width=2)),
                hovertemplate=f"<b>{name}</b><br>%{{x:.2f}}M<extra></extra>",
                text=[f"{value / 1e6:.1f}M" if value / span > 0.06 else ""],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(
                    color="white" if color != "#D9E2EC" else ui.NAVY, size=12
                ),
            )
        )
    st.markdown(
        ui.md(
            f"##### {ui.money(total_exposure)} reconstructed exposure — "
            f"{ui.safe_div(addressed, total_exposure):.0%} reached at these settings"
        )
    )
    fig.update_layout(**ui.PLOTLY_LAYOUT, barmode="stack", height=180, showlegend=True)
    fig.update_xaxes(ticksuffix="M")
    fig.update_yaxes(showticklabels=False)
    st.plotly_chart(fig, config=ui.PLOTLY_CONFIG)

    st.markdown(
        ui.md(
            f"**{ui.money(unaddressed)} is not reached by the plan** — "
            f"{ui.safe_div(unaddressed, total_exposure):.0%} of the reconstructed total. That "
            f"is not a gap in the recommendations so much as a property of the buckets: "
            f"{ui.money(exposure['regrettable']['total'])} of regrettable attrition is "
            f"already booked and no forward intervention recovers it, and most of the "
            f"{ui.money(exposure['disengagement']['total'])} disengagement exposure sits "
            f"outside Entity_C."
        )
    )

# ------------------------------------------------------------- KPI read-out
ui.section(
    "The survey-response KPI, priced and then excluded",
    "Reported as exposure brought into view rather than money saved — and kept out of the "
    "total above on purpose.",
)

with ui.guard("The response KPI"):
    kpi = plan["kpi"]
    k1, k2 = st.columns([1, 2], gap="medium")
    with k1:
        ui.stat_tile(
            "Exposure brought into view",
            f"{kpi['exits_brought_into_view']:.0f} exits",
            f"From {kpi['converted_observations']:,.0f} converted observations across "
            f"{kpi['cohorts_below']} cohorts below the {response_target:.0%} target. "
            f"Illustrative value {ui.money(kpi['illustrative_value'])} — not added to the "
            f"total.",
            ui.GREY,
            tooltip=(
                "What this shows: how many 180-day departures currently sit behind survey "
                "silence in cohorts under the target. What it does not show: savings. "
                "Answering a survey does not keep anyone."
            ),
        )
    with k2:
        st.markdown("**Why this is not in the portfolio total**")
        st.markdown(kpi["caveat"])
        st.caption(f"Formula: {kpi['formula']}")

    if kpi["cohorts_below"]:
        with st.expander(
            f"The {kpi['cohorts_below']} cohorts below the {response_target:.0%} target",
            icon=":material/format_list_bulleted:",
        ):
            below = (
                kpi["below_table"]
                .reset_index()
                .rename(
                    columns={
                        "department": "Department",
                        "legacy_entity_code": "Entity",
                        "observations": "Observations",
                        "answered": "Answered",
                        "rate": "Response rate",
                        "converted": "Observations to convert",
                    }
                )
            )
            below["Response rate"] = below["Response rate"] * 100
            st.dataframe(
                below,
                hide_index=True,
                width="stretch",
                column_config={
                    "Response rate": st.column_config.NumberColumn(format="%.1f%%"),
                    "Observations to convert": st.column_config.NumberColumn(format="%.0f"),
                },
            )
    else:
        ui.empty_state(
            f"No cohort sits below a {response_target:.0%} target",
            "Every department × entity cohort already answers surveys at or above this "
            "rate, so there is nothing for the KPI to recover.",
            "Raise the target to see which cohorts fall under a stricter floor.",
        )

# --------------------------------------------------------- provenance panel
ui.section(
    "What sits behind each number",
    "Formula, result and — for each one — what it does not establish.",
)

with ui.guard("The provenance panel"):
    for label, block in [
        ("Recommendation 1 — Entity_C containment", plan["rec1"]),
        ("Recommendation 2 — divergence flag", plan["rec2"]),
        ("Recommendation 3 — agency cap", plan["rec3"]),
    ]:
        with st.expander(label, icon=":material/function:"):
            st.markdown(ui.md(f"**Formula.** {block['formula']}"))
            st.markdown(ui.md(f"**Result.** {ui.money(block['total'])}"))
            st.markdown(ui.md(f"**What this does not establish.** {block['caveat']}"))

    with st.expander("Cost assumptions, stated in full", icon=":material/rule:"):
        for name, (value, note) in cm.ASSUMPTIONS.items():
            pretty = f"{value:.0%}" if isinstance(value, float) and value < 1 else f"{value:,}"
            st.markdown(ui.md(f"**{name.replace('_', ' ').title()} — {pretty}.** {note}"))
        st.markdown(
            ui.md(
                f"**Entity_C containment inputs.** Entity_B's 12-month cumulative loss "
                f"{plan['rec1']['mirror_12m_loss']:.1%}; settled 6-month-plus baseline "
                f"{plan['rec1']['baseline_12m_loss']:.1%}; Entity_C headcount "
                f"{plan['rec1']['headcount']:,} at a mean salary of "
                f"${plan['rec1']['mean_salary']:,.0f}. Entity_B's persistent-disengagement "
                f"rate {plan['rec1']['mirror_disengagement']:.1%} against the mature "
                f"{plan['rec1']['mature_disengagement']:.1%}."
            )
        )
        st.markdown(
            ui.md(
                f"**Reconciliation.** At the deck's defaults this page returns "
                f"{ui.money(cm.entity_c_containment(0.70)['total'])} for Recommendation 1, "
                f"inside the $5–15M band the Solutions slide quotes — that band corresponds "
                f"to roughly a 35%–105% at-risk share. Recommendation 3 returns "
                f"{ui.money(cm.agency_shift(0.30)['total'])}, matching the slide exactly. "
                f"Recommendation 2 returns {ui.money(cm.divergence_conversion()['total'])} "
                f"against the slide's ~$2.8M, because the slide used an illustrative salary "
                f"and asked in its own footnote for the real one."
            )
        )

ui.ethics_note()
ui.footer(dl.data_footer())
