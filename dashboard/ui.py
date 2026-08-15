"""Shared presentation layer: deck palette, one card component, chrome, guards.

The palette is lifted from ``reports/build_datathon_deck.py`` — the script that
built "Datathon 2026.pptx" — so the dashboard reads as the deck still running
rather than as a second product. ``.streamlit/config.toml`` carries the same
values for everything Streamlit paints natively (widgets, dataframes, badges,
chart defaults); this module carries them for the parts the app draws itself.

Two rules hold throughout:

* **One card.** Every stat callout on all four pages is :func:`stat_tile` or its
  larger sibling :func:`hero_tile`. Nothing is restyled per page.
* **Colour is never the only channel.** Every tier, status and trend ships with
  a distinct glyph and a word, so the app survives greyscale printing and
  red/green colour blindness.
"""
from __future__ import annotations

import contextlib
import html
import logging
import traceback

import pandas as pd
import streamlit as st

_log = logging.getLogger("novacorp.dashboard")

# ============================================================== deck palette
# Named exactly as build_datathon_deck.py names them.
NAVY = "#2A4263"      # headings, chart ink, NovaCorp-Origin
MID = "#3A6B95"       # primary / interactive
BLUE = "#3E8CB7"      # accent bars, underlines, highlight rules
GREY = "#6E7C8F"      # secondary text
LIGHT = "#EEF3F8"     # the deck's pale-blue panel fill
PALE = "#B9CFE2"      # the deck's decorative-circle blue
LINE = "#C5D3E0"      # panel borders and rules

# Two additions the deck does not name, for findings that are good or bad
# rather than neutral. Chosen to stay separable under deuteranopia/protanopia.
TEAL = "#1B8073"
CORAL = "#C1462F"
AMBER = "#C98A1E"

SURFACE = "#FFFFFF"
PLANE = LIGHT
INK = "#1B2A3A"
INK_2 = "#41546B"
MUTED = GREY
GRID = "#E2EAF2"
AXIS = LINE

#: Categorical slots, fixed order, mirroring config.toml's chartCategoricalColors.
SERIES = [BLUE, CORAL, TEAL, AMBER, NAVY, "#6B5B95", GREY, "#8C5C8A"]

#: Status palette — reserved for tiers and findings, never reused as a series colour.
STATUS = {
    "good": TEAL,
    "warning": AMBER,
    "serious": "#B4553C",
    "critical": CORAL,
    "muted": GREY,
}

# ------------------------------------------------------------------- tiers
#: Glyphs differ in *shape*, not just colour, and never repeat the trend arrows.
TIER_ICON = {"High": "!", "Watch": "▲", "Low": "✓", "Insufficient data": "?"}
TIER_FILL = {
    "High": "#FAE7E2",
    "Watch": "#FBF3DF",
    "Low": "#DEEFEC",
    "Insufficient data": "#ECEFF3",
}
TIER_INK = {
    "High": "#8E3221",
    "Watch": "#7E5711",
    "Low": "#125A51",
    "Insufficient data": "#4A5563",
}
TIER_EDGE = {"High": CORAL, "Watch": AMBER, "Low": TEAL, "Insufficient data": GREY}
TIER_MEANING = {
    "High": "Act now — four or more signal points.",
    "Watch": "Keep under review — two or three points.",
    "Low": "Nothing firing — zero or one point.",
    "Insufficient data": "Two or more signals could not be scored. Not the same as safe.",
}

SIGNAL_STATUS_INK = {
    "High": "#8E3221",
    "Watch": "#7E5711",
    "Clear": "#125A51",
    "No data": GREY,
    "Withheld": "#4C4069",
}
SIGNAL_STATUS_FILL = {
    "High": "#FAE7E2",
    "Watch": "#FBF3DF",
    "Clear": "#DEEFEC",
    "No data": "#ECEFF3",
    "Withheld": "#EAE7F2",
}

#: The engine returns its own arrow glyphs. Translate at render time so tier and
#: trend never share a symbol — and so the engine is not edited for a look.
TREND_RENDER = {
    "▲ improving": ("↑", "improving", TEAL),
    "▬ stable": ("→", "stable", GREY),
    "▼ worsening": ("↓", "worsening", CORAL),
    "· no trend yet": ("·", "no trend yet", GREY),
}

#: Fixed colour per entity — follows the entity, never its rank in a filter.
ENTITY_COLOR = {
    "NovaCorp-Origin": NAVY,
    "Entity_A": BLUE,
    "Entity_B": CORAL,
    "Entity_C": AMBER,
    "NovaCorp new hires": TEAL,
}

#: Colour reserved for anything simulated. Never used for a real series.
SIM = "#6B5B95"

PLOTLY_LAYOUT = dict(
    paper_bgcolor=SURFACE,
    plot_bgcolor=SURFACE,
    font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=13, color=INK_2),
    margin=dict(l=56, r=24, t=48, b=48),
    hoverlabel=dict(bgcolor="white", font_size=13, bordercolor=LINE),
    xaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=MUTED)),
    yaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=MUTED)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK_2)),
)

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


# ============================================================ formatting bits
def md(text: str) -> str:
    """Escape dollar signs for Streamlit's plain-text markdown.

    Streamlit reads a pair of ``$`` on one line as inline LaTeX and eats
    everything between them, which silently deletes figures from a sentence like
    "$22-25M and $4-6M". Raw-HTML blocks are not affected, so this is only needed
    on ``st.markdown`` / ``st.caption`` text.
    """
    return text.replace("$", r"\$")


def money(value: float | None, decimals: int = 2) -> str:
    """$12.34M / $456k, so figures line up between pages. NaN-safe."""
    if value is None or pd.isna(value):
        return "—"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.{decimals}f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:.0f}k"
    return f"${value:,.0f}"


def pct(value: float | None, decimals: int = 1) -> str:
    """A proportion as a percentage, or an em dash when it is not defined."""
    if value is None or pd.isna(value):
        return "—"
    return f"{value * 100:.{decimals}f}%"


def safe_div(numerator: float, denominator: float, default: float = float("nan")) -> float:
    """Division that survives an empty filter.

    Every rate on every page is a count over a cohort size, and a filter
    combination with no rows makes that cohort size zero. This returns
    ``default`` instead of raising or producing an infinity that then renders as
    a nonsense percentage.
    """
    try:
        if denominator is None or pd.isna(denominator) or float(denominator) == 0:
            return default
        if numerator is None or pd.isna(numerator):
            return default
        return float(numerator) / float(denominator)
    except (TypeError, ValueError):
        return default


def _tip_attr(tooltip: str | None) -> str:
    """Render the hover-tooltip marker used on cards and section headings."""
    if not tooltip:
        return ""
    return (
        f"<span class='nc-tip' tabindex='0' data-tip=\"{html.escape(tooltip, quote=True)}\">"
        f"i</span>"
    )


# ================================================================ page chrome
_CSS = f"""
<style>
/* ---- one card, used everywhere ------------------------------------- */
.nc-card {{
  background:{SURFACE};
  border:1px solid {LINE};
  border-left:4px solid var(--nc-accent, {BLUE});
  border-radius:8px;
  padding:.85rem 1.05rem .9rem;
  height:100%;
  transition:box-shadow .18s ease, transform .18s ease, border-color .18s ease;
}}
.nc-card:hover {{
  box-shadow:0 3px 14px rgba(42,66,99,.10);
  transform:translateY(-1px);
}}
.nc-card .nc-label {{
  font-size:.71rem; letter-spacing:.09em; text-transform:uppercase;
  color:{GREY}; margin-bottom:.3rem; display:flex; align-items:center; gap:.35rem;
}}
.nc-card .nc-value {{
  font-size:clamp(1.35rem, 2.4vw, 2.0rem); font-weight:650; color:{NAVY};
  line-height:1.08; white-space:nowrap; letter-spacing:-.01em;
}}
.nc-card .nc-sub {{
  font-size:.82rem; color:{INK_2}; margin-top:.4rem; line-height:1.42;
  overflow-wrap:break-word; hyphens:none;
}}
.nc-card .nc-delta {{ font-size:.76rem; font-weight:600; margin-top:.25rem; }}

/* ---- hero card: the simulator headline ----------------------------- */
.nc-hero {{
  background:linear-gradient(135deg,{LIGHT} 0%,{SURFACE} 62%);
  border:1px solid {LINE}; border-left:5px solid {BLUE}; border-radius:10px;
  padding:1.15rem 1.35rem 1.2rem; position:relative; overflow:hidden;
}}
/* the deck's pale-blue decorative circle */
.nc-hero::after {{
  content:""; position:absolute; right:-58px; top:-58px;
  width:190px; height:190px; border-radius:50%;
  background:{PALE}; opacity:.28; pointer-events:none;
}}
.nc-hero .nc-label {{
  font-size:.72rem; letter-spacing:.1em; text-transform:uppercase; color:{MID};
  display:flex; align-items:center; gap:.4rem;
}}
.nc-hero .nc-value {{
  font-size:clamp(2.4rem,5.2vw,3.5rem); font-weight:680; color:{NAVY};
  line-height:1.02; letter-spacing:-.025em; margin:.15rem 0 .1rem;
  animation:nc-pop .42s cubic-bezier(.22,1,.36,1);
}}
@keyframes nc-pop {{
  0%   {{ transform:scale(.955) translateY(3px); opacity:.35; color:{BLUE}; }}
  55%  {{ transform:scale(1.012) translateY(0);  opacity:1;   color:{MID}; }}
  100% {{ transform:scale(1) translateY(0);      opacity:1;   color:{NAVY}; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .nc-hero .nc-value {{ animation:none; }}
  .nc-card {{ transition:none; }}
}}
.nc-hero .nc-sub {{ font-size:.87rem; color:{INK_2}; line-height:1.45; max-width:46rem; }}
.nc-hero .nc-rule {{
  width:52px; height:3px; background:{BLUE}; border-radius:2px; margin:.55rem 0 .6rem;
}}

/* ---- page header, deck-style underline ------------------------------ */
.nc-head h1 {{
  font-size:1.9rem; font-weight:650; color:{NAVY}; margin:0 0 .3rem;
  letter-spacing:-.015em;
}}
.nc-head .nc-rule {{ width:64px; height:3px; background:{BLUE}; border-radius:2px; }}
.nc-head .nc-stand {{
  color:{INK_2}; font-size:1.0rem; margin:.55rem 0 0; max-width:62rem; line-height:1.5;
}}
.nc-shows {{
  background:{LIGHT}; border-radius:6px; padding:.5rem .8rem; margin:.7rem 0 .2rem;
  font-size:.84rem; color:{NAVY}; display:flex; gap:.5rem; align-items:baseline;
  max-width:62rem;
}}
.nc-shows b {{ color:{MID}; font-weight:650; white-space:nowrap; }}

/* ---- section heading with a hairline rule --------------------------- */
.nc-sec {{ margin:1.5rem 0 .15rem; }}
.nc-sec .nc-t {{
  font-size:1.08rem; font-weight:640; color:{NAVY};
  display:flex; align-items:center; gap:.4rem;
}}
.nc-sec .nc-d {{ font-size:.86rem; color:{INK_2}; margin-top:.2rem; max-width:62rem; line-height:1.45; }}
.nc-sec .nc-hr {{ height:1px; background:{GRID}; margin:.55rem 0 .1rem; }}

/* ---- chips, notes, tooltips ----------------------------------------- */
.nc-chip {{
  border-radius:4px; padding:.13rem .5rem; font-size:.78rem; font-weight:600;
  white-space:nowrap; display:inline-block;
}}
.nc-note {{
  font-size:.8rem; color:{GREY}; border-left:2px solid {GRID};
  padding-left:.75rem; margin:.35rem 0 .9rem; line-height:1.5;
}}
.nc-caveat {{
  font-size:.83rem; color:{INK_2}; background:#FBF3DF;
  border-left:3px solid {AMBER}; padding:.6rem .85rem; border-radius:6px;
  margin:.45rem 0 .9rem; line-height:1.45;
}}
.nc-fail {{
  background:#FAE7E2; border:1px solid #EBC6BC; border-left:4px solid {CORAL};
  border-radius:8px; padding:.85rem 1.05rem; margin:.6rem 0;
  color:#8E3221; font-size:.9rem; line-height:1.5;
}}
.nc-tip {{
  display:inline-flex; align-items:center; justify-content:center;
  width:14px; height:14px; border-radius:50%; background:{LIGHT}; color:{MID};
  font-size:9.5px; font-weight:700; font-style:normal; cursor:help;
  border:1px solid {LINE}; position:relative; text-transform:none; letter-spacing:0;
  flex:0 0 auto;
}}
.nc-tip:hover, .nc-tip:focus {{ background:{MID}; color:#fff; border-color:{MID}; outline:none; }}
.nc-tip::after {{
  content:attr(data-tip); position:absolute; bottom:150%; left:50%;
  transform:translateX(-50%); width:270px; background:{NAVY}; color:#fff;
  font-size:.74rem; font-weight:400; line-height:1.45; letter-spacing:.01em;
  padding:.5rem .65rem; border-radius:6px; text-align:left;
  opacity:0; visibility:hidden; transition:opacity .14s ease; z-index:1000;
  box-shadow:0 4px 16px rgba(27,42,58,.22); pointer-events:none;
}}
.nc-tip:hover::after, .nc-tip:focus::after {{ opacity:1; visibility:visible; }}

/* ---- empty state ----------------------------------------------------- */
.nc-empty {{
  border:1px dashed {LINE}; border-radius:10px; background:{SURFACE};
  padding:1.6rem 1.2rem; text-align:center; margin:.6rem 0 1rem;
}}
.nc-empty .nc-t {{ font-size:1.0rem; font-weight:640; color:{NAVY}; margin:.55rem 0 .25rem; }}
.nc-empty .nc-d {{ font-size:.86rem; color:{INK_2}; max-width:34rem; margin:0 auto; line-height:1.5; }}
.nc-empty .nc-h {{ font-size:.79rem; color:{GREY}; margin-top:.55rem; }}

/* ---- grid cell in the department x entity matrix --------------------- */
.nc-cell {{
  border-radius:6px; padding:.5rem .6rem; line-height:1.3;
  border-left:3px solid var(--nc-edge,{GREY});
  transition:box-shadow .16s ease;
}}
.nc-cell:hover {{ box-shadow:0 2px 10px rgba(42,66,99,.12); }}

/* ---- immediate feedback on interactive elements ---------------------- */
.stSlider [data-baseweb="slider"] div[role="slider"] {{ transition:box-shadow .14s ease; }}
.stSlider [data-baseweb="slider"] div[role="slider"]:hover,
.stSlider [data-baseweb="slider"] div[role="slider"]:focus {{
  box-shadow:0 0 0 6px rgba(58,107,149,.18);
}}
div[data-testid="stMetric"], div[data-testid="stExpander"] details {{
  transition:border-color .16s ease, box-shadow .16s ease;
}}
div[data-testid="stExpander"] details:hover {{ border-color:{PALE}; }}
button[kind], .stDownloadButton button {{ transition:transform .12s ease, box-shadow .12s ease; }}
button[kind]:active, .stDownloadButton button:active {{ transform:translateY(1px); }}

/* top navigation reads as a deck section rail, not a browser tab strip */
header[data-testid="stHeader"] {{ border-bottom:1px solid {GRID}; }}
</style>
"""


def inject_css() -> None:
    """Inject the component stylesheet. Idempotent; every page calls it once."""
    st.html(_CSS)


def page_shell(title: str, standfirst: str, what_it_shows: str) -> None:
    """The opening block every page shares.

    ``what_it_shows`` is the deck's "what this shows" line: one sentence, so a
    viewer who lands mid-demo is never unsure what is on screen.
    """
    inject_css()
    sidebar()
    st.html(
        f"<div class='nc-head'><h1>{html.escape(title)}</h1>"
        f"<div class='nc-rule'></div>"
        f"<p class='nc-stand'>{standfirst}</p></div>"
        f"<div class='nc-shows'><b>What this shows</b><span>{what_it_shows}</span></div>"
    )


def section(title: str, description: str = "", tooltip: str | None = None) -> None:
    """A titled section with a hairline rule — one finding per section."""
    desc = f"<div class='nc-d'>{description}</div>" if description else ""
    st.html(
        f"<div class='nc-sec'><div class='nc-t'>{html.escape(title)}{_tip_attr(tooltip)}</div>"
        f"{desc}<div class='nc-hr'></div></div>"
    )


def sidebar() -> None:
    """The standing sidebar rail: the two rules, data health, provenance.

    Navigation lives at the top of the window (``st.navigation(position='top')``),
    so the sidebar carries only what must be true on every page.
    """
    with st.sidebar:
        st.html(
            f"<div style='font-size:1.02rem;font-weight:650;color:{NAVY};'>"
            f"NovaCorp attrition risk</div>"
            f"<div style='width:40px;height:3px;background:{BLUE};border-radius:2px;"
            f"margin:.4rem 0 .5rem;'></div>"
        )
        st.caption(
            "Four evidence signals, one scoring engine, recomputed from the raw CSVs "
            "on every load."
        )

        st.markdown("**Two rules this product holds**")
        st.caption(
            "**No demographic field** — gender, age band and cultural background are "
            "dropped at load and appear in no filter, column or score."
        )
        st.caption(
            "**No individual view** — the divergence flag is reported at cohort level "
            "only, and manager rollups are suppressed below eight reports."
        )

        data_health_panel()

        st.caption(
            "Source: `0_case/Accenture_Case_Comp_Data`. Method: `experiments.ipynb` "
            "frozen spec, reconciled in `reports/SOURCE_MAP_and_RECONCILIATION.md`."
        )


def data_health_panel() -> None:
    """Collapsed row-count check against what the notebooks recorded.

    A swapped or stale CSV does not throw — it quietly changes a headline. This
    makes that visible before the headline is quoted on a slide.
    """
    import data_loader as dl

    try:
        health = dl.data_health()
        exclusion = dl.demographic_exclusion_holds()
    except Exception as exc:  # never take the sidebar down over a health check
        _log.warning("data health panel unavailable: %s", exc)
        st.caption(":material/error: Data health check unavailable.")
        return

    all_ok = all(r["ok"] for r in health) and exclusion["holds"]
    label = "Data health · all checks pass" if all_ok else "Data health · review"
    icon = ":material/verified:" if all_ok else ":material/warning:"

    with st.expander(label, icon=icon):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "File": r["file"].replace(".csv", ""),
                        "Rows": r["rows"],
                        "Expected": r["expected"],
                        "": "✓" if r["ok"] else f"{r['delta']:+,}",
                    }
                    for r in health
                ]
            ),
            hide_index=True,
            width="stretch",
            column_config={
                "Rows": st.column_config.NumberColumn(format="%d"),
                "Expected": st.column_config.NumberColumn(format="%d"),
            },
        )
        if all_ok:
            st.caption(
                "Row counts match the notebooks exactly, and `gender`, `age_band` and "
                "`cultural_background` are absent from the loaded employee frame — "
                "checked at runtime, not just asserted."
            )
        else:
            if not exclusion["holds"]:
                st.error(
                    "Demographic columns are present on the loaded frame: "
                    + ", ".join(f"`{c}`" for c in exclusion["present"]),
                    icon=":material/block:",
                )
            off = [r for r in health if not r["ok"]]
            if off:
                st.warning(
                    "Row counts differ from the notebooks for "
                    + ", ".join(f"`{r['file']}`" for r in off)
                    + ". Every figure in this app is recomputed from these files, so the "
                    "numbers on screen will not match the deck. Check whether a CSV has "
                    "been re-cut or swapped before quoting anything.",
                    icon=":material/warning:",
                )


# ================================================================ components
def stat_tile(
    label: str,
    value: str,
    caption: str = "",
    accent: str = BLUE,
    tooltip: str | None = None,
    delta: str | None = None,
    delta_color: str | None = None,
) -> None:
    """The card. Every stat callout in the app is this component.

    ``tooltip`` is the deck's "what this shows / what it does not show" line and
    renders as a hover bubble, not a caption — the honesty about limits stays
    attached to the number rather than living only on a slide.
    """
    delta_html = (
        f"<div class='nc-delta' style='color:{delta_color or GREY};'>{delta}</div>"
        if delta
        else ""
    )
    cap = f"<div class='nc-sub'>{caption}</div>" if caption else ""
    st.html(
        f"<div class='nc-card' style='--nc-accent:{accent};'>"
        f"<div class='nc-label'>{html.escape(label)}{_tip_attr(tooltip)}</div>"
        f"<div class='nc-value'>{value}</div>{delta_html}{cap}</div>"
    )


def hero_tile(
    label: str,
    value: str,
    caption: str = "",
    delta: str | None = None,
    delta_color: str | None = None,
    tooltip: str | None = None,
) -> None:
    """The oversized headline number, animated on change.

    Used once per page at most. The value animates because Streamlit only
    re-renders the node when the rendered text actually changes — so a live
    audience sees the recalculation happen instead of catching a silent swap.
    """
    delta_html = (
        f"<div class='nc-delta' style='color:{delta_color or GREY};'>{delta}</div>"
        if delta
        else ""
    )
    cap = f"<div class='nc-sub'>{caption}</div>" if caption else ""
    st.html(
        f"<div class='nc-hero'><div class='nc-label'>{html.escape(label)}"
        f"{_tip_attr(tooltip)}</div>"
        f"<div class='nc-value'>{value}</div>{delta_html}"
        f"<div class='nc-rule'></div>{cap}</div>"
    )


def tier_chip(tier: str) -> str:
    """Tier as an inline chip: fill + glyph + word, so colour never carries it alone."""
    tier = tier if tier in TIER_ICON else "Insufficient data"
    return (
        f"<span class='nc-chip' style='background:{TIER_FILL[tier]};color:{TIER_INK[tier]};'>"
        f"{TIER_ICON[tier]} {tier}</span>"
    )


def tier_legend() -> None:
    """The four tiers with what each one means, spelled out."""
    chips = " &nbsp; ".join(tier_chip(t) for t in ["High", "Watch", "Low", "Insufficient data"])
    st.html(
        f"<div style='font-size:.79rem;color:{GREY};line-height:2.0;'>{chips}"
        f"<span style='margin-left:.9rem;'>↑ improving &nbsp;·&nbsp; → stable &nbsp;·&nbsp; "
        f"↓ worsening &nbsp;·&nbsp; · no trend yet</span></div>"
    )


def trend_badge(trend: str) -> str:
    """The engine's trend string, rendered with arrows that no tier reuses."""
    glyph, word, colour = TREND_RENDER.get(trend, ("·", trend, GREY))
    return f"<span style='color:{colour};font-weight:600;'>{glyph} {word}</span>"


def empty_state(
    title: str = "No data for this combination",
    body: str = "Nothing matches the filters currently selected.",
    hint: str = "Clear one filter to widen the view.",
) -> None:
    """The intentional empty state — a designed panel, never a blank page.

    The illustration is the deck's own decorative motif: concentric pale-blue
    circles, here drawn open to read as "nothing inside".
    """
    st.html(
        f"""
        <div class='nc-empty'>
          <svg width="62" height="62" viewBox="0 0 62 62" role="img"
               aria-label="Empty result">
            <circle cx="31" cy="31" r="28" fill="{LIGHT}"/>
            <circle cx="31" cy="31" r="19" fill="none" stroke="{PALE}"
                    stroke-width="2" stroke-dasharray="4 5"/>
            <circle cx="31" cy="31" r="8" fill="none" stroke="{MID}" stroke-width="2"/>
            <line x1="37" y1="37" x2="45" y2="45" stroke="{MID}"
                  stroke-width="2.4" stroke-linecap="round"/>
          </svg>
          <div class='nc-t'>{html.escape(title)}</div>
          <div class='nc-d'>{body}</div>
          <div class='nc-h'>{html.escape(hint)}</div>
        </div>
        """
    )


def assumption(text: str) -> None:
    st.html(f"<div class='nc-note'>{text}</div>")


def caveat(text: str) -> None:
    st.html(f"<div class='nc-caveat'>{text}</div>")


def failure(what: str, detail: str = "") -> None:
    """The in-app failure card. A traceback never reaches the screen."""
    extra = f"<div style='margin-top:.35rem;font-size:.8rem;opacity:.85;'>{html.escape(detail)}</div>"
    st.html(
        f"<div class='nc-fail'><b>{html.escape(what)} could not be shown.</b> "
        f"The rest of the page is unaffected — the underlying figures are unchanged. "
        f"Details are in the server log.{extra if detail else ''}</div>"
    )


@contextlib.contextmanager
def guard(what: str):
    """Render-time error boundary around one block of a page.

    A page is a sequence of independent findings. If one of them cannot be
    built — an empty filter reaching a groupby, a cohort with no rows — the
    others should still render, and the audience should see a sentence rather
    than a stack trace.
    """
    try:
        yield
    except Exception as exc:
        _log.error("%s failed: %s\n%s", what, exc, traceback.format_exc())
        failure(what, f"{type(exc).__name__}: {exc}")


def explain_signals(breakdown: dict) -> None:
    """Render the full 'why' behind a composite tier.

    Every page that shows a tier calls this. The score never travels without it.
    """
    for sig in breakdown["signals"]:
        ink = SIGNAL_STATUS_INK.get(sig.status, GREY)
        fill = SIGNAL_STATUS_FILL.get(sig.status, "#ECEFF3")
        points = "" if not sig.available else f" · {sig.severity} pt"
        st.html(
            f"<div style='margin:.6rem 0 .75rem;padding-left:.75rem;"
            f"border-left:3px solid {ink};'>"
            f"<div style='margin-bottom:.18rem;'>"
            f"<span class='nc-chip' style='background:{fill};color:{ink};"
            f"font-size:.72rem;'>{sig.status}</span>"
            f"<span style='color:{GREY};font-size:.77rem;'> &nbsp;{sig.name} · "
            f"{sig.evidence}{points}</span></div>"
            f"<div style='color:{INK};font-size:.94rem;line-height:1.4;'>{sig.headline}</div>"
            f"<div style='color:{INK_2};font-size:.83rem;line-height:1.45;margin-top:.15rem;'>"
            f"{sig.detail}</div></div>"
        )
    st.html(
        f"<div style='font-size:.8rem;color:{GREY};line-height:1.45;"
        f"background:{LIGHT};border-radius:6px;padding:.55rem .8rem;'>"
        f"<b style='color:{NAVY};'>Composite {breakdown['score']}/{breakdown['max_score']} → "
        f"{breakdown['tier']}.</b> {breakdown['rule']}</div>"
    )


def footer(text: str) -> None:
    st.html(
        f"<hr style='border:none;border-top:1px solid {GRID};margin:2rem 0 .8rem;'>"
        f"<div style='font-size:.75rem;color:{GREY};line-height:1.55;'>{text}</div>"
    )


def ethics_note() -> None:
    st.caption(
        "No demographic field (gender, age band, cultural background) is used anywhere in "
        "this product — as a model input, a filter, a sort or a column. Those fields are "
        "dropped at the data-loading boundary. They were audited for disparity during the "
        "analysis and none was found; they were never used to predict or target, and they "
        "are not used here."
    )


def download_table(
    df: pd.DataFrame, filename: str, label: str = "Download this table (CSV)"
) -> None:
    """Download button that stays disabled rather than handing over an empty file."""
    if df is None or df.empty:
        st.button(label, disabled=True, help="Nothing to download for the current view.")
        return
    st.download_button(
        label,
        df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        icon=":material/download:",
    )
