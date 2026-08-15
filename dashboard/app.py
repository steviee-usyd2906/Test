"""NovaCorp attrition-risk dashboard — entry point, navigation and startup guard.

Run with::

    streamlit run app.py

Everything on the four pages is recomputed from the four source CSVs using the
frozen spec in ``experiments.ipynb``. Nothing is a stored constant.

Two things happen here before any page renders:

1. **Source validation.** All four CSVs must exist and carry the columns the
   engine needs. If they do not, this page says so in one actionable message —
   rather than letting a ``KeyError`` surface from inside a scoring function
   halfway through a presentation.
2. **A single warm-up load.** ``load_raw()`` is called once, so the disk read and
   date parsing happen at startup with a visible spinner instead of on the first
   click of whichever page the demo opens on.
"""
from __future__ import annotations

import pathlib
import sys

import streamlit as st

# Pages import the engine modules by name; make sure the app directory is
# importable regardless of the working directory Streamlit was launched from.
APP_DIR = pathlib.Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

st.set_page_config(
    page_title="NovaCorp attrition risk",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

import data_loader as dl  # noqa: E402 — must follow the sys.path fix above
import ui  # noqa: E402


def _fail_closed(message: str) -> None:
    """Render the startup failure page and stop. No traceback reaches the UI."""
    ui.inject_css()
    st.html(
        f"<div class='nc-head'><h1>NovaCorp attrition risk</h1>"
        f"<div class='nc-rule'></div>"
        f"<p class='nc-stand'>The dashboard could not start, because it could not read "
        f"its source data.</p></div>"
    )
    st.error(message, icon=":material/database_off:")
    st.caption(
        "Nothing else on this page depends on the data, so this is the only message "
        "you will see. Once the files are in place, refresh the browser — no restart "
        "is needed."
    )
    st.stop()


try:
    dl.validate_sources()
    dl.load_raw()
except dl.DataSourceError as exc:
    _fail_closed(str(exc))
except Exception as exc:  # anything unforeseen still fails closed and readable
    _fail_closed(
        f"Unexpected problem while loading the source data: "
        f"**{type(exc).__name__} — {exc}**\n\n"
        "**Fix:** confirm the four case CSVs in `0_case/Accenture_Case_Comp_Data` are "
        "the original files and are not open in another program."
    )

# Section language matches how the team talks about these in the pitch.
PAGES = [
    st.Page(
        "app_pages/1_executive_overview.py",
        title="Overview",
        icon=":material/dashboard:",
        default=True,
    ),
    st.Page("app_pages/2_risk_radar.py", title="Risk radar", icon=":material/radar:"),
    st.Page("app_pages/3_financial_simulator.py", title="Simulator", icon=":material/tune:"),
    st.Page(
        "app_pages/4_migration_tracker.py",
        title="Migration tracker",
        icon=":material/timeline:",
    ),
]

# Top-level navigation rather than the sidebar list: the four sections read as
# the deck's sections, and the sidebar is left to carry the product's two rules
# and the data-health check.
nav = st.navigation(PAGES, position="top")
nav.run()
