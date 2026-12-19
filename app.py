"""LeakLens - AI Data Leakage Detector (Streamlit app)

Run:  streamlit run app.py
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from gauge import gauge_html
from leaklens import __version__
from leaklens.analyzer import ai_inputs, analyze_project, attach_ai_review, audit_context, read_dataset
from leaklens.fetch import FetchError, fetch
from leaklens.notebook_export import code_to_ipynb
from leaklens.code_checks import run_code_checks
from leaklens.llm_reviewer import PROVIDERS, best_model, chat_reply, default_key, list_models, run_ai_review
from leaklens.models import Severity
from leaklens.notebook_parser import parse_notebook_bytes

HERE = Path(__file__).parent
DEMO = HERE / "demo"

st.set_page_config(page_title="LeakLens", page_icon="🔍", layout="wide", initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------- design tokens
INK, SURFACE, SURFACE2, LINE = "#F6F5F2", "#FFFFFF", "#F0EFEB", "#E3E1DB"
TEXT, MUTED, ACCENT = "#1C2430", "#6B7280", "#0E7CA8"
SEV_COLOR = {"High": "#D93F45", "Medium": "#D98200", "Low": "#B8920F"}
SAFE = "#18965A"
FONT = "Manrope, 'Segoe UI', sans-serif"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, .stApp, .stApp p, .stApp label, .stApp button, .stApp input, .stApp li, .stApp h1, .stApp h2, .stApp h3 {{
    font-family: {FONT};
}}
.stApp code, .stApp pre, .stApp pre * {{ font-family: 'JetBrains Mono', Consolas, monospace !important; }}
.stApp {{ background: {INK}; color: {TEXT}; }}

/* hide default Streamlit chrome */
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], footer {{ display: none !important; }}
[data-testid="stMainBlockContainer"] {{ padding: 1.2rem 2.4rem 4rem; max-width: 1280px; }}

/* top bar */
.ll-brand {{ display:flex; align-items:center; gap:12px; }}
.ll-brand b {{ font-size:1.35rem; font-weight:800; letter-spacing:-0.02em; color:{TEXT}; }}
.ll-brand span {{ color:{MUTED}; font-size:0.85rem; padding-left:12px; border-left:1px solid {LINE}; }}
.ll-status {{ display:inline-flex; align-items:center; gap:8px; color:{MUTED}; font-size:0.85rem;
             padding:7px 14px; border:1px solid {LINE}; border-radius:999px; float:right; margin-top:2px; }}
.ll-dot {{ width:8px; height:8px; border-radius:50%; display:inline-block; }}
.ll-rule {{ border:none; border-top:1px solid {LINE}; margin:14px 0 28px; }}

/* hero */
.ll-hero h1 {{ font-size:3.1rem; line-height:1.05; font-weight:800; letter-spacing:-0.035em; margin:6px 0 18px; color:{TEXT}; }}
.ll-hero .was {{ color:{MUTED}; text-decoration: line-through; text-decoration-color:{SEV_COLOR['High']};
                 text-decoration-thickness: 5px; }}
.ll-hero .is {{ color:{ACCENT}; }}
.ll-hero p {{ color:{MUTED}; font-size:1.08rem; line-height:1.6; max-width:34em; }}
.ll-steps {{ list-style:none; padding:0; margin:28px 0 0; }}
.ll-steps li {{ display:flex; gap:14px; padding:12px 0; border-top:1px solid {LINE}; color:{TEXT}; font-size:0.98rem; }}
.ll-steps li em {{ font-style:normal; color:{ACCENT}; font-weight:700; min-width:18px; }}
.ll-steps li small {{ display:block; color:{MUTED}; font-size:0.88rem; margin-top:2px; }}

/* panels */
.st-key-upload_panel, .st-key-summary_panel {{
    background:{SURFACE}; border:1px solid {LINE}; border-radius:14px; padding:22px 24px 22px;
}}
.st-key-upload_panel, .st-key-summary_panel, .ll-stat, .ll-bars, [class*="st-key-finding_"], .ll-issue,
[data-testid="stChatMessage"] {{ box-shadow: 0 1px 2px rgba(16,24,40,.05), 0 1px 3px rgba(16,24,40,.06); }}
.ll-panel-title {{ font-weight:700; font-size:1.05rem; margin-bottom:2px; color:{TEXT}; }}
.ll-panel-sub {{ color:{MUTED}; font-size:0.88rem; margin-bottom:12px; }}

[data-testid="stFileUploaderDropzone"] {{ background:{SURFACE2}; border:1.5px dashed {LINE}; border-radius:10px; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color:{ACCENT}; }}
[data-testid="stFileUploaderDropzone"] button {{ background:transparent; border:1px solid {LINE}; color:{TEXT}; }}

/* buttons */
.stButton button, .stDownloadButton button {{ border-radius:10px; font-weight:600; border:1px solid {LINE};
    background:{SURFACE2}; color:{TEXT}; }}
.stButton button:hover, .stDownloadButton button:hover {{ border-color:{ACCENT}; color:{ACCENT}; }}
.stButton button[kind="primary"] {{ background:{ACCENT}; color:#FFFFFF; border:none; padding:0.7rem 1rem; font-size:1rem; }}
.stButton button[kind="primary"]:hover {{ background:#0B6A90; color:#FFFFFF; }}
button:focus-visible {{ outline:2px solid {ACCENT} !important; outline-offset:2px; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap:4px; border-bottom:1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding:10px 16px; color:{MUTED}; font-weight:600; }}
.stTabs [aria-selected="true"] {{ color:{TEXT}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{ACCENT}; }}

/* dashboard */
.ll-verdict {{ font-size:1.65rem; font-weight:800; letter-spacing:-0.02em; line-height:1.2; margin:4px 0 10px; }}
.ll-summary {{ color:#3D4654; line-height:1.65; font-size:0.98rem; max-width:52em; }}
.ll-meta {{ color:{MUTED}; font-size:0.85rem; margin-top:10px; }}
.ll-meta code {{ background:{SURFACE2}; color:{TEXT}; padding:1px 6px; border-radius:4px; }}
.ll-stat {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:12px; padding:16px 18px; height:100%; }}
.ll-stat .n {{ font-size:2rem; font-weight:800; line-height:1; }}
.ll-stat .l {{ color:{MUTED}; font-size:0.85rem; margin-top:6px; }}
.ll-bars {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:12px; padding:16px 20px; }}
.ll-bar-row {{ display:grid; grid-template-columns: 150px 1fr 64px; align-items:center; gap:12px; margin:6px 0; font-size:0.9rem; }}
.ll-bar-row .t {{ color:{MUTED}; }}
.ll-bar-track {{ background:{SURFACE2}; border-radius:6px; height:12px; overflow:hidden; }}
.ll-bar-fill {{ height:100%; border-radius:6px; }}
.ll-bar-row .v {{ font-weight:700; text-align:right; }}
.ll-bars .h {{ font-weight:700; margin-bottom:6px; }}

.ll-issue {{ background:{SURFACE}; border:1px solid {LINE}; border-left:4px solid; border-radius:12px; padding:12px 16px;
    margin-bottom:10px; color:#3D4654; font-size:0.95rem; line-height:1.55; }}
.ll-issue b {{ color:{TEXT}; }}
[data-testid="stChatMessage"] {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:12px; }}
[data-testid="stChatMessage"] h1, [data-testid="stChatMessage"] h2, [data-testid="stChatMessage"] h3 {{
    font-size:1.08rem; font-weight:700; margin:14px 0 6px; padding:0; }}
.stDownloadButton button[kind="primary"] {{ background:{ACCENT}; color:#FFFFFF; border:none; }}

/* findings */
[class*="st-key-finding_"] {{ background:{SURFACE}; border:1px solid {LINE}; border-left-width:4px;
    border-radius:12px; padding:18px 20px 6px; margin-bottom:12px; }}
[class*="st-key-finding_High"] {{ border-left-color:{SEV_COLOR['High']}; }}
[class*="st-key-finding_Medium"] {{ border-left-color:{SEV_COLOR['Medium']}; }}
[class*="st-key-finding_Low"] {{ border-left-color:{SEV_COLOR['Low']}; }}
.ll-f-head {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; }}
.ll-pill {{ font-size:0.75rem; font-weight:700; padding:3px 10px; border-radius:999px; color:#FFFFFF; }}
.ll-f-title {{ font-weight:700; font-size:1.05rem; color:{TEXT}; }}
.ll-f-where {{ color:{MUTED}; font-size:0.85rem; margin-left:auto; }}
.ll-f-body {{ color:#3D4654; line-height:1.6; font-size:0.95rem; margin:10px 0 6px; max-width:60em; }}
.ll-f-body b {{ color:{TEXT}; }}
.ll-ai {{ font-size:0.85rem; color:{ACCENT}; margin-top:4px; }}
[data-testid="stExpander"] {{ border:1px solid {LINE}; border-radius:10px; background:{SURFACE2}; }}
[data-testid="stExpander"] summary {{ color:{TEXT}; }}

.ll-empty {{ text-align:left; color:{MUTED}; padding:28px; border:1px dashed {LINE}; border-radius:12px; }}
.ll-cell-note {{ color:#3D4654; font-size:0.9rem; margin:2px 0 6px; }}
.ll-cell-h {{ font-weight:700; margin-top:14px; }}

[data-testid="stPopover"] button {{ border-radius:999px; }}
[data-testid="stAlert"] {{ border-radius:10px; }}

@media (max-width: 800px) {{
  [data-testid="stMainBlockContainer"] {{ padding:1rem; }}
  .ll-hero h1 {{ font-size:2.2rem; }}
  .ll-bar-row {{ grid-template-columns: 100px 1fr 52px; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important; animation:none !important; }} }}
</style>
""", unsafe_allow_html=True)

LENS_SVG = f"""<svg width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">
<circle cx="14" cy="14" r="10.5" fill="none" stroke="{ACCENT}" stroke-width="3"/>
<path d="M9 15.5 L12.5 12 L15 14.5 L19 10" fill="none" stroke="{TEXT}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
<line x1="22" y1="22" x2="31" y2="31" stroke="{ACCENT}" stroke-width="3.5" stroke-linecap="round"/></svg>"""


def esc(text) -> str:
    return html.escape(str(text))


def md_inline(text: str) -> str:
    """Escape text and turn `code` spans into <code>."""
    parts = esc(text).split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))


def plot_style(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=TEXT, size=13), margin=dict(l=10, r=30, t=10, b=10),
        legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"))
    if fig.layout.title.text:
        fig.update_layout(margin=dict(t=48), title=dict(x=0, xanchor="left", font=dict(size=14, color=TEXT)),
                          legend=dict(y=1.0, yanchor="bottom"))
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, color=MUTED)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, color=MUTED)
    return fig


@st.cache_data(ttl=900, show_spinner=False)
def cached_models(provider: str, key: str) -> list[str]:
    return list_models(provider, key)


# --------------------------------------------------------------------------- top bar
bar_l, bar_r = st.columns([3, 1.4], vertical_alignment="center")
with bar_r:
    s1, s2 = st.columns([1.3, 1], vertical_alignment="center")
    with s2:
        with st.popover("AI settings", width="stretch"):
            st.markdown("**AI reviewer**")
            st.caption("Checks every finding, looks for extra leaks and rewrites your code. "
                       "Groq has a free tier at console.groq.com.")
            provider = st.selectbox("Provider", list(PROVIDERS), index=0)
            server_key = default_key(provider)          # from secrets.toml / environment, never shown
            own_key = st.text_input("API key", type="password",
                                    placeholder="Using the app's built-in key" if server_key else "Paste your key",
                                    help=("This app already has a key, so you can leave this empty. "
                                          "Paste your own key to use it instead." if server_key else
                                          f"Or save it as {PROVIDERS[provider]['env']} in .streamlit/secrets.toml"))
            api_key = own_key.strip() or server_key
            available = cached_models(provider, api_key) if api_key else []
            if available:
                pick = best_model(provider, available)
                model_name = st.selectbox("Model", available, index=available.index(pick),
                                          help="Models your API key can use. The recommended one is selected.")
            else:
                model_name = st.text_input("Model", value=PROVIDERS[provider]["model"])
                if api_key:
                    st.caption("Could not load the model list. Check the key and your internet connection.")
            use_ai = st.toggle("Use AI review", value=bool(api_key))
            st.divider()
            run_impact = st.toggle("Measure score inflation and run model checks", value=True)
            st.divider()
            st.markdown("**Kaggle links** (optional)")
            st.caption("Only needed to load notebooks or datasets from kaggle.com. Create a token under "
                       "Kaggle > Settings > API.")
            kaggle_user = st.text_input("Kaggle username", key="kg_user")
            kaggle_key = st.text_input("Kaggle API key", type="password", key="kg_key")
ai_on = bool(use_ai and api_key)
with s1:
    dot = SAFE if ai_on else MUTED
    label = f"AI review on ({provider.split(' ')[0]})" if ai_on else "Rule checks only"
    st.markdown(f'<div class="ll-status"><i class="ll-dot" style="background:{dot}"></i>{esc(label)}</div>',
                unsafe_allow_html=True)
with bar_l:
    st.markdown(f'<div class="ll-brand">{LENS_SVG}<b>LeakLens</b><span>Data leakage detector for ML notebooks</span></div>',
                unsafe_allow_html=True)
st.markdown('<hr class="ll-rule">', unsafe_allow_html=True)


# --------------------------------------------------------------------------- input state
def load_sample(name: str):
    st.session_state["demo"] = {"nb": (name, (DEMO / name).read_bytes()),
                                "data": ("loan_data.csv", (DEMO / "loan_data.csv").read_bytes())}
    st.session_state.pop("result", None)


result = st.session_state.get("result")
has_input = bool(st.session_state.get("nb_up") or st.session_state.get("data_up") or "demo" in st.session_state)


def upload_widgets():
    nb = st.file_uploader("Notebook (.ipynb) or Python script (.py)", type=["ipynb", "py"], key="nb_up")
    data = st.file_uploader("Dataset used by the notebook", type=["csv", "xlsx", "xls", "parquet", "json"], key="data_up")
    with st.expander("Or load from a link (GitHub or Kaggle)"):
        nb_url = st.text_input("Notebook link", placeholder="https://github.com/<user>/<repo>/blob/main/model.ipynb",
                               key="nb_url")
        data_url = st.text_input("Dataset link (optional)", placeholder="https://github.com/.../data.csv  or  "
                                 "https://www.kaggle.com/datasets/<owner>/<name>", key="data_url")
        if st.button("Load from links", width="stretch", disabled=not (nb_url or data_url)):
            loaded = {"nb": None, "data": None}
            try:
                with st.spinner("Downloading..."):
                    if nb_url:
                        loaded["nb"] = fetch(nb_url, "notebook", kaggle_user, kaggle_key)
                    if data_url:
                        loaded["data"] = fetch(data_url, "dataset", kaggle_user, kaggle_key)
            except FetchError as exc:
                st.error(str(exc))
            else:
                st.session_state["demo"] = loaded
                st.session_state.pop("result", None)
                st.rerun()
    st.caption("No files at hand? Open a sample project:")
    b1, b2 = st.columns(2)
    if b1.button("Leaky sample (100% accuracy)", width="stretch"):
        load_sample("1_leaky_loan_model.ipynb")
        st.rerun()
    if b2.button("Fixed sample", width="stretch"):
        load_sample("2_fixed_loan_model.ipynb")
        st.rerun()
    return nb, data


if not has_input:
    hero, panel = st.columns([1.15, 1], gap="large")
    with panel:
        with st.container(key="upload_panel"):
            st.markdown('<div class="ll-panel-title">Audit a project</div>'
                        '<div class="ll-panel-sub">Files are only used for this audit and are not saved. The AI review '
                        '(if turned on) sends the code and a column summary to the AI provider.</div>', unsafe_allow_html=True)
            nb_file, data_file = upload_widgets()
    with hero:
        st.markdown(f"""
<div class="ll-hero">
  <h1>Your notebook says <span class="was">100%</span>.<br>The honest number is <span class="is">73%</span>.</h1>
  <p>Data leakage lets a model peek at the answers during training. The code runs, the score looks great,
     and the model fails on real data. LeakLens reads your notebook and your dataset, finds every leak,
     measures how much of the score is fake and shows the fix.</p>
  <ol class="ll-steps">
    <li><em>1</em><div>Upload the notebook<small>LeakLens reads the code without running it.</small></div></li>
    <li><em>2</em><div>Add the dataset<small>Each column is tested for hidden answers, duplicates and overlap.</small></div></li>
    <li><em>3</em><div>Get the audit<small>Risk score, honest accuracy, and corrected code for every problem.</small></div></li>
  </ol>
</div>""", unsafe_allow_html=True)
else:
    with st.expander("Change files", expanded=False):
        nb_file, data_file = upload_widgets()
        if "demo" in st.session_state and st.button("Close loaded project"):
            st.session_state.pop("demo", None)
            st.session_state.pop("result", None)
            st.rerun()

nb_name = nb_bytes = data_name = data_bytes = None
if nb_file is not None:
    nb_name, nb_bytes = nb_file.name, nb_file.getvalue()
if data_file is not None:
    data_name, data_bytes = data_file.name, data_file.getvalue()
if nb_bytes is None and data_bytes is None and "demo" in st.session_state:
    if st.session_state["demo"].get("nb"):
        nb_name, nb_bytes = st.session_state["demo"]["nb"]
    if st.session_state["demo"].get("data"):
        data_name, data_bytes = st.session_state["demo"]["data"]

if nb_bytes is None and data_bytes is None:
    st.stop()

# --------------------------------------------------------------------------- configure + run
df = None
if data_bytes is not None:
    try:
        df = read_dataset(data_bytes, data_name)
    except Exception as exc:
        st.error(f"The dataset could not be read: {exc}. Save it as CSV (UTF-8) and upload it again.")
        st.stop()

guess = None
if nb_bytes is not None:
    try:
        guess = run_code_checks(parse_notebook_bytes(nb_bytes, nb_name))[1].target_guess
    except ValueError as exc:
        st.error(f"{exc} Upload a .ipynb file saved from Jupyter, or a .py script.")
        st.stop()

c_files, c_target, c_go = st.columns([1.3, 1.2, 1], vertical_alignment="bottom")
with c_files:
    names = " and ".join(f"<code>{esc(n)}</code>" for n in (nb_name, data_name) if n)
    shape = f"<br>{len(df):,} rows, {df.shape[1]} columns" if df is not None else ""
    st.markdown(f'<div class="ll-meta" style="font-size:0.95rem">Ready to audit {names}{shape}</div>',
                unsafe_allow_html=True)
    if df is None:
        st.markdown(f'<div class="ll-meta" style="color:{SEV_COLOR["Medium"]}">No dataset added, so leaky columns, '
                    f'duplicates and the impact test are skipped. Add the CSV under <b>Change files</b>.</div>',
                    unsafe_allow_html=True)
    elif nb_bytes is None:
        st.markdown(f'<div class="ll-meta" style="color:{SEV_COLOR["Medium"]}">No notebook added, so only the '
                    f'dataset is checked. Add the notebook under <b>Change files</b>.</div>', unsafe_allow_html=True)
target = None
with c_target:
    if df is not None:
        cols = list(df.columns)
        idx = cols.index(guess) if guess in cols else len(cols) - 1
        target = st.selectbox("Column the model predicts", cols, index=idx,
                              help="Found automatically in the notebook code when possible.")
with c_go:
    run = st.button("Run leakage audit", type="primary", width="stretch")

if run:
    st.session_state["chat"] = []
    with st.spinner("Reading the code, testing every column and running model checks..."):
        result = analyze_project(nb_bytes or b"", nb_name or "", df, data_name or "", target, run_impact)
        if target and target == guess:
            result.target_source = "found in the notebook code"
    if ai_on:
        with st.spinner(f"The AI reviewer ({model_name}) is reading your notebook..."):
            nb_text, ds_text = ai_inputs(result, df)
            review = run_ai_review(provider, api_key, nb_text, ds_text, result.findings, model_name)
        attach_ai_review(result, review)
    st.session_state["result"] = result

if result is None:
    st.stop()


# --------------------------------------------------------------------------- dashboard
st.markdown('<hr class="ll-rule">', unsafe_allow_html=True)
if result.ai and not result.ai.ok:
    st.warning(f"AI review did not run: {result.ai.error} The rule-based audit below is complete.")

score = result.risk_score
score_color = SEV_COLOR["High"] if score >= 40 else SEV_COLOR["Medium"] if score >= 10 else SAFE
counts = result.counts()
imp = result.impact
verdict, _, advice = result.verdict.partition(": ")

# speed-test style dial: needle sweeps to the risk score, then the readouts count up
readouts = []
if imp and imp.get("naive") and imp.get("clean") and score == 0:
    m = next(iter(imp["naive"]))
    readouts = [
        {"label": f"Honest {m}", "value": round(imp["clean"].get(m, 0), 3), "decimals": 3, "color": SAFE},
        {"label": "Dataset traps handled", "value": len(result.resolved), "decimals": 0, "color": ACCENT},
        {"label": "Problems found", "value": 0, "decimals": 0, "color": SAFE},
    ]
elif imp and imp.get("naive") and imp.get("clean"):
    m = next(iter(imp["naive"]))
    a, b = imp["naive"][m], imp["clean"].get(m, 0)
    fake = max(0.0, (a - b) / a * 100) if a > 0 else 0.0
    readouts = [
        {"label": f"Reported {m}", "value": round(a, 3), "decimals": 3, "color": SEV_COLOR["High"]},
        {"label": f"Honest {m}", "value": round(b, 3), "decimals": 3, "color": SAFE},
        {"label": "Fake part of the score", "value": round(fake, 1), "decimals": 0, "suffix": "%", "color": SEV_COLOR["Medium"]},
    ]
else:
    readouts = [{"label": "Findings", "value": sum(counts.values()), "decimals": 0, "color": TEXT},
                {"label": "High severity", "value": counts["High"], "decimals": 0, "color": SEV_COLOR["High"]},
                {"label": "Medium severity", "value": counts["Medium"], "decimals": 0, "color": SEV_COLOR["Medium"]}]
components.html(gauge_html(score, verdict, readouts, counts), height=372, scrolling=False)

with st.container(key="summary_panel"):
    tgt = (f'Target <code>{esc(result.target)}</code> ({esc(result.target_source)})' if result.target else "")
    st.markdown(f'<div class="ll-summary">{md_inline(advice.capitalize() + ". " if advice else "")}'
                f'{md_inline(result.summary_text())}</div><div class="ll-meta">{tgt}</div>',
                unsafe_allow_html=True)

st.write("")
active = result.active_findings()
tabs = st.tabs([f"Findings ({len(active)})", "Score inflation", "Data health", "Drift", "Fairness", "Model check",
                "Notebook", "Columns", "Fixed code", "Ask AI", "Report"])
ins = result.insights or {}

# ---- findings ------------------------------------------------------------
with tabs[0]:
    if not active:
        st.markdown(f'<div class="ll-empty"><b style="color:{SAFE}">No leakage found.</b> '
                    'The checks found nothing that lets the model see test data or future information.</div>',
                    unsafe_allow_html=True)
    rule_count = len(result.findings) - (len(result.ai.additional) if result.ai and result.ai.ok else 0)
    idx_of = {id(f): i for i, f in enumerate(result.findings)}
    shown = st.segmented_control("Severity", ["High", "Medium", "Low"], selection_mode="multi",
                                 default=["High", "Medium", "Low"], label_visibility="collapsed")
    for n, f in enumerate(sorted(active, key=lambda x: x.severity.rank)):
        if f.severity.value not in (shown or []):
            continue
        with st.container(key=f"finding_{f.severity.value}_{n}"):
            where = esc(f.location) if f.location else ""
            origin = "AI reviewer" if f.source == "llm" else f.category + " check"
            ai_line = ""
            i = idx_of.get(id(f))
            if result.ai and result.ai.ok and i is not None and i < rule_count and i in result.ai.verdicts:
                verdict_ai, reason = result.ai.verdicts[i]
                ai_line = f'<div class="ll-ai">AI reviewer {esc(verdict_ai.replace("_", " "))}: {md_inline(reason)}</div>'
            st.markdown(f"""
<div class="ll-f-head"><span class="ll-pill" style="background:{SEV_COLOR[f.severity.value]}">{f.severity.value}</span>
<span class="ll-f-title">{md_inline(f.title)}</span><span class="ll-f-where">{where}{', ' if where else ''}{esc(origin)}</span></div>
<div class="ll-f-body"><b>What is wrong.</b> {md_inline(f.explanation)}<br><b>How to fix it.</b> {md_inline(f.fix)}</div>
{ai_line}""", unsafe_allow_html=True)
            if f.evidence or f.fix_code:
                with st.expander("Show evidence and corrected code"):
                    if f.evidence:
                        st.caption("Evidence")
                        st.code(f.evidence, language="python" if f.category == "Code" else None)
                    if f.fix_code:
                        st.caption("Corrected code")
                        st.code(f.fix_code, language="python")

    if result.ai and result.ai.ok:
        fps = [(i, f) for i, f in enumerate(result.findings[:rule_count])
               if result.ai.verdicts.get(i, ("",))[0] == "false_positive"]
        if fps:
            with st.expander(f"{len(fps)} finding(s) the AI reviewer judged to be false alarms"):
                for i, f in fps:
                    st.markdown(f"- **{f.title}**: {result.ai.verdicts[i][1]}")
    if result.resolved:
        with st.expander(f"{len(result.resolved)} dataset problem(s) your notebook already handles"):
            for f in result.resolved:
                st.markdown(f"- **{f.title}**: handled in the notebook (column dropped, duplicates removed "
                            f"or a safe split used).")

# ---- impact ----------------------------------------------------------------
with tabs[1]:
    if not imp:
        st.markdown('<div class="ll-empty">Add a dataset and turn on the impact test in AI settings to measure '
                    'how much leakage inflates the score.</div>', unsafe_allow_html=True)
    elif imp.get("error"):
        st.warning(f"The impact test could not run: {imp['error']}")
    else:
        st.markdown(f'<div class="ll-summary">LeakLens trained the same gradient-boosting model twice. '
                    f'The <b style="color:{SEV_COLOR["High"]}">careless setup</b> uses every column, keeps duplicates and '
                    f'splits at random. The <b style="color:{SAFE}">leaks removed</b> setup drops leaky and ID columns, '
                    f'removes duplicates and uses a {md_inline(imp["split"])}.</div>', unsafe_allow_html=True)
        metrics = list(imp["naive"])
        fig = go.Figure([
            go.Bar(name="Careless setup", x=metrics, y=[imp["naive"][m] for m in metrics], marker_color=SEV_COLOR["High"],
                   text=[f"{imp['naive'][m]:.3f}" for m in metrics], textposition="outside"),
            go.Bar(name="Leaks removed", x=metrics, y=[imp["clean"].get(m, 0) for m in metrics], marker_color=SAFE,
                   text=[f"{imp['clean'].get(m, 0):.3f}" for m in metrics], textposition="outside"),
        ])
        fig.update_layout(barmode="group", yaxis_range=[0, 1.12], bargap=0.35)
        st.plotly_chart(plot_style(fig, 380), width="stretch", config={"displayModeBar": False})
        st.markdown(f'<div class="ll-meta">Columns removed: {esc(", ".join(imp["dropped_columns"]) or "none")}. '
                    f'Duplicate rows removed: {imp["duplicates_removed"]}. Rows used: {imp["rows_used"]:,}.</div>',
                    unsafe_allow_html=True)

def _no_data(msg="Add a dataset and keep <b>Measure score inflation and run model checks</b> on in AI settings."):
    st.markdown(f'<div class="ll-empty">{msg}</div>', unsafe_allow_html=True)


def _err(section):
    st.warning(f"This check could not run on your data: {section['error']}")


def _note_card(level: str, title: str, body: str):
    col = SEV_COLOR["Medium"] if level == "Warning" else ACCENT if level == "Info" else SEV_COLOR["High"]
    st.markdown(f'<div class="ll-issue" style="border-left-color:{col}"><span class="ll-pill" style="background:{col}">'
                f'{esc(level)}</span> <b>{md_inline(title)}</b><div>{md_inline(body)}</div></div>',
                unsafe_allow_html=True)


def _big(value: str, label: str, color: str):
    st.markdown(f'<div class="ll-stat"><div class="n" style="color:{color}">{value}</div>'
                f'<div class="l">{label}</div></div>', unsafe_allow_html=True)


# ---- data health -----------------------------------------------------------
with tabs[2]:
    h = ins.get("health")
    if not h:
        _no_data()
    elif "error" in h:
        _err(h)
    else:
        hs = h["score"]
        hcol = SAFE if hs >= 85 else SEV_COLOR["Medium"] if hs >= 60 else SEV_COLOR["High"]
        a1, a2, a3 = st.columns([1, 1, 2.2])
        with a1:
            _big(f"{hs}", "data health / 100", hcol)
        with a2:
            warn = sum(1 for i in h["issues"] if i["level"] == "Warning")
            _big(f"{warn} / {len(h['issues'])}", "warnings / all notes", SEV_COLOR["Medium"] if warn else SAFE)
        with a3:
            st.markdown('<div class="ll-summary">Data quality problems are not leakage, but they make every score less '
                        'reliable. This checks missing values, constant columns, numbers stored as text, extreme '
                        'outliers and class imbalance.</div>', unsafe_allow_html=True)
        st.write("")
        if not h["issues"]:
            st.markdown(f'<div class="ll-empty"><b style="color:{SAFE}">No data quality problems found.</b></div>',
                        unsafe_allow_html=True)
        for i in h["issues"]:
            _note_card(i["level"], i["title"], i["detail"])
        if h.get("class_balance"):
            cb = h["class_balance"]
            fig = go.Figure(go.Bar(x=[v * 100 for v in cb.values()], y=[f"class {k}" for k in cb], orientation="h",
                                   marker_color=ACCENT, text=[f"{v:.1%}" for v in cb.values()], textposition="outside"))
            fig.update_layout(xaxis_title="share of rows (%)", title="Class balance of the target")
            st.plotly_chart(plot_style(fig, 80 + 45 * len(cb)), width="stretch", config={"displayModeBar": False})
        with st.expander("Column-by-column table"):
            st.dataframe(pd.DataFrame(h["columns"]), width="stretch", hide_index=True)

# ---- drift -------------------------------------------------------------------
with tabs[3]:
    d = ins.get("drift")
    if not d:
        _no_data()
    elif "error" in d:
        _err(d)
    elif d.get("auc") is None:
        _no_data(d.get("note", "Not enough data to check drift."))
    else:
        dcol = SEV_COLOR["High"] if d["level"] == "strong" else SEV_COLOR["Medium"] if d["level"] == "moderate" else SAFE
        b1, b2 = st.columns([1, 3.2])
        with b1:
            _big(f"{d['auc']:.2f}", "drift AUC (0.5 = none)", dcol)
        with b2:
            msg = {"none": "The newest rows look like the older ones, so a model trained on the past should still fit the future.",
                   "moderate": "The newest rows are somewhat different from the older ones. Expect real-world performance to be lower "
                               "than a random split suggests; prefer a time-based split.",
                   "strong": "The newest rows are very different from the older ones. A random train/test split will give an "
                             "over-optimistic score; test on the newest data and consider retraining often."}[d["level"]]
            st.markdown(f'<div class="ll-verdict" style="color:{dcol};font-size:1.3rem">{"No" if d["level"] == "none" else d["level"].capitalize()} drift</div>'
                        f'<div class="ll-summary">LeakLens split the rows by {md_inline(d["by"])} into the oldest 80% and the '
                        f'newest 20%, then trained a model to tell them apart (adversarial validation). {msg}</div>',
                        unsafe_allow_html=True)
        if d.get("top"):
            top = d["top"][::-1]
            fig = go.Figure(go.Bar(x=[t["importance"] for t in top], y=[t["column"] for t in top], orientation="h",
                                   marker_color=dcol, text=[f"{t['importance']:.2f}" for t in top], textposition="outside"))
            fig.update_layout(xaxis_title="how much each column changed between old and new rows", title="Columns that changed most")
            st.plotly_chart(plot_style(fig, 320), width="stretch", config={"displayModeBar": False})
            rows = []
            for t in d["top"]:
                if "old_mean" in t:
                    rows.append({"column": t["column"], "older rows": f"mean {t['old_mean']:,.2f}", "newest rows": f"mean {t['new_mean']:,.2f}"})
                else:
                    rows.append({"column": t["column"], "older rows": f"most common: {t['old_top']}", "newest rows": f"most common: {t['new_top']}"})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        ts = d.get("target_shift")
        if ts and "class" in ts:
            st.markdown(f'<div class="ll-meta">Target: class <code>{esc(ts["class"])}</code> is {ts["old"]:.1%} of older rows '
                        f'and {ts["new"]:.1%} of the newest rows.</div>', unsafe_allow_html=True)
        elif ts:
            st.markdown(f'<div class="ll-meta">Target: average {ts["old"]:,.2f} in older rows, {ts["new"]:,.2f} in the newest rows.</div>',
                        unsafe_allow_html=True)

# ---- fairness ----------------------------------------------------------------
with tabs[4]:
    f = ins.get("fairness")
    if not f:
        _no_data()
    elif "error" in f:
        _err(f)
    elif not f.get("columns"):
        _no_data(esc(f.get("note", "No sensitive columns found.")) + " Fairness is checked automatically when the data has "
                 "columns such as gender, age, race, religion or marital status.")
    else:
        st.markdown('<div class="ll-summary">LeakLens looked at how the leak-free model treats each group in the test data. '
                    'A difference is a signal to investigate, not proof of unfairness: it can be justified (for example, age '
                    'genuinely affects health risk) or it can mean the model is biased.</div>', unsafe_allow_html=True)
        for c in f["columns"]:
            st.markdown(f'<div class="ll-cell-h" style="font-size:1.1rem">{esc(c["column"])}</div>', unsafe_allow_html=True)
            for fl in c["flags"]:
                _note_card("Warning", "Possible bias", fl)
            if not c["flags"]:
                st.markdown(f'<div class="ll-meta" style="color:{SAFE}">No large differences between groups.</div>',
                            unsafe_allow_html=True)
            g = c["groups"]
            names = [f"{x['group']} (n={x['n']})" for x in g]
            if f.get("task") == "classification":
                fig = go.Figure([
                    go.Bar(name=f"predicted '{f.get('positive')}' rate", x=names, y=[x["selection_rate"] for x in g],
                           marker_color=SEV_COLOR["Medium"], text=[f"{x['selection_rate']:.0%}" for x in g], textposition="outside"),
                    go.Bar(name="accuracy", x=names, y=[x["accuracy"] for x in g], marker_color=ACCENT,
                           text=[f"{x['accuracy']:.0%}" for x in g], textposition="outside")])
                fig.update_layout(barmode="group", yaxis_range=[0, 1.15], yaxis_tickformat=".0%")
            else:
                fig = go.Figure(go.Bar(x=names, y=[x["mae"] for x in g], marker_color=ACCENT,
                                       text=[f"{x['mae']:,.1f}" for x in g], textposition="outside"))
                fig.update_layout(yaxis_title="average error")
            st.plotly_chart(plot_style(fig, 330), width="stretch", config={"displayModeBar": False})

# ---- model check -------------------------------------------------------------
with tabs[5]:
    o, e = ins.get("overfitting"), ins.get("explain")
    if not o and not e:
        _no_data()
    if o:
        if "error" in o:
            _err(o)
        else:
            ocol = SEV_COLOR["High"] if o["level"] == "high" else SEV_COLOR["Medium"] if o["level"] == "moderate" else SAFE
            st.markdown(f'<div class="ll-verdict" style="color:{ocol};font-size:1.3rem">{o["level"].capitalize()} overfitting</div>'
                        f'<div class="ll-summary">A regularised reference model trained on the leak-free data scores '
                        f'{o["metric"]} {o["train"]:.3f} on its training rows and {o["test"]:.3f} on unseen test rows '
                        f'(gap {o["gap"]:+.3f}). A big gap means the model memorises instead of learning patterns.</div>',
                        unsafe_allow_html=True)
            c1, c2 = st.columns([1, 2])
            with c1:
                fig = go.Figure(go.Bar(x=["training", "test"], y=[o["train"], o["test"]], marker_color=[ACCENT, ocol],
                                       text=[f"{o['train']:.3f}", f"{o['test']:.3f}"], textposition="outside"))
                fig.update_layout(yaxis_range=[min(0, o["test"]) if o["metric"] == "R²" else 0, 1.12], title=o["metric"])
                st.plotly_chart(plot_style(fig, 320), width="stretch", config={"displayModeBar": False})
            with c2:
                cv = o.get("curve")
                if cv:
                    fig = go.Figure([
                        go.Scatter(x=cv["sizes"], y=cv["train"], name="training score", mode="lines+markers", line=dict(color=ACCENT)),
                        go.Scatter(x=cv["sizes"], y=cv["valid"], name="validation score", mode="lines+markers", line=dict(color=SAFE))])
                    fig.update_layout(title="Learning curve: does more data help?", xaxis_title="training rows",
                                      yaxis_title=o["metric"])
                    st.plotly_chart(plot_style(fig, 320), width="stretch", config={"displayModeBar": False})
                    still_rising = len(cv["valid"]) > 1 and cv["valid"][-1] - cv["valid"][-2] > 0.01
                    st.markdown(f'<div class="ll-meta">{"The validation curve is still rising, so more data would probably help." if still_rising else "The validation curve has flattened, so more rows alone will not help much; better features would."}</div>',
                                unsafe_allow_html=True)
    if e:
        st.markdown('<hr class="ll-rule">', unsafe_allow_html=True)
        if "error" in e:
            _err(e)
        else:
            st.markdown(f'<div class="ll-verdict" style="font-size:1.3rem">What drives the predictions</div>'
                        f'<div class="ll-summary">{esc(e["method"])} on the leak-free model. Longer bars mean the feature '
                        f'changes predictions more. If a feature you would not know at prediction time is near the top, '
                        f'check it for leakage.</div>', unsafe_allow_html=True)
            feats = e["features"][::-1]
            fig = go.Figure(go.Bar(x=[x["mean_abs"] for x in feats], y=[x["feature"] for x in feats], orientation="h",
                                   marker_color=ACCENT, text=[f"{x['mean_abs']:.3f}" for x in feats], textposition="outside"))
            fig.update_layout(xaxis_title="average impact on the prediction (mean |SHAP|)")
            st.plotly_chart(plot_style(fig, max(300, 30 * len(feats))), width="stretch", config={"displayModeBar": False})
            if e.get("points"):
                import numpy as _np
                fig = go.Figure()
                pts = e["points"][::-1]
                for k, ptn in enumerate(pts):
                    jitter = _np.random.default_rng(k).uniform(-0.28, 0.28, len(ptn["shap"]))
                    fig.add_trace(go.Scatter(x=ptn["shap"], y=k + jitter, mode="markers", name=ptn["feature"],
                                               marker=dict(size=5, color=ptn["value"], colorscale=[[0, "#3E8EDE"], [1, SEV_COLOR["High"]]],
                                                           cmin=0, cmax=1, showscale=(k == 0), opacity=0.75,
                                                           colorbar=dict(title="feature value", tickvals=[0, 1], ticktext=["low", "high"]))))
                fig.update_layout(showlegend=False, xaxis_title="SHAP value (pushes prediction down ← → up)",
                                  title="How each value pushes the prediction")
                fig.update_yaxes(tickvals=list(range(len(pts))), ticktext=[p["feature"] for p in pts])
                fig.add_vline(x=0, line_color=LINE)
                st.plotly_chart(plot_style(fig, 60 + 45 * len(pts)), width="stretch", config={"displayModeBar": False})
            if e.get("note"):
                st.markdown(f'<div class="ll-meta">{esc(e["note"])}</div>', unsafe_allow_html=True)
# ---- notebook view ---------------------------------------------------------
with tabs[6]:
    if not result.cells:
        st.markdown('<div class="ll-empty">Upload a notebook to see its cells with problem lines marked.</div>',
                    unsafe_allow_html=True)
    else:
        by_cell: dict[int, list] = {}
        for f in active:
            if f.cell is not None:
                by_cell.setdefault(f.cell, []).append(f)
        only_flagged = st.toggle("Only cells with problems", value=True)
        for c in result.cells:
            issues = by_cell.get(c.number, [])
            if only_flagged and not issues:
                continue
            st.markdown(f'<div class="ll-cell-h">Cell {c.number}</div>', unsafe_allow_html=True)
            for i in issues:
                st.markdown(f'<div class="ll-cell-note"><span class="ll-pill" style="background:'
                            f'{SEV_COLOR[i.severity.value]}">{i.severity.value}</span>&nbsp; line {i.line}: '
                            f'{md_inline(i.title)}</div>', unsafe_allow_html=True)
            st.code(c.original, language="python", line_numbers=True)

# ---- columns -------------------------------------------------------------
with tabs[7]:
    prof = result.profile
    if prof is None:
        st.markdown('<div class="ll-empty">Add a dataset to see how strongly each column predicts the target.</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="ll-summary">How well each column predicts <code>{esc(result.target)}</code> '
                    f'<b>on its own</b> ({esc(prof.power_metric)}; a random guess scores about {prof.baseline:.2f}). '
                    f'A column that is nearly perfect by itself is usually a leak.</div>', unsafe_allow_html=True)
        pw = pd.Series(prof.feature_power).dropna().sort_values()
        hi = 0.97 if prof.power_metric == "ROC AUC" else 0.95
        mid = 0.90 if prof.power_metric == "ROC AUC" else 0.85
        colors = [SEV_COLOR["High"] if v >= hi else SEV_COLOR["Medium"] if v >= mid else "#9DBBD0" for v in pw.values]
        fig = go.Figure(go.Bar(x=pw.values, y=pw.index, orientation="h", marker_color=colors,
                               text=[f"{v:.3f}" for v in pw.values], textposition="outside"))
        fig.add_vline(x=mid, line_dash="dot", line_color=SEV_COLOR["Medium"])
        fig.update_layout(xaxis_title=prof.power_metric)
        st.plotly_chart(plot_style(fig, max(320, 30 * len(pw))), width="stretch", config={"displayModeBar": False})
        facts = [("Rows", f"{prof.n_rows:,}"), ("Duplicate rows", f"{prof.duplicate_rows:,}"),
                 ("Date columns", ", ".join(prof.date_columns) or "none"),
                 ("ID and group columns", ", ".join(([prof.group_column] if prof.group_column else []) + prof.id_columns) or "none")]
        for col, (label, value) in zip(st.columns(4), facts):
            col.markdown(f'<div class="ll-stat"><div class="n" style="font-size:1.25rem">{esc(value)}</div>'
                         f'<div class="l">{label}</div></div>', unsafe_allow_html=True)

# ---- fixed code ------------------------------------------------------------
with tabs[8]:
    if result.ai and result.ai.ok and result.ai.fixed_code:
        st.markdown(f'<div class="ll-meta">Rewritten by {esc(result.ai.model)} ({esc(result.ai.provider)}). '
                    'Read it through before you use it.</div>', unsafe_allow_html=True)
        stem_fix = Path(result.notebook_name or "notebook").stem
        f1, f2 = st.columns(2)
        f1.download_button("Download fixed notebook (.ipynb)",
                           code_to_ipynb(result.ai.fixed_code, f"{stem_fix} (leak-free)", result.notebook_name),
                           file_name=f"{stem_fix}_leakfree.ipynb", mime="application/x-ipynb+json", width="stretch",
                           type="primary")
        f2.download_button("Download fixed code (.py)", result.ai.fixed_code,
                           file_name=f"{stem_fix}_leakfree.py", mime="text/x-python", width="stretch")
        st.code(result.ai.fixed_code, language="python", line_numbers=True)
    else:
        st.markdown('<div class="ll-empty">Turn on the AI reviewer in <b>AI settings</b> (top right) to get a '
                    'complete corrected version of the notebook. Each finding already includes its own corrected '
                    'code.</div>', unsafe_allow_html=True)

# ---- ask AI ------------------------------------------------------------------
with tabs[9]:
    if not ai_on:
        st.markdown('<div class="ll-empty">Add an API key in <b>AI settings</b> (top right) to chat with the AI about '
                    'this audit, for example "Which leak should I fix first?" or "Write the corrected split for me".</div>',
                    unsafe_allow_html=True)
    else:
        history = st.session_state.setdefault("chat", [])
        st.markdown('<div class="ll-summary">Ask anything about this audit. The AI sees your code, the dataset summary, '
                    'every finding and the model checks.</div>', unsafe_allow_html=True)
        sugg = ["Which problem should I fix first?", "Explain the biggest leak in simple words",
                "Write the corrected train/test split and pipeline", "What do the drift and fairness results mean?"]
        picked = None
        cols_s = st.columns(len(sugg))
        for col_s, q in zip(cols_s, sugg):
            if col_s.button(q, key=f"sugg_{q}", width="stretch"):
                picked = q
        box = st.container()
        typed = st.chat_input("Ask about your audit...", key="chat_q")
        question = typed or picked
        if question:
            history.append({"role": "user", "content": question})
            with st.spinner("Thinking..."):
                ok, answer = chat_reply(provider, api_key, model_name, audit_context(result, df), history)
            if ok:
                history.append({"role": "assistant", "content": answer})
            else:
                history.pop()
                st.warning(answer)
        with box:
            for m in history:
                with st.chat_message(m["role"], avatar="🔍" if m["role"] == "assistant" else None):
                    st.markdown(m["content"])
        if history and st.button("Clear chat"):
            st.session_state["chat"] = []
            st.rerun()

# ---- report ----------------------------------------------------------------
with tabs[10]:
    stem = Path(result.notebook_name or "dataset").stem
    d1, d2 = st.columns(2)
    d1.download_button("Download report (HTML)", result.to_html(), file_name=f"leaklens_report_{stem}.html",
                       mime="text/html", width="stretch")
    d2.download_button("Download report (Markdown)", result.to_markdown(), file_name=f"leaklens_report_{stem}.md",
                       mime="text/markdown", width="stretch")
    with st.expander("Preview report"):
        st.markdown(result.to_markdown())

st.markdown(f'<div class="ll-meta" style="margin-top:40px">LeakLens {__version__}</div>', unsafe_allow_html=True)
