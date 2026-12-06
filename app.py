"""LeakLens - AI Data Leakage Detector (Streamlit app)

Run:  streamlit run app.py
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from leaklens import __version__
from leaklens.analyzer import ai_inputs, analyze_project, attach_ai_review, read_dataset
from leaklens.code_checks import run_code_checks
from leaklens.llm_reviewer import PROVIDERS, best_model, default_key, list_models, run_ai_review
from leaklens.models import Severity
from leaklens.notebook_parser import parse_notebook_bytes

HERE = Path(__file__).parent
DEMO = HERE / "demo"

st.set_page_config(page_title="LeakLens", page_icon="🔍", layout="wide", initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------- design tokens
INK, SURFACE, SURFACE2, LINE = "#0E1621", "#172231", "#1E2B3D", "#2B3A50"
TEXT, MUTED, ACCENT = "#E6EDF5", "#8C9BB0", "#5BC8E8"
SEV_COLOR = {"High": "#F2555A", "Medium": "#F5A524", "Low": "#E8D35B"}
SAFE = "#3DD68C"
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
.ll-panel-title {{ font-weight:700; font-size:1.05rem; margin-bottom:2px; color:{TEXT}; }}
.ll-panel-sub {{ color:{MUTED}; font-size:0.88rem; margin-bottom:12px; }}

[data-testid="stFileUploaderDropzone"] {{ background:{SURFACE2}; border:1.5px dashed {LINE}; border-radius:10px; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color:{ACCENT}; }}
[data-testid="stFileUploaderDropzone"] button {{ background:transparent; border:1px solid {LINE}; color:{TEXT}; }}

/* buttons */
.stButton button, .stDownloadButton button {{ border-radius:10px; font-weight:600; border:1px solid {LINE};
    background:{SURFACE2}; color:{TEXT}; }}
.stButton button:hover, .stDownloadButton button:hover {{ border-color:{ACCENT}; color:{ACCENT}; }}
.stButton button[kind="primary"] {{ background:{ACCENT}; color:{INK}; border:none; padding:0.7rem 1rem; font-size:1rem; }}
.stButton button[kind="primary"]:hover {{ background:#7FD6F0; color:{INK}; }}
button:focus-visible {{ outline:2px solid {ACCENT} !important; outline-offset:2px; }}

/* tabs */
.stTabs [data-baseweb="tab-list"] {{ gap:4px; border-bottom:1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ padding:10px 16px; color:{MUTED}; font-weight:600; }}
.stTabs [aria-selected="true"] {{ color:{TEXT}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{ACCENT}; }}

/* dashboard */
.ll-verdict {{ font-size:1.65rem; font-weight:800; letter-spacing:-0.02em; line-height:1.2; margin:4px 0 10px; }}
.ll-summary {{ color:#C3CEDB; line-height:1.65; font-size:0.98rem; max-width:52em; }}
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

/* findings */
[class*="st-key-finding_"] {{ background:{SURFACE}; border:1px solid {LINE}; border-left-width:4px;
    border-radius:12px; padding:18px 20px 6px; margin-bottom:12px; }}
[class*="st-key-finding_High"] {{ border-left-color:{SEV_COLOR['High']}; }}
[class*="st-key-finding_Medium"] {{ border-left-color:{SEV_COLOR['Medium']}; }}
[class*="st-key-finding_Low"] {{ border-left-color:{SEV_COLOR['Low']}; }}
.ll-f-head {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; }}
.ll-pill {{ font-size:0.75rem; font-weight:700; padding:3px 10px; border-radius:999px; color:{INK}; }}
.ll-f-title {{ font-weight:700; font-size:1.05rem; color:{TEXT}; }}
.ll-f-where {{ color:{MUTED}; font-size:0.85rem; margin-left:auto; }}
.ll-f-body {{ color:#C3CEDB; line-height:1.6; font-size:0.95rem; margin:10px 0 6px; max-width:60em; }}
.ll-f-body b {{ color:{TEXT}; }}
.ll-ai {{ font-size:0.85rem; color:{ACCENT}; margin-top:4px; }}
[data-testid="stExpander"] {{ border:1px solid {LINE}; border-radius:10px; background:{SURFACE2}; }}
[data-testid="stExpander"] summary {{ color:{TEXT}; }}

.ll-empty {{ text-align:left; color:{MUTED}; padding:28px; border:1px dashed {LINE}; border-radius:12px; }}
.ll-cell-note {{ color:#C3CEDB; font-size:0.9rem; margin:2px 0 6px; }}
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
            run_impact = st.toggle("Measure score inflation (impact test)", value=True)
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
        if "demo" in st.session_state and st.button("Close sample project"):
            st.session_state.pop("demo", None)
            st.session_state.pop("result", None)
            st.rerun()

nb_name = nb_bytes = data_name = data_bytes = None
if nb_file is not None:
    nb_name, nb_bytes = nb_file.name, nb_file.getvalue()
if data_file is not None:
    data_name, data_bytes = data_file.name, data_file.getvalue()
if nb_bytes is None and data_bytes is None and "demo" in st.session_state:
    nb_name, nb_bytes = st.session_state["demo"]["nb"]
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
    with st.spinner("Reading the code and testing every column..."):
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
circ = 2 * 3.14159 * 70
lens = f"""
<svg viewBox="0 0 180 180" width="100%" style="max-width:210px" role="img" aria-label="Leakage risk {score} of 100">
  <circle cx="90" cy="90" r="70" fill="none" stroke="{SURFACE2}" stroke-width="14"/>
  <circle cx="90" cy="90" r="70" fill="none" stroke="{score_color}" stroke-width="14" stroke-linecap="round"
          stroke-dasharray="{circ * score / 100:.1f} {circ:.1f}" transform="rotate(-90 90 90)"/>
  <circle cx="90" cy="90" r="54" fill="none" stroke="{LINE}" stroke-width="1"/>
  <text x="90" y="92" text-anchor="middle" font-family="Manrope, sans-serif" font-size="44" font-weight="800" fill="{TEXT}">{score}</text>
  <text x="90" y="116" text-anchor="middle" font-family="Manrope, sans-serif" font-size="12" fill="{MUTED}">leakage risk / 100</text>
</svg>"""

with st.container(key="summary_panel"):
    g, v = st.columns([1, 3.2], vertical_alignment="center", gap="large")
    g.markdown(lens, unsafe_allow_html=True)
    with v:
        verdict, _, advice = result.verdict.partition(": ")
        tgt = (f'Target <code>{esc(result.target)}</code> ({esc(result.target_source)})' if result.target else "")
        st.markdown(f'<div class="ll-verdict" style="color:{score_color}">{esc(verdict)}</div>'
                    f'<div class="ll-summary">{md_inline(advice.capitalize() + ". " if advice else "")}'
                    f'{md_inline(result.summary_text())}</div><div class="ll-meta">{tgt}</div>',
                    unsafe_allow_html=True)

st.write("")
counts = result.counts()
k1, k2, k3, k4 = st.columns([1, 1, 1, 3.2])
for col, sev, desc in [(k1, "High", "high severity"), (k2, "Medium", "medium severity"), (k3, "Low", "low severity")]:
    col.markdown(f'<div class="ll-stat"><div class="n" style="color:{SEV_COLOR[sev] if counts[sev] else MUTED}">'
                 f'{counts[sev]}</div><div class="l">{desc}</div></div>', unsafe_allow_html=True)
imp = result.impact
with k4:
    if imp and imp.get("naive") and imp.get("clean"):
        m = next(iter(imp["naive"]))
        a, b = imp["naive"][m], imp["clean"].get(m, 0)
        lo = min(0.0, b) if m == "R²" else 0.0

        def width(x):
            return max(0, min(100, (x - lo) / (1 - lo) * 100))
        st.markdown(f"""<div class="ll-bars"><div class="h">{esc(m)} on this dataset</div>
<div class="ll-bar-row"><span class="t">Careless setup</span><div class="ll-bar-track"><div class="ll-bar-fill"
 style="width:{width(a):.0f}%;background:{SEV_COLOR['High']}"></div></div><span class="v">{a:.3f}</span></div>
<div class="ll-bar-row"><span class="t">Leaks removed</span><div class="ll-bar-track"><div class="ll-bar-fill"
 style="width:{width(b):.0f}%;background:{SAFE}"></div></div><span class="v">{b:.3f}</span></div></div>""",
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="ll-bars"><div class="h">Score inflation</div><div class="ll-meta">'
                    'Add a dataset and turn on the impact test in AI settings to see this.</div></div>',
                    unsafe_allow_html=True)

st.write("")
active = result.active_findings()
tabs = st.tabs([f"Findings ({len(active)})", "Score inflation", "Notebook", "Columns", "Fixed code", "Report"])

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

# ---- notebook view ---------------------------------------------------------
with tabs[2]:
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
with tabs[3]:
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
        colors = [SEV_COLOR["High"] if v >= hi else SEV_COLOR["Medium"] if v >= mid else "#3E6E8E" for v in pw.values]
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
with tabs[4]:
    if result.ai and result.ai.ok and result.ai.fixed_code:
        st.markdown(f'<div class="ll-meta">Rewritten by {esc(result.ai.model)} ({esc(result.ai.provider)}). '
                    'Read it through before you use it.</div>', unsafe_allow_html=True)
        st.code(result.ai.fixed_code, language="python", line_numbers=True)
        st.download_button("Download fixed code (.py)", result.ai.fixed_code,
                           file_name="leaklens_fixed_code.py", mime="text/x-python")
    else:
        st.markdown('<div class="ll-empty">Turn on the AI reviewer in <b>AI settings</b> (top right) to get a '
                    'complete corrected version of the notebook. Each finding already includes its own corrected '
                    'code.</div>', unsafe_allow_html=True)

# ---- report ----------------------------------------------------------------
with tabs[5]:
    stem = Path(result.notebook_name or "dataset").stem
    d1, d2 = st.columns(2)
    d1.download_button("Download report (HTML)", result.to_html(), file_name=f"leaklens_report_{stem}.html",
                       mime="text/html", width="stretch")
    d2.download_button("Download report (Markdown)", result.to_markdown(), file_name=f"leaklens_report_{stem}.md",
                       mime="text/markdown", width="stretch")
    with st.expander("Preview report"):
        st.markdown(result.to_markdown())

st.markdown(f'<div class="ll-meta" style="margin-top:40px">LeakLens {__version__}</div>', unsafe_allow_html=True)
