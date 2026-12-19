"""Speed-test style result dial for LeakLens.

Renders an animated gauge (needle sweeps from 0 to the leakage risk, the number
counts up) plus a trustworthy-vs-leaky split bar and score readouts. Returned as a
self-contained HTML document for streamlit.components.v1.html.
"""

from __future__ import annotations

import html
import json
import math

INK, SURFACE, SURFACE2, LINE = "#F6F5F2", "#FFFFFF", "#F0EFEB", "#E3E1DB"
TEXT, MUTED, ACCENT = "#1C2430", "#6B7280", "#0E7CA8"
RED, AMBER, YELLOW, GREEN = "#D93F45", "#D98200", "#B8920F", "#18965A"

CX, CY, R = 160, 160, 124          # dial geometry (SVG units)
SWEEP = 240                         # degrees, from -120 to +120


def _pt(angle_deg: float, radius: float) -> tuple[float, float]:
    a = math.radians(angle_deg)
    return CX + radius * math.sin(a), CY - radius * math.cos(a)


def _ticks() -> str:
    out = []
    for v in range(0, 101, 5):
        ang = -SWEEP / 2 + SWEEP * v / 100
        major = v % 10 == 0
        x1, y1 = _pt(ang, R - 20)
        x2, y2 = _pt(ang, R - (32 if major else 26))
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                   f'stroke="{MUTED if major else LINE}" stroke-width="{2 if major else 1.4}" stroke-linecap="round"/>')
        if v % 20 == 0 and 0 < v < 100:
            tx, ty = _pt(ang, R - 48)
            out.append(f'<text x="{tx:.1f}" y="{ty + 4:.1f}" text-anchor="middle" class="tick">{v}</text>')
    return "\n".join(out)


def gauge_html(score: int, verdict: str, readouts: list[dict], counts: dict[str, int]) -> str:
    """score: leakage risk 0-100.  readouts: [{label, value, decimals, suffix, color}]."""
    score = max(0, min(100, int(score)))
    color = RED if score >= 40 else AMBER if score >= 10 else GREEN
    start, end = _pt(-SWEEP / 2, R), _pt(SWEEP / 2, R)
    arc = f"M {start[0]:.2f} {start[1]:.2f} A {R} {R} 0 1 1 {end[0]:.2f} {end[1]:.2f}"
    arc_len = R * math.radians(SWEEP)

    cards = "".join(
        f'<div class="card"><div class="lab">{html.escape(r["label"])}</div>'
        f'<div class="big" style="color:{r["color"]}" data-to="{r["value"]}" data-dec="{r["decimals"]}" '
        f'data-suf="{html.escape(r.get("suffix", ""))}">0</div></div>' for r in readouts)
    chips = "".join(
        f'<span class="chip"><i style="background:{c}"></i><b>{counts.get(k, 0)}</b> {k.lower()}</span>'
        for k, c in (("High", RED), ("Medium", AMBER), ("Low", YELLOW)))

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&display=swap" rel="stylesheet">
<style>
* {{ box-sizing:border-box; margin:0; padding:0; }}
body {{ background:transparent; font-family:Manrope,'Segoe UI',sans-serif; color:{TEXT}; }}
.wrap {{ display:flex; gap:28px; align-items:center; flex-wrap:wrap; background:{SURFACE}; border:1px solid {LINE};
        border-radius:16px; padding:18px 26px; margin:2px; box-shadow:0 1px 2px rgba(16,24,40,.05), 0 1px 3px rgba(16,24,40,.06); }}
.dial {{ flex:0 0 340px; max-width:100%; }}
.dial svg {{ width:100%; height:auto; display:block; }}
.tick {{ fill:{MUTED}; font-size:12px; font-weight:600; }}
.num {{ fill:{TEXT}; font-size:58px; font-weight:800; letter-spacing:-2px; }}
.unit {{ fill:{MUTED}; font-size:14px; font-weight:600; }}
.side {{ flex:1 1 380px; min-width:280px; }}
.status {{ color:{MUTED}; font-size:13px; font-weight:600; display:flex; align-items:center; gap:8px; }}
.status i {{ width:8px; height:8px; border-radius:50%; background:{ACCENT}; display:inline-block; animation:blink 1s infinite; }}
.status.done i {{ background:{color}; animation:none; }}
@keyframes blink {{ 50% {{ opacity:.25; }} }}
.verdict {{ font-size:30px; font-weight:800; letter-spacing:-.5px; color:{color}; margin:4px 0 16px; opacity:0;
           transition:opacity .5s; }}
.split-h {{ display:flex; justify-content:space-between; font-size:14px; font-weight:700; margin-bottom:6px; }}
.split-h .t {{ color:{GREEN}; }} .split-h .l {{ color:{RED}; }}
.split {{ display:flex; height:14px; border-radius:7px; overflow:hidden; background:{SURFACE2}; }}
.split div {{ width:0; transition:width 1.2s cubic-bezier(.2,.8,.2,1); }}
.cards {{ display:flex; gap:12px; margin-top:18px; flex-wrap:wrap; }}
.card {{ flex:1 1 140px; background:{SURFACE2}; border:1px solid {LINE}; border-radius:12px; padding:12px 14px; }}
.lab {{ color:{MUTED}; font-size:12.5px; font-weight:600; }}
.big {{ font-size:30px; font-weight:800; letter-spacing:-1px; margin-top:2px; }}
.chips {{ display:flex; gap:10px; margin-top:14px; flex-wrap:wrap; }}
.chip {{ display:inline-flex; align-items:center; gap:7px; font-size:13px; color:{MUTED}; border:1px solid {LINE};
         border-radius:999px; padding:5px 12px; }}
.chip b {{ color:{TEXT}; }} .chip i {{ width:8px; height:8px; border-radius:50%; display:inline-block; }}
@media (max-width:760px) {{ .dial {{ flex-basis:280px; margin:0 auto; }} .verdict {{ font-size:24px; }} }}
</style></head><body>
<div class="wrap">
  <div class="dial">
    <svg viewBox="0 0 320 300" role="img" aria-label="Leakage risk {score} out of 100">
      <defs>
        <linearGradient id="g" gradientUnits="userSpaceOnUse" x1="40" y1="0" x2="280" y2="0">
          <stop offset="0" stop-color="{GREEN}"/><stop offset=".5" stop-color="{AMBER}"/><stop offset="1" stop-color="{RED}"/>
        </linearGradient>
        <filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="2" result="b"/>
          <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
      </defs>
      <path d="{arc}" fill="none" stroke="{SURFACE2}" stroke-width="18" stroke-linecap="round"/>
      <path id="prog" d="{arc}" fill="none" stroke="url(#g)" stroke-width="18" stroke-linecap="round" filter="url(#glow)"
            stroke-dasharray="{arc_len:.2f}" stroke-dashoffset="{arc_len:.2f}"/>
      {_ticks()}
      <g id="needle" transform="rotate({-SWEEP / 2} {CX} {CY})">
        <polygon points="{CX - 5},{CY} {CX},{CY - R + 30} {CX + 5},{CY}" fill="{TEXT}"/>
        <circle cx="{CX}" cy="{CY}" r="12" fill="{SURFACE2}" stroke="{ACCENT}" stroke-width="3"/>
      </g>
      <text x="{start[0]:.1f}" y="{start[1] + 30:.1f}" text-anchor="middle" class="tick">0</text>
      <text x="{end[0]:.1f}" y="{end[1] + 30:.1f}" text-anchor="middle" class="tick">100</text>
      <text id="num" x="{CX}" y="{CY + 92}" text-anchor="middle" class="num">0</text>
      <text x="{CX}" y="{CY + 116}" text-anchor="middle" class="unit">leakage risk %</text>
    </svg>
  </div>
  <div class="side">
    <div class="status" id="status"><i></i><span id="stxt">Measuring leakage...</span></div>
    <div class="verdict" id="verdict">{html.escape(verdict)}</div>
    <div class="split-h"><span class="t" id="tlab">Trustworthy 0%</span><span class="l" id="llab">Leaky 0%</span></div>
    <div class="split"><div id="tbar" style="background:{GREEN}"></div><div id="lbar" style="background:{RED}"></div></div>
    <div class="cards">{cards}</div>
    <div class="chips">{chips}</div>
  </div>
</div>
<script>
const TARGET = {json.dumps(score)}, LEN = {arc_len:.2f}, SWEEP = {SWEEP}, CX = {CX}, CY = {CY};
const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const needle = document.getElementById('needle'), prog = document.getElementById('prog'), num = document.getElementById('num');
function draw(v) {{
  const c = Math.max(0, Math.min(100, v));
  needle.setAttribute('transform', 'rotate(' + (-SWEEP / 2 + SWEEP * c / 100) + ' ' + CX + ' ' + CY + ')');
  prog.setAttribute('stroke-dashoffset', LEN * (1 - c / 100));
}}
function finish() {{
  draw(TARGET); num.textContent = TARGET;
  document.getElementById('status').classList.add('done');
  document.getElementById('stxt').textContent = 'Audit complete';
  document.getElementById('verdict').style.opacity = 1;
  const trust = 100 - TARGET;
  document.getElementById('tbar').style.width = trust + '%';
  document.getElementById('lbar').style.width = TARGET + '%';
  document.getElementById('tlab').textContent = 'Trustworthy ' + trust + '%';
  document.getElementById('llab').textContent = 'Leaky ' + TARGET + '%';
  document.querySelectorAll('.big').forEach((el, i) => {{
    const to = parseFloat(el.dataset.to), dec = +el.dataset.dec, suf = el.dataset.suf;
    if (reduce) {{ el.textContent = to.toFixed(dec) + suf; return; }}
    const t0 = performance.now() + i * 180;
    (function step(now) {{
      const p = Math.max(0, Math.min(1, (now - t0) / 900)), e = 1 - Math.pow(1 - p, 3);
      el.textContent = (to * e).toFixed(dec) + suf;
      if (p < 1) requestAnimationFrame(step);
    }})(performance.now());
  }});
}}
if (reduce) {{ finish(); }} else {{
  const DUR = 2600, t0 = performance.now();
  (function frame(now) {{
    const t = Math.min(1, (now - t0) / DUR);
    // speed-test feel: quick climb, a little wobble while "measuring", then settle on the result
    const e = 1 - Math.pow(1 - t, 3);
    const wobble = (1 - t) * Math.sin(t * 38) * 4;
    const v = TARGET * e + (t < 1 ? wobble : 0);
    draw(v); num.textContent = Math.round(Math.max(0, Math.min(100, v)));
    if (t < 1) requestAnimationFrame(frame); else finish();
  }})(t0);
}}
</script></body></html>"""
