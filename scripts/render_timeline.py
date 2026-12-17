"""Render a run timeline (training segments, restarts, node reclaims) as light and dark SVGs.

    python scripts/render_timeline.py docs/assets/first-run-timeline.json docs/assets/first-run-timeline

Writes <prefix>-light.svg and <prefix>-dark.svg for a README <picture> block. Standard library
only. Colors: training is the one series hue, restarts are a neutral that recedes, a reclaim is a
status marker with its own label; text always uses the text tokens, never a series color.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from xml.sax.saxutils import escape

QUOTE = {'"': "&quot;"}   # escape() alone leaves `"`, which would end an attribute value

W, H = 880, 262
X0, X1 = 36, 844
BAR_Y, BAR_H = 128, 20
THEMES = {
    "light": {"surface": "#ffffff", "border": "#d8dee4", "text": "#191919", "muted": "#666666", "grid": "#e6e8eb",
              "train": "#197ECF", "restart": "#d5dae1", "reclaim": "#FC4C02"},
    "dark": {"surface": "#0d1117", "border": "#30363d", "text": "#efefef", "muted": "#9c9c9c", "grid": "#262c34",
             "train": "#4AA3E8", "restart": "#3a424d", "reclaim": "#FC4C02"},
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def render(spec: dict, theme: str) -> str:
    c = THEMES[theme]
    t0 = minutes(spec["start"])
    span = (minutes(spec["end"]) - t0) % 1440

    def x(hhmm: str) -> float:
        return X0 + ((minutes(hhmm) - t0) % 1440) / span * (X1 - X0)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           f'aria-label="{escape(spec["title"], QUOTE)}: {escape(spec["subtitle"], QUOTE)}" font-family="{FONT}">',
           f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="10" fill="{c["surface"]}" stroke="{c["border"]}"/>',
           f'<text x="{X0}" y="38" font-size="17" font-weight="600" fill="{c["text"]}">{escape(spec["title"])}</text>',
           f'<text x="{X0}" y="60" font-size="12.5" fill="{c["muted"]}">{escape(spec["subtitle"])}</text>']
    # hour gridlines and tick labels (recessive)
    first_hour = (t0 // 60 + 1) * 60
    for k in range(first_hour, t0 + span + 1, 60):
        hh = f"{(k // 60) % 24:02d}:00"
        gx = x(hh)
        out.append(f'<line x1="{gx:.1f}" y1="{BAR_Y - 10}" x2="{gx:.1f}" y2="{BAR_Y + BAR_H + 10}" stroke="{c["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{gx:.1f}" y="{BAR_Y + BAR_H + 26}" font-size="11" fill="{c["muted"]}" text-anchor="middle">{hh}</text>')
    out.append(f'<text x="{X1}" y="{BAR_Y + BAR_H + 26}" font-size="11" fill="{c["muted"]}" text-anchor="end">{escape(spec.get("timezone", ""))}</text>')
    # segments with a 2px surface gap between neighbours
    for seg in spec["segments"]:
        xa, xb = x(seg["from"]) + 1, x(seg["to"]) - 1
        fill = c["train"] if seg["kind"] == "train" else c["restart"]
        out.append(f'<rect x="{xa:.1f}" y="{BAR_Y}" width="{max(xb - xa, 1):.1f}" height="{BAR_H}" rx="4" fill="{fill}"/>')
        if seg.get("label") and xb - xa > 50:  # a resume label only where it fits above its own segment
            out.append(f'<text x="{xa:.1f}" y="{BAR_Y - 16}" font-size="11" fill="{c["muted"]}">{escape(seg["label"])}</text>')
    # reclaim markers: a dot with a surface ring on the bar's top edge, time printed beneath the axis labels
    for i, t in enumerate(spec.get("reclaims", [])):
        rx = x(t)
        out.append(f'<line x1="{rx:.1f}" y1="{BAR_Y - 4}" x2="{rx:.1f}" y2="{BAR_Y + BAR_H + 4}" stroke="{c["reclaim"]}" stroke-width="2"/>')
        out.append(f'<circle cx="{rx:.1f}" cy="{BAR_Y - 6}" r="5" fill="{c["reclaim"]}" stroke="{c["surface"]}" stroke-width="2"/>')
        out.append(f'<text x="{rx:.1f}" y="{BAR_Y + BAR_H + 44}" font-size="11" fill="{c["text"]}" text-anchor="middle">{t}</text>')
    # legend: always present, marks beside text-token labels
    ly = H - 30
    out += [f'<rect x="{X0}" y="{ly - 9}" width="14" height="10" rx="2" fill="{c["train"]}"/>',
            f'<text x="{X0 + 20}" y="{ly}" font-size="12" fill="{c["text"]}">training</text>',
            f'<rect x="{X0 + 92}" y="{ly - 9}" width="14" height="10" rx="2" fill="{c["restart"]}"/>',
            f'<text x="{X0 + 112}" y="{ly}" font-size="12" fill="{c["text"]}">restart: new pod, setup, steps redone since the checkpoint</text>',
            f'<circle cx="{X0 + 468}" cy="{ly - 4}" r="5" fill="{c["reclaim"]}"/>',
            f'<text x="{X0 + 480}" y="{ly}" font-size="12" fill="{c["text"]}">node reclaimed (time below)</text>']
    if spec.get("note"):
        out.append(f'<text x="{X1}" y="{H - 12}" font-size="10.5" fill="{c["muted"]}" text-anchor="end">{escape(spec["note"])}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(__doc__)
        return 2
    spec = json.loads(Path(args[0]).read_text())
    for theme in THEMES:
        Path(f"{args[1]}-{theme}.svg").write_text(render(spec, theme))
        print(f"wrote {args[1]}-{theme}.svg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
