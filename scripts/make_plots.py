"""Generate dark-theme SVG charts for Forkworld training curves and fork benchmarks."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs" / "train"
OUT_DIR = ROOT / "results"

TRAINING_RUNS = [
    ("20261206-212556-main-linear", "Linear-GRPO", "#38bdf8", "solid"),
    ("20261213-165049-main-tree-hybrid", "Tree-GRPO (hybrid, α=0.5)", "#4ade80", "solid"),
    ("20261212-140317-main-tree-undamped", "Tree-GRPO (undamped)", "#fbbf24", "solid"),
    ("20261206-212556-main-tree", "Tree-GRPO (damped)", "#94a3b8", "dashed"),
]

# Modal-controller p50 / p95 fork latency in seconds (10-file workspace, docs/modal_notes.md)
FORK_BENCH = [
    ("Dir snapshot (prewarmed)", 0.48, 0.98, False),
    ("Filesystem snapshot (new, chosen)", 0.65, 1.09, True),
    ("Tar + Volume (prewarmed)", 0.77, 1.38, False),
    ("Tar + Volume (new)", 1.14, 1.90, False),
    ("10-step replay (prewarmed)", 3.16, 5.01, False),
    ("10-step replay (new)", 5.40, 9.02, False),
]


def _load_summary(run_id: str) -> dict:
    return json.loads((RUNS_DIR / run_id / "summary.json").read_text())


def _est_cost(summary: dict) -> float:
    usd = summary.get("estimated_usd") or {}
    return float(usd.get("sandbox", 0.0)) + float(usd.get("function", 0.0))


def build_training_curves_svg() -> str:
    W, H = 820, 430
    pad_l, pad_r, pad_t, pad_b = 64, 240, 64, 52
    cw = W - pad_l - pad_r
    ch = H - pad_t - pad_b
    max_step = 32
    max_rate = 0.32

    def sx(step: float) -> float:
        return pad_l + (step / max_step) * cw

    def sy(rate: float) -> float:
        return pad_t + (1.0 - rate / max_rate) * ch

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<defs>',
        '  <linearGradient id="bg-grad" x1="0%" y1="0%" x2="100%" y2="100%">',
        '    <stop offset="0%" stop-color="#07090f"/>',
        '    <stop offset="100%" stop-color="#0d1320"/>',
        '  </linearGradient>',
        '</defs>',
        f'<rect width="{W}" height="{H}" rx="14" fill="url(#bg-grad)" stroke="#1e293b" stroke-width="1.2"/>',
        '<text x="28" y="34" fill="#f1f5f9" font-family="ui-sans-serif, system-ui, sans-serif" font-size="16" font-weight="700">Held-Out Solve Rate vs Training Step (119 Tasks, Greedy)</text>',
        '<text x="28" y="52" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5">Qwen3-1.7B + LoRA (1 seed, L40S) · Equal-compute step budget</text>',
    ]

    # Grid lines (Y)
    for pct_val in (0, 5, 10, 15, 20, 25, 30):
        r = pct_val / 100.0
        y = sy(r)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + cw}" y2="{y:.1f}" stroke="#1e293b" stroke-dasharray="3 4"/>')
        parts.append(f'<text x="{pad_l - 10}" y="{y + 4:.1f}" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="11" text-anchor="end">{pct_val}%</text>')

    # X axis ticks
    for step in (0, 8, 16, 24, 32):
        x = sx(step)
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + ch}" stroke="#141c2b"/>')
        parts.append(f'<text x="{x:.1f}" y="{pad_t + ch + 20}" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="11" text-anchor="middle">{step}</text>')

    parts.append(f'<text x="{pad_l + cw / 2:.1f}" y="{H - 14}" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5" text-anchor="middle">Training Step</text>')

    # Axes
    parts.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ch}" stroke="#334155" stroke-width="1.2"/>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t + ch}" x2="{pad_l + cw}" y2="{pad_t + ch}" stroke="#334155" stroke-width="1.2"/>')

    # Base model dashed line at 8.4%
    base_y = sy(0.084)
    parts.append(f'<line x1="{pad_l}" y1="{base_y:.1f}" x2="{pad_l + cw}" y2="{base_y:.1f}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="5 4"/>')
    parts.append(f'<text x="{pad_l + 6}" y="{base_y - 6:.1f}" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10.5">base 8.4%</text>')

    # Plot lines + legend
    legend_x = pad_l + cw + 20
    legend_y = pad_t + 16
    for idx, (run_id, label, color, style) in enumerate(TRAINING_RUNS):
        summary = _load_summary(run_id)
        evals = sorted(summary["evals"], key=lambda e: e["step"])
        cost = _est_cost(summary)
        pts = " ".join(f"{sx(e['step']):.1f},{sy(e['solve_rate']):.1f}" for e in evals)
        dash = ' stroke-dasharray="6 4"' if style == "dashed" else ""
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"{dash} points="{pts}"/>')
        for e in evals:
            cx, cy = sx(e["step"]), sy(e["solve_rate"])
            parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{color}" stroke="#07090f" stroke-width="1.5"/>')

        last = evals[-1]
        lx = sx(last["step"]) + 8
        ly = sy(last["solve_rate"]) + 4
        if run_id.endswith("main-linear"):
            ly -= 2
        parts.append(f'<text x="{lx:.1f}" y="{ly:.1f}" fill="{color}" font-family="ui-monospace, monospace" font-size="11" font-weight="700">{last["solve_rate"] * 100:.1f}%</text>')

        # Legend entry
        ey = legend_y + idx * 46
        parts.append(f'<line x1="{legend_x}" y1="{ey}" x2="{legend_x + 22}" y2="{ey}" stroke="{color}" stroke-width="2.6"{dash}/>')
        parts.append(f'<circle cx="{legend_x + 11}" cy="{ey}" r="3.5" fill="{color}"/>')
        parts.append(f'<text x="{legend_x + 30}" y="{ey + 4}" fill="#f1f5f9" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5" font-weight="600">{escape(label)}</text>')
        parts.append(f'<text x="{legend_x + 30}" y="{ey + 19}" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="10.5">final {last["solve_rate"] * 100:.1f}% · est. ${cost:.2f}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_fork_benchmark_svg() -> str:
    W, H = 820, 380
    pad_l, pad_r, pad_t, pad_b = 240, 64, 68, 48
    cw = W - pad_l - pad_r
    ch = H - pad_t - pad_b
    max_s = 9.5

    def sx(sec: float) -> float:
        return pad_l + (sec / max_s) * cw

    row_h = ch / len(FORK_BENCH)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<defs>',
        '  <linearGradient id="bg-grad-b" x1="0%" y1="0%" x2="100%" y2="100%">',
        '    <stop offset="0%" stop-color="#07090f"/>',
        '    <stop offset="100%" stop-color="#0d1320"/>',
        '  </linearGradient>',
        '</defs>',
        f'<rect width="{W}" height="{H}" rx="14" fill="url(#bg-grad-b)" stroke="#1e293b" stroke-width="1.2"/>',
        '<text x="28" y="34" fill="#f1f5f9" font-family="ui-sans-serif, system-ui, sans-serif" font-size="16" font-weight="700">Modal Sandbox Fork Latency (p50 / p95 Seconds)</text>',
        '<text x="28" y="52" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5">Controller on Modal · 10-file workspace (~18 KB) · Lower is faster</text>',
        # Legend top-right
        f'<rect x="{W - 220}" y="22" width="12" height="10" rx="2" fill="#38bdf8"/>',
        f'<text x="{W - 202}" y="31" fill="#cbd5e1" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11">p50</text>',
        f'<rect x="{W - 160}" y="22" width="12" height="10" rx="2" fill="#6366f1" opacity="0.75"/>',
        f'<text x="{W - 142}" y="31" fill="#cbd5e1" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11">p95</text>',
    ]

    for s in (0, 2, 4, 6, 8):
        x = sx(s)
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + ch}" stroke="#1e293b" stroke-dasharray="3 4"/>')
        parts.append(f'<text x="{x:.1f}" y="{pad_t + ch + 18}" fill="#94a3b8" font-family="ui-monospace, monospace" font-size="11" text-anchor="middle">{s}s</text>')

    parts.append(f'<text x="{pad_l + cw / 2:.1f}" y="{H - 12}" fill="#94a3b8" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11.5" text-anchor="middle">Latency (seconds)</text>')

    for idx, (label, p50, p95, chosen) in enumerate(FORK_BENCH):
        y0 = pad_t + idx * row_h + 6
        bar_h = 11
        if chosen:
            parts.append(f'<rect x="16" y="{y0 - 4:.1f}" width="{W - 32}" height="{row_h - 4:.1f}" rx="8" fill="rgba(34, 197, 94, 0.08)" stroke="rgba(34, 197, 94, 0.32)"/>')
        lbl_color = "#4ade80" if chosen else "#e2e8f0"
        parts.append(f'<text x="{pad_l - 12}" y="{y0 + 16:.1f}" fill="{lbl_color}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="{"700" if chosen else "500"}" text-anchor="end">{escape(label)}</text>')

        w50 = max(2.0, sx(p50) - pad_l)
        w95 = max(2.0, sx(p95) - pad_l)
        c50 = "#22c55e" if chosen else "#38bdf8"
        c95 = "#16a34a" if chosen else "#6366f1"
        parts.append(f'<rect x="{pad_l}" y="{y0 + 2:.1f}" width="{w50:.1f}" height="{bar_h}" rx="3" fill="{c50}"/>')
        parts.append(f'<rect x="{pad_l}" y="{y0 + bar_h + 5:.1f}" width="{w95:.1f}" height="{bar_h}" rx="3" fill="{c95}" opacity="0.78"/>')
        parts.append(f'<text x="{pad_l + w95 + 8:.1f}" y="{y0 + 18:.1f}" fill="#cbd5e1" font-family="ui-monospace, monospace" font-size="10.5">{p50:.2f}s / {p95:.2f}s</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tc_path = OUT_DIR / "training_curves.svg"
    fb_path = OUT_DIR / "fork_benchmark.svg"
    tc_svg = build_training_curves_svg()
    fb_svg = build_fork_benchmark_svg()
    ET.fromstring(tc_svg)
    ET.fromstring(fb_svg)
    tc_path.write_text(tc_svg + "\n")
    fb_path.write_text(fb_svg + "\n")
    print(f"wrote {tc_path} and {fb_path}")


if __name__ == "__main__":
    main()
