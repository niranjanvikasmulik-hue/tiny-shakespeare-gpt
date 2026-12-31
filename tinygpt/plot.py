"""Draw an SVG of train and validation loss using only the standard library."""

import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--baseline", type=Path, help="Draw the baseline's best validation loss")
    parser.add_argument("--previous", type=Path, help="Preceding run whose best checkpoint initialized this run")
    parser.add_argument("--output", type=Path, default=Path("loss.svg"))
    args = parser.parse_args()
    report = json.loads(args.metrics.read_text(encoding="utf-8"))
    history = report["history"]
    boundary = None
    if args.previous:
        previous = json.loads(args.previous.read_text(encoding="utf-8"))
        if previous["config"] != report["config"]:
            parser.error("The preceding run must have the same model configuration")
        boundary = min(previous["history"], key=lambda row: row["val"])["step"]
        history = ([row for row in previous["history"] if row["step"] <= boundary] +
                   [{**row, "step": row["step"] + boundary} for row in history if row["step"] > 0])
    baseline = None
    if args.baseline:
        other = json.loads(args.baseline.read_text(encoding="utf-8"))
        baseline = min(row["val"] for row in other["history"])
    width, height = 760, 430
    left, right, top, bottom = 68, 728, 54, 358
    xmax = max(1, max(row["step"] for row in history))
    ymax = max(1, math.ceil(max(max(row["train"], row["val"]) for row in history)), math.ceil(baseline or 0))

    def x(step):
        return left + (right - left) * step / xmax

    def y(loss):
        return bottom - (bottom - top) * loss / ymax

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
           '<title>Training and validation loss</title>',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<g font-family="Arial, sans-serif" fill="#263447">',
           f'<text x="{left}" y="28" font-size="19" font-weight="bold">{escape(report["model"])} learning curve</text>']
    for value in range(ymax + 1):
        yy = y(value)
        svg.extend([f'<path d="M {left} {yy:.1f} H {right}" stroke="#e0e6ed"/>',
                    f'<text x="{left - 12}" y="{yy + 4:.1f}" text-anchor="end" font-size="12">{value}</text>'])
    for i in range(6):
        step = round(xmax * i / 5)
        xx = x(step)
        svg.append(f'<text x="{xx:.1f}" y="{bottom + 19}" text-anchor="middle" font-size="12">{step}</text>')
    svg.extend([f'<text x="{(left + right) / 2}" y="{bottom + 41}" text-anchor="middle" font-size="13">Training steps</text>',
                f'<text x="18" y="{(top + bottom) / 2}" transform="rotate(-90 18 {(top + bottom) / 2})" text-anchor="middle" font-size="13">Cross-entropy (nats)</text>'])
    for key, color in (("train", "#1769aa"), ("val", "#c25416")):
        points = " ".join(f'{x(row["step"]):.1f},{y(row[key]):.1f}' for row in history)
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    if boundary is not None:
        xx = x(boundary)
        svg.extend([f'<path d="M {xx:.1f} {top} V {bottom}" stroke="#586675" stroke-dasharray="3 4"/>',
                    f'<text x="{xx + 6:.1f}" y="{top + 14}" font-size="12">Optimizer restart</text>'])
    svg.extend(['<text x="68" y="420" font-size="13" fill="#1769aa">● Train</text>',
                '<text x="158" y="420" font-size="13" fill="#c25416">● Validation</text>'])
    if baseline is not None:
        svg.extend([f'<path d="M {left} {y(baseline):.1f} H {right}" stroke="#586675" stroke-width="1.8" stroke-dasharray="6 4"/>',
                    f'<text x="280" y="420" font-size="13" fill="#586675">– – Baseline validation ({baseline:.3f})</text>'])
    svg.append('</g></svg>')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(svg), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
