"""Generates docs/assets/logo.svg (the Robustera mark): a pass/fail boundary with the
sample points an adaptive search concentrates along it. Deterministic.

    python docs/assets/src/make_logo.py
"""

import math
from pathlib import Path

W = 128
OUT = Path(__file__).resolve().parent.parent / "logo.svg"


def curve(t: float) -> tuple[float, float]:
    """The boundary: lower-left to upper-right, gently S-shaped."""
    return 14 + 100 * t, 108 - 88 * t + 9 * math.sin(2 * math.pi * t)


def normal(t: float) -> tuple[float, float]:
    (x1, y1), (x2, y2) = curve(max(0.0, t - 0.005)), curve(min(1.0, t + 0.005))
    nx, ny = y2 - y1, -(x2 - x1)  # SVG y points down: this is the upper-left (pass) side
    n = math.hypot(nx, ny)
    return nx / n, ny / n


def main() -> None:
    line = [curve(i / 80) for i in range(81)]
    path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in line)
    # the fail region: below/right of the boundary, closed through the lower-right corner
    fail = path + f" L{W + 20},{-20} L{W + 20},{W + 20} L{-20},{W + 20} Z"
    dots = []
    for i, t in enumerate([0.12, 0.24, 0.36, 0.48, 0.6, 0.72, 0.84]):
        x, y = curve(t)
        nx, ny = normal(t)
        side = 1 if i % 2 == 0 else -1  # alternate pass / fail side, close to the line
        d = side * 9.5
        colour = "#5eead4" if side > 0 else "#fb7185"
        dots.append(
            f'<circle cx="{x + nx * d:.1f}" cy="{y + ny * d:.1f}" r="4.2" fill="{colour}"/>'
        )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {W}" width="{W}" \
height="{W}" role="img" aria-label="Robustera">
  <title>Robustera</title>
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#1e1b4b"/>
      <stop offset="1" stop-color="#0c4a6e"/>
    </linearGradient>
    <clipPath id="tile"><rect width="{W}" height="{W}" rx="28"/></clipPath>
  </defs>
  <rect width="{W}" height="{W}" rx="28" fill="url(#bg)"/>
  <g clip-path="url(#tile)">
    <path d="{fail}" fill="#fb7185" opacity="0.2"/>
    <path d="{path}" fill="none" stroke="#ffffff" stroke-width="6.5" \
stroke-linecap="round" stroke-linejoin="round"/>
    {"".join(dots)}
  </g>
</svg>
"""
    OUT.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
