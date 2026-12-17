"""Shared formatting for the benchmarks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def rule(title=""):
    if title:
        print(f"\n{title}")
        print("-" * max(len(title), 68))
    else:
        print("-" * 68)


def row(*cells, widths=None):
    widths = widths or [24] + [12] * (len(cells) - 1)
    parts = []
    for index, cell in enumerate(cells):
        width = widths[index] if index < len(widths) else 12
        text = str(cell)
        parts.append(text.ljust(width) if index == 0 else text.rjust(width))
    print("  ".join(parts))
