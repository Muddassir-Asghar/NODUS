#!/usr/bin/env python3
"""
LaTeX Issue Finder (src/evaluation/check_latex_issues.py)
Scans reports/mid_eval1/main.log for Overfull/Underfull boxes and LaTeX warnings,
and maps them to the source lines in main.tex.
"""

import re
from pathlib import Path

LOG_PATH = Path("reports/mid_eval1/main.log")
TEX_PATH = Path("reports/mid_eval1/main.tex")


def main():
    if not LOG_PATH.exists():
        print(f"Log file not found: {LOG_PATH}")
        return

    content = LOG_PATH.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines()

    overfull_hboxes = []
    overfull_vboxes = []
    underfull_hboxes = []
    warnings = []

    pattern_hbox = re.compile(r"Overfull \\hbox \(([0-9.]+pt) too wide\) in paragraph at lines ([0-9]+)--([0-9]+)")
    pattern_vbox = re.compile(r"Overfull \\vbox \(([0-9.]+pt) too high\)")
    pattern_under = re.compile(r"Underfull \\hbox \(badness ([0-9]+)\) in paragraph at lines ([0-9]+)--([0-9]+)")

    for idx, line in enumerate(lines):
        m_hb = pattern_hbox.search(line)
        if m_hb:
            pts, start_l, end_l = m_hb.groups()
            overfull_hboxes.append((int(start_l), int(end_l), float(pts[:-2]), line))
            continue

        m_vb = pattern_vbox.search(line)
        if m_vb:
            pts = m_vb.group(1)
            # Find context
            ctx = lines[max(0, idx - 2):min(len(lines), idx + 3)]
            overfull_vboxes.append((pts, " ".join(ctx)))
            continue

        m_un = pattern_under.search(line)
        if m_un:
            badness, start_l, end_l = m_un.groups()
            underfull_hboxes.append((int(start_l), int(end_l), int(badness), line))
            continue

        if "Warning:" in line and "LaTeX" in line:
            warnings.append(line)

    print("=" * 80)
    print(f"LATEX DIAGNOSTIC REPORT: {LOG_PATH.name}")
    print("=" * 80)
    print(f"Total Overfull \\hbox: {len(overfull_hboxes)}")
    print(f"Total Overfull \\vbox: {len(overfull_vboxes)}")
    print(f"Total Underfull \\hbox: {len(underfull_hboxes)}")
    print(f"Total LaTeX Warnings: {len(warnings)}")
    print("-" * 80)

    # Group overfull by tex line
    print("\n>>> OVERFULL \\HBOX (CONTENT OVERFLOWING MARGINS):")
    seen_lines = set()
    for start_l, end_l, pts, raw in overfull_hboxes:
        key = (start_l, end_l)
        if key not in seen_lines:
            seen_lines.add(key)
            print(f"Lines {start_l}--{end_l} (Overflow: {pts:.1f} pt)")

    print("\n>>> OVERFULL \\VBOX (CONTENT OVERFLOWING VERTICAL PAGE HEIGHT):")
    for pts, ctx in overfull_vboxes:
        print(f"Overfull \\vbox: {pts}")

    print("\n>>> UNDERFULL \\HBOX (HIGH BADNESS / AWKWARD SPACING):")
    seen_under = set()
    for start_l, end_l, badness, raw in underfull_hboxes:
        if badness >= 5000:
            key = (start_l, end_l)
            if key not in seen_under:
                seen_under.add(key)
                print(f"Lines {start_l}--{end_l} (Badness: {badness})")

    if warnings:
        print("\n>>> OTHER WARNINGS:")
        for w in warnings:
            print(f"  {w}")


if __name__ == "__main__":
    main()
