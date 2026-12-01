"""Write the appendix tables as LaTeX (needs `booktabs`).

Table A.2 lists every winner's test score per query type, since Figure 5.3 shows only one winner
per method; that winner is set in bold.

Usage:
    uv run python -m analysis.tables    # into analysis/tables/
"""
from __future__ import annotations

import argparse
from pathlib import Path

from analysis.data import ARMS, CELLS, LENGTHS, SELECTIVITIES, baseline, winners

OUT = Path(__file__).resolve().parent / "tables"


def num(v: float) -> str:
    """Three decimals without the leading zero, as on the figures' axes."""
    return f"{v:.3f}".lstrip("0") if v < 1 else f"{v:.2f}"


def query_types() -> str:
    ws = winners()
    cols = "l r " + " ".join(["rrr"] * len(SELECTIVITIES))
    lines = [
        r"\begin{table}[p]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\caption{Test score per query type of every winner and of each arm's baseline. Columns are "
        r"grouped by selectivity, then by query length in bytes. Fitness is the training fitness. "
        r"Bold: the winner shown in Figure~\ref{fig:query-types}, each method's winner with the "
        r"highest training fitness on its arm.}",
        r"\label{tab:query-types}",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{s}}}" for s in SELECTIVITIES) + r" \\",
        " ".join(rf"\cmidrule(lr){{{3 + 3 * k}-{5 + 3 * k}}}" for k in range(len(SELECTIVITIES))),
        r"Run & Fitness & " + " & ".join(str(n) for _ in SELECTIVITIES for n in LENGTHS) + r" \\",
        r"\midrule",
    ]
    for i, (arm, a) in enumerate(ARMS.items()):
        if i:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{{2 + len(CELLS)}}}{{l}}{{\textit{{{a['name']}}}}} \\")
        b = baseline(arm).cells
        lines.append(r"baseline & -- & " + " & ".join(num(b[c]) for c in CELLS) + r" \\")
        for m in ("cc", "sh"):
            three = sorted((w for w in ws if w.arm == arm and w.method == m), key=lambda w: w.run)
            top = max(three, key=lambda w: w.fitness)
            for w in three:
                cells = [num(w.own.cells[c]) for c in CELLS]
                row = [w.run, num(w.fitness)] + cells
                if w is top:
                    row = [rf"\textbf{{{x}}}" for x in row]
                lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


TABLES = {"query-types": ("tableA2-query-types.tex", query_types)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for file, make in TABLES.values():
        tmp = a.out / f".{file}.tmp"
        tmp.write_text(make())
        tmp.rename(a.out / file)
        print(a.out / file)


if __name__ == "__main__":
    main()
