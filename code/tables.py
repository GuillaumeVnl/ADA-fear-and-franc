"""
tables.py turns a DataFrame into a LaTeX table for the paper.

Code written with the assistance of Claude (Anthropic, Claude Opus 5.6). Typing, review and additional annotations by the author.
"""
import pandas as pd

import config


def cell(value, decimals):
    """One cell as LaTeX text -> rounded numbers, a dash for a missing value, special characters escaped."""
    if isinstance(value, float):
        return "--" if value != value else f"{value:z.{decimals}f}" 
    return str(value).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def save_latex(table, name, caption, decimals=3):
    """Write figures/<name>.tex in Overleaf: \\input{<name>.tex}, then refer to it with \\ref{tab:<name>}."""
    header = [table.index.name] + list(table.columns)
    lines = [" & ".join(cell(title, decimals) for title in header) + r" \\ \hline"]
    for label, row in zip(table.index, table.astype(object).to_numpy()):
        lines.append(" & ".join(cell(value, decimals) for value in [label, *row]) + r" \\")
    alignment = "l" + "".join("r" if pd.api.types.is_numeric_dtype(table[c]) else "l" for c in table.columns)
    text = r"\begin{table}[htbp]" + "\n" + r"\centering\footnotesize\setlength{\tabcolsep}{4pt}" + "\n"
    text += rf"\caption{{{caption}}}\label{{tab:{name}}}" + "\n"
    text += rf"\begin{{tabular}}{{{alignment}}} \hline" + "\n"
    text += "\n".join(lines) + r" \hline" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n"
    (config.FIGURES / f"{name}.tex").write_text(text, encoding="utf-8")
    print(f"Saved figures/{name}.tex")