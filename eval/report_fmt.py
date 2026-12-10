"""Markdown formatting shared by the report scripts.

Byte-for-byte output of the committed reports depends on these exact rules.
"""
from __future__ import annotations

MISSING = "—"


def num(x, d: int = 3) -> str:
    """Floats to ``d`` decimals; ints and strings unchanged; None as a dash."""
    if x is None:
        return MISSING
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def fixed(x, d: int = 3) -> str:
    """Any number to ``d`` decimals (ints too); None as a dash."""
    return MISSING if x is None else f"{x:.{d}f}"


def ci(pair, d: int = 3) -> str:
    if not pair or len(pair) != 2:
        return MISSING
    return f"[{pair[0]:.{d}f}, {pair[1]:.{d}f}]"


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)
