#!/usr/bin/env python3
"""Yeni üretilen çıktıları commit'lenmiş sonuçlarla karşılaştırır.

    python3 check_results.py --expected results/ --actual out/

Karşılaştırma kuralları:
- JSON değerleri: sayılar 1e-9 göreli toleransla, diğer her şey birebir.
- ID listeleri (subsets/*.txt): birebir.
Fark bulunursa çıkış kodu 1 olur.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def compare(a, b, path="$"):
    if isinstance(a, bool) or isinstance(b, bool):
        return [] if a == b else [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) else [f"{path}: {a} != {b}"]
    if type(a) is not type(b):
        return [f"{path}: tür farklı ({type(a).__name__} / {type(b).__name__})"]
    if isinstance(a, dict):
        out = [f"{path}.{k}: eksik" for k in a.keys() - b.keys()]
        out += [f"{path}.{k}: fazladan" for k in b.keys() - a.keys()]
        for k in a.keys() & b.keys():
            out += compare(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}: uzunluk {len(a)} != {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += compare(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected", type=Path, required=True)
    ap.add_argument("--actual", type=Path, required=True)
    a = ap.parse_args()
    problems = []
    for name in ("results.json", "robustness.json"):
        exp = json.loads((a.expected / name).read_text())
        act = json.loads((a.actual / name).read_text())
        problems += [f"{name} {p}" for p in compare(exp, act)]
    for f in sorted((a.expected / "subsets").glob("*.txt")):
        g = a.actual / "subsets" / f.name
        if not g.exists() or f.read_text() != g.read_text():
            problems.append(f"subsets/{f.name}: farklı ya da eksik")
    if problems:
        print(f"{len(problems)} fark bulundu:")
        for p in problems[:50]:
            print("  -", p)
        sys.exit(1)
    print("Tüm sonuçlar commit'lenmiş değerlerle aynı.")


if __name__ == "__main__":
    main()
