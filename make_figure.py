#!/usr/bin/env python3
"""Şekil 1'i (figures/fig1_kisa_yol.svg) analiz çıktılarından üretir.

Sadece Python standart kütüphanesi kullanılır.
    python3 make_figure.py --results results/ --out figures/fig1_kisa_yol.svg

Model puanları analizden gelmez. TÜBİTAK BİLGEM'in bilge.gov.tr'de raporladığı değerlerdir
(Aralık 2026; değerlendirme protokolü yayınlanmamıştır).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPORTED = [("Bilge-9B-base", 58.40), ("gemma-2-9b", 58.04),
            ("glm-4-9b", 54.27), ("Qwen3-8B-Base", 50.51)]
N_ITEMS = 1554
COLORS = {"model": "#257de0", "base": "#f47230"}  # doğrulanmış iki renkli palet


def fmt(v: float) -> str:
    return f"{v:.1f}".replace(".", ",")


def binom_ci(v: float, n: int = N_ITEMS) -> tuple[float, float]:
    p = v / 100
    h = 1.96 * math.sqrt(p * (1 - p) / n) * 100
    return v - h, v + h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("figures/fig1_kisa_yol.svg"))
    a = ap.parse_args()
    res = json.loads((a.results / "results.json").read_text())
    rob = json.loads((a.results / "robustness.json").read_text())

    rule = 100 * res["shortcut"]["overall"]["acc"]
    rule_ci = tuple(100 * x for x in rob["shortcut_cluster_bootstrap_ci95"])
    learned = 100 * rob["learned_choice_only"]["acc"]
    learned_ci = tuple(100 * x for x in rob["learned_choice_only"]["cluster_ci95"])

    rows = [("Yüzeysel özellik modeli*", learned, "base", learned_ci),
            ("Okumadan uygulanan kural", rule, "base", rule_ci)]
    rows += [(name, v, "model", binom_ci(v)) for name, v in REPORTED]
    rows.sort(key=lambda r: -r[1])

    W, H, L, R, T, bh, gap = 780, 455, 210, 630, 86, 28, 14
    x = lambda v: L + (R - L) * v / 70  # noqa: E731
    yb = T + len(rows) * (bh + gap) - gap
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         'font-family="system-ui,-apple-system,Segoe UI,Roboto,sans-serif" role="img" '
         'aria-label="HellaSwag-TR: shortcut baseline\'lar ve raporlanan model puanları">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         '<text x="24" y="32" font-size="18" font-weight="600" fill="#191919">'
         'HellaSwag-TR: soruyu anlamadan ulaşılan doğruluk</text>',
         '<text x="24" y="54" font-size="13" fill="#666666">Doğruluk (%), çizgiler %95 güven aralığı. '
         f'<tspan fill="{COLORS["model"]}" font-weight="600">■</tspan> TÜBİTAK\'ın raporladığı model puanları  '
         f'<tspan fill="{COLORS["base"]}" font-weight="600">■</tspan> shortcut baseline\'lar</text>']
    for t in range(0, 71, 10):
        s.append(f'<line x1="{x(t):.1f}" y1="{T-6}" x2="{x(t):.1f}" y2="{yb+4}" stroke="#ececec" stroke-width="1"/>')
        s.append(f'<text x="{x(t):.1f}" y="{yb+20}" font-size="11" fill="#666666" text-anchor="middle">{t}</text>')
    for i, (name, v, kind, (lo, hi)) in enumerate(rows):
        y = T + i * (bh + gap); cy = y + bh / 2; xv = x(v); w = 600 if kind == "base" else 400
        s.append(f'<text x="{L-10}" y="{cy+4}" font-size="13" fill="#191919" text-anchor="end" font-weight="{w}">{name}</text>')
        s.append(f'<path d="M{L},{y} H{xv-4:.1f} Q{xv:.1f},{y} {xv:.1f},{y+4} V{y+bh-4} Q{xv:.1f},{y+bh} {xv-4:.1f},{y+bh} H{L} Z" '
                 f'fill="{COLORS[kind]}"><title>{name}: %{fmt(v)} (GA {fmt(lo)}–{fmt(hi)})</title></path>')
        s.append(f'<line x1="{x(lo):.1f}" y1="{cy}" x2="{x(hi):.1f}" y2="{cy}" stroke="#191919" stroke-width="1.5"/>')
        for e in (lo, hi):
            s.append(f'<line x1="{x(e):.1f}" y1="{cy-5}" x2="{x(e):.1f}" y2="{cy+5}" stroke="#191919" stroke-width="1.5"/>')
        s.append(f'<text x="{x(hi)+8:.1f}" y="{cy+4}" font-size="13" fill="#191919" font-weight="{w}">{fmt(v)}</text>')
    s.append(f'<line x1="{x(25):.1f}" y1="{T-12}" x2="{x(25):.1f}" y2="{yb+4}" stroke="#666666" stroke-width="1.5" stroke-dasharray="4 4"/>')
    s.append(f'<text x="{x(25)+6:.1f}" y="{T-14}" font-size="12" fill="#666666">Şans: %25</text>')
    notes = [
        "Model puanları: bilge.gov.tr (TÜBİTAK BİLGEM, Aralık 2026; protokol yayınlanmamış). "
        f"Aralıkları yaklaşık (binom, n = {N_ITEMS:,}).".replace("n = 1,554", "n = 1.554"),
        "Okumadan uygulanan kural: 1mQA biçiminde küçük harfle başlayan tek şık, yoksa en uzun şık; wikihow biçiminde en kısa şık.",
        "*Yüzeysel özellik modeli: 20 özellik (biçim ve bağlamla kelime örtüşmesi; anlam yok); tekrar gruplarına göre 5 katlı çapraz doğrulama.",
        "Baseline aralıkları tekrar gruplarına göre küme bootstrap. Yeniden üretim: reproduce_ ve robustness_hellaswag_tr.py",
    ]
    for j, t in enumerate(notes):
        s.append(f'<text x="24" y="{yb+44+16*j}" font-size="11" fill="#666666">{t}</text>')
    s.append("</svg>")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(s))
    print(f"yazıldı: {a.out}")


if __name__ == "__main__":
    main()
