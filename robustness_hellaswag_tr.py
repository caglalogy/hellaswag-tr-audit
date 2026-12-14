#!/usr/bin/env python3
"""HellaSwag-TR bulgularının sağlamlık analizleri.

Sadece Python standart kütüphanesi kullanılır. reproduce_hellaswag_tr.py ile aynı klasörde çalıştırılır:
    python3 robustness_hellaswag_tr.py --out results/

Yapılan analizler:
  1. Tekrar gruplarına göre küme bootstrap güven aralığı. Tekrarlar bağımsız sayılmaz.
  2. Ayrık veride doğrulama. Önceden ilan edilmiş bir kural ailesinden, her biçim için kural
     verinin yarısında seçilir, diğer yarısında raporlanır. Bölme tekrar gruplarına göre yapılır.
     100 farklı rastgele bölme denenir.
  3. Öğrenilmiş bir "sadece şıklar" tabanı. Yüzey özellikleri üzerinde koşullu logit modeli,
     tekrar gruplarına göre 5 katlı çapraz doğrulama.
  4. Doğru cevap ile yanlış şıkların betimsel karşılaştırması.
  5. Tekrar eşiği için duyarlılık analizi.
  6. dedup_shortcut_hard alt kümesindeki seçim yanlılığı.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reproduce_hellaswag_tr as R  # noqa: E402

SEED = 20261214


# ---------- kural ailesi (önceden ilan edilmiş; yazıdaki tüm denemeler) ----------
def _len(c): return len(c["text"])
def _ov(item):
    ctx = R.words(item["question"])
    return lambda c: len(R.words(c["text"]) & ctx) / max(1, len(R.words(c["text"])))

def rule_longest(it): return max(it["choices"], key=_len)["label"]
def rule_shortest(it): return min(it["choices"], key=_len)["label"]
def rule_min_overlap(it): return min(it["choices"], key=_ov(it))["label"]
def rule_max_overlap(it): return max(it["choices"], key=_ov(it))["label"]
def rule_odd_length(it):
    L = {c["label"]: _len(c) for c in it["choices"]}
    return max(L, key=lambda k: abs(L[k] - sum(v for j, v in L.items() if j != k) / 3))
def rule_lower_else_longest(it):
    low = [c for c in it["choices"] if R.starts_lowercase(c["text"])]
    return low[0]["label"] if len(low) == 1 else rule_longest(it)
def rule_lower_else_min_overlap(it):
    low = [c for c in it["choices"] if R.starts_lowercase(c["text"])]
    return low[0]["label"] if len(low) == 1 else rule_min_overlap(it)

RULES = {f.__name__: f for f in (rule_longest, rule_shortest, rule_min_overlap, rule_max_overlap,
                                 rule_odd_length, rule_lower_else_longest,
                                 rule_lower_else_min_overlap)}


# ---------- öğrenilmiş sadece-şıklar tabanı ----------
def option_features(it, c):
    t = c["text"]
    lens = [len(x["text"]) for x in it["choices"]]
    ov = _ov(it)
    qa = 1.0 if R.is_qa_format(it) else 0.0
    base = [
        math.log1p(len(t)) - math.log1p(st.mean(lens)),
        1.0 if len(t) == max(lens) else 0.0,
        1.0 if len(t) == min(lens) else 0.0,
        1.0 if R.starts_lowercase(t) else 0.0,
        0.0 if t.rstrip().endswith((".", "!", "?", '"', "”", ")")) else 1.0,
        float(t.count('"') % 2),
        1.0 if len([s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]) == 2 else 0.0,
        ov(c),
        1.0 if re.search(r"[·◽•#]|\d\)|\b\d+-", t) else 0.0,
        1.0 if re.search(r"\w[.,]\w|\s{2,}", t) else 0.0,
    ]
    return base + [b * qa for b in base]  # biçime göre ayrı ağırlıklar


def fit_clogit(X, y, epochs=60, lr=0.1, l2=1e-3, seed=0):
    """X: öğe başına 4 şıkkın özellik listesi; y: doğru şıkkın indeksi."""
    d = len(X[0][0]); w = [0.0] * d; rng = random.Random(seed); idx = list(range(len(X)))
    for ep in range(epochs):
        rng.shuffle(idx); step = lr / (1 + 0.05 * ep)
        for i in idx:
            s = [sum(wj * xj for wj, xj in zip(w, x)) for x in X[i]]
            m = max(s); e = [math.exp(v - m) for v in s]; z = sum(e); p = [v / z for v in e]
            for j in range(d):
                g = sum(p[k] * X[i][k][j] for k in range(4)) - X[i][y[i]][j]
                w[j] -= step * (g + l2 * w[j])
    return w


def predict(w, x4):
    return max(range(len(x4)), key=lambda k: sum(a * b for a, b in zip(w, x4[k])))


# ---------- yardımcılar ----------
def clusters(items):
    groups = R.near_duplicate_groups(items)
    cid = list(range(len(items)))
    for g in groups:
        for i in g: cid[i] = g[0]
    return cid, groups


def cluster_bootstrap(correct, cid, B=2000, seed=SEED):
    by = {}
    for i, c in enumerate(cid): by.setdefault(c, []).append(i)
    keys = list(by); rng = random.Random(seed); vals = []
    for _ in range(B):
        k = n = 0
        for c in (rng.choice(keys) for _ in keys):
            k += sum(correct[i] for i in by[c]); n += len(by[c])
        vals.append(k / n)
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def chi2_sf_df3(x):
    return math.erfc(math.sqrt(x / 2)) + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--cache", type=Path, default=Path(".cache"))
    a = ap.parse_args()
    items = R.download(a.cache); n = len(items)
    fmt = ["qa" if R.is_qa_format(it) else "wh" for it in items]
    cid, groups = clusters(items)
    out = {}

    # 1. küme bootstrap
    main_ok = [R.shortcut_prediction(it) == it["answer"] for it in items]
    lo, hi = cluster_bootstrap(main_ok, cid)
    out["shortcut_cluster_bootstrap_ci95"] = [lo, hi]

    # 2. ayrık doğrulama (kural seçimi A yarısında, rapor B yarısında)
    rule_ok = {name: [f(it) == it["answer"] for it in items] for name, f in RULES.items()}
    keys = sorted(set(cid)); held = []; chosen = {}
    for s in range(100):
        rng = random.Random(SEED + s); half = {k: rng.random() < 0.5 for k in keys}
        A = [i for i in range(n) if half[cid[i]]]; B = [i for i in range(n) if not half[cid[i]]]
        pick = {}
        for f in ("qa", "wh"):
            cand = {r: sum(rule_ok[r][i] for i in A if fmt[i] == f) for r in RULES}
            pick[f] = max(cand, key=cand.get)
        chosen[str(pick)] = chosen.get(str(pick), 0) + 1
        held.append(sum(rule_ok[pick[fmt[i]]][i] for i in B) / len(B))
    out["held_out"] = {"n_splits": 100, "mean": st.mean(held), "min": min(held), "max": max(held),
                       "rules_chosen": chosen, "rule_family": list(RULES)}
    out["rule_family_full_set"] = {
        r: {"all": sum(v) / n,
            "qa": sum(v[i] for i in range(n) if fmt[i] == "qa") / fmt.count("qa"),
            "wh": sum(v[i] for i in range(n) if fmt[i] == "wh") / fmt.count("wh")}
        for r, v in rule_ok.items()}

    # 3. öğrenilmiş sadece-şıklar tabanı (gruplu 5 katlı CV)
    X = [[option_features(it, c) for c in it["choices"]] for it in items]
    y = [[c["label"] for c in it["choices"]].index(it["answer"]) for it in items]
    rng = random.Random(SEED); fold = {k: rng.randrange(5) for k in keys}
    learned_ok = [False] * n
    for f in range(5):
        tr = [i for i in range(n) if fold[cid[i]] != f]; te = [i for i in range(n) if fold[cid[i]] == f]
        w = fit_clogit([X[i] for i in tr], [y[i] for i in tr], seed=f)
        for i in te: learned_ok[i] = predict(w, X[i]) == y[i]
    p = sum(learned_ok) / n; lo, hi = cluster_bootstrap(learned_ok, cid)
    out["learned_choice_only"] = {"acc": p, "cluster_ci95": [lo, hi],
                                  "qa": sum(learned_ok[i] for i in range(n) if fmt[i] == "qa") / fmt.count("qa"),
                                  "wh": sum(learned_ok[i] for i in range(n) if fmt[i] == "wh") / fmt.count("wh"),
                                  "n_features": len(X[0][0])}

    # 4. betimsel: doğru cevap ve yanlış şıklar
    desc = {}
    for f in ("qa", "wh"):
        g, d = [], []
        for i, it in enumerate(items):
            if fmt[i] != f: continue
            ov = _ov(it)
            for c in it["choices"]:
                row = (len(c["text"]), R.starts_lowercase(c["text"]), ov(c))
                (g if c["label"] == it["answer"] else d).append(row)
        desc[f] = {k: {"mean_len": st.mean(r[0] for r in v), "sd_len": st.pstdev(r[0] for r in v),
                       "lowercase_start": sum(r[1] for r in v) / len(v),
                       "ctx_overlap": st.mean(r[2] for r in v)} for k, v in (("gold", g), ("distractor", d))}
    out["descriptive"] = desc

    # 5. tekrar eşiği duyarlılığı
    sens = {}
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        gg = R.near_duplicate_groups(items, threshold=t)
        sens[str(t)] = {"groups": len(gg), "redundant": sum(len(x) - 1 for x in gg)}
    out["dup_threshold_sensitivity"] = sens

    # 6. dedup_shortcut_hard seçim yanlılığı
    red = {i for g in groups for i in g[1:]}
    ident = {i for i, it in enumerate(items) if R.identical_options(it)}
    dedup = [i for i in range(n) if i not in red and i not in ident]
    hard = [i for i in dedup if not main_ok[i]]
    out["hard_subset_bias"] = {
        "n": len(hard),
        "gold_is_longest": sum(rule_longest(items[i]) == items[i]["answer"] for i in hard) / len(hard),
        "rule_shortest_acc": sum(rule_ok["rule_shortest"][i] for i in hard) / len(hard),
        "learned_choice_only_acc": sum(learned_ok[i] for i in hard) / len(hard),
    }
    out["learned_choice_only_on_dedup"] = sum(learned_ok[i] for i in dedup) / len(dedup)

    # şık konumu p değeri
    pos = {}
    for it in items: pos[it["answer"]] = pos.get(it["answer"], 0) + 1
    chi2 = sum((c - n / 4) ** 2 / (n / 4) for c in pos.values())
    out["answer_position"] = {"chi2": chi2, "df": 3, "p": chi2_sf_df3(chi2)}

    (a.out / "robustness.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
