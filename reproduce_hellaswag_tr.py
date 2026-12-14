#!/usr/bin/env python3
"""HellaSwag-TR deterministik bulgularını yeniden üretir.

Yalnızca Python standart kütüphanesi kullanılır. Kullanım:
    python3 reproduce_hellaswag_tr.py --out results/

Yaptıkları:
  1. Veri setini sabit bir revizyondan indirir ve SHA-256 değerini doğrular.
  2. "Okumadan çözme" (shortcut) kurallarını hesaplar.
  3. Neredeyse aynı bağlamları (tekrar grupları) ve birebir aynı şıkları bulur.
  4. Şık konumu dengesini test eder.
  5. Sonuçları (results.json) ve soru ID listelerini (subsets/*.txt) yazar.

Hiçbir LLM yargısı kullanılmaz; her sayı bu betikten aynen çıkar.
Veri setinin metinleri yeniden dağıtılmaz; çıktılarda yalnızca soru ID'leri yer alır.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import urllib.request
from pathlib import Path

REPO = "BILGEM-AI/Hellaswag-TR"
REVISION = "55e4ac26ba6c7cb40161a26a46b8ea170f79948c"  # 14.12.2026 itibarıyla main
FILENAME = "HellaSwag-TR.json"
SHA256 = "77624d9632b9b6b214f753fa919f31e679138acbc777fb379ccecb4e274ca183"

WORD = re.compile(r"\w+")
NONWORD = re.compile(r"\W+")


# ---------- yardımcılar ----------
def download(cache: Path) -> list[dict]:
    path = cache / f"{REVISION[:12]}_{FILENAME}"
    if not path.exists():
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILENAME}"
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as r:
            path.write_bytes(r.read())
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"SHA-256 uyuşmuyor: {digest} (beklenen {SHA256})")
    return json.loads(data)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, center - half, center + half


def words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def starts_lowercase(text: str) -> bool:
    t = text.lstrip(' "“\'(').strip()
    return bool(t) and t[0].islower()


def is_qa_format(item: dict) -> bool:
    # 1mQA öğelerinde [bölüm] etiketi boştur. Bu bilgi modelin girdisinde görünür.
    q = item["question"]
    return "[bölüm]  [adım]" in q or "[bölüm] [adım]" in q


def choice_text(item: dict, label: str) -> str:
    return next(c["text"] for c in item["choices"] if c["label"] == label)


# ---------- 1. okumadan çözme ----------
def shortcut_prediction(item: dict) -> str:
    """Bağlamın içeriğine hiç bakmadan, sadece şıkların biçimiyle tahmin.

    Girdiden okunan tek bilgi, öğenin biçimi (1mQA'da [bölüm] etiketi boş).
    - 1mQA biçimi: küçük harfle başlayan tek şık varsa o, yoksa en uzun şık.
    - wikihow biçimi: en kısa şık.
    Bu kural çifti, robustness_hellaswag_tr.py'deki ayrık-veri prosedürünün
    100 bölmenin 97'sinde seçtiği çifttir.
    """
    choices = item["choices"]
    if is_qa_format(item):
        lower = [c for c in choices if starts_lowercase(c["text"])]
        if len(lower) == 1:
            return lower[0]["label"]
        return max(choices, key=lambda c: len(c["text"]))["label"]
    return min(choices, key=lambda c: len(c["text"]))["label"]


def overlap_prediction(item: dict) -> str:
    """İkincil kural: bağlamla en az kelime paylaşan şık (wikihow'daki 'yankı' izi)."""
    ctx = words(item["question"])
    return min(item["choices"],
               key=lambda c: len(words(c["text"]) & ctx) / max(1, len(words(c["text"]))))["label"]


# ---------- 2. tekrarlar ----------
def near_duplicate_groups(items: list[dict], k: int = 5, threshold: float = 0.5,
                          max_df: int = 30) -> list[list[int]]:
    """Başlık atılmış bağlam gövdeleri üzerinde 5'li kelime shingle'ları ve Jaccard ≥ 0.5.

    max_df: 30'dan fazla öğede geçen shingle'lar (kalıp ifadeler) aday üretiminde atlanır.
    """
    def body(q: str) -> str:
        q = re.sub(r"\[başlık\].*?\[bölüm\]", "", q, flags=re.S)
        return NONWORD.sub(" ", q.lower()).strip()

    def shingles(t: str) -> set[str]:
        w = t.split()
        return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}

    sh = [shingles(body(it["question"])) for it in items]
    index: dict[str, list[int]] = collections.defaultdict(list)
    for i, s in enumerate(sh):
        for g in s:
            index[g].append(i)
    shared = collections.Counter()
    for ids in index.values():
        if len(ids) < max_df:
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    shared[(ids[a], ids[b])] += 1
    parent = list(range(len(items)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), c in shared.items():
        if c / len(sh[a] | sh[b]) >= threshold:
            parent[find(a)] = find(b)
    groups = collections.defaultdict(list)
    for i in range(len(items)):
        groups[find(i)].append(i)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def identical_options(item: dict) -> list[tuple[str, str]]:
    norm = [NONWORD.sub(" ", c["text"].lower()).strip() for c in item["choices"]]
    labels = [c["label"] for c in item["choices"]]
    return [(labels[i], labels[j]) for i in range(len(norm)) for j in range(i + 1, len(norm))
            if norm[i] == norm[j]]


# ---------- ana akış ----------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--cache", type=Path, default=Path(".cache"))
    args = ap.parse_args()

    items = download(args.cache)
    n = len(items)
    ids = [it["id"] for it in items]
    src = ["1mQA" if is_qa_format(it) else "wikihow" for it in items]
    res: dict = {"dataset": REPO, "revision": REVISION, "sha256": SHA256, "n_items": n,
                 "subset_sizes": dict(collections.Counter(src))}

    # 1. okumadan çözme
    correct = [shortcut_prediction(it) == it["answer"] for it in items]
    p, lo, hi = wilson(sum(correct), n)
    res["shortcut"] = {"overall": {"acc": p, "ci95": [lo, hi], "k": sum(correct)}, "chance": 0.25}
    for s in ("1mQA", "wikihow"):
        idx = [i for i in range(n) if src[i] == s]
        k = sum(correct[i] for i in idx)
        p, lo, hi = wilson(k, len(idx))
        res["shortcut"][s] = {"acc": p, "ci95": [lo, hi], "k": k, "n": len(idx)}
    longest = sum(max(it["choices"], key=lambda c: len(c["text"]))["label"] == it["answer"]
                  for it in items)
    unique_lower = [it for it in items
                    if sum(starts_lowercase(c["text"]) for c in it["choices"]) == 1]
    ul_correct = sum(next(c for c in it["choices"] if starts_lowercase(c["text"]))["label"]
                     == it["answer"] for it in unique_lower)
    res["shortcut"]["rule_longest_only"] = longest / n
    wh = [i for i in range(n) if src[i] == "wikihow"]
    res["shortcut"]["wikihow_overlap_rule"] = sum(overlap_prediction(items[i]) == items[i]["answer"]
                                                  for i in wh) / len(wh)
    res["shortcut"]["rule_unique_lowercase"] = {"applicable": len(unique_lower),
                                                "correct": ul_correct}

    # 2. tekrarlar ve aynı şıklar
    groups = near_duplicate_groups(items)
    redundant = {i for g in groups for i in g[1:]}  # her gruptan ilk (en küçük ID) tutulur
    same_gold = sum(len({NONWORD.sub(" ", choice_text(items[i], items[i]["answer"]).lower())
                         for i in g}) < len(g) for g in groups)
    ident = {i: identical_options(it) for i, it in enumerate(items) if identical_options(it)}
    res["duplicates"] = {
        "groups": len(groups), "items_in_groups": sum(len(g) for g in groups),
        "redundant_copies": len(redundant), "largest_group": max(len(g) for g in groups),
        "groups_with_shared_gold_text": same_gold,
        "group_ids": [[ids[i] for i in g] for g in sorted(groups, key=len, reverse=True)],
    }
    res["identical_options"] = [{"id": ids[i], "pairs": v, "answer": items[i]["answer"]}
                                for i, v in ident.items()]

    # 3. şık konumu dengesi
    pos = collections.Counter(it["answer"] for it in items)
    chi2 = sum((c - n / 4) ** 2 / (n / 4) for c in pos.values())
    res["answer_position"] = {"counts": dict(sorted(pos.items())), "chi2_df3": chi2,
                              "note": "df=3 için χ² kritik değeri (α=0.05) 7.81"}

    # 4. alt kümeler (yalnızca deterministik kurallar)
    drop = redundant | set(ident)
    dedup = [i for i in range(n) if i not in drop]
    hard = [i for i in dedup if not correct[i]]
    sub_dir = args.out / "subsets"
    sub_dir.mkdir(parents=True, exist_ok=True)
    for name, sel in (("dedup", dedup), ("dedup_shortcut_hard", hard),
                      ("shortcut_solvable", [i for i in range(n) if correct[i]])):
        (sub_dir / f"{name}.txt").write_text("\n".join(ids[i] for i in sel) + "\n")
    p, lo, hi = wilson(sum(correct[i] for i in dedup), len(dedup))
    res["subsets"] = {"dedup": len(dedup), "dedup_shortcut_hard": len(hard),
                      "shortcut_acc_on_dedup": {"acc": p, "ci95": [lo, hi]}}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))

    s = res["shortcut"]
    d = res["duplicates"]
    print(f"Öğe sayısı: {n}  {res['subset_sizes']}")
    print(f"Okumadan çözme: %{100*s['overall']['acc']:.1f} "
          f"[binom GA {100*s['overall']['ci95'][0]:.1f}–{100*s['overall']['ci95'][1]:.1f}; "
          f"tekrarları hesaba katan küme GA için robustness_hellaswag_tr.py] (şans %25)")
    print(f"  1mQA %{100*s['1mQA']['acc']:.1f} · wikihow %{100*s['wikihow']['acc']:.1f} · "
          f"sadece en uzun şık %{100*s['rule_longest_only']:.1f} · "
          f"tek küçük harfli şık {s['rule_unique_lowercase']['correct']}/"
          f"{s['rule_unique_lowercase']['applicable']}")
    print(f"Tekrar: {d['groups']} grup, {d['items_in_groups']} öğe, "
          f"{d['redundant_copies']} fazla kopya, en büyük grup {d['largest_group']}, "
          f"aynı doğru cevaplı grup {d['groups_with_shared_gold_text']}")
    print(f"Aynı şık (noktalama ve büyük-küçük harf hariç): {len(res['identical_options'])} öğe")
    print(f"Şık konumu: {res['answer_position']['counts']} χ²={chi2:.2f}")
    print(f"Alt kümeler: dedup {len(dedup)}, dedup∩kısa-yol-zor {len(hard)}; "
          f"dedup üzerinde okumadan çözme %{100*p:.1f}")


if __name__ == "__main__":
    main()
