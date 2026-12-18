# HellaSwag-TR denetimi: shortcut baseline'lar ve tekrarlar

Bu repo, **[Soruyu Okumadan Yarıdan Fazlası: HellaSwag-TR Gerçekte Neyi Ölçüyor?](https://caglasener.substack.com/p/soruyu-okumadan-yardan-fazlas-hellaswag)** yazısındaki her sayıyı yeniden üreten kodu içerir.

İncelenen veri seti, TÜBİTAK BİLGEM'in yayınladığı [`BILGEM-AI/Hellaswag-TR`](https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR) (1.554 soru, revizyon `55e4ac26`). Bu repodaki bulguların hepsi **deterministik**. LLM yargısı ya da öznel etiketleme kullanılmadı.

*English summary below.*

## Bulgular

| Bulgu | Sonuç |
|---|---|
| Bağlamın içeriğine bakmayan iki kural (shortcut baseline) | **%54,6** doğruluk (%95 GA 51,7–57,5, tekrar gruplarına göre küme bootstrap). Şans %25. |
| Kural seçimi verinin bir yarısında, ölçüm diğer yarısında (100 bölme) | Ortalama **%54,3** (en düşük %49,8, en yüksek %58,6) |
| 20 yüzeysel özellikle eğitilmiş model (5 katlı gruplu çapraz doğrulama) | **%59,7** (%95 GA 56,9–62,5) |
| Neredeyse aynı bağlamlar (Jaccard ≥ 0,5, 5'li kelime öbekleri) | 169 grup, **328 fazla kopya (%21)**, en büyük grup 17 soru |
| Aynı şıklar | 4 soru |
| Şık konumu dengesi | χ² = 4,4, sd = 3, p ≈ 0,22. Dengesizlik yok. |

**Kurallar:**
- **1mQA biçimi** (`[bölüm]` etiketi boş): Küçük harfle başlayan tek şık varsa onu, yoksa en uzun şıkkı seç.
- **wikihow biçimi:** En kısa şıkkı seç.

Kuralları seçmek için yedi kurallık önceden ilan edilmiş bir aile kullanıldı. Ailenin tamamı `robustness_hellaswag_tr.py` içinde.

## Yeniden üretim

Gereken tek şey Python 3.9 veya üstü. Dış bağımlılık yok. (Otomatik test 3.10 ve 3.12 ile çalışıyor, 3.9 yerelde test edildi.)

```bash
python3 reproduce_hellaswag_tr.py --out results/    # ana bulgular ve ID listeleri (<1 sn)
python3 robustness_hellaswag_tr.py --out results/   # ayrık doğrulama, öğrenilmiş baseline, duyarlılık (~5 sn)
python3 make_figure.py                              # figures/fig1_kisa_yol.svg
python3 check_results.py --expected results/ --actual results/
```

Betikler veri setini sabit bir revizyondan indirir (`.cache/`) ve SHA-256 ile doğrular. Repodaki `results/` klasörü, bu betiklerin çıktısının commit'lenmiş halidir. GitHub Actions her değişiklikte betikleri temiz bir ortamda yeniden çalıştırır ve çıktıları bu dosyalarla karşılaştırır.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `reproduce_hellaswag_tr.py` | Shortcut kuralları, tekrar grupları, aynı şıklar, şık konumu, ID listeleri |
| `robustness_hellaswag_tr.py` | Küme bootstrap, ayrık doğrulama, öğrenilmiş baseline, betimsel tablo, eşik duyarlılığı, `dedup_shortcut_hard` seçim yanlılığı |
| `make_figure.py` | Yazıdaki Şekil 1 |
| `check_results.py` | Yeni çıktıları commit'lenmiş sonuçlarla karşılaştırır |
| `results/results.json`, `results/robustness.json` | Tüm sayılar, tekrar gruplarının ID listeleri dahil |
| `results/subsets/dedup.txt` | Tekrarlar ve aynı şıklı sorular çıkarılmış, 1.223 soru ID'si |
| `results/subsets/dedup_shortcut_hard.txt` | `dedup` içinde kuralların çözemediği 556 soru. **Sadece tanı amaçlı**, ters yönde seçim yanlılığı taşır (bkz. yazı). |
| `results/subsets/shortcut_solvable.txt` | Kuralların doğru çözdüğü sorular |

**ID listelerini kullanmak için:** Veri setini Hugging Face'ten kendiniz indirin ve `id` alanına göre filtreleyin.

## Sınırlar

- **Model davranışı test edilmedi.** Bu analiz, modellerin bu kısa yolları gerçekten kullandığını göstermez. Gösterdiği şey şu: veri setinde, soruyu anlamadan ulaşılabilen bir taban var.
- **Model puanları** TÜBİTAK BİLGEM'in bilge.gov.tr'de raporladığı değerlerdir. Değerlendirme protokolü yayınlanmamıştır.
- **İçerik düzeyindeki sorunlar** (birden fazla geçerli şık, tartışmalı doğru cevap vb.) bu repoda yok. İnsan doğrulamasından sonra ayrıca yayınlanacak.
- **Kapsam:** Betikler HellaSwag-TR'ye özgüdür. Herhangi bir çoktan seçmeli sette çalışan genel bir denetim aracı bir sonraki yazıyla ayrı bir repo olarak yayınlanacak.

## Veri ve lisans

- **Veri yok:** Bu repoda HellaSwag-TR'nin hiçbir metni bulunmuyor, sadece soru ID'leri ve sayılar var. Veri setinin kartında lisans belirtilmemiştir. Veriyi kullanırken TÜBİTAK BİLGEM'in koşullarına uyun.
- **Kod lisansı:** [Apache-2.0](LICENSE).
- **Bağımsızlık:** Bu çalışma TÜBİTAK BİLGEM ile bağlantılı değildir ve onlar tarafından onaylanmamıştır. Bulgular yayından önce TÜBİTAK BİLGEM ile paylaşılmıştır.

## Atıf

[`CITATION.cff`](CITATION.cff) dosyasına bakın. GitHub'daki "Cite this repository" düğmesi de bu dosyayı kullanır.

---

## English summary

This repository reproduces every number in the blog post above, an audit of TÜBİTAK BİLGEM's Turkish commonsense benchmark [`BILGEM-AI/Hellaswag-TR`](https://huggingface.co/datasets/BILGEM-AI/Hellaswag-TR) (1,554 items). All results are deterministic and use only the Python standard library.

- **Shortcut baseline:** Two rules that ignore the content of the context reach **54.6%** accuracy (95% cluster-bootstrap CI 51.7–57.5; chance 25%). The rules are: on 1mQA-format items, pick the single lowercase-initial option, else the longest; on wikihow items, pick the shortest. With held-out rule selection over 100 group-aware splits the result is 54.3% on average. A conditional-logit model on 20 surface features reaches **59.7%** (grouped 5-fold CV).
- **Duplicates:** 328 items (21%) are near-duplicates of other items (169 groups, largest 17).
- **Other:** 4 items contain two identical options. Answer positions are balanced.
- **Subset lists:** ID-only subsets are provided. No dataset text is redistributed.
- **License:** Code is Apache-2.0. Not affiliated with or endorsed by TÜBİTAK BİLGEM.
