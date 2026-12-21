# Evaluace na DFG: YOLO samo vs. YOLO + ViT

Datum měření: 2026-12-21
Testovací sada: DFG `default/test.json` (1 703 snímků, 3 438 hodnocených boxů)

## Shrnutí

| Varianta | Skórování | mAP50 | mAP50-95 |
|---|---|---:|---:|
| 1. YOLO samo | původní (200 DFG tříd) | 0,749 | 0,711 |
| 1. YOLO samo | union (156 tříd) | **0,963** | **0,911** |
| 2. YOLO + ViT | původní (200 DFG tříd) | 0,751 | 0,711 |
| 2. YOLO + ViT | union (156 tříd) | **0,970** | **0,916** |

- V **union skórování** překračují obě varianty 0,9, a to u mAP50 s velkou rezervou (0,96 až 0,97), u mAP50-95 těsně (0,911 a 0,916).
- **Původní skórování** vychází kolem 0,75 jen kvůli způsobu počítání sourozeneckých DFG tříd (viz níže), ne kvůli kvalitě modelu.
- Rozdíl mezi variantami je malý (union mAP50 +0,008, mAP50-95 +0,005 ve prospěch YOLO + ViT). Největší je u malých značek (+0,045 mAP50-95). Z jednoho měření nelze říct, že je rozdíl významný.

## Co se měřilo

| | Varianta 1: YOLO samo | Varianta 2: YOLO + ViT |
|---|---|---|
| Hledání značek | YOLO | YOLO (stejné váhy, třída z YOLO se ignoruje) |
| Určení třídy | YOLO (365 českých tříd + rozšíření) | ViT na výřezu značky |
| Skript | `pova/online/evaluate.py` | `pova/offline/evaluate.py` |
| Váhy | `v2-35epochs.pt` (35 epoch) | YOLO `v2-35epochs.pt` + ViT `v1-30epochs.pt` (30 epoch) |

YOLO se trénovalo s `fliplr = 0.0` (bez zrcadlení), takže nezaměňuje levé a pravé směrové značky kvůli augmentaci.

## Nastavení měření

| Parametr | Hodnota |
|---|---|
| GPU / přesnost | Tesla T4, fp32 (YOLO i ViT) |
| `imgsz` | 1280 |
| `conf` / `iou` | 0,001 / 0,7 (protokol COCO pro mAP) |
| `max_det` | 1000 |
| Varianta 2: NMS | `agnostic_nms = True` (jedna krabička, jedna třída z ViT) |
| Varianta 2: výřezy | `margin = 0,35` (stejně jako při trénování ViT) |
| Varianta 2: jistota | jistota detekce × pravděpodobnost třídy z ViT |
| Varianta 2: `topk` | 1 (jedna třída na krabičku) |
| Ignorované instance | 955 `ignore` boxů vyřazeno (neškolí se, neskórují) |

## Výsledky

### Původní skórování (200 DFG tříd, `pova.eval.coco_equiv`)

| Metrika | YOLO samo | YOLO + ViT |
|---|---:|---:|
| mAP50-95 | 0,711 | 0,711 |
| mAP50 | 0,749 | 0,751 |
| mAP75 | 0,745 | 0,746 |
| mAP50-95 malé | 0,581 | 0,620 |
| mAP50-95 střední | 0,656 | 0,661 |
| mAP50-95 velké | 0,750 | 0,747 |
| Recall při 1 detekci | 0,871 | 0,873 |
| Recall při 100 detekcích | 0,931 | 0,932 |
| Recall malé / střední / velké | 0,684 / 0,869 / 0,958 | 0,714 / 0,879 / 0,957 |

### Union skórování (156 union tříd, `pova.eval.union_score`)

| Metrika | YOLO samo | YOLO + ViT |
|---|---:|---:|
| mAP50-95 | 0,911 | 0,916 |
| mAP50 | 0,963 | 0,970 |
| mAP75 | 0,957 | 0,963 |
| mAP50-95 malé | 0,610 | 0,655 |
| mAP50-95 střední | 0,835 | 0,845 |
| mAP50-95 velké | 0,947 | 0,947 |
| Recall při 1 detekci | 0,903 | 0,905 |
| Recall při 100 detekcích | 0,930 | 0,932 |
| Recall malé / střední / velké | 0,691 / 0,864 / 0,959 | 0,721 / 0,873 / 0,957 |

## Proč dvě metriky

Náš model mluví **union třídami**, kde se víc slovinských značek může slít do jedné české. Původní skórování (`coco_equiv.py`) proto zkopíruje každou detekci do **všech DFG tříd**, které mapování pro danou union třídu povoluje. Správná kopie je zásah, ostatní jsou falešné detekce u sourozeneckých tříd. Takové třídy mají strukturálně omezené AP, ať je klasifikátor jakkoli dobrý.

Rozpad AP50 pro variantu 1:

| Skupina DFG tříd | Počet | AP50 |
|---|---:|---:|
| bez sourozenců (mapování 1:1) | 131 | 0,971 |
| se sourozenci | 69 | 0,328 |
| všechny | 200 | 0,749 |

Union skórování (`pova/eval/union_score.py`) sloučí i správné odpovědi do union tříd, takže žádné sourozenecké kopie nevznikají. Jde o jinou metriku (156 tříd místo 200), proto nejsou čísla přímo srovnatelná s původními ani s články o DFG.

## Další zjištění

- **Detekce je dobrá, slabší je klasifikace.** Recall bez ohledu na třídu je 0,936, se správnou třídou 0,931. AP50 bez tříd je 0,979 (dolní odhad, duplicitní tipy s různými třídami ho srážejí).
- **Chybí hlavně malé značky.** Recall malých značek je 0,68 až 0,72, velkých 0,96.
- **Klasifikátory se shodují.** Na 240 jistých detekcích (jistota nad 0,25, prvních 100 testovacích snímků) se třída z YOLO a z ViT shoduje v 97 %.

## Omezení

- Oba modely nejsou dotrénované (YOLO 35 epoch, ViT 30 epoch), jde o stav k 2026-12-21.
- Jedno měření, bez intervalů spolehlivosti. Malé rozdíly mezi variantami (kolem 0,005 až 0,01) mohou být šum.
- Detekce českých tříd bez slovinského protějšku se při skórování na DFG přeskakují a netrestají (varianta 1: 112 resp. 134 detekcí, varianta 2: 251 resp. 290).
- Union skórování zatím není v repu. Přibyly dva nové soubory: `pova/eval/union_score.py` a `pova/offline/evaluate.py`.
- V `metrics.json` ze skriptů `evaluate.py` jsou klíče `AR100` a `AR300` pojmenované špatně: odpovídají recallu při 1 resp. 100 detekcích (`stats[6]` a `stats[8]` z pycocotools). V tomto dokumentu jsou použity hodnoty z výpisu pycocotools. U `union_metrics.json` jsou klíče `AR1` a `AR100` správně.

## Jak to zopakovat

```bash
# varianta 1: YOLO samo
python -m pova.online.evaluate --weights <yolo.pt> --name <název> --stages dfg
python -m pova.eval.union_score --dets runs/eval/<název>/dfg_dets.json

# varianta 2: YOLO + ViT
python -m pova.offline.evaluate --detector <yolo.pt> --vit <vit.pt> --name varianta2
python -m pova.eval.union_score --dets runs/eval/varianta2/dfg_dets.json
```

Předpoklady: existuje `datasets/union/gt/dfg_test.json` a symlinky na testovací snímky v `datasets/union/dfg/images/test/`, dále `datasets/school-data/dataset_by_source/classes.txt` (365 českých tříd) a `datasets/GTSDB/classes.txt` (`build_union_space` je při startu vyžaduje, i když GTSDB neskórujeme).