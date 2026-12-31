# Kampania I, X01–X03 na Modal A100-40GB: wyniki (2026-12-31)

**EXPLORATORY – no confirmatory claim.** Wybór modelu odbywa się na foldzie A (3 zdarzenia, 271 kafli), checkpoint `last.pt`, 1 seed na ramię. Foldu B nie dotykano.

## Przebieg

| Ramię | Kroki | Czas treningu | Koszt (księga) | Stabilność |
|---|---|---|---|---|
| X01 B-REDUCED (bright_unet) | 7418 / 7418 | 38 min | 1,81 USD | 0 pominiętych kroków, 3 przepełnienia AMP |
| X02 M1 (dual_r34_unet) | 7272 / 7272 | 27 min | 1,29 USD | 0 pominiętych, 4 przepełnienia AMP |
| X03 M2 (damageformer) | 6211 / 6211 | 57 min | 2,70 USD | 0 pominiętych, 2 przepełnienia AMP |

- Wszystkie trzy runy mają `completed_planned_budget: true` i `final_eval.json` dla `last.pt`. Kod `1a14625`, konfiguracje zamrożone przed startem.
- **Koszt kampanii do tej pory (księga): 6,23 USD**, razem z przygotowaniem danych i X00. Nie obejmuje budowy obrazów i krótkich wywołań connectora.

## Wyniki na foldzie A (makro po 3 zdarzeniach, last.pt)

| Metryka | X01 B-REDUCED | X02 M1 | X03 M2 |
|---|---|---|---|
| **eF1-DD (główna)** | 0,087 | 0,198 | 0,146 |
| Δ eF1-DD względem B-REDUCED | — | **+0,111** | **+0,059** |
| F1_loc | 0,639 | 0,726 | 0,763 |
| FPR intact → DD | 0,0125 | **0,0837** | 0,0127 |
| IoU damaged | 0,009 | 0,018 | 0,012 |
| mIoU (oficjalne) | 0,377 | 0,433 | 0,445 |

eF1-DD w podziale na zdarzenia:

| Zdarzenie | X01 | X02 M1 | X03 M2 |
|---|---|---|---|
| congo-volcano | 0,232 | 0,382 | 0,406 |
| haiti-earthquake | 0,028 | 0,066 | 0,027 |
| marshall-wildfire | 0,001 | 0,145 | 0,005 |

## Kwalifikacja do X04 (reguła P02-9 pkt 4, zarejestrowana przed wynikami)

- **M1 (X02): NIEKWALIFIKOWANY.** Spełnia E1 (Δ = +0,111 > 0), ale narusza zabezpieczenie E2: FPR intact → DD wynosi 0,0837 wobec 0,0125, czyli jest gorszy o 0,071, a limit to 0,02. Najwięcej tracą marshall (0,146) i congo (0,089). Według reguły kandydat z naruszonym zabezpieczeniem nigdy nie przechodzi dalej.
- **M2 (X03): KWALIFIKOWANY.**
  - E1: Δ = +0,059.
  - E2: F1_loc jest lepszy (+0,124), a FPR intact → DD gorszy tylko o 0,0002.
  - E3: run zakończył zaplanowany budżet.
  - Poprawa wystąpiła w 2 z 3 zdarzeń: congo +0,174 i marshall +0,004 (marginalnie). Haiti jest równe (−0,001).
- **Do X04 przechodzi M2.** X04 to drugi seed B-REDUCED i M2, z tymi samymi zamrożonymi ustawieniami i seedem 2.

## Uwagi

1. Przewaga M2 pochodzi głównie z congo. Na haiti i marshall eF1-DD wszystkich modeli jest bliskie zera, więc wynik jednego seeda jest bardzo niepewny. Właśnie dlatego istnieje X04.
2. Rzeczywisty czas treningu był krótszy, niż zakładał plan: 38, 27 i 57 min wobec 57 min planowanego G. Reżim A zamraża liczbę kroków policzoną z X00 (0,95 × zmierzone tempo, zapas na start i ewaluacje). B-REDUCED i M1 trenowały szybciej niż przy pomiarze, więc nie wykorzystały całego G. Porównanie dotyczy więc równego planu obliczeń zamrożonego przed startem, a nie równego zmierzonego czasu. Opiszę to w raporcie kampanii jako odchylenie wykonania od planu, bez zmiany reguły.
3. Pliki `train_summary.json`, `final_eval.json`, `budget_log.jsonl`, `run_manifest.json`, `provenance.json` i `last.pt` są w Volume `dmgcd-v2`, w katalogach `runs/X01..X03/`.
