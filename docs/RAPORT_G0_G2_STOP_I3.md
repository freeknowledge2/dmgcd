# dmgcd: raport z bramek G0–G2 (protokół 1.0), wynik STOP_I3

Data: 2026-12-02. Wszystkie uruchomienia na Kaggle zlecono i pobrano wyłącznie przez Kaggle API/CLI.
Repozytorium `C:\dev\dmgcd`, HEAD `288320a` (w chwili pisania raportu jeszcze niewypchnięte na serwer). Kod: `0938aa2` (G0), `442555c` (G1), `1986416` (G2), `70e8b3a`, `caaba05`, `288320a` (notebooki i kafle buffer418).

## Werdykt

Bramka G2 dała **STOP_I3**. Zgodnie z protokołem kończymy rozbudowę własnego potoku. Dalsze prace mogą polegać wyłącznie na opisaniu rozbieżności w raporcie albo na przejściu na oficjalny kod BRIGHT/ChangeMamba. Bramka G3 nie jest dozwolona.

## G0: linia bazowa (protokół, last.pt, średnia makro po zdarzeniach)

| model | F1_any_damage test_iid | F1_any_damage ood_test |
|---|---|---|
| A_r34 (n=3) | 0,197 ± 0,024 | 0,158 ± 0,026 |
| B (cross-attn) | 0,194 | 0,029 |
| A_noshift (n=1) | 0,200 | 0,131 |

A_r34 − B na ood_test: Δ = 0,129, 95% CI [0,056; 0,187], P(Δ>0) = 1,00.

## G1: wkład SAR post (A_r34 − optical_only, last.pt, seedy 0 i 1, bootstrap klastrowy po raw_id, 1000 losowań)

| split | metryka | SAR | optyka | Δ | 95% CI | P(Δ>0) |
|---|---|---|---|---|---|---|
| test_iid | F1_any_damage | 0,186 | 0,045 | +0,141 | [0,072; 0,216] | 1,00 |
| test_iid | F1_destroyed | 0,337 | 0,061 | +0,276 | [0,140; 0,402] | 1,00 |
| ood_test | F1_any_damage | 0,143 | 0,135 | +0,008 | [−0,068; 0,070] | 0,52 |
| ood_test | F1_destroyed | | | +0,006 | [−0,058; 0,060] | 0,50 |

Decyzja według reguły: **PASS**, ponieważ próg został spełniony na jednym splicie (test_iid).

Zastrzeżenia:
- Zysk w IID pochodzi prawie wyłącznie ze zdarzenia la_palma-volcano (+0,52). Bez niego średnia Δ pozostałych zdarzeń wynosi około +0,014, czyli mniej niż próg. Tę wartość policzono ręcznie z wyników dla poszczególnych zdarzeń.
- Na OOD (bata −0,045, marshall +0,036, noto +0,035) SAR nie przynosi mierzalnego zysku.

Wniosek: SAR niesie informację o zniszczeniach w IID, ale w tym ujęciu ta informacja nie przenosi się na nowe zdarzenia.

## G2: kalibracja na oficjalnym splicie BRIGHT (standard ML, test)

Przygotowanie danych:
- 418 obrazów, które nasz split odrzucił przez bufor 60 m, pocięto dodatkowo na kafle. Powstał z nich osobny zbiór danych `bright-tiles-512-v1-buffer418` (1672 kafle, 0 odrzuconych, ten sam hash konfiguracji kafelkowania).
- Pokrycie oficjalnego splitu wynosi 100% w train, val i test. Na kafle nie pocięto jedynie zdarzeń z ograniczoną licencją (mexico, myanmar, ukraine), których nie ma również w pozostałych wynikach.
- Sonda skali SAR zwróciła wynik UNDETERMINED, dlatego ramię diagnostyczne trenowano z `sar_aug_mode: none`.
- Oba runy wykonały 25 000/25 000 iteracji bez wartości nieskończonych ani NaN; sesja trwała 3,48 h.

| run | ckpt | IoU tło | IoU intact | IoU damaged | IoU destroyed | mIoU | F1_loc | F1_clf | F1_any_damage |
|---|---|---|---|---|---|---|---|---|---|
| runda 0 (legacy) | last | 0,960 | 0,739 | **0,204** | 0,558 | 0,615 | 0,883 | 0,577 | 0,662 |
| runda 0 (legacy) | best | 0,960 | 0,739 | 0,213 | 0,557 | 0,617 | 0,883 | 0,587 | 0,663 |
| runda 1 (sar none) | last | 0,960 | 0,741 | **0,209** | 0,572 | 0,620 | 0,885 | 0,587 | 0,666 |
| runda 1 (sar none) | best | 0,960 | 0,737 | 0,225 | 0,563 | 0,621 | 0,883 | 0,608 | 0,673 |

Reguła: PASS wymaga IoU_damaged ≥ 0,30 i mIoU ≥ 0,60. Runda 0 zakończyła się decyzją REPAIR (IoU_damaged 0,204 < 0,25). Po jedynej rundzie diagnostycznej IoU_damaged wynosi 0,209, więc decyzja brzmi **STOP_I3**.

Interpretacja:
- Lokalizacja (F1_loc 0,88) i mIoU (0,615–0,621) spełniają progi.
- Słabo wypada wyłącznie klasa damaged, która ma najmniejsze wsparcie: 5,4 mln px w teście wobec 7,9 mln px dla klasy destroyed.
- Wyłączenie augmentacji SAR zmienia IoU_damaged tylko o +0,005, więc przyczyną nie jest augmentacja radiometryczna.
- Nie wykonano ręcznego przeglądu wag DamageLoss ani normalizacji pre/post. Protokół przewidywał taki przegląd w rundzie diagnostycznej, ale nie został on zautomatyzowany. Ta możliwa przyczyna pozostaje niewyjaśniona.

## Co z tego wynika (bez zmian w architekturze)

1. Główne pytanie badawcze (Q1, wkład SAR):
   - W IID wkład jest istotny, ale odpowiada za niego głównie jedno zdarzenie.
   - W OOD wkładu nie ma.
   - Ten wynik pozostaje ważny, ponieważ G1 porównuje dwa warianty tego samego potoku.
2. Własny potok nie osiąga progu literaturowego dla klasy damaged. Wartości bezwzględne z G0/G1 nie są więc porównywalne z wynikami SOTA na BRIGHT.
3. Zgodnie z protokołem są dwie drogi:
   - (a) raport rozbieżności i zamknięcie wątku;
   - (b) powtórzenie G1 (optical_only vs SAR) na oficjalnym kodzie BRIGHT/ChangeMamba, jeśli wynik ma być porównywalny z literaturą.
   Ręczny przegląd DamageLoss jest diagnozą, a nie nową rundą treningu.

## Zasoby

- Limit GPU: zużyto 27,13 h z 30 h, zostało 2,87 h; limit odnawia się 2026-12-05 o 00:00 UTC.
- Lekkie wyniki: `C:\dev\_kaggle_stage\g1_out`, `g2_cov`, `g2_out\v3`. Checkpointy pozostały w wynikach (output) kerneli na Kaggle.
