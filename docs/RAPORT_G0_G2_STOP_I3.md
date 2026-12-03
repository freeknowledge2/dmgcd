# dmgcd: raport z bramek G0–G2 (protokół 1.0), wynik STOP_I3

Data: 2026-12-02. Wszystkie runy Kaggle uruchomione i pobrane wyłącznie przez Kaggle API/CLI.
Repo `C:\dev\dmgcd`, HEAD `288320a`, bez pusha. Kod: `0938aa2` (G0), `442555c` (G1), `1986416` (G2), `70e8b3a`, `caaba05`, `288320a` (notebooki i kafle buffer418).

## Werdykt

Bramka G2 dała **STOP_I3**. Zgodnie z protokołem kończymy rozbudowę własnego potoku. Kolejne prace to albo raport rozbieżności, albo przejście na oficjalny kod BRIGHT/ChangeMamba. G3 nie jest dozwolone.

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

Decyzja według reguły: **PASS**, bo próg jest spełniony na jednym splicie (test_iid).

Zastrzeżenia:
- Zysk w IID niesie prawie wyłącznie la_palma-volcano (+0,52). Bez niego średnia Δ z pozostałych zdarzeń wynosi około +0,014, czyli poniżej progu. To rachunek ręczny z wartości per zdarzenie.
- Na OOD (bata −0,045, marshall +0,036, noto +0,035) SAR nie daje mierzalnego zysku.

Wniosek: SAR niesie informację o zniszczeniach w IID, ale w tym ujęciu nie uogólnia się na nowe zdarzenia.

## G2: kalibracja na oficjalnym splicie BRIGHT (standard ML, test)

Przygotowanie danych:
- 418 obrazów odrzuconych przez bufor 60 m naszego splitu dokafelkowano. Powstał osobny dataset `bright-tiles-512-v1-buffer418` (1672 kafle, 0 odrzuconych, ten sam hash konfiguracji kafelkowania).
- Pokrycie oficjalnego splitu: 100% w train, val i test. Nie są pokafelkowane tylko zdarzenia z ograniczoną licencją (mexico, myanmar, ukraine), których nie ma też w pozostałych wynikach.
- Sonda skali SAR dała UNDETERMINED, więc ramię diagnostyczne trenowano z `sar_aug_mode: none`.
- Oba runy: 25 000/25 000 iteracji, bez wartości niefinitywnych, sesja 3,48 h.

| run | ckpt | IoU tło | IoU intact | IoU damaged | IoU destroyed | mIoU | F1_loc | F1_clf | F1_any_damage |
|---|---|---|---|---|---|---|---|---|---|
| runda 0 (legacy) | last | 0,960 | 0,739 | **0,204** | 0,558 | 0,615 | 0,883 | 0,577 | 0,662 |
| runda 0 (legacy) | best | 0,960 | 0,739 | 0,213 | 0,557 | 0,617 | 0,883 | 0,587 | 0,663 |
| runda 1 (sar none) | last | 0,960 | 0,741 | **0,209** | 0,572 | 0,620 | 0,885 | 0,587 | 0,666 |
| runda 1 (sar none) | best | 0,960 | 0,737 | 0,225 | 0,563 | 0,621 | 0,883 | 0,608 | 0,673 |

Reguła: PASS wymaga IoU_damaged ≥ 0,30 i mIoU ≥ 0,60. Runda 0 dała REPAIR (IoU_damaged 0,204 < 0,25). Po jedynej rundzie diagnostycznej IoU_damaged = 0,209, więc decyzja to **STOP_I3**.

Interpretacja:
- Lokalizacja (F1_loc 0,88) i mIoU (0,615–0,621) mieszczą się w progu.
- Słaba jest wyłącznie klasa damaged. Ma najmniejsze wsparcie: 5,4 mln px w teście wobec 7,9 mln px dla destroyed.
- Wyłączenie augmentacji SAR zmienia IoU_damaged o +0,005, więc przyczyną nie jest augmentacja radiometryczna.
- Nie wykonano ręcznego przeglądu wag DamageLoss ani normalizacji pre/post. Protokół przewidywał go w rundzie diagnostycznej, ale nie jest on zautomatyzowany. To otwarta przyczyna.

## Co z tego wynika (bez zmian w architekturze)

1. Główne pytanie badawcze (Q1, wkład SAR):
   - W IID jest istotny wkład, głównie jedno zdarzenie.
   - W OOD wkładu nie ma.
   - Ten wynik pozostaje ważny, bo G1 porównuje dwa warianty tego samego potoku.
2. Własny potok nie osiąga progu literaturowego dla klasy damaged. Bezwzględne liczby z G0/G1 nie są więc porównywalne z wynikami SOTA na BRIGHT.
3. Zgodnie z protokołem są dwie drogi:
   - (a) raport rozbieżności i zamknięcie wątku;
   - (b) powtórzenie G1 (optical_only vs SAR) na oficjalnym kodzie BRIGHT/ChangeMamba, jeśli wynik ma być porównywalny z literaturą.
   Ręczny przegląd DamageLoss to diagnoza, nie nowa runda treningu.

## Zasoby

- Limit GPU: zużyte 27,13 h z 30 h, zostało 2,87 h, reset 2026-12-05 00:00 UTC.
- Lekkie wyniki: `C:\dev\_kaggle_stage\g1_out`, `g2_cov`, `g2_out\v3`. Checkpointy zostały w outputach kerneli.
