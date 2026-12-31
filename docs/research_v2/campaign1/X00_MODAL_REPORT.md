# X00 na Modal 1×A100-40GB: raport (2026-12-31)

**Werdykt: PASS** (run `0ec0f7976cb94c9c934d05e1b7173c10`, 17:44–17:48 UTC, 4,4 min, kod `6ffce9a`).

Pliki: Volume `dmgcd-v2` na Twoim koncie Modal, katalog `runs/x00/20261231T174407Z/`. Są tam `stage_report.json`, `x00_summary.json`, `stage_log.txt` i `gpu_util.csv`. Niczego z foldu B nie pobierano.

## Co sprawdzono

- Karta: NVIDIA A100-SXM4-40GB (sm_80, 39,5 GiB), torch 2.11.0+cu130, CUDA 13.0, Python 3.13.
- Łańcuch K00–K03: wszystkie PASS. Zamrożone pliki foldów są identyczne z wynikiem K02.
- Przygotowanie danych (PASS): 10 185 plików, każdy z tą samą sumą sha256 co w K01. Manifest `8432f843…`, 3395 kafli. Wagi ResNet-34 i Swin-T są identyczne z K03.
- Trening próbny trzech modeli na GPU (FP16 + GradScaler) bez nieskończonych strat, plus ocena `last.pt`. M2 miał 1 pominięty krok przez przepełnienie AMP na 40 prób (normalne zachowanie GradScalera).
- Mikro-batch 16 mieści się bez gradient checkpointingu. Szczytowa pamięć: B-REDUCED 26 GB, M1 15 GB, M2 35 GB z 40 GB.

## Pomiar i plan ramienia (reżim A, równe obliczenia)

| Ramię | próbek/s (mediana) | do planu (×0,95) | trening G | epok foldu T | czas ramienia |
|---|---|---|---|---|---|
| B-REDUCED (bright_unet) | 42,6 | 34,8 | 0,948 h | 50,1 | 1,05 h |
| M1 (dual_r34_unet) | 42,0 | 34,1 | 0,948 h | 49,1 | 1,05 h |
| M2 (damageformer) | 30,8 | 29,1 | 0,948 h | 41,9 | 1,06 h |

- Każde ramię kosztuje około **3,0 USD** (1,06 h × 2,82 USD/h).
- Start kontenera zmierzono na ok. 190 s.
- Każde ramię ma 4 ewaluacje na foldzie A, łącznie z końcową.

## Koszty

- Księga (Volume `ledger/modal_spend.json`):
  - przygotowanie: 0,13 USD;
  - X00: 0,31 USD;
  - **razem 0,44 USD** z limitu roboczego 25 USD.
- Poza księgą: dwie budowy obrazu (pierwsza nieudana przy Pythonie 3.11), wgrywanie plików i krótkie wywołania connectora. Sprawdź łączną kwotę w panelu Modal (Usage).
- Koszt X00 rozliczyłem ręcznie: czas od startu do zakończenia etapu według `stage_report.json`, plus 120 s. Wynik funkcji leżał jako plik na serwerze CDN, którego connector nie widzi. Poprawka w commicie `1fd1d67`: w trybie connectora funkcje zwracają tylko nazwy plików.

## Kampania I w 25 USD (przeliczenie z pomiaru)

| Etap | Ramiona | Koszt |
|---|---|---|
| X01–X03 (B-REDUCED, M1, M2) | 3 | ok. 9,0 USD |
| X04 | 2 | ok. 6,0 USD |
| X05 | 2 | ok. 6,0 USD |
| **Razem z dotychczasowymi 0,44 USD** | 7 | **ok. 21,5 USD** |

Mieści się w 25 USD, ale zapas jest mały, ok. 3,5 USD na obrazy, wgrywanie i ewentualną preempcję. Przy `NO_ELIGIBLE_CANDIDATE` X04 i X05 się nie odbywają, a wydatek kończy się na ok. 9,5 USD.

## Wątpliwości

1. **Wąskim gardłem jest ładowanie danych, nie GPU.** Przy treningu próbnym mediana wykorzystania GPU wynosiła 1–8 % dla B-REDUCED i M1 oraz 65 % dla M2. Loader dał ok. 40 próbek/s przy 4 workerach (8 rdzeni). W równym reżimie obliczeń nie psuje to porównania, bo każde ramię ma te same G godzin. Wszystkie modele dostają jednak mniej kroków, niż pozwala karta, a B-REDUCED i M1 są ograniczone tym samym loaderem. Nie zmieniam tego teraz: to zmiana infrastruktury, a protokół jej przed G0–G2 zabrania.
2. Fold A ma 271 kafli w 3 zdarzeniach, więc 4 ewaluacje na A będą zaszumione.
3. Ścieżka connectora jest nowa. Działała dla przygotowania danych i X00, ale trening z wznowieniem po preempcji przetestowano tylko na CPU (K03).
