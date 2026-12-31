# Kampania I, X04 (drugi seed B-REDUCED i M2): wynik według R1–R4 (2026-12-31)

**EXPLORATORY – no confirmatory claim.** Twoja zgoda: karta „Tak, X04 teraz”, 2026-12-31 19:37 UTC. Ocena na foldzie A, `last.pt`, kod `2e070ba`. Konfiguracje są identyczne z X01 i X03, z wyjątkiem seeda (2). Foldu B nie dotykano.

## Przebieg X04

| Ramię | Kroki | Czas | Koszt (księga) | Stabilność |
|---|---|---|---|---|
| X04-B (B-REDUCED, seed 2) | 7418 / 7418 | 38 min | 1,79 USD | 0 pominiętych kroków, 3 przepełnienia AMP |
| X04-M2 (M2, seed 2) | 6211 / 6211 | 52 min | 2,46 USD | 0 pominiętych kroków, 3 przepełnienia AMP |

Oba runy mają `completed_planned_budget: true`. **Koszt kampanii do tej pory: 10,48 USD** według księgi, bez budowy obrazów i krótkich wywołań connectora.

## Wyniki (fold A, 3 zdarzenia)

| Metryka (makro) | B seed 1 | B seed 2 | **B średnia** | M2 seed 1 | M2 seed 2 | **M2 średnia** |
|---|---|---|---|---|---|---|
| eF1-DD | 0,0867 | 0,0912 | **0,0890** | 0,1459 | 0,1417 | **0,1438** |
| F1_loc | 0,6393 | 0,4085 | **0,5239** | 0,7628 | 0,7714 | **0,7671** |
| FPR intact → DD | 0,0125 | 0,0048 | **0,0087** | 0,0127 | 0,1550 | **0,0839** |

Wartości F1_loc i FPR dla seeda 2 to średnie z 3 zdarzeń, policzone przeze mnie z wyników per zdarzenie.

eF1-DD per zdarzenie (średnia z 2 seedów):

| Zdarzenie | B-REDUCED | M2 | Δ |
|---|---|---|---|
| congo-volcano | 0,2486 | 0,4002 | +0,152 |
| haiti-earthquake | 0,0159 | 0,0233 | +0,007 |
| marshall-wildfire | 0,0024 | 0,0078 | +0,005 |

## Reguły R1–R4 (P02-9 pkt 5, zarejestrowane przed wynikami)

- **R1 Δ ≥ +0,015: TAK.** Δ = +0,055. Na seedach osobno wynosi +0,059 i +0,051, więc wynik nie jest nierozstrzygnięty w sensie pkt 6.
- **R2 poprawa w ≥ 2/3 zdarzeń A: TAK.** Poprawa jest w 3 z 3 zdarzeń, ale na haiti i marshall wynosi poniżej 0,01.
- **R3 zabezpieczenia: NIE.** FPR intact → DD dla M2 wynosi średnio 0,084 wobec 0,009 dla B-REDUCED, czyli jest gorszy o 0,075, a limit to 0,02. Naruszenie pochodzi z seeda 2: haiti 0,215 i marshall 0,209. F1_loc jest w porządku (+0,24).
- **R4: nie oceniano**, bo przy R3 = NIE nie zmienia wyniku.

**Wynik kampanii I: brak kandydata z kampanii I** (pkt 5, „pozostałe”). M2 nie przechodzi do etapu B. Według pkt 4 kandydat z naruszonym zabezpieczeniem nigdy nie przechodzi dalej. Według pkt 7 wyższe eF1-DD tego nie zmienia.

## Co z tego wynika i wątpliwości

1. Oba modele z wagami ImageNet (M1 w X02 i M2 w X04) częściej oznaczają nieuszkodzone budynki jako uszkodzone lub zniszczone. M1 robi to już przy pierwszym seedzie, M2 przy drugim. Wygląda to na systematyczne zjawisko, a nie przypadek, ale przy 2 seedach i 3 zdarzeniach to tylko hipoteza.
2. Rozrzut między seedami jest duży: F1_loc B-REDUCED 0,64 i 0,41, FPR M2 0,013 i 0,155. Fold A z 271 kaflami w 3 zdarzeniach daje mało stabilną ocenę.
3. Reżim A zamroził liczbę kroków. Rzeczywisty czas treningu był krótszy od G = 57 min (B-REDUCED 38 min, M2 52–57 min). Opisuję to jako odchylenie wykonania od planu.
4. **X05** według protokołu wydłuża baseline i kandydata, opisowo. Skoro kandydata nie ma, X05 nie zmieni decyzji. Właściciel może zamiast tego zlecić osobny eksperyment diagnostyczny przyczyny FPR, z własnym opisem i budżetem. Taki eksperyment nie zmienia wyniku kampanii I.

Pliki są w Volume `dmgcd-v2`, w katalogach `runs/X04-B/` i `runs/X04-M2/`.
