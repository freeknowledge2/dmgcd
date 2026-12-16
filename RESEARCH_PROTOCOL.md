# Protokół badawczy dmgcd (wersja 1.0, 2026-12-01; wersja 1.1, 2026-12-15: sekcja 4a, eksperyment E1)

Ten dokument zamraża cel, metryki i reguły decyzji **przed** kolejnymi uruchomieniami GPU. Zmiana progu albo metryki po
zobaczeniu wyniku jest niedozwolona. Wymaga nowej wersji protokołu z datą i uzasadnieniem, a wyniki uzyskane według
poprzedniej wersji raportuje się bez zmian. Progi są też zapisane w kodzie (`dmgcd.gates.G1`, `G2`, `G3`), a test
`tests/test_gates.py` pilnuje, żeby kod i ten dokument się zgadzały.

## 1. Cel

**Cel naukowy:** zmierzyć rzeczywisty wkład obrazowania SAR po zdarzeniu oraz zdolność uogólniania przestrzennego (IID vs OOD)
w ocenie uszkodzeń budynków na benchmarku BRIGHT, przy rygorystycznym podziale bez przestrzennego wycieku.

**Pytania badawcze:**
1. **Q1 (G1):** czy model korzystający z optyki sprzed zdarzenia i SAR po zdarzeniu klasyfikuje uszkodzenia lepiej niż ta
   sama architektura bez informacji SAR, na test_iid i na zdarzeniach OOD?
2. **Q2 (G2):** czy nasz potok na oficjalnym splicie BRIGHT osiąga poziom wyników z literatury? Jeśli tak, różnica między naszym
   splitem a literaturą wynika z rygoru przestrzennego, a nie z błędu potoku.
3. **Q3 (G3):** czy jedna, wcześniej zarejestrowana zmiana poprawia wykorzystanie SAR na OOD?

**Poza zakresem:** produkt operacyjny, tor komercyjny i dalsza rozbudowa infrastruktury.
- Tor `C-commercial` (UrbanSARFloods) jest **nieaktywny**. Kod bramki licencyjnej zostaje, ale nie jest rozwijany.
- Wagi trenowane na BRIGHT mają licencję NC (CC BY-NC 4.0 optyki Maxar).

## 2. Dane i splity

| Split | Źródło | Rola |
|---|---|---|
| `train`, `val_iid`, `test_iid` | `bright-tiles-512-v1`, bloki 2 km i bufor 60 m w obrębie 8 zdarzeń treningowych | IID |
| `ood_test` | bata-explosion, marshall-wildfire, noto-earthquake | OOD, nigdy w treningu ani przy wyborze checkpointu |
| oficjalny split BRIGHT | `configs/splits/bright_official_standard_ML` (sha256 w `source.json`), relabeling manifestu przez `dmgcd.data.official_split` | tylko G2 |

Znane ograniczenia, raportowane przy każdym wyniku:
- W test_iid 96% pikseli „uszkodzony” pochodzi z turkey-earthquake, a w val_iid 49% z 36 kafli libya-flood.
- OOD obejmuje tylko 3 zdarzenia.
- Zdarzenia z ograniczoną licencją (restricted: ukraine, mexico, myanmar) nie są pocięte na kafle, więc oficjalny split jest pokryty tylko dla
  11 zdarzeń R-core (`coverage.json`).

## 3. Metryki

Wszystkie liczy `dmgcd.research_metrics` z macierzy pomyłek 4×4. Zgodność z oficjalnym `Evaluator` BRIGHT sprawdza
test `tests/test_research_metrics.py`.

**Pierwszorzędowe** (na pikselach, których GT to budynek; budynek przewidziany jako tło liczy się jako pominięcie):
- `F1_any_damage`: binarne „uszkodzony lub zniszczony” vs „nienaruszony”.
  - TP = GT 2|3 i pred 2|3;
  - FN = GT 2|3 i pred 0|1;
  - FP = GT 1 i pred 2|3.
- `F1_destroyed`: klasa 3.

**Pomocnicze:**
- `F1_damaged_aux`: klasa 2, tylko informacyjnie, bo jej GT pochodzi z 1–2 zdarzeń.
- `F1_intact`, `F1_loc`.
- `FPR_any_damage`: fałszywe alarmy w zdarzeniach bez uszkodzeń.

**Oficjalne BRIGHT:** `IoU_background`, `IoU_intact`, `IoU_damaged`, `IoU_destroyed`, `mIoU_official`, `F1_clf_official`.

**Reguły:**
- F1 klasy jest **niezdefiniowany**, gdy GT nie ma pozytywów w danej grupie.
- **Makro po zdarzeniach:** metrykę liczy się per zdarzenie (kafle zdarzenia sumowane), potem bierze się średnią po
  zdarzeniach, w których jest zdefiniowana i ma wsparcie ≥ 10 000 pikseli GT danej klasy (`MIN_SUPPORT_PX`).
  - Zbiór zdarzeń ustala się na pełnej próbie i jest wspólny dla porównywanych modeli.
  - Raport podaje średnią ± SD po seedach oraz medianę i IQR po zdarzeniach.
- **Niepewność:** sparowany bootstrap klastrowy po scenach (`raw_id`), z losowaniem w obrębie zdarzeń, 1000 prób, seed 0.
  Każdy run obu modeli dostaje to samo losowanie. Raportuje się 95% CI różnicy (percentylowe) oraz P(Δ>0).
- **Checkpoint:** `last.pt` jest punktem raportowania naukowego. `best.pt` (wybór na val_iid) to kolumna pomocnicza do
  analizy przeuczenia.
- Wskaźnik score `0,3·F1_loc + 0,7·F1_dmg` (średnia harmoniczna 3 klas) pozostaje w raportach dla ciągłości, ale **nie jest
  metryką decyzyjną**.

## 4. Bramki i reguły decyzji (zarejestrowane z góry)

### G0: linia bazowa (CPU, 0 h GPU)

`python -m dmgcd.gates g0 --runs-root <runs Etapu 4> --models A_r34,B,A_noshift --out <dir>`

Przelicza istniejące runy (z `per_tile_counts*.parquet`, bez nowej inferencji) na metryki z sekcji 3, osobno dla last
i best, z tabelą per zdarzenie dla test_iid i dla 3 zdarzeń OOD. Wynik jest twardą linią bazową dla G1–G3.

### G1: kontrola „tylko optyka”

- **Model:** `configs/train_A_optical_only.yaml`. To A_r34 z `input_mode: optical_only`: stały tensor post w treningu
  i ewaluacji, przy tej samej architekturze, liczbie parametrów, 25 000 it, batchu, harmonogramie i seedach 0 i 1.
- **Porównanie:** A_r34 s0+s1 vs optical-only s0+s1, last.pt, makro `F1_any_damage` (decyzja) i `F1_destroyed`
  (wtórnie), na test_iid i ood_test. Δ = SAR − optyka.
- **Reguły:**
  - **PASS:** Δ ≥ 0,02 i dolna granica 95% CI > 0 na co najmniej jednym splicie. Przechodzimy do G2.
  - **STOP_I2:** Δ(ood_test) < 0,02 i żaden split nie ma dolnej granicy CI > 0. CI obejmuje 0 na obu splitach
    (albo w całości leży poniżej 0, co znaczy, że SAR szkodzi). Zamykamy wątek fuzji SAR i piszemy raport z wynikiem
    negatywnym albo zmieniamy kierunek (lokalizacja albo detekcja bez SAR).
  - **INCONCLUSIVE:** żadne z powyższych. Jeden raz dodajemy seed 2 do obu ramion i powtarzamy bramkę. Drugie
    INCONCLUSIVE liczy się jako STOP_I2.
- Uruchomienie na Kaggle: `tools/kaggle/make_nb_g1.py`.

### G2: kalibracja względem oficjalnego benchmarku

- **Przed treningiem:** `python -m dmgcd.data.sar_scale_probe` sprawdza (heurystycznie), czy 8-bitowy SAR to liniowa
  amplituda czy rozciągnięte dB. Od tego zależy, który `sar_aug_mode` jest fizyczny: `legacy` dla amplitudy,
  `physical_db` dla dB, `none` przy wyniku nierozstrzygniętym.
- **Runda 0:** `configs/train_A_bright_official.yaml` (1 seed, 25 000 it, niezmieniony potok), ewaluacja test_iid
  oficjalnego splitu, `python -m dmgcd.gates g2 --run <run> --round 0`.
- **Wykonanie na Kaggle (`tools/kaggle/make_nb_g2.py`):** runda 0 trenuje na GPU 0, a ramię diagnostyczne
  (według sondy: `..._sar_none.yaml` albo `..._sar_db.yaml`, seed 0) równolegle na GPU 1, bez dodatkowego czasu sesji.
  Ramię diagnostyczne wchodzi do decyzji (`--round 1`) wyłącznie wtedy, gdy runda 0 da REPAIR albo BORDERLINE; w przeciwnym
  razie jest raportowane tylko informacyjnie. Przegląd wag `DamageLoss` i normalizacji pre/post wykonuje się ręcznie.
- **Kafle dla oficjalnego splitu (2026-12-02):** `bright-tiles-512-v1` nie zawiera 418 obrazów, które split dmgcd
  odrzucił buforem 60 m (`discard`), a oficjalne listy ich używają (pokrycie 86,7–88% < progu 0,9; diagnoza na CPU:
  wszystkie brakujące to obrazy z bufora, rozkład 7 zdarzeń zgodny co do sztuki z `splits.log`). Uzupełnienie:
  `dmgcd.data.tiling --raw-ids` (ta sama konfiguracja Stage 1, `config_hash` 21dcd0b6…) → osobny zbiór
  `bright-tiles-512-v1-buffer418` (split `discard`, katalog shardów `discard/`); główny zbiór i jego manifest pozostają
  bez zmian (Stage 4 / G1 są odtwarzalne). Notatnik łączy oba przez `dmgcd.data.merge_tiles` (dowiązania, `stats.json`
  i `meta/` głównego zbioru) i relabeluje połączony manifest; próg pokrycia 0,9 bez zmian, sprawdzany per split.
- **Reguły:**
  - **PASS:** IoU_damaged ≥ 0,30 i mIoU ≥ 0,60. Przechodzimy do G3.
  - **REPAIR:** IoU_damaged < 0,25. Dokładnie jedna runda diagnostyki:
    - `train_A_bright_official_sar_none.yaml` albo `..._sar_db.yaml` (według sondy);
    - przegląd wag `DamageLoss` i normalizacji pre/post;
    - potem `--round 1`.
  - **STOP_I3:** IoU_damaged < 0,25 po rundzie diagnostyki. Nie budujemy dalej własnego potoku: raportujemy
    rozbieżność albo przechodzimy na oficjalny kod BRIGHT/ChangeMamba.
  - **BORDERLINE:** pomiędzy progami. Ta sama pojedyncza runda diagnostyki. Po niej **PASS_WITH_CAVEAT**: G3 jest
    dozwolone, a raport musi opisać pozostałą lukę.

### G3: jedna zarejestrowana hipoteza poprawy (tylko po G1 = PASS i G2 = PASS / PASS_WITH_CAVEAT)

- **Kandydat:** wybrany i opisany w tym dokumencie **przed** treningiem, jako nowa wersja protokołu. Możliwości:
  - asymetryczny dropout modalności optycznej z rozdzieleniem głowic;
  - albo oficjalny ChangeMamba bez własnej kompilacji kerneli.
- **Reguła PASS:** Δ makro `F1_any_damage` na ood_test (kandydat − A_r34, last.pt, n=3) ≥ 0,05, dolna granica
  95% CI > 0 **oraz** Δ > 0 na co najmniej 2 z 3 zdarzeń OOD. Inaczej **STOP_I4**.
- Polecenie: `python -m dmgcd.gates g3`.

## 4a. Wersja 1.1 (2026-12-15): eksperyment diagnostyczny E1

**Powód.** G2 dało STOP_I3 (IoU_damaged 0,204 / 0,209 wobec progu 0,30). Diagnostyka CPU z 2026-12-15 pokazała, że
metryki zgadzają się z oficjalnym `Evaluator` BRIGHT, a IoU intact i destroyed są na poziomie UNet z literatury. Próg
0,30 wyprowadzono jednak z wyników na 14 zdarzeniach, a nasz test ma 11 (bez ukraine, mexico, myanmar). Klasa damaged
stanowi 10,7% pikseli budynków w całym BRIGHT i tylko 5,0% w naszym teście. E1 sprawdza, czy próg był osiągalny na
naszym zbiorze testowym. **Wynik G2 (STOP_I3) pozostaje zapisany bez zmian**; E1 go nie rewiduje i nie otwiera G3.

- **Model referencyjny:** opublikowany UNet BRIGHT (standard ML) z Zenodo 15349462, architektura z oficjalnego kodu
  (`dmgcd.models.bright_unet`, ładowanie `strict=True`), bez treningu i bez TTA, predykcja `argmax` z 4 klas.
  Wejście jak w oficjalnym kodzie: optyka RGB i SAR powielony do 3 kanałów, średnia/odchylenie ImageNet w skali 0..255.
- **Dane:** te same kafle 512 co runda 0 G2: `test_iid` oficjalnego splitu po relabelingu (11 zdarzeń R-core).
- **Metryka:** U = IoU_damaged sumowane po pikselach całego testu (jak w G2). Pomocniczo Δ = U − IoU_damaged rundy 0 G2
  (last.pt) z 95% CI ze sparowanego bootstrapu klastrowego po `raw_id` w obrębie zdarzeń (1000 prób, seed 0).
- **Licencja:** wagi trenowano także na zdarzeniach restricted, więc ewaluacja wymaga `--allow-restricted-eval`
  (rejestr: `bright_official_weights`, `research_ok: restricted`). Licencję wag z Zenodo zapisuje `weights_source.json`.
- **Reguły (zarejestrowane przed uruchomieniem):**
  - **INVALID:** F1_loc < 0,80 modelu referencyjnego. Format wejścia nie pasuje do wag; wyniku nie interpretujemy.
  - **COMPOSITION:** IoU_damaged < 0,30. Opublikowany model sam nie osiąga progu G2 na naszym teście, więc próg nie był
    osiągalny na 11 zdarzeniach. Raport rozbieżności podaje U i Δ.
  - **PIPELINE_GAP:** IoU_damaged ≥ 0,35 i (gdy podano rundę 0 G2) dolna granica CI Δ > 0. Luka leży w potoku dmgcd.
  - **MIXED:** pozostałe przypadki. Raportujemy obie składowe, bez dalszej reguły.
- **Koszt:** ok. 0,5 h GPU (sama inferencja). Kolejne kroki (korekta logitu, przepis treningu BRIGHT) wymagają osobnej
  wersji protokołu i decyzji właściciela projektu.
- Polecenia: `python -m dmgcd.bright_reference fetch|eval`, decyzja `python -m dmgcd.gates e1`; notebook Kaggle:
  `tools/kaggle/make_nb_e1.py`.

## 5. Kryteria STOP (z audytu, sekcja I)

- **I1:** celem staje się narzędzie operacyjne albo komercyjne.
- **I2:** G1 = STOP_I2.
- **I3:** G2 = STOP_I3.
- **I4:** G3 = STOP_I4.
- **I5:** łączny koszt G0–G3 przekracza 25 h GPU albo 2 tygodnie kalendarzowe bez rozstrzygnięcia.

Po spełnieniu któregokolwiek kryterium nie wprowadza się dalszych zmian architektury. Zamiast tego powstaje raport
naukowy z uzyskanym wynikiem, także negatywnym.

## 6. Kompatybilność wsteczna

- `configs/train_A.yaml`, `train_A_noshift.yaml` i `train_B_*.yaml` są niezmienione. Ich `config_hash` (część z
  konfiguracji) pilnuje `tests/test_research_configs.py`.
- Nowe pola mają wartości domyślne równe dotychczasowemu zachowaniu:
  - `TrainConfig.input_mode = optical_sar`;
  - `AugConfig.sar_aug_mode = legacy`.
- Istniejące checkpointy A_r34 i B ewaluuje się bez zmian.
