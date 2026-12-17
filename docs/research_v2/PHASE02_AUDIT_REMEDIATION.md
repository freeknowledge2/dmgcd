# DMGCD 2.0, Phase 02: naprawa po niezależnym audycie (AUD-01..AUD-10)

Data: 2026-12-17. Gałąź `research/dmgcd-v2-phase02`, commit podany w raporcie końcowym (`COMMIT_AND_DIFF_SUMMARY.md`). Zakres: wyłącznie poprawki z audytu i dokumenty wymagane do startu X00. Nic nie zostało uruchomione na GPU, Kaggle ani Windows; prerejestracja nie została zatwierdzona; nic nie zostało wypchnięte.

Oznaczenia weryfikacji: **CPU-TEST** (test w tym repo, uruchomiony na Linux CPU), **PWSH7-TEST** (PowerShell 7 na Linuksie z fałszywym `kaggle`), **GPU VALIDATION PENDING** (wymaga prawdziwego X00), **ENV VALIDATION PENDING** (wymaga prawdziwego Kaggle lub Windows PowerShell 5.1).

| Id | Werdykt | Zmienione pliki | Testy regresyjne | Wynik |
|---|---|---|---|---|
| AUD-01 | CONFIRMED | `src/dmgcd/v2/x00_schema.py` (nowy), `tools/kaggle/v2/x00_gpu.py`, `tools/research_v2/plan_steps_v2.py`, `tools/kaggle/v2/dryrun_synthetic.py` | `tests/test_plan_steps_v2.py` (6) | PASS |
| AUD-02 | CONFIRMED | `src/dmgcd/v2/x00_schema.py` | `tests/test_plan_steps_v2.py` | PASS |
| AUD-03 | CONFIRMED | `src/dmgcd/v2/train.py`, `tools/kaggle/v2/x00_gpu.py` | `tests/test_train_v2.py::test_final_eval_*`, `::test_incomplete_run_has_no_final_eval` | PASS |
| AUD-04 | CONFIRMED | `tools/kaggle/v2/k01_data.py`, `tools/kaggle/v2/kaggle_v2.ps1`, `tools/kaggle/v2/make_kernels_v2.py`, A2 | `tests/test_kaggle_v2_isolation.py` (2) | PASS |
| AUD-05 | CONFIRMED | `tools/kaggle/v2/kaggle_v2.ps1` | `tests/test_kaggle_v2_ps1.py` (6 testów ledgera) | PASS (PWSH7-TEST); ENV VALIDATION PENDING |
| AUD-06 | CONFIRMED | `docs/research_v2/PROTOCOL_AMENDMENTS_A1_A3.md` (P02-9 p. 4) | dokument (brak kodu selekcji) | poprawione |
| AUD-07 | CONFIRMED | `src/dmgcd/v2/train.py`, `src/dmgcd/v2/x00_schema.py`, `tools/kaggle/v2/x00_gpu.py` | `tests/test_train_v2.py::test_ddp_nonfinite_loss_on_one_rank_skipped_by_all` | PASS (CPU, gloo); ścieżka AMP: GPU VALIDATION PENDING |
| AUD-08 | CONFIRMED | `tools/kaggle/v2/stage_lib.py`, `tools/kaggle/v2/kaggle_v2.ps1` | `tests/test_kaggle_v2_provenance.py` (6), `tests/test_kaggle_v2_ps1.py` (2 testy bramki) | PASS |
| AUD-09 | CONFIRMED (sprzeczność źródeł) | brak zmian w R-core i regule; dokumentacja | brak | decyzja właściciela |
| AUD-10 | CONFIRMED | A3 (sprostowanie) | `tests/test_train_v2.py::test_accumulated_micro_batch_loss_differs_from_global_batch_loss` | PASS |

## AUD-01 (CRITICAL): niezgodny kontrakt X00 → planer

**Dowód.** `x00_gpu.py` zapisywał `validation_s_fold_A_subset`, `validation_tiles`, `validation_s_per_tile`, a `plan_steps_v2.py` czytał `validation_s_fold_A`. Test planera używał ręcznego fixture w formacie konsumenta, więc błąd był niewidoczny.

**Naprawa.** Jeden moduł kontraktu `dmgcd.v2.x00_schema` (schemat `dmgcd.x00_summary/2`):
- producent (`x00_gpu.py`) buduje rekord każdego modelu funkcją `smoke_record()` z wierszy `budget_log.jsonl` trenera i sam sprawdza `validate_summary()` (check `x00_summary_matches_planner_schema`);
- konsument (`plan_steps_v2.py`) wywołuje tę samą `equal_compute_plan()`, której X00 używa do wstępnej projekcji;
- brakujący pomiar podnosi `DataIntegrityError`, nigdy nie jest zerem.

**Testy.** Fixture powstaje przez `smoke_record()` z wierszy w formacie trenera. Test integracyjny `test_integration_real_trainer_budget_log_to_plan` uruchamia prawdziwy trener na CPU (przerwanie SIGINT + wznowienie jak w X00), czyta jego `budget_log.jsonl` i podaje wynik do `plan()`. Dry run (`dryrun_synthetic.py`) podaje do planera faktyczny `x00_summary.json` zapisany przez X00 (`X00_summary_to_planner`).

**Ograniczenie.** Prawdziwy X00 na 2×T4 nie był uruchomiony; kontrakt jest sprawdzony na danych z CPU.

## AUD-02 (HIGH): koszt walidacji pełnego foldu A i zbieżność planu

**Dowód.** Planer brał czas walidacji 64-kaflowego podzbioru jako koszt pełnego foldu A.

**Naprawa** (`x00_schema.equal_compute_plan`):
- koszt jednej ewaluacji = 1,25 × max(eval_s / n_kafli) × n_A; skalowanie całego czasu (także części stałej) daje górne oszacowanie;
- start = 540 s kontenera (ESTIMATED, niemierzalne ze skryptu) + 1,25 × najdłuższy zmierzony start procesu;
- checkpointy = (k + ceil(4 × h runu) + 1) × 1,25 × najdłuższy zapis;
- przepustowość planu = 0,95 × najwolniejsze okno ustalone (okno rozgrzewki po każdym starcie wykluczone);
- każde ramię ma tę samą liczbę k ewaluacji (ostatnia = last.pt) w tych samych ułamkach G; k ∈ {4, 3, 2, 1}, największe przy którym ewaluacje zajmują ≤ 20 % runu;
- przy ustalonym k koszt jest liniowy w G, więc G liczone jest w postaci zamkniętej (bez iteracji, nie ma problemu zbieżności), kroki zaokrąglane w dół, wynik sprawdzany ponownie; brak wykonalnego planu (mniej niż 50 kroków albo przekroczenie) podnosi `ConfigMismatchError`.

**Zmiana względem wcześniejszego projektu.** Wspólna kadencja w krokach (ta sama liczba kroków między ewaluacjami) dawała szybszym ramionom wielokrotnie więcej ewaluacji pełnego foldu A i w realistycznych liczbach przekraczała budżet. Zastąpiłem ją równą liczbą ewaluacji w równych ułamkach obliczeń. Tekst A3 został zmieniony odpowiednio (wymaga Twojej akceptacji razem z A1–A4).

**Testy.** Różne przepustowości (1,5–100 próbek/s), fold A 500 i 8000 kafli, mnożnik 1× i 2×, za mały budżet (0,3 h), walidacja przekraczająca run, brak każdego pomiaru (4 przypadki), stary schemat, brak `fold_tiles`. Każdy plan: przewidywana kwota ≤ budżet runu, równe G (z dokładnością do jednego kroku).

**Ograniczenia.** Marginesy 1,25 i 0,95 oraz 540 s startu są założeniami do weryfikacji w X00. Kwota zmierzona po X00 jest jedyną podstawą zamrożenia.

## AUD-03 (HIGH): ewaluacja faktycznego last.pt

**Dowód.** Ewaluacja wykonywała się tylko co `eval_every_steps`; przy `max_steps` niebędącym wielokrotnością ostatnie wagi nie były oceniane.

**Naprawa.** Po zakończeniu (`status == completed`) trener ocenia ostatnie wagi, jeśli nie były ocenione, zapisuje last.pt, a potem `final_eval.json`: sha256 last.pt, krok, krok ewaluacji, split, status, `max_steps`, `completed_planned_budget`, liczniki, `config_hash`, pełne metryki. Run przerwany lub zatrzymany limitem czasu nie ma `final_eval.json`, a `train_summary.json` ma `completed_planned_budget: false`. Koszt ewaluacji końcowej jest wliczony w plan (AUD-02). X00 sprawdza `smoke_final_eval_of_last_pt_<model>`.

**Testy.** `max_steps` 5 przy ewaluacji co 3: `final_eval.json` ma krok 5, sha256 równe plikowi last.pt, historia [3, 5]. Limit czasu 0: brak `final_eval.json`, `completed_planned_budget: false`.

## AUD-04 (HIGH): ekspozycja informacji o foldzie B

**Dowód.** `$FetchPattern` pobierał lokalnie `DATASET_MANIFEST.json` (px i komponenty per kafel i per zdarzenie) oraz `composition.csv` (komponenty per zdarzenie). Raport K01 podawał sumy px i komponentów po wszystkich 11 zdarzeniach; suma minus `fold_stats_TA.json` daje statystyki foldu B.

**Naprawa (minimalna).**
- K01 zapisuje `DATASET_MANIFEST_REDACTED.json` (sha256 pełnego manifestu, liczby kafli, bajty, liczba plików, lista pól wstrzymanych) i nie raportuje już sum etykiet.
- `$FetchPattern` nie pobiera `DATASET_MANIFEST.json` ani `composition.csv`; pobiera wersję zredagowaną.
- Pełny manifest i `sealed/fold_B_stats.json` zostają w prywatnym wyjściu notatnika Kaggle, gdzie K02 potrzebuje ich do losowania.

**Odblokowanie B.** Sprawdziłem: kod wymusza przypięty `manifest_sha256`, fazę `confirmation_B` i jeden odczyt na model. Faza jest argumentem CLI, więc wymagania „zatwierdzona rejestracja etapu B” i „zakończone runy” są **wyłącznie proceduralne**. A2 mówi to wprost. Nie jest to zabezpieczenie kryptograficzne; właściciel konta Kaggle może otworzyć pełny manifest.

**Testy.** Wzorzec `$FetchPattern` wyciągnięty z pliku ps1: odrzuca pełny manifest, `composition.csv`, GeoTIFF, `.pt`, statystyki B; przepuszcza wersję zredagowaną, listy foldów, `fold_stats_TA.json`. Zredagowany manifest nie zawiera px ani komponentów.

**Ograniczenie.** Reguła losowania jest publiczna, więc wiadomo, że każde zdarzenie B ma ≥ 50 komponentów.

## AUD-05 (HIGH): rozliczanie kwoty GPU

Hard limit X00 to **mechanizm oczekujący na walidację środowiskową**: logika jest przetestowana z fałszywym `kaggle`, ale rzeczywiste opóźnienie aktualizacji `kaggle quota` i mnożnik 2×T4 nie są znane.

**Naprawa** (`kaggle_v2.ps1`, rejestr `x00_spend.json`):
- rezerwacja zapisywana **przed** `kernels push`; push zakończony błędem lub o nieznanym wyniku zostaje zarezerwowany (`push: failed_or_unknown`);
- push X00 odmawia, gdy sesja X00 jest w kolejce, trwa albo jej stan jest nieznany (brak równoległych X00);
- `-Action X00Quota` zastępuje rezerwację pomiarem tylko gdy: sesja zakończona, raport X00 nowszy niż push, dwa odczyty kwoty w odstępie `-SettleMinutes` (domyślnie 10) są równe, `refreshAt` bez zmian od pushu, delta ≥ 0 i ≥ 0,9 × czas skryptu, wpis nie był wcześniej mierzony (inaczej odmowa, brak podwójnego liczenia);
- odrzucony pomiar zostawia rezerwację (podnosi ją, gdy delta jest większa); kod wyjścia 3;
- delta większa niż rezerwacja jest zawsze liczona (inne użycie GPU w tym oknie obciąża X00);
- kwota, która pojawi się po zaakceptowanym pomiarze (opóźnione rozliczenie), jest doliczana do tego runu przy następnym pushu (`late_billing_h`);
- przekroczenie limitu blokuje kolejne pushe; mnożnik z pomiaru jest tylko informacyjny i nie jest stosowany automatycznie.

**Testy (PWSH7-TEST).** Pełny cykl rezerwacja → pomiar → późne rozliczenie (następny timeout 1260 s), odmowa przy sesji w toku, ponowny pomiar odrzucony, cztery przypadki odrzucenia (kwota się zmienia, odnowienie okresu, delta ujemna, delta mniejsza niż czas skryptu), nieudany push i delta ponad rezerwację.

**Ograniczenia.** Windows PowerShell 5.1 nie był uruchomiony. Jeśli Kaggle księguje kwotę z opóźnieniem dłuższym niż 10 min i odczyty są akurat równe, pomiar może być zaniżony do czasu następnego pushu (wtedy działa `late_billing_h`); po odnowieniu tygodniowym tej korekty nie da się już zrobić.

## AUD-06 (HIGH): sprzeczność w P02-9

**Dowód.** P02-9 p. 4 przewidywał X04 dla kandydata z naruszonym zabezpieczeniem.

**Naprawa.** Kwalifikacja do X04 zdefiniowana przed wynikami: (E1) Δ eF1-DD > 0, (E2) F1_loc i FPR intact → DD nie gorsze o > 0,02, (E3) oba runy z zakończonym budżetem i `final_eval.json`. Brak kwalifikowanego → `NO_ELIGIBLE_CANDIDATE`; X04/X05 nie startują. Eksperyment diagnostyczny tylko osobno, nigdy jako kontynuacja. R1–R4 i progi H1 bez zmian.

## AUD-07 (HIGH): liczniki kroków

**Dowód.** `step` liczył próby z finitywną stratą łącznie z aktualizacjami pominiętymi przez GradScaler.

**Naprawa.** Liczniki `attempted_steps`, `finite_loss_steps` (= `step`, steruje `max_steps`), `optimizer_updates`, `skipped_nonfinite_loss`, `amp_overflow_skips`, `samples_consumed`, `samples_in_optimizer_updates`; zapisywane w checkpointach (wznowienie), oknach `budget_log`, `train_summary.json`, `final_eval.json` i w X00.

**Zachowanie DDP.** Niefinitywna strata na dowolnej karcie: MIN all-reduce, wszystkie karty pomijają krok (test CPU/gloo z NaN tylko na ostatniej karcie: 5 prób, 4 aktualizacje, 1 pominięcie). Przepełnienie AMP: gradienty są uśrednione przed `unscale_`, więc wszystkie karty widzą to samo inf i pomijają razem. **GPU VALIDATION PENDING** (na CPU GradScaler jest wyłączony).

**Ograniczenie.** `max_steps` nadal liczy kroki z finitywną stratą (w tym pominięte przez AMP), więc liczba aktualizacji może być mniejsza; raport X00 i kampanii podaje obie liczby.

## AUD-08 (HIGH): proweniencja raportów etapów

**Naprawa w `stage_lib`** (schemat raportu `dmgcd.kaggle_stage_report/2`):
- `run_id` (uuid), `session` (host, typ uruchomienia Kaggle), `code.tree_sha256` (src, tools, configs bez `configs/v2/frozen`), `finished` z milisekundami;
- `require_previous`: odrzuca raporty bez schematu/`run_id`, wybiera najnowszy raport każdego etapu, blokuje gdy najnowszy nie jest PASS (starszy PASS się nie liczy), wymaga jednego łańcucha (`previous_stages.run_id` każdego poprzednika = raport znaleziony), od K02 wymaga identycznych plików protokołu (`fold_assignment_prereg.json`, `folds_v2.py`, `access_policy.json`); inne zmiany commitu (FreezeCommit, poprawki po `approve_prereg`) są dozwolone i zapisywane.

**Naprawa w `kaggle_v2.ps1`** (`Assert-Gate`): raport poprzednika musi mieć schemat 2 i `run_id`, być nowszy niż lokalny `push.json` tego etapu (brak zapisu pushu blokuje) i wskazywać jako poprzedników dokładnie lokalnie pobrane raporty.

**Testy.** Python: starszy PASS + nowszy FAIL → BLOCKED; nowszy PASS akceptowany; różne łańcuchy → BLOCKED; stary schemat → BLOCKED; inny plik prerejestracji w K02 → BLOCKED, sam inny commit → dozwolony. PowerShell 7: raport sprzed pushu → odmowa, potem świeży → PASS; FAIL, stary schemat, inny łańcuch → odmowa.

## AUD-09: licencje Hawaii, Marshall, Noto

**Źródła (sprzeczne).**
- README BRIGHT (kopia `licenses/evidence/bright_README_2026-11-26.md`, VERIFIED): wszystkie optyki poza Hawaii i La Palma pochodzą z Maxar Open Data (CC BY-NC 4.0); Hawaii: NOAA OCM High-Resolution Orthoimagery, licencja niepodana; etykiety mają licencję optyki danego zdarzenia.
- Artykuł BRIGHT, Tabela 2 (wersja arXiv HTML, odczyt z Phase 00, `A2_datasets_notes.md`): Marshall = NAIP, Noto = GSI.
- `configs/data_registry.yaml` (rejestr wymuszany w kodzie) przypisuje Marshall i Noto do Maxar na podstawie README; `configs/v2/data_registry_v2.yaml` podaje NAIP i GSI. Rejestry są ze sobą niespójne.

**Warunki wynikające ze źródeł.** Jeśli optyka to Maxar: CC BY-NC 4.0, użycie badawcze niekomercyjne z atrybucją, bez redystrybucji poza licencją. NAIP i NOAA to prace rządu USA, prawdopodobnie domena publiczna (HYPOTHESIS, niezweryfikowane). Warunki GSI: UNKNOWN. Etykiety dziedziczą licencję optyki, więc przy NAIP, NOAA lub GSI ich licencja jest nieokreślona. `research_ok: true` i prywatność notatnika nie rozstrzygają tego; prywatny notatnik tylko ogranicza redystrybucję.

**Wpływ wykluczenia na regułę foldów** (ESTIMATED: liczby kafli z Tabeli 2 artykułu, komponenty założone ≥ 50). Obecna reguła ma 184 ważne podziały dla 11 zdarzeń, ale **0** po wykluczeniu samego Hawaii, Hawaii + Marshall albo wszystkich trzech. Przyczyną jest warunek pokrycia zagrożeń: zagrożenie reprezentowane przez jedno zdarzenie (powódź, a po wykluczeniu jednego pożaru także pożar) musi trafić do T, więc T ma za mało miejsca, by pokryć zagrożenia A i B (sprawdzone kodem `valid_partitions`; inne warunki nie są tu wiążące). Wykluczenie wymagałoby więc nowej reguły i nowej prerejestracji, a przy wykluczeniu Hawaii i Marshall znika cały typ zagrożenia „pożar”.

**Propozycja decyzji właściciela** (R-core i reguły nie zmieniałem):
1. (rekomendowana) Zostawić trzy zdarzenia w R-core na torze research z zapisanym statusem UNKNOWN, atrybucją źródeł, prywatnymi wyjściami i zakazem użycia komercyjnego; przed publikacją wyników sprawdzić warunki NOAA, NAIP i GSI.
2. Wstrzymać K01 do czasu weryfikacji warunków NOAA, NAIP i GSI (strony tych instytucji nie są dostępne z mojego środowiska).
3. Wykluczyć zdarzenia: wymaga nowej reguły foldów i ponownej prerejestracji (powyższe szacunki).

E1 pozostaje BLOCKED; `allow_restricted_eval` nie jest ustawione.

## AUD-10: akumulacja gradientu a straty

**Dowód.** A3 twierdził, że mikro-batch „nie zmienia matematyki kroku poza statystykami BN”. To nieprawda: CE jest średnią po ważnych pikselach mikro-batcha (mikro-batch z wieloma pikselami 255 waży więcej na piksel), Lovász-softmax (`per_image=False`) jest nieliniowy względem całego mikro-batcha, tak samo pomocnicza strata DamageFormer. To samo dotyczy DDP (średnia gradientów kart).

**Naprawa.** Sprostowanie w A3 z opisem skutków (ramiona z różnym mikro-batchem optymalizują nieco inną stratę; DDP 2×8 już różni się od upstreamu z batchem 16). Bez przepisywania strat.

**Test.** Na danych syntetycznych: CE z nierówną liczbą ignorowanych pikseli 1,697 (batch globalny) vs 1,650 (średnia mikro-batchy); Lovász 0,495 vs 0,400; strata DamageFormer różna; CE bez pikseli ignorowanych jest niezmiennicza.

## Poprawione A1–A3 (skrót; pełny tekst w `PROTOCOL_AMENDMENTS_A1_A3.md`)

- **A1:** K4-E bez zmian (2 kampanie albo 60 h kwoty). K4-C: budżet konfirmacji skończony, ustalany w rejestracji etapu B z empirycznej analizy mocy (sprzęt może być spoza Kaggle). K4-T: program = etap A w limicie K4-E + co najwyżej jeden etap B w zarejestrowanym limicie; wszystko ponad to wymaga nowej poprawki. Usunięta sprzeczność 2 kampanii z kosztem 84–112 h.
- **A2:** wymuszone technicznie vs proceduralnie przy odblokowaniu B; izolacja statystyk etykiet (5a); rozróżnienie „dowód wewnętrzny” vs „niezależny holdout” (8).
- **A3:** wygrana = lepszy od B-REDUCED przy równych obliczeniach, nie SOTA; późniejsze porównanie z pełnym baseline'em BRIGHT możliwe osobno; zgoda na kierunek ≠ prerejestracja; ewaluacje w równych ułamkach G; reżim A z marginesami; run niekompletny nie jest porównaniem; sprostowanie AUD-10.
- **P02-9:** kwalifikacja E1–E3 i `NO_ELIGIBLE_CANDIDATE` (AUD-06).
- **Q1** (plan kampanii): porównanie kompletnych konfiguracji treningowych; pretrening nie jest izolowany od architektury.

## Testy pominięte i niewykonane

- Windows PowerShell 5.1, Kaggle, CUDA, NCCL: nieuruchomione (brak środowiska). Ścieżka przepełnienia AMP: GPU VALIDATION PENDING.
- Pełna regresja i dry run: wyniki w `TEST_SUMMARY.md` (skipy wymienione z nazwy).
