# Poprawki protokołu DMGCD 2.0: A1–A3 oraz kryteria selekcji kampanii I (P02-1, P02-9)

Status: **PENDING_OWNER_APPROVAL**. Dokument dotyczy `RESEARCH_PROTOCOL_2.0_DRAFT.md` (Phase 01) i `EXPLORATORY_CONFIRMATORY_PROTOCOL.md` (Phase 01B). Zatwierdzenie i zamrożenie wykonuje właściciel poleceniem `python tools/research_v2/approve_prereg.py --approver "<imię>"`. Polecenie zapisuje sha256 tego pliku i reguły foldów w `configs/v2/fold_assignment_prereg.json`. Bez tego zatwierdzenia losowanie foldów (K02) jest technicznie zablokowane. Każda późniejsza zmiana tego pliku blokuje je ponownie (sprawdza to `dmgcd.v2.prereg.check_approved` i test `tests/test_freeze_folds_v2.py`).

**Uwaga dotycząca H1.** A1 i A2 nie zmieniają hipotezy H1 ani kryteriów jej zaliczenia (SESOI 0,03, margines NI 0,02, mapa wyników §4.1, zabezpieczenia §4.3, Welch na makro per seed, last.pt). A3 zmienia **komparator** w H1 z „najlepszy B0” na „B-REDUCED w reżimie równych obliczeń”. To zmiana definicji hipotezy, więc wymaga Twojej osobnej, jawnej zgody. Zatwierdzenie tego pliku jest tą zgodą. Zatwierdzasz A1–A3 łącznie albo zgłaszasz poprawki przed zatwierdzeniem.

## A1. Kryterium STOP K4

**Obecne brzmienie** (`RESEARCH_PROTOCOL_2.0_DRAFT.md` §6, dosłownie):

> K4 | > 2 kampanie albo > 6 tygodni bez rozstrzygnięcia H1 | stop i raport

**Problem.** Phase 01B rozdzieliło eksplorację (etap A, kampanie I–II) od konfirmacji (etap B). H1 rozstrzyga się dopiero w etapie B, czyli najwcześniej w kampanii III. Przy obecnym brzmieniu K4 jest więc spełnione z konstrukcji. Dodatkowo „rozstrzygnięcie” i „tydzień” nie mają zdefiniowanego początku.

**Proponowane brzmienie:**

| Id | Warunek (mierzalny) | Skutek |
|---|---|---|
| K4-E (eksploracja) | Etap A nie wyłonił decyzji selekcyjnej (≤ 2 kandydatów spełniających R1–R4 albo jawne „brak kandydata”) po zakończeniu kampanii II **albo** po zużyciu 60 h kwoty GPU w etapie A, zależnie od tego, co nastąpi wcześniej. Kwotę liczy się z różnic `kaggle quota` przed i po każdej sesji, a pomocniczo z `budget_log.jsonl`. | stop toru architektur, raport eksploracyjny; etap B się nie odbywa |
| K4-C (konfirmacja) | H1 nie ma wyniku z mapy §4.1 (INCONCLUSIVE jest wynikiem końcowym i rozstrzyga) po 2 kampaniach etapu B **albo** po 10 tygodniach kalendarzowych od daty rejestracji etapu B (`stage_B_registration.json`). | stop i raport; brak kolejnych prób H1 na foldzie B |
| K4-T (całość) | Ponad 4 kampanie łącznie albo ponad 18 tygodni kalendarzowych od startu X01. | stop programu 2.0 i raport końcowy |

**Wykonalność** (ESTIMATED, Phase 01B §5). Etap B potrzebuje 84–112 h kwoty (12–16 par seedów po ok. 7 h). Kaggle daje 30 h kwoty tygodniowo, więc minimum to 3–4 tygodnie. 10 tygodni zostawia zapas na nieudane sesje i przerwy. Kryteria eksploracyjne (K4-E) są oddzielone od konfirmacyjnych (K4-C). Żaden próg H1 nie maleje.

## A2. Dane w eksploracji i w konfirmacji H1, moment zamrożenia i odblokowania foldu B

**Obecne brzmienie** (Phase 01 §1.2, dosłownie):

> kampania 1: trening na T, selekcja (architektura, hiperparametry, cięcia) na A; kampania 2: trening na T + A, decyzje H1/H2 na B; B nie występuje w kampanii 1 ani w treningu, ani w ewaluacji, ani w logach.

**Proponowane brzmienie** (doprecyzowanie bez zmiany H1):

1. **Etap A (kampanie I–II, eksploracja).**
   - Trening wyłącznie na foldzie T (`fold_T.txt`, rola `train` w `dataset_lock.json`).
   - Monitoring i selekcja wyłącznie na foldzie A (`fold_A.txt`, rola `selection`): eF1-DD makro po zdarzeniach, last.pt, krzywe uczenia.
   - Fold B, ood_ext i holdouty zewnętrzne są niedostępne. Trener odrzuca listę z rolą `decision` (kod 3). Ewaluacja odrzuca split `fold_B` poza fazą `confirmation_B` oraz każdą listę zawierającą zdarzenia foldu B lub ood_ext (`check_events`, kod 3).
2. **Decyzje zabronione poza foldem A.** Fold B oraz ood_ext nie mogą uczestniczyć w wyborze architektury, hiperparametrów, progów klasyfikacji, normalizacji ani innych decyzjach optymalizacyjnych. Predykcja to `argmax` z 4 klas, a normalizacja wejścia jest stała (ImageNet w skali 0..255, SAR ×3) i zamrożona w kodzie. Jeśli w etapie A pojawi się korekta progów lub logitów, dopasowuje się ją wyłącznie na foldzie A i zamraża przed etapem B.
3. **Moment zamrożenia.** Przed pierwszym treningiem etapu B powstaje `stage_B_registration.json`, zatwierdzony przez właściciela. Zawiera:
   - architektury (≤ 2 kandydatów i B-REDUCED);
   - wszystkie hiperparametry i liczbę kroków N z reżimu A3;
   - liczbę seedów n z analizy mocy (≥ 3; seedy nowe, nieużywane w etapie A);
   - commit kodu, sha256 konfiguracji, reguły decyzji i sha256 polityki dostępu.

   Po rejestracji nie zmienia się nic z tej listy.
4. **Etap B (konfirmacja H1).**
   - Ramiona H1 trenuje się na T + A (`campaign2_train`) zamrożonymi przepisami. Fold A staje się danymi treningowymi i nie służy już do żadnego wyboru.
   - Checkpoint to last.pt, bez selekcji.
   - Monitoring ogranicza się do straty treningowej i stabilności numerycznej.
5. **Odblokowanie foldu B.** Fold B można otworzyć dopiero wtedy, gdy spełnione są łącznie cztery warunki:
   - rejestracja etapu B jest zatwierdzona;
   - wszystkie runy obu ramion (n seedów) są zakończone, a sha256 ich last.pt zapisane;
   - polityka dostępu ma ustawione `manifest_sha256` foldu B;
   - działa faza `confirmation_B`.

   Każdy model ma jeden odczyt (`max_reads_per_model: 1`). Po decyzji `close_purpose` zamyka cel, także przy INCONCLUSIVE.
6. **Holdout zewnętrzny.** Nigdy nie służy do selekcji. Odczytuje się go jednorazowo po rozstrzygnięciu H1 na foldzie B (H4), dopiero po wpisaniu sha256 manifestu holdoutu do polityki. Bez holdoutu wynik etapu B nosi nazwę „potwierdzenie wewnątrz BRIGHT”. LA 2025 jest ewaluacją eksponowaną w benchmarku (N5), a nie niezależnym holdoutem.
7. **Ograniczenie niezależności** (zapisywane w każdym raporcie). Wszystkie 11 zdarzeń R-core było używanych w rozwoju DMGCD 1.x i w opublikowanym benchmarku BRIGHT. Fold B nie jest więc niezależny od historii 1.0, a wynik na nim jest dowodem wewnętrznym.

## A3. Protokół porównania B-REDUCED, M1 i M2

**Obecne brzmienie** (Phase 01 §4, dosłownie):

> H1 | najlepszy kandydat (wybrany na A) > najlepszy B0 | fold B, last.pt

oraz §5:

> Każde porównanie deklaruje reżim: A równy budżet obliczeń (GPU-h), B równa ekspozycja (liczba próbek × rozmiar cropu), C najlepszy osiągalny w budżecie.

**Proponowane brzmienie:**

1. **Komparator H1** (zmiana definicji, wymaga zgody). „Najlepszy B0” zastępuje B-REDUCED, czyli oficjalny przepis UNet BRIGHT (od zera, CE + 0,75 Lovász, AdamW 1e-4, wd 5e-3, crop 640, flips + rot90) trenowany w tym samym reżimie obliczeń co kandydat. B-REDUCED **nie jest reprodukcją** opublikowanego modelu BRIGHT: ma znacznie mniej kroków i trenuje tylko na zdarzeniach R-core foldu T. Nie wolno go tak nazywać ani porównywać z liczbami z artykułu jako z „naszą reprodukcją”.
2. **Parametry identyczne dla wszystkich ramion:**
   - dane: fold T / fold A z tego samego `dataset_lock.json`;
   - augmentacje: oficjalny crop 640 z odrzucaniem, flips + rot90, ten sam strumień per próbka;
   - batch globalny 16, AdamW lr 1e-4 stały, wd 5e-3, waga Lovásza 0,75, brak clippingu;
   - FP16 autocast + GradScaler, SyncBN pod DDP;
   - seedy, last.pt, metryka eF1-DD (K = 50);
   - kadencja ewaluacji: ta sama liczba kroków między ewaluacjami we wszystkich ramionach, więc istnieją punkty porównania przy równej liczbie kroków.

   Parametry zależne od architektury: model, plik wag enkodera (z sha256), dodatkowa strata lokalizacji DamageFormer (jak upstream), mikro-batch i gradient checkpointing (tylko gdy X00 pokaże, że batch 8 na kartę nie mieści się w T4; nie zmienia to matematyki kroku poza statystykami BN). Pełna lista: `configs/v2/campaign1/X0?_*.yaml` oraz `deviations_from_upstream` w `run_manifest.json`.
3. **Reżimy:**
   - **A, równe obliczenia** (reżim główny kampanii I i H1). Każde ramię dostaje ten sam budżet G godzin treningu na 2×T4. N_m = floor(G · 3600 · s_m / 16), gdzie s_m to przepustowość end-to-end (globalne próbki/s w stanie ustalonym, z loaderem, DDP 2×T4) zmierzona w X00. Ewaluacje, checkpointy i start sesji mają dla wszystkich ramion tę samą politykę i są raportowane osobno.
   - **B, równa liczba kroków optymalizatora.** Raport opisowy przy wspólnych krokach z krzywych uczenia, do N najwolniejszego modelu.
   - **C, równa ekspozycja na dane** (próbki × crop). Przy identycznym batchu i cropie pokrywa się z B; raportowane razem.
   - **D, najlepszy osiągalny.** Nieużywany w kampanii I.
4. **Zakazy:**
   - Nie przedstawia się wyniku modelu trenowanego znacznie dłużej jako dowodu wyższości architektury nad krócej trenowanym baseline'em.
   - Wydłużenie (X05) dotyczy zawsze baseline'u i kandydata o ten sam budżet i jest raportowane jako „dłuższy trening obu ramion”.
   - Porównania między reżimami nie łączy się w jedną liczbę.

## P02-9. Kryteria selekcji kampanii I (zarejestrowane przed pierwszym treningiem jakościowym)

1. **Metryka główna:** Δ eF1-DD makro po zdarzeniach foldu A, last.pt, kandydat − B-REDUCED, reżim A.
2. **Raportowane obowiązkowo** (bez wpływu na regułę poza punktami 4–5):
   - IoU damaged;
   - F1_loc;
   - FPR intact → DD;
   - Δ per zdarzenie foldu A i liczba zdarzeń z poprawą (uogólnianie między zdarzeniami);
   - stabilność: pominięte kroki, spadki skali GradScalera, przy 2 seedach rozrzut między seedami;
   - efektywność: h kwoty na run, próbki/s, szczyt VRAM;
   - krzywe uczenia na A, w tym nachylenie na ostatniej ćwiartce.
3. **Nigdy:**
   - wybór po jednym najwyższym mIoU;
   - wybór po metrykach foldu B, ood_ext lub holdoutu;
   - zmiana kryteriów po zobaczeniu wyników.
4. **Po kampanii I** (1 seed na ramię) powstaje wyłącznie ranking opisowy (etykieta `EXPLORATORY – no confirmatory claim`). Kandydat do X04 (drugi seed) to ten z wyższym Δ eF1-DD, pod warunkiem że jego estymaty punktowe F1_loc i FPR intact → DD nie są gorsze od B-REDUCED o więcej niż 0,02.
   - Remis (|Δ_M1 − Δ_M2| < 0,01) rozstrzygają kolejno: (a) większa liczba zdarzeń foldu A z poprawą, (b) wyższe F1_loc, (c) M1 jako prostszy.
   - Jeśli żaden kandydat nie spełnia warunku zabezpieczeń, X04 dostaje kandydata z wyższym Δ, a wynik oznacza się jako „kandydat z naruszonym zabezpieczeniem”.
5. **Po X04** (2 seedy baseline'u i kandydata) stosuje się R1–R4 z Phase 01B na średnich:
   - R1: Δ ≥ +0,015;
   - R2: poprawa w ≥ 2/3 wspieranych zdarzeń A;
   - R3: zabezpieczenia jak wyżej;
   - R4: koszt ≤ 1,5× baseline'u (w reżimie A koszt treningu jest równy z konstrukcji; R4 dotyczy kosztu inferencji i VRAM).

   Wyniki:
   - wszystkie R1–R4 spełnione → kandydat do etapu B;
   - R2 tak, R1 nie → „obiecujący, niedostatecznie zbadany”, kolejne seedy w kampanii II, bez etapu B;
   - pozostałe → brak kandydata z kampanii I.
6. **Wynik nierozstrzygnięty.** Jeśli przedział Welcha przy 2 seedach obejmuje zarówno −0,02, jak i +0,03, wynik jest „nierozstrzygnięty eksploracyjnie”. Nie dokłada się seedów poza planem kampanii; decyzję o kampanii II podejmuje właściciel.
7. Kandydat, który przegrywa z baseline'em w metryce głównej, nie wygrywa liczbą parametrów, skalowalnością ani „potencjałem”.
8. **X05** (wydłużenie baseline'u i kandydata o ten sam budżet) jest opisowe: sprawdza, czy ranking utrzymuje się przy 2× obliczeniach. Nie zmienia decyzji z punktu 5.

Fałszywe przejście przez screening (ESTIMATED, Phase 01B): 0,2–0,35. Błąd I rodzaju kontroluje etap B, nie kampania I. Dokładna symulacja Monte Carlo reguły R1–R4 jest zaplanowana przed rejestracją etapu B.
