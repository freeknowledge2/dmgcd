# Poprawki protokołu DMGCD 2.0: A1–A6 oraz kryteria selekcji kampanii I (P02-1, P02-9)

Status: **PENDING_OWNER_APPROVAL**. Dokument dotyczy `RESEARCH_PROTOCOL_2.0_DRAFT.md` (Phase 01) i `EXPLORATORY_CONFIRMATORY_PROTOCOL.md` (Phase 01B). Zatwierdzenie i zamrożenie wykonuje właściciel poleceniem `python tools/research_v2/approve_prereg.py --approver "<imię>"`. Polecenie zapisuje sha256 tego pliku i reguły foldów w `configs/v2/fold_assignment_prereg.json`. Bez tego zatwierdzenia losowanie foldów (K02) jest technicznie zablokowane. Każda późniejsza zmiana tego pliku blokuje je ponownie (sprawdza to `dmgcd.v2.prereg.check_approved` i test `tests/test_freeze_folds_v2.py`).

**Uwaga dotycząca H1.** A1, A2 i A4 nie zmieniają hipotezy H1 ani kryteriów jej zaliczenia (SESOI 0,03, margines NI 0,02, mapa wyników §4.1, zabezpieczenia §4.3, Welch na makro per seed, last.pt). A3 zmienia **komparator** w H1 z „najlepszy B0” na „B-REDUCED w reżimie równych obliczeń”. To zmiana definicji hipotezy, więc wymaga Twojej osobnej, jawnej zgody. Zatwierdzenie tego pliku jest tą zgodą. Zatwierdzasz A1–A6 łącznie albo zgłaszasz poprawki przed zatwierdzeniem.

## A1. Kryterium STOP K4

**Obecne brzmienie** (`RESEARCH_PROTOCOL_2.0_DRAFT.md` §6, dosłownie):

> K4 | > 2 kampanie albo > 6 tygodni bez rozstrzygnięcia H1 | stop i raport

**Problem.** Phase 01B rozdzieliło eksplorację (etap A, kampanie I–II) od konfirmacji (etap B). H1 rozstrzyga się dopiero w etapie B, czyli najwcześniej w kampanii III. Przy obecnym brzmieniu K4 jest więc spełnione z konstrukcji. Dodatkowo „rozstrzygnięcie” i „tydzień” nie mają zdefiniowanego początku.

**Proponowane brzmienie:**

| Id | Warunek (mierzalny) | Skutek |
|---|---|---|
| K4-E (eksploracja) | Etap A nie wyłonił decyzji selekcyjnej (≤ 2 kandydatów spełniających R1–R4 albo jawne „brak kandydata”) po zakończeniu kampanii II **albo** po zużyciu 60 h kwoty GPU w etapie A, zależnie od tego, co nastąpi wcześniej. Kwotę liczy się z różnic `kaggle quota` przed i po każdej sesji, a pomocniczo z `budget_log.jsonl`. | stop toru architektur, raport eksploracyjny; etap B się nie odbywa |
| K4-C (konfirmacja) | Etap B nie może się zacząć bez `stage_B_registration.json` zatwierdzonego przez właściciela, który wpisuje **przed pierwszym treningiem etapu B** skończony budżet konfirmacji: liczbę seedów n z empirycznej analizy mocy (na wariancji zmierzonej w etapie A), sprzęt (np. Kaggle 2×T4 albo wynajęte A100/H100), twardy limit kwoty lub GPU-h oraz datę końcową. K4-C jest spełnione, gdy H1 nie ma wyniku z mapy §4.1 (INCONCLUSIVE jest wynikiem końcowym i rozstrzyga) po wyczerpaniu tego limitu **albo** po dacie końcowej. | stop i raport; brak kolejnych prób H1 na foldzie B |
| K4-T (całość) | Program 2.0 to dokładnie: etap A w limicie K4-E (≤ 2 kampanie i ≤ 60 h kwoty) oraz co najwyżej jeden etap B w limicie zarejestrowanym w K4-C. Każda praca poza tymi limitami wymaga nowej, osobno zatwierdzonej poprawki protokołu i nie jest kontynuacją programu. | stop programu 2.0 i raport końcowy |

**Wykonalność.** Wstępny szacunek kosztu etapu B (ESTIMATED, Phase 01B §5: 84–112 h kwoty Kaggle przy 12–16 parach seedów) przekracza limit dwóch kampanii eksploracyjnych, dlatego budżet konfirmacji **nie** jest wyznaczany z liczby kampanii. Ustala go osobno właściciel w rejestracji etapu B, na podstawie analizy mocy z danych etapu A, i może on obejmować sprzęt spoza Kaggle. Program nie ma otwartego końca: limit etapu A jest twardy (2 kampanie albo 60 h kwoty, co nastąpi wcześniej), a limit etapu B jest skończony i zapisany przed jego startem. Żaden próg H1 nie maleje.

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

   **Co jest wymuszone technicznie, a co proceduralnie.** Kod (`dmgcd.v2.access.authorize`) wymusza tylko trzy rzeczy: przypięty `manifest_sha256` foldu B w polityce, fazę `confirmation_B` i limit odczytów. Faza jest argumentem wiersza poleceń, więc dwa pierwsze warunki (zatwierdzona rejestracja, zakończone runy) są **proceduralne**: pilnuje ich właściciel, a ich spełnienie dokumentują pliki rejestracji, `final_eval.json` runów i dziennik dostępu. To jest umowna blokada dostępu, a nie zabezpieczenie kryptograficzne.
5a. **Izolacja informacji o foldzie B przed etapem B.** Statystyki etykiet (liczby pikseli klas i komponentów per kafel i per zdarzenie: pełny `DATASET_MANIFEST.json`, `composition.csv`, `sealed/fold_B_stats.json`) pozostają wyłącznie w prywatnym wyjściu notatnika Kaggle, gdzie K02 potrzebuje ich do losowania. Lokalnie pobiera się tylko `DATASET_MANIFEST_REDACTED.json` (rozmiary, liczby kafli, sha256) oraz statystyki T i A. Raport K01 nie podaje sum po wszystkich zdarzeniach, bo suma minus statystyki T i A dawałaby statystyki B. Wiadomo jedynie to, co wynika z publicznej reguły losowania (każde zdarzenie B ma co najmniej K = 50 komponentów). Rola trenera i ewaluatora w etapie A nie otwiera pełnego manifestu; to także jest reguła proceduralna.
6. **Holdout zewnętrzny.** Nigdy nie służy do selekcji. Odczytuje się go jednorazowo po rozstrzygnięciu H1 na foldzie B (H4), dopiero po wpisaniu sha256 manifestu holdoutu do polityki. Bez holdoutu wynik etapu B nosi nazwę „potwierdzenie wewnątrz BRIGHT”. LA 2025 jest ewaluacją eksponowaną w benchmarku (N5), a nie niezależnym holdoutem.
7. **Ograniczenie niezależności** (zapisywane w każdym raporcie). Wszystkie 11 zdarzeń R-core było używanych w rozwoju DMGCD 1.x i w opublikowanym benchmarku BRIGHT. Fold B nie jest więc niezależny od historii 1.0, a wynik na nim jest dowodem wewnętrznym.
8. **Dwa rodzaje dowodu, nazywane osobno w każdym raporcie.**
   - **Dowód wewnętrzny:** wynik H1 na foldzie B (zdarzenia BRIGHT znane z historii 1.x, izolowane proceduralnie). Nazwa w raportach: „potwierdzenie wewnątrz BRIGHT”.
   - **Niezależny holdout:** dane spoza BRIGHT, nieużywane w żadnej fazie 1.x ani 2.0, odczytane jednorazowo (H4). Tylko ten wynik może być nazwany niezależnym potwierdzeniem. Do czasu jego istnienia żaden raport nie używa słowa „niezależny” wobec foldu B.

## A3. Protokół porównania B-REDUCED, M1 i M2

**Obecne brzmienie** (Phase 01 §4, dosłownie):

> H1 | najlepszy kandydat (wybrany na A) > najlepszy B0 | fold B, last.pt

oraz §5:

> Każde porównanie deklaruje reżim: A równy budżet obliczeń (GPU-h), B równa ekspozycja (liczba próbek × rozmiar cropu), C najlepszy osiągalny w budżecie.

**Proponowane brzmienie:**

1. **Komparator H1** (zmiana definicji, wymaga zgody). „Najlepszy B0” zastępuje B-REDUCED, czyli oficjalny przepis UNet BRIGHT (od zera, CE + 0,75 Lovász, AdamW 1e-4, wd 5e-3, crop 640, flips + rot90) trenowany w tym samym reżimie obliczeń co kandydat. B-REDUCED **nie jest reprodukcją** opublikowanego modelu BRIGHT: ma znacznie mniej kroków i trenuje tylko na zdarzeniach R-core foldu T. Nie wolno go tak nazywać ani porównywać z liczbami z artykułu jako z „naszą reprodukcją”.
   - **Znaczenie wygranej.** Pozytywny wynik H1 oznacza wyłącznie: kandydat jest lepszy od B-REDUCED przy równych obliczeniach (reżim A), na tych danych i w tym budżecie. Nie oznacza wyniku state of the art ani przewagi nad opublikowanym modelem BRIGHT; raporty nie mogą tak tego formułować.
   - **Późniejsze porównanie z pełnym baseline'em BRIGHT** (opublikowane wagi albo pełna reprodukcja przepisu) pozostaje możliwe jako osobna analiza po osobnej decyzji właściciela (wymaga m.in. odblokowania E1, zob. A4). Nie zmienia ono H1 ani jej wyniku.
   - Zgoda na kierunek tej zmiany nie jest formalną prerejestracją; formalnie wiąże dopiero zatwierdzenie tego pliku przez `approve_prereg.py`.
2. **Parametry identyczne dla wszystkich ramion:**
   - dane: fold T / fold A z tego samego `dataset_lock.json`;
   - augmentacje: oficjalny crop 640 z odrzucaniem, flips + rot90, ten sam strumień per próbka;
   - batch globalny 16, AdamW lr 1e-4 stały, wd 5e-3, waga Lovásza 0,75, brak clippingu;
   - FP16 autocast + GradScaler, SyncBN pod DDP;
   - seedy, last.pt, metryka eF1-DD (K = 50);
   - ewaluacje monitorujące: ta sama liczba k ewaluacji w każdym ramieniu, w tych samych ułamkach wspólnego czasu treningu G (kadencja ramienia C_m = ceil(N_m / k)), więc punkty porównania są punktami równych obliczeń; ostatnia z nich to ewaluacja last.pt (`final_eval.json`: sha256 checkpointu, krok, split, pełne metryki). k ∈ {4, 3, 2, 1} jest największą liczbą, przy której ewaluacje pełnego foldu A zajmują ≤ 20 % runu (`dmgcd.v2.x00_schema`).

   Parametry zależne od architektury: model, plik wag enkodera (z sha256), dodatkowa strata lokalizacji DamageFormer (jak upstream), mikro-batch i gradient checkpointing (tylko gdy X00 pokaże, że batch 8 na kartę nie mieści się w T4). Pełna lista: `configs/v2/campaign1/X0?_*.yaml` oraz `deviations_from_upstream` w `run_manifest.json`.

   **Akumulacja gradientu i DDP zmieniają więcej niż statystyki BN** (sprostowanie wcześniejszego zdania, AUD-10). Gradient kroku to średnia gradientów strat liczonych osobno na każdym mikro-batchu (i na każdej karcie pod DDP), a nie gradient straty całego batcha 16. CE jest średnią po ważnych pikselach (≠ 255) danego mikro-batcha, więc mikro-batch z wieloma ignorowanymi pikselami waży więcej na piksel. Lovász-softmax (`per_image=False`) jest nieliniową funkcją posortowanych błędów całego mikro-batcha, więc jego średnia po mikro-batchach to inna funkcja niż Lovász batcha globalnego. To samo dotyczy pomocniczej straty lokalizacji DamageFormer. Test `test_accumulated_micro_batch_loss_differs_from_global_batch_loss` pokazuje różnice na danych syntetycznych (CE przy nierównej liczbie ignorowanych pikseli: 1,697 vs 1,650; Lovász: 0,495 vs 0,400). Skutki: (a) ramię z mniejszym mikro-batchem optymalizuje nieco inną stratę niż ramię z mikro-batchem 8; (b) DDP 2×8 już różni się od jednokartowego batcha 16 upstreamu. Różnica jest raportowana jako odchylenie (`deviations_from_upstream`), a mikro-batch każdego ramienia jest zamrażany z X00. Przepisanie strat na wersje równoważne globalnemu batchowi nie jest planowane.
3. **Reżimy:**
   - **A, równe obliczenia** (reżim główny kampanii I i H1). Każde ramię dostaje ten sam budżet G godzin treningu na 2×T4. N_m = floor(G · 3600 · s_m / 16), gdzie s_m = 0,95 × najwolniejsze okno ustalone (globalne próbki/s z loaderem, DDP 2×T4, bez okna rozgrzewki po każdym starcie sesji) zmierzone w X00. G to największa wartość, przy której przewidywany koszt każdego ramienia (start kontenera i procesu, trening, k ewaluacji pełnego foldu A przeskalowanych z podzbioru z marginesem 1,25, checkpointy) mieści się w kwocie runu przy mnożniku rozliczenia; brak któregokolwiek pomiaru blokuje plan, nigdy nie jest traktowany jako zero. Ewaluacje, checkpointy i start sesji mają dla wszystkich ramion tę samą politykę i są raportowane osobno.
   - **Run niekompletny.** Run zakończony przed `max_steps` (limit czasu, przerwanie) ma `completed_planned_budget: false`, nie ma `final_eval.json` i nie jest przedstawiany jako porównanie przy równych obliczeniach. Liczniki runu rozdzielają próby kroku, udane aktualizacje optymalizatora, kroki pominięte z powodu niefinitywnej straty i aktualizacje pominięte przez przepełnienie AMP oraz faktyczną ekspozycję na dane.
   - **B, równa liczba kroków optymalizatora.** Raport opisowy przy wspólnych krokach z krzywych uczenia, do N najwolniejszego modelu.
   - **C, równa ekspozycja na dane** (próbki × crop). Przy identycznym batchu i cropie pokrywa się z B; raportowane razem.
   - **D, najlepszy osiągalny.** Nieużywany w kampanii I.
4. **Zakazy:**
   - Nie przedstawia się wyniku modelu trenowanego znacznie dłużej jako dowodu wyższości architektury nad krócej trenowanym baseline'em.
   - Wydłużenie (X05) dotyczy zawsze baseline'u i kandydata o ten sam budżet i jest raportowane jako „dłuższy trening obu ramion”.
   - Porównania między reżimami nie łączy się w jedną liczbę.

## A4. E1 poza kampanią I (decyzja właściciela z 2026-12-17)

**Obecne brzmienie** (dosłownie):

- `OWNER_DECISIONS_RECORD.md` (Phase 01), D12: „ZASADNICZO ZATWIERDZONE: E1 priorytetem, przygotowanie w osobnym wątku”;
- `E1_READINESS_REPORT.md` (Phase 01) §2: „Wynik E1 jest diagnostyczny, nie zmienia STOP_I3 i jest warunkiem wejścia do kampanii 1 (D12).”;
- `BASELINE_COMPARISON_PROTOCOL.md` (Phase 01B): kotwica „B-REF-local (E1)”, oficjalne wagi UNet ewaluowane naszym kodem na oficjalnym splicie.

**Proponowane brzmienie:**

1. E1 pozostaje BLOCKED. `allow_restricted_eval` nie jest ustawiane; wpis `bright_official_weights` (`research_ok: restricted`) nie jest używany w żadnym runie kampanii I.
2. E1 **nie jest** warunkiem wejścia do kampanii I. Zdanie z E1_READINESS_REPORT §2 przestaje obowiązywać dla programu 2.0.
3. Kotwica B-REF-local (E1) jest w kampanii I niedostępna. Raporty kampanii I zawierają zdanie: „Brak kotwicy opublikowanych wag BRIGHT (E1 zablokowane decyzją właściciela); B-REDUCED nie jest reprodukcją opublikowanego modelu.”
4. Kampania I używa wyłącznie zatwierdzonych danych R-core i dozwolonych foldów (T do treningu, A do selekcji).
5. Bez zmian: H1 i jej kryteria (E1 / R0 nie był komparatorem H1; „B0” w Phase 01 oznacza przepisy trenowane, nie opublikowane wagi), H3, kryteria kwalifikacji H1, końcowa niezależna ewaluacja (fold B, holdout) i protokół 1.1 §4a dla programu 1.x (nie jest zmieniany).
6. Odblokowanie E1 wymaga osobnej decyzji właściciela i osobnej poprawki.

**Konsekwencja.** Wyniki kampanii I nie mają odniesienia do skali opublikowanego modelu na naszym kodzie. Porównania kandydat vs baseline (reżim A) nie zależą od E1.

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
4. **Po kampanii I** (1 seed na ramię) powstaje wyłącznie ranking opisowy (etykieta `EXPLORATORY – no confirmatory claim`). Kwalifikacja do X04 jest zdefiniowana tutaj, przed wynikami. Kandydat (M1 lub M2) jest **kwalifikowany**, gdy łącznie:
   - (E1) Δ eF1-DD > 0 względem B-REDUCED;
   - (E2) jego estymaty punktowe F1_loc i FPR intact → DD nie są gorsze od B-REDUCED o więcej niż 0,02;
   - (E3) jego run i run B-REDUCED zakończyły zaplanowany budżet (`completed_planned_budget: true`) i mają `final_eval.json` dla last.pt.

   Do X04 (drugi seed) przechodzi kwalifikowany kandydat z wyższym Δ eF1-DD. Remis (|Δ_M1 − Δ_M2| < 0,01, obaj kwalifikowani) rozstrzygają kolejno: (a) większa liczba zdarzeń foldu A z poprawą, (b) wyższe F1_loc, (c) M1 jako prostszy.

   **Jeżeli żaden kandydat nie jest kwalifikowany** (w tym gdy oba mają Δ ≤ 0 albo każdy z Δ > 0 narusza zabezpieczenie), wynik kampanii I brzmi `NO_ELIGIBLE_CANDIDATE`: nie wybiera się zwycięzcy, X04 i X05 nie startują, a ich budżet wraca do rezerwy i decyzji właściciela. Kandydat z naruszonym zabezpieczeniem nigdy nie przechodzi dalej. Właściciel może osobno zlecić eksperyment diagnostyczny (np. analizę przyczyny naruszenia); taki eksperyment ma własny opis i budżet, nie jest kontynuacją selekcji i nie może zmienić wyniku `NO_ELIGIBLE_CANDIDATE`.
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

## A5. Sprzęt kampanii I: Modal 1×A100 40 GB i limit kosztu 30 USD (decyzja właściciela z 2026-12-30)

A5 ma pierwszeństwo przed A1 i A3 tam, gdzie tekst odwołuje się do Kaggle 2×T4 lub kwoty Kaggle. Kryteria H1, P02-9, R1–R4, reguła foldów i A4 bez zmian.

1. **Podział platform.** K00–K03 (CPU, bez GPU) na Kaggle. X00 i wszystkie treningi X01–X05 na Modal, na **jednym** typie karty `A100-40GB` (dokładnie ten ciąg; `A100` Modal może zamienić na 80 GB). Wszystkie porównywane ramiona działają na tej samej karcie, z tym samym obrazem, kodem i pomiarem X00. Zmiana karty lub platformy w trakcie kampanii I jest niedozwolona; rozłożenie kampanii na kolejne miesiące rozliczeniowe jest dozwolone.
2. **Budżet w USD zamiast kwoty.** Limit kampanii I (X00–X05 łącznie z nieudanymi próbami, GPU + CPU + RAM) to 30 USD, z roboczą granicą 25 USD w księdze `modal_spend.json` (fail-closed: przed startem rezerwacja `timeout × pełna stawka × 1,10`, start odrzucany, gdy wydane + rezerwacje > 25 USD; koszt runu = większa z wartości: czas wywołania po stronie klienta × stawka, rozliczenie z panelu Modal).
3. **A3, reżim A.** „G godzin treningu na 2×T4” czyta się jako „G godzin treningu na 1×A100 40 GB”. s_m = 0,95 × najwolniejsze okno ustalone zmierzone w X00 na tej karcie (jeden proces, bez DDP). G to największa wartość, przy której przewidywany koszt każdego ramienia mieści się w budżecie USD runu, rozpisanym przed X01 w planie kroków i zatwierdzonym przez właściciela; mnożnik rozliczenia = 1, a start kontenera jest mierzony w X00 (różnica czasu po stronie klienta i w kontenerze), nie przyjmowany.
4. **A3, parametry wspólne.** Batch globalny 16 na jednej karcie. Gdy mikro-batch 16 mieści się w 40 GB, nie ma akumulacji ani DDP, więc znika odchylenie AUD-10 względem upstreamu; SyncBN nie jest używany. Mikro-batch i gradient checkpointing zamraża X00 per ramię. FP16 autocast + GradScaler bez zmian (kontrakt repozytorium), mimo że A100 obsługuje bf16.
5. **A1, K4-E i K4-T.** „60 h kwoty GPU w etapie A” → „budżet USD etapu A zatwierdzony przez właściciela”, liczony z księgi `modal_spend.json` (koszty rozliczone plus otwarte rezerwacje). Zatwierdzony dziś budżet to **30 USD łącznie** (kampania I, bez dopłat ponad kredyt Modal). Druga kampania etapu A albo jakakolwiek kwota ponad 30 USD wymaga osobnej, jawnej decyzji właściciela przed jej rozpoczęciem; do tego czasu K4-E jest spełnione po kampanii I albo po wyczerpaniu 30 USD, co nastąpi wcześniej.
6. **Dane.** Modal pobiera BRIGHT z HF @46f202d9 tym samym `prepare_bright_v2.py` do prywatnego Volume. Przed treningiem każdy plik musi mieć sha256 równe `files_sha256` z `DATASET_MANIFEST_REDACTED.json` z K01 (inaczej kod 3). Statystyki etykiet foldu B nie opuszczają Volume ani Kaggle; lokalnie pobiera się tylko raporty, `x00_summary.json`, `budget_log.jsonl` i `final_eval.json`.
7. **Przerwania.** Funkcje działają jako aplikacja efemeryczna (`modal run`), `retries=0`; preempcja wznawia run z checkpointu (`--resume auto`, co ≤ 15 min na Volume), a łączny czas runu z `budget_log.jsonl` nie może przekroczyć jego pozycji w planie.

## A6. Wyłączenie potwierdzonych bliskich duplikatów między zdarzeniami przed losowaniem foldów (decyzja właściciela z 2026-12-30)

K01 (run `4beca2b22a4c411a970284192a244c73`) znalazł 5 potwierdzonych par bardzo podobnych obrazów „przed” z różnych zdarzeń: 1 parę bata–morocco i 4 pary congo–morocco. Para jest potwierdzona, gdy ma równy aHash, MAD miniatur ≤ 4 i odchylenie standardowe miniatury ≥ 8. Para rozdzielona między fold A i fold B oznacza STOP bez ponownego losowania. Pary obejmują 7 różnych kafli, bo kafle się powtarzają: `congo-volcano_00000117` jest w 3 parach, a `morocco-earthquake_00000266` w 2.

1. **Reguła.** Przed losowaniem oba kafle każdej potwierdzonej pary są wyłączane ze wszystkich foldów. Każdy kafel liczy się raz, więc wyłączonych jest 7 z 3395 kafli i zostaje 3388. Reguła jest zapisana w `configs/v2/fold_assignment_prereg.json` (`pre_draw_exclusions`, źródło `validation.cross_event_near_duplicates`, `tiles: both_of_each_pair`) i w `known_limitations`.
2. **Skład i zapis.** Skład zdarzeń do losowania liczy się z manifestu bez wyłączonych kafli (`composition_effective.csv`). Lista wyłączonych kafli trafia do zamrożonego zapisu foldów.
3. **Bez wpływu etykiet.** Reguła korzysta wyłącznie z obrazów „przed”, nigdy z masek ani statystyk etykiet.
4. **Co się nie zmienia.** Kod losowania `src/dmgcd/folds_v2.py` (pinowany sha256), seed 20261216, n_a = n_b = 3, K = 50 i pojedyncze losowanie. Kontrola po losowaniu zostaje: każdy bliski duplikat rozdzielony między foldy nadal oznacza STOP.
5. **Ograniczenie.** Wyłączenie zmniejsza zbiór bata, congo i morocco o 7 kafli (0,2 %). Wyniki raportuje się dla 3388 kafli.
