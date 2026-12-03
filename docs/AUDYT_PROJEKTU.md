# AUDYT PROJEKTU dmgcd: analiza od A do Z i decyzja o kontynuacji

Data: 2026-12-01. Audyt tylko do odczytu, bez zmian w kodzie, bez uruchomień GPU.

**Zakres przejrzanego materiału**
- Plan `PLAN_DMGCD_KAGGLE_v2_2.md` (108 KB) i prompty `prompts/etap_0..6.md`.
- Przekazania `NEXT_AI_po_etapie_2..5.md`.
- Repo `C:\dev\dmgcd`: 20 commitów, ~23,8 tys. linii Pythona w `src/`, `tests/` i `tools/`; konfiguracje i `AGENTS.md`.
- Raporty: `reports/stage4_final_report.md`, `stage4_s1_iid_drop.md`, `stage5_report.md`.
- Log Etapu 6 (`C:\dev\_kaggle_stage\s6_live.txt`) z **wynikami ablacji SAR**. Run zakończył się o 16:55, wszystkie kody 0, 0,35 h GPU.
- Opublikowane wyniki benchmarku BRIGHT (arXiv 2501.06019, ESSD 17/6217/2025).

**Oznaczenia wniosków**
- **[P]** Potwierdzony.
- **[WP]** Wysoce prawdopodobny.
- **[H]** Hipoteza.
- **[N]** Niezweryfikowany.

---

## A. Streszczenie

**Inżynieria jest solidna, ale model nie realizuje celu, a ewaluacja nie pozwala tego rzetelnie zmierzyć.**

**Co działa**
- Potok danych, trening, ewaluacja, pakowanie i inferencja działają i są odtwarzalne.
- `eval` odtwarza wyniki Etapu 4 co do 4. miejsca po przecinku [P].
- Inferencja na pełnej scenie zgadza się z potokiem kafelkowym w 99,99% pikseli [P].

**Co nie działa: klasyfikacja uszkodzeń**
- F1_dmg wynosi 0,134 na test_iid i 0,065 na OOD [P].
- F1 klasy „uszkodzony” wynosi 0,053 (test) i 0,029 (OOD) [P].
- Przewaga nad modelem „lokalizuje idealnie, nie klasyfikuje uszkodzeń wcale” to tylko **+0,094 score na teście i +0,045 na OOD** [P, przeliczenie w D1].

**Wykorzystanie SAR (ablacja z Etapu 6)**
- Model A korzysta z SAR częściowo: przy SAR zastąpionym stałą F1_dmg spada na teście z 0,126 do 0,049 [P].
- Na OOD drobna struktura SAR nic nie wnosi do klas uszkodzeń. Przy SAR uśrednionym do 1/32 rozdzielczości F1_dmg jest **taki sam** (0,065 → 0,065) [P].
- Model B **w ogóle nie korzysta z SAR**: po usunięciu SAR jego wynik na OOD *rośnie* z 0,223 do 0,239 [P].

**Ewaluacja jest strukturalnie wadliwa dla klas uszkodzeń**
- 96% pikseli „uszkodzony” w test_iid pochodzi z jednego zdarzenia (turkey) [P].
- Zbiór walidacyjny, na którym wybiera się checkpoint, w ~49% zależy od 36 kafli libya-flood [P].
- OOD to tylko 3 zdarzenia [P].
- Wszystkie dotychczasowe decyzje modelowe (A vs B, augmentacja przesunięć) mają przez to niską moc statystyczną [WP].

**Brak celu i kryterium sukcesu**
- Projekt nie ma zdefiniowanego celu końcowego ani progu jakości. Wszystkie „warunki przejścia” w planie są inżynieryjne: testy, przepustowość, artefakty [P].
- Ścieżka komercyjna jest na BRIGHT niemożliwa (licencja NC) [P].

**Werdykt: CONTINUE WITH CONDITIONS, pewność średnia.**
- Kontynuacja ma sens tylko jako krótkie, zamknięte badanie z 2–3 rozstrzygającymi eksperymentami (łącznie ~8–12 h GPU) i twardymi kryteriami STOP.
- Kontynuacja w obecnym kierunku nie jest uzasadniona: dopracowywanie paczki, nowe funkcje, kolejne poprawki infrastruktury.
- Jeśli celem jest narzędzie operacyjne albo komercyjne, właściwą decyzją jest **STOP** (uzasadnienie w J).

---

## B. Rzeczywisty stan projektu

### Działa (zweryfikowane wynikami z Kaggle)

| Element | Dowód | Status |
|---|---|---|
| Inwentaryzacja BRIGHT, split przed kafelkowaniem, 9 asercji braku wycieku | `check_splits` 9/9, dataset `bright-tiles-512-v1` | [P] (według raportów etapów) |
| Trening FP16 z resume i limitem czasu | 7/7 runów po 25 000 it, `non_finite` 0, skipped ~0,05% | [P] |
| Ewaluacja (ścisła, 3 px, komponenty, bootstrap) | odtworzenie Etapu 4 co do 1e-4 | [P] |
| Kalibracja temperaturą | ECE IID spada (np. B 0,036 → 0,015) | [P] |
| Pakowanie i inferencja GeoTIFF | `package` 0, `infer` 0; zgodność infer vs kafle 99,989%, średnie \|Δp\| 0,0045 | [P] |
| Bramka licencyjna | `package_commercial` kończy się kodem 4, zgodnie z założeniem | [P] |

### Działa częściowo

- **Lokalizacja budynków.** F1_loc wynosi 0,89 na IID, ale 0,68 na OOD (0,78 z tolerancją 3 px) [P]. To poziom zgodny z literaturą: BRIGHT podaje F1_loc 0,88–0,91 na swoim splicie [P].
- **Klasa „zniszczony”.** F1 wynosi 0,46 na teście, ale tylko 0,17 na OOD, przy SD seedów 0,05–0,10 [P].

### Wadliwe albo nieosiągnięte

- **Klasa „uszkodzony”** jest praktycznie nierozpoznawana: F1 0,053 na teście i 0,029 na OOD [P]. Bez turkey F1 = 0,000 u wszystkich modeli [P].
- **Główna przesłanka projektu**, czyli wykrywanie uszkodzeń z pary optyka pre → SAR post, jest potwierdzona tylko częściowo, na IID. Na OOD informacja SAR wpływa na klasy uszkodzeń tylko zgrubnie [P, ablacja].
- **Demo inferencji Etapu 6 niczego nie waliduje.** Wybrana scena `noto-earthquake_00000010` nie ma w GT ani jednego piksela budynku (macierz pomyłek: tylko wiersz tła), więc score = 0,0 jest bez znaczenia [P].

### Istnieje tylko w założeniach

- Tor komercyjny (UrbanSARFloods, `C-commercial`). To inne zadanie (zalanie terenu, a nie uszkodzenia budynków), a pochodzenie GT jest oznaczone jako „pending” [P, plan §1.2]. Nic z tego nie zostało zaimplementowane w potoku treningowym.
- Model B = ChangeMamba, czyli najlepsza architektura w benchmarku BRIGHT. Odpadła na bramce kerneli (`compile_timeout`) i zastąpiono ją własnym CrossAttn-UNet [P].
- Pretraining na xBD i zdarzenia R-ext nie zostały użyte [P].

---

## C. Fundamenty projektu

**1. Problem.** Ocena uszkodzeń budynków w każdych warunkach pogodowych, z optyką sprzed zdarzenia i SAR po nim, to problem realny i istotny. Istnieje dla niego publiczny benchmark (BRIGHT, DFC 2025). Problem w projekcie *nie jest jednak zdefiniowany operacyjnie*:
- nie wiadomo, kto jest odbiorcą;
- nie określono minimalnej użytecznej jakości;
- nie wiadomo, czy celem jest badanie, portfolio czy produkt.

Plan zawiera ~108 KB specyfikacji inżynieryjnej i ani jednego progu typu „F1_dmg ≥ X na OOD” [P, grep planu: jedyne „warunki przejścia” dotyczą artefaktów, testów i przepustowości].

**2. Założenia.**
- „SAR post niesie informację o uszkodzeniach komplementarną do optyki pre”: założenie rozsądne (to sens BRIGHT), ale w tym modelu słabo potwierdzone (sekcja D2).
- „Split przestrzenny z buforem daje uczciwą ocenę IID”: założenie **poprawne co do intencji**, ale realizacja przydziela grupy zachłannie po liczbie komponentów, a nie po klasach uszkodzeń (`splits.py:196–233`) [P]. W efekcie piksele „uszkodzony” w val i test pochodzą z 1–2 zdarzeń [P].

**3. Metodologia oceny.**
- Metryka xView2-like: `score = 0,3·F1_loc + 0,7·F1_dmg`, gdzie F1_dmg to średnia harmoniczna 3 klas [P, `metrics.py:9–11`]. Przy takiej konstrukcji jedna rzadka klasa (2,3% pikseli budynków w teście) wyznacza cały wynik.
- Przy takim składzie splitów score mierzy głównie „F1 klasy uszkodzony na turkey-earthquake” [P, `stage4_s1_iid_drop.md`].
- Wybór checkpointu na val_iid jest zaszumiony: ranking seedów na val nie przewiduje testu, a last.pt jest równy lub lepszy od best.pt [P].

**4. Architektura.**
- Pseudo-Siamese U-Net z dwoma ResNet-34 i fuzją przez konkatenację to standardowy, rozsądny baseline [P].
- Jedna wspólna ścieżka dekodera dla lokalizacji i klas sprawia, że lokalizacja też zależy od SAR: po ablacji SAR F1_loc na OOD spada z 0,68 do 0,56 [P]. Teza z raportu Etapu 5, że „lokalizacja jest liczona z optyki pre”, jest więc **błędna** [P].

**5. Logika inżynieryjna.** Bardzo dobra:
- atomowe zapisy, kody wyjścia, resume, provenance;
- testy (według raportów 376 passed, przeze mnie niezweryfikowane, zob. „Ograniczenia tego audytu”);
- spójność eval ↔ infer.

**6. Złożoność.** Złożoność infrastruktury (licencje z torami, bramka kerneli, orkiestracja macierzy, kodeki, 23,8 tys. linii) jest **nieproporcjonalna** do wyniku naukowego i do faktu, że tor komercyjny jest martwy [WP].

---

## D. Najważniejsze problemy

### Krytyczne

**D1. Model praktycznie nie klasyfikuje uszkodzeń, a przewaga nad trywialnym baseline’em jest mała.** [P]
- Model z idealną lokalizacją i zerową wiedzą o uszkodzeniach (wszystko „nienaruszony”) ma F1_dmg ≈ 0, czyli score = 0,3·F1_loc.
- Przy F1_loc A_r34 daje to **0,267 na teście i 0,205 na OOD**. Rzeczywiste wyniki to 0,361 i 0,250.
- Cała „wiedza o uszkodzeniach” to +0,094 (test) i +0,045 (OOD) score, czyli F1_dmg 0,134 i 0,065.
- F1 klasy „uszkodzony” na OOD wynosi 0,029 ± 0,026: nieodróżnialne od zera przy 3 seedach.
- **Konsekwencja:** w obecnej postaci model nie ma wartości użytkowej dla oceny szkód poza lokalizacją budynków, a do samej lokalizacji SAR nie jest potrzebny.

**D2. Wartość SAR, czyli główna przesłanka projektu, jest słabo udowodniona.** [P dla liczb, H dla interpretacji]

Ablacja z Etapu 6 (1500 kafli test / 1052 OOD; score / F1_loc / F1_dmg):

| model, split | SAR bez zmian | SAR = stała | SAR z innego kafla | SAR 1/32 rozdzielczości |
|---|---|---|---|---|
| A_r34, test_iid | 0,356 / 0,891 / 0,126 | 0,288 / 0,844 / 0,049 | 0,315 / 0,881 / 0,072 | 0,293 / 0,864 / 0,048 |
| A_r34, ood_test | 0,250 / 0,683 / 0,065 | 0,194 / 0,562 / 0,037 | 0,222 / 0,604 / 0,059 | 0,217 / 0,570 / **0,065** |
| B, test_iid | 0,318 / 0,912 / 0,063 | 0,303 / 0,910 / 0,042 | 0,301 / 0,912 / 0,040 | 0,310 / 0,911 / 0,052 |
| B, ood_test | 0,223 / 0,710 / 0,015 | **0,239** / 0,706 / 0,038 | 0,233 / 0,705 / 0,030 | 0,239 / 0,708 / 0,038 |

Interpretacja:
- **B ignoruje SAR** [P]: wyniki bez SAR są takie same albo lepsze.
- **A używa SAR na IID** [P]: F1_dmg spada o 0,08 przy stałej. Na OOD F1_dmg przy SAR o rozdzielczości 1/32 jest identyczny jak przy pełnym SAR.
  - Do klas uszkodzeń na nowych zdarzeniach model bierze z SAR co najwyżej informację zgrubną, na poziomie ~16 m na piksel, a nie strukturę budynków [P/WP].
- **Spadki przy „SAR = stała” mogą częściowo wynikać z podania wejścia spoza rozkładu, a nie z utraty informacji** [H].
- **Wariant „inny kafel” jest słabszą ablacją, niż sugeruje nazwa** [H]. `torch.roll` w batchu posortowanym po `tile_id` (`stress.py:114`) często podstawia SAR sąsiedniego kafla tej samej sceny.
- **Brakuje właściwej kontroli: modelu trenowanego tylko na optyce.** Bez niej nie da się powiedzieć, ile SAR naprawdę wnosi [P, brak takiego runu].

**D3. Ewaluacja klas uszkodzeń ma zbyt małą efektywną liczebność próby, żeby rozstrzygać decyzje.** [P]
- test_iid: 96,2% pikseli „uszkodzony” z turkey. Bez turkey F1_dmg = 0 u wszystkich modeli i score nie rozróżnia modeli.
- val_iid: libya-flood (36 kafli, 1,9% splitu) daje 48,9% pikseli „uszkodzony”. Bez libya val spada o ~0,2, a przewaga A nad B maleje z 0,031 do 0,006.
- OOD: 3 zdarzenia. Na bata F1_dmg ≈ 0 u wszystkich, przewaga A pochodzi z jednego zdarzenia (noto). CI per zdarzenie, np. noto [0,17; 0,37], są szersze niż różnice między modelami.
- **Konsekwencja:**
  - wybór A zamiast B to w praktyce porównanie F1_damaged ~0,01–0,07 na 1–2 zdarzeniach;
  - wniosek o augmentacji przesunięć to szum (różnice ~0,004 przy n=1, co raport Etapu 5 sam przyznaje);
  - każda przyszła „poprawa” mierzona tym protokołem będzie trudna do odróżnienia od szumu.

### Wysokie

**D4. Brak zdefiniowanego celu i kryterium sukcesu.** [P] Bez progu nie da się powiedzieć, kiedy projekt się udał albo kiedy przestać. Etapy 0–6 zostały „zaliczone” bez sprawdzania, czy model jest dobry.

**D5. Niewyjaśniona przepaść względem opublikowanego benchmarku.** [P dla liczb, H dla przyczyny]
- BRIGHT na swoim splicie standardowym (podział 7:1:2 w obrębie każdego zdarzenia) raportuje IoU klasy „uszkodzony” 0,35–0,40 (F1 ≈ 0,52–0,57) i F1_clf ≈ 0,70–0,73 dla UNet…ChangeMamba.
- Ten projekt ma F1 klasy „uszkodzony” 0,05 na test_iid. Split projektu jest ostrzejszy (bloki 2 km i bufor 60 m), więc część różnicy to uczciwsza ocena [WP].
- Różnica rzędu 10× w F1 jednej klasy jest jednak zbyt duża, żeby przypisać ją bez sprawdzenia tylko splitowi. Możliwe są też defekty potoku (augmentacje SAR, normalizacja, strata) [H].
- Literatura dla zero-shot (leave-one-event-out) podaje średnie mIoU < 0,40 dla wszystkich metod, więc słabe OOD jest zgodne ze stanem wiedzy [P]. Nie wiadomo jednak, czy na IID model jest „na poziomie literatury”.
- **Tego nie da się rozstrzygnąć bez jednego eksperymentu kalibracyjnego** (H, krok G2).

**D6. Najsilniejsza znana architektura została porzucona z powodów środowiskowych.** [P] ChangeMamba, najlepsza w BRIGHT, odpadła na `compile_timeout`. Jako B zastąpił ją własny CrossAttn-UNet bez osobnego strojenia: ten sam LR, batch 8 i harmonogram co w A. Porównanie A vs B nie odpowiada więc na pytanie, czy lepsza architektura pomaga.

**D7. Nadmierna złożoność względem celu.** [WP]
- Rozbudowany system torów licencyjnych, bramka commercial, orkiestracja kilkusesyjna, ~24 tys. linii.
- Większość z 20 commitów to infrastruktura. Żaden nie dotyczył poprawy klasyfikacji uszkodzeń.
- Klasyczny przypadek mylenia aktywności z postępem: 6 etapów „zaliczonych” w 6 dni, a główna metryka celu nie była nigdzie progiem.

### Średnie

**D8. Augmentacje SAR są niezgodne z fizyką.** [P dla kodu, H dla wpływu]
- Post BRIGHT to uint8, więc `normalize_sar` przepuszcza go bez zmian (`preprocess.py`, tryb identity). Skala tych 8 bitów (liniowa czy logarytmiczna) nie jest udokumentowana [N].
- Augmentacja traktuje te wartości jako amplitudę w [0, 1]: speckle `sqrt(A²·Gamma)` i „wzmocnienie dB” przez mnożenie (`augmentations.py:438–444, 605–620`). Model card przyznaje, że są nakładane na wartości po rozciągnięciu w dB.
- Jeśli dane są w skali logarytmicznej, speckle multiplikatywny i mnożenie jako „gain” są fizycznie błędne (w dB gain jest addytywny).
- Wspólne flipy i rot90 dla SAR zmieniają geometrię obserwacji (kierunek patrzenia, layover, cień). Jest to dopuszczalne jako regularyzacja, ale niespójne z odrzuceniem TTA właśnie z tego powodu.
- Wpływ jest prawdopodobnie umiarkowany, bo modele są niewrażliwe na zakłócenia SAR. Te błędy mogą jednak *przyczyniać się* do tej niewrażliwości [H].

**D9. Wybór checkpointu na val_iid jest nieprzydatny.** [P] best.pt jest gorszy albo równy last.pt na teście i OOD, przy większym SD (OOD: 0,039 vs 0,010).

**D10. Kalibracja na OOD nie działa.** [P] Temperatura z val pogarsza ECE dla A_r34_s0 na OOD (0,038 → 0,058), a B na OOD zostaje przy 0,06–0,08. Probabilistyczne wyjścia nie są wiarygodne poza IID.

**D11. Brak zdalnej kopii repo.** [P] `git remote -v` jest puste, a `C:\dev` leży poza OneDrive. 20 commitów istnieje na jednym dysku.

**D12. Budżet obliczeń ogranicza tempo.** [P] Kaggle daje ~30 h GPU tygodniowo. Pełna macierz 7 runów to ~13,3 h, a kolejka T4×2 bywa nieprzewidywalna (0–4 h). Na rzetelne n=3 dla każdego wariantu stać projekt na 1–2 porównania tygodniowo.

### Niskie

- **D13.** Demo z Etapu 6 na scenie bez budynków (B).
- **D14.** Kosmetyka raportów: licznik sesji, komunikat „gate not binding”, zły filtr kolumn w podsumowaniu Etapu 5.
- **D15.** Przepustowość 68,9 kafli/s zamiast ≥ 100 (zatwierdzone odstępstwo). Bez wpływu na wnioski, bo `data_wait` wynosi 0,08%.

---

## E. Ocena dotychczasowych poprawek

| Poprawka | Problem | Rozwiązany? | Trwałość / skutki | Ocena |
|---|---|---|---|---|
| Stage 3: graceful SIGTERM, warm-up, single save (`b257cf2`) | stabilność sesji Kaggle | tak | trwałe | infrastruktura, potrzebna |
| `--overfit` wyłącza flipy CPU (`18a4957`) | test zapamiętywania był nieczysty | tak | trwałe | poprawna |
| `discover_state_inputs` (`16b7f76`) | ResumeError przy kopii stanu bez runów | tak | trwałe | infrastruktura |
| Fallback B: ChangeMamba → CrossAttn-UNet | `compile_timeout` kerneli Mamba | **obejście**, nie rozwiązanie | utrata najsilniejszej architektury z literatury | **maskuje** brak porównania z SOTA (D6) |
| Odstępstwo przepustowości | 68,9 < 100 kafli/s | zatwierdzone | bez wpływu | OK |
| Warianty „bez libya / bez turkey”, last.pt, per zdarzenie (Etapy 4–5) | zaszumiona ewaluacja | **zdiagnozowany, nienaprawiony** | wyniki dalej raportowane na tych samych splitach | dobra diagnoza; poprawka tylko raportowa |
| Ablacja SAR (`be4ab06`, Etap 6) | czy model używa SAR | częściowo (D2) | wynik dał odpowiedź | **najcenniejszy eksperyment projektu** |

**Wniosek**
- Poprawki rozwiązywały problemy **infrastruktury**, a nie **celu**.
- Żadna nie dotyczyła jakości klasyfikacji uszkodzeń ani konstrukcji splitów i metryki.
- Liczba poprawek nie wskazuje na wadę kodu. Ich charakter (wyłącznie orkiestracja) pokazuje jednak, że wysiłek szedł w miejsce, które nie decyduje o sensie projektu.
- Diagnozy z Etapów 4–5 były rzetelne i samokrytyczne, co działa na plus. Wnioski z nich nie zmieniły jednak kierunku: zamiast naprawić ewaluację, przeszliśmy do pakowania (Etap 6).

---

## F. Potencjał projektu

**Realny, a nie teoretyczny:**
1. **Jako produkt operacyjny albo komercyjny: bliski zera.**
   - F1 „uszkodzony” na OOD ~0,03.
   - Opublikowany SOTA zero-shot na BRIGHT ma mIoU < 0,40.
   - Licencja NC wyklucza komercję.
   - Nic nie wskazuje, że ten zespół i ten budżet (30 h T4 tygodniowo) przebiją literaturę o rząd wielkości [WP].
2. **Jako projekt badawczy lub portfolio: umiarkowany.** Infrastruktura jest ponadprzeciętna jakościowo i pozwala tanio odpowiedzieć na *prawdziwe, otwarte pytanie*: ile SAR post naprawdę wnosi do klasyfikacji uszkodzeń na nowych zdarzeniach przy uczciwym splicie przestrzennym. Wynik negatywny (SAR nic nie wnosi poza IID) też ma wartość, o ile jest rzetelnie zmierzony [WP].
3. **Jako baza do zmiany koncepcji: umiarkowany.** Potok można przełączyć na inne cele, np. lokalizację budynków z SAR po zdarzeniu, binarne zniszczony / niezniszczony albo ewaluację na poziomie obiektu, małym kosztem [WP].

---

## G. Opcje dalszego działania

| Opcja | Koszt | Prawdopodobieństwo sensownego wyniku | Ryzyko | Ocena |
|---|---|---|---|---|
| **1. Kontynuacja bez zmian** (dopracowanie paczki, nowe funkcje, kolejne runy na tym samym protokole) | niski–średni | bardzo niskie: mierzy szum (D3), model bez wartości (D1) | dalsze inwestowanie w nierokujące rozwiązanie | **odrzucić** |
| **2. Minimalne poprawki** (last.pt, raport per zdarzenie, poprawka augmentacji SAR, kilka runów) | ~1–2 dni + 5–10 h GPU | niskie: nie usuwa D3 ani D2, poprawa F1_damaged 0,03 → 0,05 nie zmieni oceny | złudzenie postępu | **niewystarczające samo w sobie** |
| **3. Gruntowna przebudowa ewaluacji i bramki eksperymentalne** (plan H) | ~2–4 dni + 8–12 h GPU | średnie: daje rozstrzygnięcie w obie strony | wynik może oznaczać STOP | **rekomendowana** |
| **4. Zmiana koncepcji** (np. binarna detekcja zniszczonych budynków albo cel czysto badawczy „wartość SAR”) | jak w 3 + redefinicja celu | średnie | mniejsza ambicja | sensowna jako wynik bramek G1/G2 |
| **5. Zakończenie** | 0 | — | utrata taniej możliwości rozstrzygnięcia | **właściwe**, jeśli cel jest operacyjny albo komercyjny |

**Alternatywa prostsza i tańsza:** jeśli celem jest „mieć działający model uszkodzeń z SAR”, użyj oficjalnego kodu i wag BRIGHT/ChangeMamba (Apache-2.0, kod na GitHub). Daje to poziom literatury bez własnej infrastruktury, przy tej samej licencji NC danych [WP]. Własna infrastruktura ma przewagę tylko w uczciwszym protokole OOD, co jest wartością badawczą, a nie użytkową.

---

## H. Plan działań warunkowych

Każdy krok kończy się jedną decyzją. Bez nowych funkcji infrastruktury do czasu przejścia G2.

**G0. Zdefiniuj cel i protokół (0 h GPU, ≤ 1 dzień)**
- **Cel na piśmie:** badanie lub portfolio, czy narzędzie. Jeśli narzędzie, przejdź do I1 i zakończ.
- **Pierwszorzędowa metryka:** zamiast score z F1 harmoniczną:
  - F1 klasy „zniszczony” i F1 binarne „uszkodzony lub zniszczony” vs „nienaruszony” na pikselach budynków;
  - liczone per zdarzenie i uśredniane makro po zdarzeniach;
  - z CI z bootstrapu po scenach.
  - Klasę „uszkodzony” raportować, ale nie używać do decyzji: jej GT w teście pochodzi praktycznie z jednego zdarzenia.
- **Wybór checkpointu:** last.pt, bez selekcji na val. Wymaga to tylko zmiany raportowania.
- **Kryterium G0:** dokument celu i metryki zamrożony przed kolejnymi runami.

**G1. Kontrola „tylko optyka” (~3–4 h GPU, 1 sesja, 2 runy równolegle na 2×T4)**
- Wytrenuj A z wejściem post wyzerowanym w treningu i ewaluacji (ta sama architektura, 25 k it, seedy 0 i 1).
- Porównaj z A_r34 (s0, s1, last.pt) na metrykach G0 dla test i OOD.
- **Decyzja:**
  - (a) A_r34 − optyka-only < 0,02 w binarnym F1 uszkodzeń na OOD **albo** CI różnicy obejmuje 0 na OOD i na teście: SAR nie wnosi wartości w tym modelu. Przejdź do I2.
  - (b) Różnica ≥ 0,02 z CI > 0 na co najmniej jednym splicie: przejdź do G2.

**G2. Kalibracja względem literatury (~4–6 h GPU)**
- Wytrenuj A (1 seed) na **oficjalnym splicie standardowym BRIGHT**, z list w repo autorów.
- Policz oficjalne metryki: mIoU, IoU per klasa, F1_loc, F1_clf.
- **Decyzja:**
  - IoU „uszkodzony” ≥ 0,30 i mIoU ≥ 0,60 (literatura 0,35–0,40 i 0,64–0,68): potok jest sprawny, a niskie liczby wynikają z ostrzejszego splitu. Przejdź do G3.
  - IoU „uszkodzony” < 0,25: potok ma defekt. Najpierw przegląd augmentacji SAR (D8), normalizacji i straty, potem jedno powtórzenie. Jeśli dalej < 0,25, przejdź do I3.

**G3. Jedna, wcześniej zarejestrowana próba poprawy (≤ 10 h GPU, n=3)**
- Jedna zmiana z uzasadnieniem, np.:
  - poprawione fizycznie augmentacje SAR (addytywny gain w dB, speckle w domenie liniowej);
  - albo osobny enkoder SAR lub wymuszenie użycia SAR (dropout modalności optycznej);
  - albo ChangeMamba z oficjalnego kodu bez własnej kompilacji kerneli.
- **Próg ustalony z góry:**
  - makro-F1 binarne uszkodzeń na OOD ≥ obecne + 0,05;
  - CI różnicy > 0;
  - poprawa na ≥ 2 z 3 zdarzeń OOD.
- **Decyzja:** spełnione → raport końcowy (wynik badawczy), potem ewentualnie dalsza praca w nowym planie. Niespełnione → przejdź do I4.

Łącznie: ~17–20 h GPU w najgorszym przypadku, czyli 1 tydzień kwoty Kaggle, i jasna odpowiedź.

---

## I. Kryteria STOP

Zakończ inwestowanie zasobów w ten projekt, jeśli zajdzie **którekolwiek** z poniższych:

- **I1.** Celem jest narzędzie operacyjne albo komercyjne dla nowych zdarzeń. Literatura (zero-shot mIoU < 0,40), licencja NC i obecne F1 „uszkodzony” na OOD (0,03) wykluczają to w realnym horyzoncie.
- **I2.** G1 wykazuje, że model tylko z optyką jest statystycznie nieodróżnialny od modelu z SAR na OOD i na teście. Przesłanka „optyka pre → SAR post” w tej realizacji upada. Dopuszczalny jest PIVOT na zadanie bez SAR albo na inne pytanie, ale nie dalsza praca nad tym modelem.
- **I3.** G2 po jednej rundzie poprawek daje IoU „uszkodzony” < 0,25 na oficjalnym splicie. Potok jest gorszy od publicznego kodu, a taniej jest użyć kodu autorów niż naprawiać własny.
- **I4.** G3 nie osiąga zarejestrowanego progu. Dalsze iteracje to „poprawki bez końca” na słabym sygnale.
- **I5.** Łączny koszt G0–G3 przekracza 25 h GPU albo 2 tygodnie kalendarzowe bez rozstrzygnięcia.

---

## J. Ostateczny werdykt

### **CONTINUE WITH CONDITIONS**

**Uzasadnienie**
- **Za kontynuacją:**
  - problem jest realny i otwarty;
  - dane i potok są poprawne inżynieryjnie i odtwarzalne [P];
  - koszt rozstrzygnięcia jest mały: G1 + G2 to ~8–10 h GPU;
  - uczciwy protokół OOD to rzadka wartość badawcza.
- **Przeciw kontynuacji w obecnej formie:**
  - model nie klasyfikuje uszkodzeń w użyteczny sposób (D1);
  - SAR wnosi niewiele, a na OOD głównie informację zgrubną (D2);
  - protokół ewaluacji nie rozróżnia modeli (D3);
  - brak celu i kryterium sukcesu (D4);
  - nie wiadomo, czy potok w ogóle dorównuje literaturze (D5).
- Werdykt nie jest REBUILD, bo implementacja nie jest wadliwa u podstaw [P]: przebudowy wymaga **protokół ewaluacji i cel**, a nie kod. Nie jest to też jeszcze PIVOT ani STOP, bo brakuje dwóch tanich pomiarów (G1, G2), które rozstrzygają, czy przesłanka projektu się broni.
- **Warunkiem koniecznym jest cel badawczy lub portfolio.** Dla celu operacyjnego albo komercyjnego werdykt brzmi **STOP**.

**Szacowane prawdopodobieństwo, że po G1–G3 decyzją będzie STOP albo PIVOT: ~50–60%** [H, ocena audytora].

**Poziom pewności oceny: średni.**

**Informacje, których brak mógłby zmienić werdykt**
1. Wynik kontroli „tylko optyka” (G1). Jeśli SAR nic nie wnosi, werdykt zmienia się na STOP lub PIVOT.
2. Wynik na oficjalnym splicie BRIGHT (G2). Jeśli potok jest dużo gorszy od literatury, werdykt zmienia się na STOP (albo przejście na kod autorów).
3. Deklaracja celu projektu przez autora. Cel operacyjny oznacza STOP.
4. Skala wartości SAR uint8 w BRIGHT (liniowa czy dB) [N]: wpływa na ocenę D8.
5. Wynik testów CPU [N, poniżej].

---

## Ograniczenia tego audytu

- **Testy jednostkowe nie zostały przeze mnie uruchomione.**
  - VM na komputerze użytkownika nie ma dostępu do sieci.
  - W kontenerze chmurowym instalacja `torch` zawieszała się w obu próbach (download.pytorch.org niedostępny, PyPI bez postępu przez ~8 min).
  - Liczba „376 passed, 1 skipped” pochodzi z raportu poprzedniej sesji [N].
  - Nie wpływa to na werdykt: problemy krytyczne dotyczą metodologii i wyników, nie poprawności kodu.
- **Nie przeliczałem metryk z plików `per_tile.parquet`** (są tylko na Kaggle). Liczby pochodzą z raportów i logów, sprawdzonych krzyżowo między Etapami 4, 5 i 6 (zgodność co do 1e-3) [P].
- **Nie uruchamiałem niczego na GPU** (zgodnie z zakresem).
- **Porównanie z literaturą opiera się na tabelach z arXiv 2501.06019.** Sposób uśredniania F1_clf w BRIGHT nie jest jednoznacznie opisany, więc porównuję głównie IoU klas.

## Premortem (załóżmy, że projekt się nie udał; najbardziej prawdopodobne przyczyny)

1. Klasa „uszkodzony” okazała się niemożliwa do nauczenia z SAR VHR uint8 przy ~5% pikseli budynków i dwóch zdarzeniach z jej istotnym udziałem. Model nauczył się kontekstu optyki pre, a nie zmian.
2. Ewaluacja na 1–2 zdarzeniach zamieniła każdą decyzję w rzut monetą. Iteracje „poprawiały” szum.
3. Infrastruktura pochłonęła czas i uwagę, a najważniejsze pytanie (czy SAR pomaga) zadano dopiero w Etapie 6.
4. Budżet 30 h GPU tygodniowo przy ~13 h na macierz ograniczył liczbę rzetelnych eksperymentów do kilku na miesiąc.
5. Brak celu sprawił, że nie było momentu, w którym wynik mógł zostać uznany za porażkę, więc projekt dryfował.

## Najmocniejsze argumenty

- **Za kontynuacją:** tani, rozstrzygający test (G1 + G2 ≤ 10 h GPU) na gotowej, sprawdzonej infrastrukturze. Pytanie o wartość SAR przy uczciwym splicie jest otwarte i publikowalne nawet z wynikiem negatywnym.
- **Przeciw:** po 6 etapach model nie ma wartości użytkowej. Główna przesłanka jest słabo potwierdzona, a literatura sugeruje twardy sufit OOD. Każda godzina poza G1–G2 to inwestycja bez dowodu sensu.

---

Źródła zewnętrzne:
- [BRIGHT, arXiv 2501.06019 (HTML v3)](https://arxiv.org/html/2501.06019v3)
- [BRIGHT, arXiv PDF v4](https://arxiv.org/pdf/2501.06019v4)
- [BRIGHT, ESSD 17/6217/2025](https://essd.copernicus.org/articles/17/6217/2025/essd-17-6217-2025.html)
