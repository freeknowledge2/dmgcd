# Uruchomienie etapów Kaggle DMGCD 2.0 (K00 → K01 → K02 → K03 → X00) z Windows PowerShell

Instrukcję sprawdzono z dokumentacją oficjalnego repozytorium Kaggle CLI (`github.com/Kaggle/kaggle-api`, commit `f411c226`, 2026-12-15, wydanie 2.2.5): `docs/README.md`, `docs/kernels.md`, `docs/kernels_metadata.md`, `docs/datasets.md`, polecenie `kaggle quota`. Strona kaggle.com/docs renderuje się w JavaScript i nie dało się jej odczytać automatycznie. Dwie rzeczy są więc **niezweryfikowane**: rzeczywisty mnożnik naliczania kwoty dla „GPU T4 ×2” oraz to, czy `-t` liczy się od startu kontenera. Skrypt przyjmuje najgorszy przypadek (×2), a X00 mierzy rzeczywistość poleceniem `kaggle quota` przed i po sesji.

## 0. Zasady

- Każdy etap to prywatny notebook. Kolejny etap wypycha się dopiero po pobraniu `stage_report.json` poprzedniego z werdyktem **PASS**. Skrypt `kaggle_v2.ps1 -Action Push` sam to sprawdza (gate), a notebook sprawdza to drugi raz po stronie Kaggle (wejścia `kernel_sources`).
- Token Kaggle nigdy nie trafia do `C:\dev\dmgcd`, gita, notebooków, logów ani raportów. Skrypt go nie czyta i nie wypisuje. Przed wysłaniem kodu i po pobraniu wyników skanuje pliki w poszukiwaniu plików poświadczeń i ciągów przypominających tokeny.
- K00–K03 działają bez akceleratora (CPU). Pobieranie i przygotowanie danych nigdy nie uruchamia GPU.
- Do `C:\dev\_kaggle_stage\dmgcd_v2` trafiają tylko lekkie artefakty (raporty, logi, manifest, listy foldów, JSON-y benchmarku). Obrazy, wagi i checkpointy zostają w prywatnych wynikach notebooków.
- Statystyki etykiet foldu B (`sealed/fold_B_stats.json`) nie są pobierane.

## 1. Instalacja Kaggle CLI (jednorazowo)

```powershell
py -3 --version                      # wymagany Python 3.11+ (wymóg Kaggle CLI 2.2.x)
py -3 -m pip install --user pipx
py -3 -m pipx ensurepath             # potem otwórz nowe okno PowerShell
pipx install kaggle                  # albo: pipx upgrade kaggle
kaggle --version                     # oczekiwane: Kaggle CLI 2.2.5 lub nowsze
```

Alternatywa bez pipx: `py -3 -m pip install --user --upgrade kaggle`. Polecenie `kaggle` leży wtedy w `%APPDATA%\Python\Python3xx\Scripts`, który musi być w PATH. Wersja ≥ 2.2.5 jest ważna, bo wymaga certyfikatów bez skompromitowanych CA (changelog 2.2.5).

## 2. Uwierzytelnienie lokalne (bez zapisu w repo)

Wybierz jedną opcję:

```powershell
# A. OAuth w przeglądarce (zalecane; poświadczenia w %USERPROFILE%\.kaggle, poza repo)
kaggle auth login

# B. Tylko na czas bieżącego okna PowerShell (nic nie zostaje na dysku ani w historii)
$sec = Read-Host -AsSecureString "Kaggle API token"
$env:KAGGLE_API_TOKEN = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
Remove-Variable sec
```

Token generuje się na kaggle.com → Settings → API → „Generate New Token”. Opcja z plikiem `%USERPROFILE%\.kaggle\access_token` też działa i również leży poza repo.

## 3. Przygotowanie (każdorazowo po zmianie kodu)

```powershell
cd C:\dev\dmgcd
git checkout research/dmgcd-v2-phase02        # albo commit przekazany w raporcie
$O = '<twoja-nazwa-uzytkownika-kaggle>'
.\tools\kaggle\v2\kaggle_v2.ps1 -Action Check      -Owner $O   # wersja CLI, autoryzacja, kwota GPU, brak sekretów w repo
.\tools\kaggle\v2\kaggle_v2.ps1 -Action UploadCode -Owner $O   # git archive HEAD -> prywatny dataset $O/dmgcd-code (nowa wersja)
.\tools\kaggle\v2\kaggle_v2.ps1 -Action Generate   -Owner $O   # 5 notebooków + kernel-metadata.json w C:\dev\_kaggle_stage\dmgcd_v2\kernels
```

Po zmianie kodu (np. po zatwierdzeniu prerejestracji) zawsze ponownie wykonaj `UploadCode`. Notebook używa najnowszej wersji datasetu `dmgcd-code`.

## 4. Etapy

Dla każdego etapu kolejność jest ta sama: Push → Wait (albo Status) → Fetch → przeczytaj werdykt.

```powershell
foreach ($s in 'K00','K01') {   # przykład; każdy etap uruchamiaj świadomie, po przeczytaniu poprzedniego raportu
  .\tools\kaggle\v2\kaggle_v2.ps1 -Action Push  -Stage $s -Owner $O
  .\tools\kaggle\v2\kaggle_v2.ps1 -Action Wait  -Stage $s -Owner $O
  .\tools\kaggle\v2\kaggle_v2.ps1 -Action Fetch -Stage $s -Owner $O
}
```

| Etap | Akcelerator / Internet | Wejścia | Co robi | Czas (ESTIMATED) |
|---|---|---|---|---|
| K00 | brak / tak | dmgcd-code | wersje, dysk, RAM, dostęp do HF @46f202d9 i do wag, szybkie testy CPU | 10–20 min |
| K01 | brak / tak | + K00 | plan z katalogów archiwów; ekstrakcja tylko R-core (oryginalne GeoTIFF 1024); walidacja; DATASET_MANIFEST.json | 1–3 h |
| K02 | brak / nie | + K00, K01 | **wymaga zatwierdzonej prerejestracji**; jedno losowanie foldów; dataset_lock.json | 5–15 min |
| K03 | brak / tak | + K00–K02 | pobranie wag M1/M2; testy v2; smoke każdego modelu na prawdziwych danych z przerwaniem i wznowieniem; odmowy foldu B | 30–60 min |
| X00 | GPU T4 ×2 / nie | + K00–K03 | walidacja GPU i benchmark (raport GPU_X00_BENCHMARK_REPORT.md) | ≤ 1 h ściany = ≤ 2 h kwoty przy ×2 |

### Przed K02: zatwierdzenie A1–A3 i reguły foldów

Najpierw przeczytaj `docs\research_v2\PROTOCOL_AMENDMENTS_A1_A3.md` i `configs\v2\fold_assignment_prereg.json`. Potem:

```powershell
py -3 tools\research_v2\approve_prereg.py --approver "<Twoje imię>"
git add configs/v2/fold_assignment_prereg.json; git commit -m "Owner approval of fold pre-registration and A1-A3"
.\tools\kaggle\v2\kaggle_v2.ps1 -Action UploadCode -Owner $O
```

Bez tego kroku K02 kończy się werdyktem BLOCKED i niczego nie losuje. Każda zmiana reguły, seeda, `folds_v2.py` albo dokumentu A1–A3 po zatwierdzeniu znów blokuje losowanie.

### X00: twardy limit kwoty

```powershell
.\tools\kaggle\v2\kaggle_v2.ps1 -Action Push     -Stage X00 -Owner $O   # sprawdza: gate K00-K03 PASS, pozostała kwota >= 2 h; zapisuje quota_before.json
.\tools\kaggle\v2\kaggle_v2.ps1 -Action Wait     -Stage X00 -Owner $O
.\tools\kaggle\v2\kaggle_v2.ps1 -Action Fetch    -Stage X00 -Owner $O
.\tools\kaggle\v2\kaggle_v2.ps1 -Action X00Quota -Owner $O              # quota_after.json, zużycie i szacunek mnożnika
```

- `Push` dla X00 wywołuje `kaggle kernels push -p ... -t 3600 --accelerator NvidiaTeslaT4`, czyli 2,0 h kwoty / ×2 = 3600 s ściany. Kaggle zatrzymuje sesję po tym czasie po swojej stronie.
- Skrypt X00 ma własny termin wewnętrzny: 3600 s − 300 s na start − 240 s na raport. Pomija kroki, które by się nie zmieściły, więc raport zawsze powstaje.
- Jeśli `X00Quota` pokaże mnożnik ok. 1,0, kolejne sesje GPU można planować z `-BillingMultiplier 1.0`. X00 nie powtarza się automatycznie: decyzję podejmuje właściciel.
- Nieudana sesja X00 też zużywa kwotę z budżetu 2 h. Przed ponownym uruchomieniem sprawdź `-Action Quota`.

## 5. Po X00 (nie startuje automatycznie)

X01–X05 wymagają Twojego zatwierdzenia raportu X00. Po zatwierdzeniu konfiguracje zamraża:

```powershell
py -3 tools\research_v2\plan_steps_v2.py --x00-report C:\dev\_kaggle_stage\dmgcd_v2\reports\X00\x00\stage_report.json `
  --x00-summary C:\dev\_kaggle_stage\dmgcd_v2\reports\X00\x00\x00_summary.json `
  --weights-json C:\dev\_kaggle_stage\dmgcd_v2\reports\K03\k03\weights\weights_fetch.json `
  --quota-per-run-h 3.5 --billing-mult <zmierzony> --x00-approved-by "<Twoje imię>"
```

## 6. Ponowne użycie danych między sesjami (bez publikacji)

- Dane R-core (ok. 8–11 GB, ESTIMATED; dokładną wartość podaje `plan.json` w K01) leżą w wyniku **prywatnego** notebooka `dmgcd-v2-k01-data`.
- Kolejne notebooki dostają go jako wejście (`kernel_sources`), bez ponownego pobierania z HF. Wynik notebooka trwa, dopóki istnieje wersja notebooka, i liczy się do limitu 20 GB `/kaggle/working`.
- **Nie zmieniaj notebooka K01 na publiczny.** Upublicznienie notebooka upublicznia jego wynik, czyli obrazy BRIGHT na CC BY-NC 4.0 (Maxar) oraz zdarzenia z licencją UNKNOWN (hawaii, marshall, noto). Skrypt odmawia push notebooka z `is_private` innym niż `true`.
- Ewentualny prywatny Kaggle Dataset z wyniku K01 to osobna decyzja właściciela; nic go nie tworzy automatycznie.

## 7. Awaryjnie: interfejs WWW (tylko właściciel)

Notebooki z `C:\dev\_kaggle_stage\dmgcd_v2\kernels\<etap>\*.ipynb` działają też po imporcie przez interfejs Kaggle:

- New Notebook → File → Import;
- ustaw Accelerator i Internet jak w tabeli;
- Add Input: dataset `dmgcd-code` i wyniki notebooków poprzednich etapów;
- Save Version → Save & Run All.

Kod komórek pozostaje bez zmian. Limitu `-t` nie da się wtedy ustawić; X00 polega tylko na wewnętrznym terminie skryptu. Dlatego X00 uruchamiaj przez CLI.

## 8. Diagnostyka

- `-Action Status` / `kaggle kernels status <owner>/<slug>`: stan sesji.
- `kaggle kernels logs <owner>/<slug>`: log sesji. `Fetch` zapisuje go jako `kaggle_kernel_log.txt`.
- W wyniku etapu: `stage_log.txt` (pełny log), `logs/<krok>.txt` (wyjście każdego polecenia), `stage_report.json` (kontrole z dowodami).
- BLOCKED oznacza niespełniony warunek wstępny (brak PASS poprzednika, brak zatwierdzenia, GPU w etapie CPU). FAIL oznacza nieudaną wymaganą kontrolę. W obu przypadkach nie wypychaj następnego etapu; przekaż raport do analizy.
