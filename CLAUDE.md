# Kontrakt projektu dmgcd — obowiązuje w KAŻDYM etapie
## Sprzęt i platformy
- Kaggle: 2×T4 sm_75, 4 CPU, 29 GB RAM, /kaggle/working ≤ 20 GB, sesja ≤ 12 h. Lokalnie: Windows, CPU.
- Kod musi przeżyć ubicie sesji: checkpoint co ≤ 15 min, --time-budget-h (domyślnie 11.25), wznowienie --resume auto.
## Precyzja
- Wyłącznie FP16: torch.autocast(device_type="cuda", dtype=torch.float16) + torch.amp.GradScaler("cuda"); kolejność: scale(loss).backward() → unscale_(opt) → clip_grad_norm_ → step → update.
- Strata, softmax do straty, Dice, metryki kalibracji: FP32 (logits.float()).
- Zakaz bfloat16 w src/ (poza precision.py i env_audit.py — test statyczny). Zakaz autocast bez dtype. Lock: configs/precision.lock.json.
## Kody wyjścia (dmgcd.errors)
0 OK (także status "time_budget_reached" i wynik bramki FAIL) | 1 nieoczekiwany wyjątek | 2 EnvironmentError (brak GPU gdy wymagane, zły lock, zła platforma)
3 DataIntegrityError / DataLeakError | 4 LicenseTrackError | 5 DiskBudgetError | 6 ResumeError / ConfigMismatchError
7 TrainingDivergedError | 8 QualityGateError | 9 RemoteIOError
Każdy CLI: main() opakowane @cli_entry, które mapuje wyjątki na kody, loguje traceback i zapisuje <out>/report.json.
## I/O
- Ścieżki tylko pathlib. Zapisy atomowe: plik .tmp w tym samym katalogu + os.replace; na Windows retry 5× (backoff 0.2 s) przy PermissionError.
- Przed zapisem > 100 MB: require_free_gb. Budżet danych w /kaggle/working ≤ 15 GB.
- Nigdy nie zapisuj pikselowych predykcji całych splitów.
## Dane
- Splity robione PRZED kafelkowaniem, po grupach (zdarzenie, blok przestrzenny) z buforem. ood_test i ood_ext nigdy w treningu ani przy wyborze checkpointu.
- Maska: 0 tło, 1 nienaruszony, 2 uszkodzony, 3 zniszczony, 255 ignoruj. Inne wartości → DataIntegrityError.
## Kontrakt tensorów
- Batch z loadera (CPU): pre uint8 (B,3,512,512) RGB; post uint8 (B,1,512,512); mask int64 (B,512,512).
- Po GpuPairAugment (GPU): pre float32 (B,3,512,512), post float32 (B,1,512,512), znormalizowane, channels_last; mask int64.
- Model: forward(pre, post) → {"loc": (B,1,H,W), "dmg": (B,3,H,W)} (logity; pod autocast dtype float16).
## Licencje
- Każdy config treningu ma track: research|commercial i sources: [...]. dmgcd.licenses.validate_track() przed startem.
- commercial wymaga commercial_ok: true dla KAŻDEGO źródła i rodzica; unknown/brak/restricted → kod 4.
- Źródła research_ok: restricted wymagają jawnej flagi allow_restricted_training / allow_restricted_eval.
- Każdy run zapisuje provenance.json (źródła, rodzice, commercial_ok = AND rodziców).
## Windows
- Brak fork-only API; DataLoader z num_workers>0 tylko z dataset picklable i otwieraniem plików leniwie w workerze; guard if __name__ == "__main__".
- Sygnały: SIGINT zawsze, SIGTERM i SIGBREAK jeśli istnieją (hasattr). os.sched_getaffinity i /proc tylko pod guardem.
- Testy CPU nie wymagają sieci (marker network dla tych, które wymagają).
## Jakość
- Type hints, docstringi, brak placeholderów i TODO, wyjątki z kontekstem (ścieżka, wartość, oczekiwanie).
## Program badawczy (od 2026-12-01)
- Obowiązuje RESEARCH_PROTOCOL.md: cel naukowy, metryki pierwszorzędowe (makro po zdarzeniach, last.pt), bramki G0–G3 z progami zarejestrowanymi z góry i kryteriami STOP.
- Do przejścia G0–G2 zakaz nowych funkcji infrastruktury, pakowania, kodeków, torów licencyjnych, demo i orkiestracji. Tor komercyjny (C-commercial, UrbanSARFloods) jest nieaktywny.
- Nie zmieniaj configs/train_A.yaml, train_A_noshift.yaml ani train_B_*.yaml (config_hash istniejących runów pilnuje tests/test_research_configs.py).
## Podpisy AI
- Nie dodawaj „Generated with/by Claude Code”, „Co-Authored-By: Claude” ani linków do sesji i wątków claude.ai w commitach, opisach PR i issue, komentarzach i plikach.
