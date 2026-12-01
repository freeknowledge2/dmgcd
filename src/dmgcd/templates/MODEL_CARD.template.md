# Karta modelu: $package_name

> Wygenerowano automatycznie przez `dmgcd.model_card` ($created) wyłącznie z plików JSON/CSV paczki. Nie edytuj ręcznie.

## Model

- Architektura: **$model_name** (run `$run_name`, seed $seed, checkpoint `best.pt` wybrany na val_iid).
- Zadanie: segmentacja uszkodzeń budynków z pary optyka sprzed zdarzenia (RGB) → SAR po zdarzeniu (1 kanał);
  klasy: 0 tło, 1 nienaruszony, 2 uszkodzony, 3 zniszczony; 255 = brak danych.
- Decyzja wyboru modelu (Etap 4): $decision_summary
- Tor licencyjny: **$track_tag**.

## Zamierzone użycie

Badania naukowe oraz wsparcie analityka przy szybkiej ocenie szkód po katastrofie. Każda decyzja operacyjna wymaga
weryfikacji przez człowieka; wynik modelu jest wskazówką do przeglądu, nie rozstrzygnięciem.

## Poza zakresem

- Autonomiczne decyzje (bez weryfikacji człowieka) o pomocy, odszkodowaniach, ewakuacji itp.
- Użycie komercyjne przy tagu R (`R-noncommercial`): wagi dziedziczą licencje NC danych treningowych.
- Sensory i rozdzielczości spoza zakresu treningowego (patrz Ograniczenia: zakres GSD).
- Wskazywanie celów (targeting) i jakiekolwiek zastosowania militarne.

## Dane

- Zbiór: BRIGHT (optyka pre: Maxar Open Data / IGN / NOAA wg zdarzenia; SAR post: Capella Space i Umbra).
- Zdarzenia treningowe (train): $data_train_events
- Zdarzenia IID (val_iid / test_iid, rozłączne przestrzennie z train): $data_iid_events
- Zdarzenia OOD (ood_test, nigdy w treningu ani przy wyborze checkpointu): $data_ood_events
- ood_ext (restricted, poza treningiem): $data_ood_ext
- Wykluczenia (excluded.csv): $excluded_summary

## Ewaluacja

Średnia ± SD po seedach modelu (ddof=1). „Komponent” = spójny region maski, w którym sąsiednie budynki się zlewają;
**komponent ≠ budynek**.

$eval_iid_ood

### OOD per zdarzenie (run $run_name, 95% CI z bootstrapu po scenach raw_id)

$eval_ood_events

### Tolerancja granic i metryki komponentowe

$eval_relaxed_component

### Kalibracja (temperatura dopasowana na val_iid)

$eval_calibration

### Odporność (stress, ta sama podpróbka i ten sam szum dla wszystkich runów)

$eval_stress

TTA (flipy, rot180) nie jest zalecane: SAR nie jest symetryczny względem odbić (kierunek obserwacji, layover, cień),
a w Etapie 5 TTA obniżało score.

## Ograniczenia (generowane automatycznie)

$limitations

## Licencje

> To nie jest porada prawna; wagi trenowane na danych NC traktujemy jako NC.

Tor paczki: **$track_tag**. Wagi dziedziczą licencje NC danych treningowych.

$licenses_table

## Reprodukowalność

- config_hash: `$config_hash`
- commit kodu: `$code_commit`
- sha256 splitów (`splits_bright.yaml`): `$splits_sha256`
- sha256 manifestu kafli (`manifest_tiles.parquet`): `$manifest_sha256`
- Precyzja: $precision
- Sprzęt: $hardware
