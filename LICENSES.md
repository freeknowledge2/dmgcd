# LICENSES — dmgcd

> **To nie jest porada prawna; wagi trenowane na danych NC traktujemy jako NC.**

Wygenerowane przez `python -m dmgcd.licenses render` z `configs/data_registry.yaml` (sha256 `831d52e20a13882d…`).
Nie edytuj ręcznie — zmień rejestr i wygeneruj ponownie.

## Datasety

| id | licencje | commercial_ok | research_ok | kandydat C | uwagi | dowody |
|---|---|---|---|---|---|---|
| `bright` | CC-BY-SA-4.0 (HF metadata), CC-BY-NC-4.0, CC-BY-4.0 | false | true | — | sprzeczność HF vs README; etykiety = licencja optyki per zdarzenie | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md), [2](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `urbansarfloods` | CC-BY-4.0 (GitHub README) | true | true | tak | HF card bez pola licencji; GT provenance: pending; gt_provenance: pending | [1](https://github.com/jie666-6/UrbanSARFloods/blob/main/README.md) |
| `kurosiwo` | MIT (paper), CC-BY (HF) | unknown | true | — | licencja niejednoznaczna; do potwierdzenia przed torem commercial | [1](https://github.com/Orion-AI-Lab/KuroSiwo) (DO WERYFIKACJI) |
| `xbd` | CC-BY-NC-SA | false | true | — | NC-SA: tylko research | [1](https://xview2.org/dataset) (DO WERYFIKACJI) |
| `levircd` | ACADEMIC (Google Earth imagery) | false | true | — | odrzucony na start: jeden region, zmiana = budowa, brak OOD po zdarzeniach | [1](https://justchenhao.github.io/LEVIR/) (DO WERYFIKACJI) |
| `spacenet8` | CC-NC (wersja do weryfikacji; artykuł CVPRW 2022) | false | true | — | odrzucony na start: słaby OOD; NC wbrew popularnej opinii CC BY-SA | [1](https://spacenet.ai/sn8-challenge/) (DO WERYFIKACJI) |

## Zdarzenia BRIGHT

| id | licencje | commercial_ok | research_ok | kandydat C | uwagi | dowody |
|---|---|---|---|---|---|---|
| `bright:bata-explosion` | CC-BY-NC-4.0 (optyka+etykiety, Maxar), CC-BY-4.0 (SAR) | false | true | — | Maxar Open Data; NC | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md), [2](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `bright:beirut-explosion` | CC-BY-NC-4.0 (optyka+etykiety, Maxar), CC-BY-4.0 (SAR) | false | true | — | Maxar Open Data; NC | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md), [2](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `bright:congo-volcano` | CC-BY-NC-4.0 (optyka+etykiety, Maxar), CC-BY-4.0 (SAR) | false | true | — | Maxar Open Data; NC | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md), [2](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `bright:haiti-earthquake` | CC-BY-NC-4.0 (optyka+etykiety, Maxar), CC-BY-4.0 (SAR) | false | true | — | Maxar Open Data; NC | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md), [2](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `bright:libya-flood` | CC-BY-NC-4.0 (optyka+etykiety, Maxar), CC-BY-4.0 (SAR) | false | true | — | Maxar Open Data; NC | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md), [2](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `bright:marshall-wildfire` | CC-BY-NC-4.0 (optyka+etykiety, Maxar), CC-BY-4.0 (SAR) | false | true | — | Maxar Open Data; NC; ood_test | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md), [2](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `bright:morocco-earthquake` | CC-BY-NC-4.0 (optyka+etykiety, Maxar), CC-BY-4.0 (SAR) | false | true | — | Maxar Open Data; NC | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md), [2](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `bright:noto-earthquake` | CC-BY-NC-4.0 (optyka+etykiety, Maxar), CC-BY-4.0 (SAR) | false | true | — | Maxar Open Data; NC; ood_test | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md), [2](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `bright:turkey-earthquake` | CC-BY-NC-4.0 (optyka+etykiety, Maxar), CC-BY-4.0 (SAR) | false | true | — | Maxar Open Data; NC | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md), [2](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `bright:hawaii-wildfire` | UNKNOWN-NOAA | unknown | true | — | optyka NOAA OCM; licencja DO WERYFIKACJI (HIPOTEZA: domena publiczna US) | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `bright:la_palma-volcano` | CC-BY-4.0 (optyka IGN), CC-BY-4.0 (SAR) | false | true | tak | wymaga pisemnego potwierdzenia autorów (HF metadata CC-BY-SA-4.0) | [1](https://huggingface.co/datasets/Kullervo/BRIGHT/blob/main/README.md) |
| `bright:ukraine-conflict` | CONFLICT: Maxar wg README / Google Earth wg tutorial.md | false | restricted | — | R-ext: domyślnie poza treningiem; tylko ood_ext z flagą allow_restricted_eval | [1](https://github.com/ChenHongruixuan/BRIGHT/blob/master/tutorial.md), [2](https://github.com/ChenHongruixuan/BRIGHT/blob/master/tutorial.md) |
| `bright:mexico-hurricane` | CONFLICT: Maxar wg README / Google Earth wg tutorial.md | false | restricted | — | R-ext: domyślnie poza treningiem; tylko ood_ext z flagą allow_restricted_eval | [1](https://github.com/ChenHongruixuan/BRIGHT/blob/master/tutorial.md), [2](https://github.com/ChenHongruixuan/BRIGHT/blob/master/tutorial.md) |
| `bright:myanmar-hurricane` | CONFLICT: Maxar wg README / Google Earth wg tutorial.md | false | restricted | — | R-ext: domyślnie poza treningiem; tylko ood_ext z flagą allow_restricted_eval | [1](https://github.com/ChenHongruixuan/BRIGHT/blob/master/tutorial.md), [2](https://github.com/ChenHongruixuan/BRIGHT/blob/master/tutorial.md) |

## Wagi

| id | licencje | commercial_ok | research_ok | kandydat C | uwagi | dowody |
|---|---|---|---|---|---|---|
| `timm_imagenet_weights` | PER-MODEL (timm pretrained_cfg.license) | unknown | true | — | ImageNet-1k: warunki ImageNet niejasne dla użycia komercyjnego wag | [1](https://huggingface.co/timm) (DO WERYFIKACJI) |
| `changemamba_vmamba_weights` | UNKNOWN | unknown | true | — | licencja wag VMamba/ChangeMamba do potwierdzenia przez człowieka; license_ids z LICENSE repo kodu | — |
| `bright_official_weights` | UNKNOWN (Zenodo 15349462; id licencji zapisuje bright_reference fetch w weights_source.json) | false | restricted | — | opublikowane wagi modeli bazowych BRIGHT (standard ML, 14 zdarzeń, w tym restricted); tylko ewaluacja E1 (protokół 1.1), wymaga allow_restricted_eval; licencję wag potwierdza człowiek | [1](https://github.com/ChenHongruixuan/BRIGHT/blob/master/README.md) |

- `timm_imagenet_weights` / timm `resnet34`: pretrained_cfg.license = apache-2.0
- `timm_imagenet_weights` / timm `convnext_tiny`: pretrained_cfg.license = apache-2.0

## Kod

| id | licencje | commercial_ok | research_ok | kandydat C | uwagi | dowody |
|---|---|---|---|---|---|---|
| `bright_benchmark_code` | Apache-2.0 | true | true | — | kod benchmarku; nie dotyczy danych | [1](https://github.com/ChenHongruixuan/BRIGHT/blob/master/LICENSE) |
| `changemamba_code` | UNKNOWN | unknown | true | — | license_ids odczytywane z third_party/ChangeMamba/LICENSE; brak pliku -> UNKNOWN | — |

## Grupy

- `bright:@rcore` (11): `bright:bata-explosion`, `bright:beirut-explosion`, `bright:congo-volcano`, `bright:haiti-earthquake`, `bright:hawaii-wildfire`, `bright:la_palma-volcano`, `bright:libya-flood`, `bright:marshall-wildfire`, `bright:morocco-earthquake`, `bright:noto-earthquake`, `bright:turkey-earthquake`
- `bright:@rext` (3): `bright:mexico-hurricane`, `bright:myanmar-hurricane`, `bright:ukraine-conflict`

## Tor research

- dozwolone: `bright`, `bright:bata-explosion`, `bright:beirut-explosion`, `bright:congo-volcano`, `bright:haiti-earthquake`, `bright:libya-flood`, `bright:marshall-wildfire`, `bright:morocco-earthquake`, `bright:noto-earthquake`, `bright:turkey-earthquake`, `bright:hawaii-wildfire`, `bright:la_palma-volcano`, `urbansarfloods`, `kurosiwo`, `xbd`, `levircd`, `spacenet8`, `timm_imagenet_weights`, `changemamba_vmamba_weights`, `bright_benchmark_code`, `changemamba_code`
- restricted (tylko z `allow_restricted_training` / `allow_restricted_eval`, nigdy w paczce): `bright:ukraine-conflict`, `bright:mexico-hurricane`, `bright:myanmar-hurricane`, `bright_official_weights`
- zabronione: —

## Tor commercial

Wymaga `commercial_ok: true` dla każdego źródła i każdego rodzica; `unknown` = zakaz.

- dozwolone: `urbansarfloods`, `bright_benchmark_code`
- blokada pakowania (`gt_provenance: pending`): `urbansarfloods`
- kandydaci (wymagają pisemnego potwierdzenia, obecnie zakaz): `bright:la_palma-volcano`
- unknown (zakaz do wyjaśnienia): `bright:hawaii-wildfire`, `kurosiwo`, `timm_imagenet_weights`, `changemamba_vmamba_weights`, `changemamba_code`
- pozostałe: zakaz (`commercial_ok: false`).
