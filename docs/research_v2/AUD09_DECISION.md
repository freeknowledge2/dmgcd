# AUD-09 przed X00: czego brakuje i jaką decyzję podejmujesz

Data: 2026-12-30. Status: AUD-09 **CONDITIONAL / OPEN** (Twoja decyzja z 2026-12-17, punkt 2). X00 jest zablokowane do wyjaśnienia praw do danych (punkt 7).

## 1. Stan na dziś

| Zdarzenie | Optyka: źródło | Licencja optyki | Etykiety | Czego brakuje |
|---|---|---|---|---|
| Hawaii (Maui 2023) | NOAA OCM; README i Tabela 2 artykułu BRIGHT są zgodne | brak podanej licencji (rejestr: UNKNOWN-NOAA) | „ta sama licencja co optyka” | jawna licencja albo zgoda na użycie zdjęć NOAA (zwykle domena publiczna jako praca rządu USA, ale nie potwierdziłem tego dla tych plików) |
| Marshall (Boulder 2021) | **sprzeczność:** README mówi Maxar, Tabela 2 mówi NAIP | Maxar CC BY-NC 4.0 albo NAIP domena publiczna | dziedziczą licencję optyki | które źródło jest prawdziwe |
| Noto (2024) | **sprzeczność:** README mówi Maxar, Tabela 2 mówi GSI | Maxar CC BY-NC 4.0 albo GSI PDL 1.0 z wyjątkami | dziedziczą licencję optyki | które źródło jest prawdziwe i czy wyjątki GSI obejmują te zdjęcia |

Rejestr w repo (`configs/data_registry.yaml`) podaje dla Marshall i Noto „CC-BY-NC-4.0 (Maxar)”, a runbook podaje UNKNOWN. Rejestr przyjmuje wersję z README i pomija sprzeczność z Tabelą 2. Niczego nie poprawiam, bo to wynik do Twojej decyzji.

**Co jest pewne:** każdy możliwy wariant licencji (Maxar CC BY-NC, NAIP lub NOAA w domenie publicznej, GSI PDL 1.0) pozwala na prywatne, niekomercyjne użycie badawcze z atrybucją. Niepewne jest tylko to, czy wyjątki GSI dotyczą tych plików, i co wolno przy publikacji.

## 2. Co mogę sprawdzić bez Ciebie, a co wymaga Twojej zgody

- **Bez zgody:** nic więcej. Strony HF, NOAA, NAIP i GSI są zablokowane w moim środowisku, a dane leżą tylko w prywatnym wyniku K01 na Kaggle.
- **Za Twoją zgodą (prywatny notebook CPU na Kaggle, 0 USD, kilka minut):** odczyt samych metadanych GeoTIFF obrazów „przed” z Hawaii, Marshall i Noto, po kilka plików na zdarzenie. Odczytałbym układ współrzędnych (EPSG), rozmiar piksela i tagi TIFF (oprogramowanie, opis, metadane GDAL). Bez masek i bez statystyk etykiet. To mocna wskazówka co do źródła:
  - NAIP ma zwykle NAD83 / UTM (EPSG 269xx) i piksel 0,6 m;
  - GSI ma układ JGD2011 i piksel ok. 0,2 m;
  - Maxar Open Data ma WGS84 / UTM (EPSG 326xx) i piksel ok. 0,3–0,5 m.

  To wciąż tylko wskazówka, bo BRIGHT mógł przeprojektować obrazy.
- **Tylko Ty:** zapytanie autorów BRIGHT (kontakt z artykułu w ESSD) o źródło optyki Marshall i Noto oraz licencję etykiet.

## 3. Decyzja przed X00 (do wyboru)

1. **Uznać podstawę badawczą za wystarczającą do prywatnego treningu.** AUD-09 zostaje zamknięte dla toru research: trening, prywatne wyniki, bez publikacji danych. Dla publikacji wyników i użycia komercyjnego Hawaii, Marshall i Noto zostają UNKNOWN. Wymagana atrybucja: BRIGHT oraz NOAA OCM, USDA NAIP lub GSI, Maxar, Capella i Umbra. To moja rekomendacja: każdy wariant licencji na to pozwala.
2. **Najpierw odczytać metadane (punkt 2)**, potem wybrać 1 albo 3. Opóźnienie: jeden krótki przebieg na Kaggle.
3. **Czekać na odpowiedź autorów BRIGHT** przed X00. Termin jest nieznany.

Wykluczenie zdarzeń nie wchodzi w grę: bez któregokolwiek z tych trzech reguła foldów nie ma żadnego poprawnego podziału (ESTIMATED), a reguły nie zmieniamy.

## 4. Decyzja (2026-12-30, 21:21 czasu polskiego)

Antek odpowiedział „ta” na pytanie, czy podstawa licencyjna wystarcza do prywatnego, niekomercyjnego treningu bez publikowania danych. Odczytano to jako wybór wariantu 1. AUD-09 jest zamknięte **dla toru research: prywatny trening i prywatne wyniki**. Dla publikacji wyników i użycia komercyjnego Hawaii, Marshall i Noto zostają UNKNOWN. Zapis w repo zostanie dodany dopiero po zatwierdzeniu prerejestracji, żeby nie zmieniać commitu d2c9b44.
