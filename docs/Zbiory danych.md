---
tags: [dane, zbiory]
aliases: [Zbiory, Cytowania zbiorów, Licencje zbiorów]
---

# Zbiory danych

Benchmark liczy się na zbiorach syntetycznych ([[generate_datasets]], `data/generated/`)
i rzeczywistych z repozytorium UCI ([[data_download_real]], `data/real_data/`). Format plików:
[[Formaty danych]]. Każdy plik ma wiersz w manifeście (`data/generated/manifest.csv`,
`data/real_data/manifest.csv`) z pochodzeniem, ziarnem, rozmiarem i, dla zbiorów
rzeczywistych, wprowadzonymi zmianami; kolumna `path` odpowiada `dataset_path` w pliku
wyników.

Zbiorów jest dużo i są od siebie niezależne, bo porównanie metod na wielu zbiorach (testy
statystyczne) traktuje zbiór jako jednostkę obserwacji: dwa zbiory, które dzielą większość
wierszy, liczą się jak jeden.

## Zbiory rzeczywiste

### Kryteria doboru

- **Licencja CC BY 4.0**, sprawdzona na stronie każdego zbioru w UCI. Pozwala kopiować
  i zmieniać dane pod warunkiem podania autorów, źródła, licencji i wprowadzonych zmian,
  stąd tabele niżej i kolumna `changes` manifestu.
- **Co najmniej 10 000 wierszy**, żeby zbiory testowe walidacji krzyżowej miały tysiące
  próbek, a zgodność z pełnym lasem była mierzona dokładnie.
- **Braki tylko w kolumnach kategorycznych.** [[data#load_dataset]] daje brakowi
  w kolumnie kategorycznej kod −1, a wiersz z brakiem w cesze liczbowej albo w celu jest
  usuwany. Zbiór z wieloma brakami liczbowymi straciłby przez to dużą i niejednorodną część
  danych, więc odpada.
- **Do 100 000 wierszy**: większe zbiory są przycinane losowo (w klasyfikacji warstwowo,
  proporcje klas zachowane), ziarno `seed` z configu, żeby czas benchmarku był rozsądny.
- **Klasy z co najmniej 100 wierszami**: mniejsze są usuwane, bo w zbiorze testowym
  zostałoby ich po kilka i metryki na klasę (`agree_*_minclass`) byłyby szumem.
- Po ok. 10 zbiorów na zadanie, z różnych dziedzin.

### Przygotowanie

Wszystkie zbiory przechodzą przez to samo [[data_download_real#prepare]]: usunięcie
kolumn z `drop`, `bool` → `int`, normalizacja etykiet (białe znaki, końcowa kropka),
usunięcie wierszy z brakami w cechach liczbowych lub w celu, usunięcie klas < 100 wierszy,
kodowanie klas jako `0..l−1` w porządku rosnącym etykiet (mapowanie: kolumna `label_map`
manifestu), przycięcie do 100 000 wierszy, ewentualne przekształcenie celu. Każdy plik ma
cechy przemianowane na `f0, f1, …` i cel w kolumnie `target`. Zmiany specyficzne dla zbioru
są w kolumnie „Zmiany” tabel niżej i w `changes` manifestu.

### Tabele

Wszystkie zbiory: UCI Machine Learning Repository, licencja
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cytowanie w formie podawanej
przez UCI; gdy UCI nie podaje autorów, cytowanie zaczyna się od tytułu. „Wiersze” to liczba
w pliku źródłowym → liczba w pliku `.parquet`.

#### Binarne (`real_data/binary`)

| Plik | Cytowanie | Wiersze | Cechy | Zmiany |
|---|---|---|---|---|
| `adult` | Becker, B., Kohavi, R. (1996). *Adult* [zbiór danych]. https://doi.org/10.24432/C5XW20 | 48 842 → 48 842 | 14 | „?” jako brak; etykiety bez końcowej kropki (`>50K.` → `>50K`) |
| `bank_marketing` | Moro, S., Rita, P., Cortez, P. (2014). *Bank Marketing* [zbiór danych]. https://doi.org/10.24432/C5K306 | 45 211 → 45 211 | 15 | usunięte `duration` (czas rozmowy, znany dopiero po niej: wyciek celu) |
| `magic` | Bock, R. (2004). *MAGIC Gamma Telescope* [zbiór danych]. https://doi.org/10.24432/C52C8B | 19 020 → 19 020 | 10 | — |
| `credit_default` | Yeh, I.-C. (2009). *Default of Credit Card Clients* [zbiór danych]. https://doi.org/10.24432/C55S3H | 30 000 → 30 000 | 23 | usunięte `ID` |
| `miniboone` | Roe, B. (2005). *MiniBooNE particle identification* [zbiór danych]. https://doi.org/10.24432/C5QC87 | 130 064 → 100 000 | 50 | klasa z pozycji wiersza (1 = sygnał, 0 = tło); usunięte 468 wierszy z −999 we wszystkich cechach (brak pomiaru); przycięte warstwowo |
| `susy` | Whiteson, D. (2014). *SUSY* [zbiór danych]. https://doi.org/10.24432/C54606 | 5 000 000 → 100 000 | 18 | przycięte warstwowo |
| `eeg_eye_state` | Roesler, O. (2013). *EEG Eye State* [zbiór danych]. https://doi.org/10.24432/C57G7J | 14 980 → 14 980 | 14 | — |
| `occupancy` | Candanedo, L. (2016). *Occupancy Detection* [zbiór danych]. https://doi.org/10.24432/C5X01N | 20 560 → 20 560 | 5 | złączone trzy pliki (trening, test, test 2) bez powtórzonych nagłówków; usunięte `id`, `date` |
| `online_shoppers` | Sakar, C., Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [zbiór danych]. https://doi.org/10.24432/C5F88Q | 12 330 → 12 330 | 17 | `Weekend`, `Revenue`: bool → int |
| `phishing` | Mohammad, R., McCluskey, L. (2012). *Phishing Websites* [zbiór danych]. https://doi.org/10.24432/C51W2X | 11 055 → 11 055 | 30 | — |
| `census_kdd` | *Census-Income (KDD)* (2000) [zbiór danych]. https://doi.org/10.24432/C5N30T | 199 523 → 100 000 | 40 | tylko część treningowa (tyle zawiera `data.csv`); usunięta waga próby `MARSUPWRT`; etykiety bez spacji i kropki; przycięte warstwowo |

#### Wieloklasowe (`real_data/multiclass`)

| Plik | Cytowanie | Wiersze | Cechy | Klasy | Zmiany |
|---|---|---|---|---|---|
| `shuttle` | *Statlog (Shuttle)* (b.d.) [zbiór danych]. https://doi.org/10.24432/C5WS31 | 58 000 → 57 927 | 9 | 4 | pominięty nagłówek `data.csv` (8 nazw przy 10 polach); usunięte klasy 2 (50 wierszy), 6 (10), 7 (13) |
| `covertype` | Blackard, J. (1998). *Covertype* [zbiór danych]. https://doi.org/10.24432/C50K5N | 581 012 → 100 000 | 54 | 7 | przycięte warstwowo |
| `letter` | Slate, D. (1991). *Letter Recognition* [zbiór danych]. https://doi.org/10.24432/C5ZP40 | 20 000 → 20 000 | 16 | 26 | — |
| `pendigits` | Alpaydin, E., Alimoglu, F. (1996). *Pen-Based Recognition of Handwritten Digits* [zbiór danych]. https://doi.org/10.24432/C5MG6K | 10 992 → 10 992 | 16 | 10 | — |
| `dry_bean` | *Dry Bean* (2020) [zbiór danych]. https://doi.org/10.24432/C50S4B | 13 611 → 13 611 | 16 | 7 | — |
| `sensorless_drive` | Bator, M. (2013). *Dataset for Sensorless Drive Diagnosis* [zbiór danych]. https://doi.org/10.24432/C5VP5F | 58 509 → 58 509 | 48 | 11 | — |
| `connect4` | Tromp, J. (1995). *Connect-4* [zbiór danych]. https://doi.org/10.24432/C59P43 | 67 557 → 67 557 | 42 | 3 | — |
| `avila` | Stefano, C., Fontanella, F., Maniaci, M., Freca, A. (2018). *Avila* [zbiór danych]. https://doi.org/10.24432/C5K02X | 20 867 → 20 768 | 10 | 10 | złączone `avila-tr` i `avila-ts`; usunięte klasy B (10 wierszy), W (89) |

#### Regresja (`real_data/regression`)

| Plik | Cytowanie | Wiersze | Cechy | Zmiany |
|---|---|---|---|---|
| `gas_turbine` | *Gas Turbine CO and NOx Emission Data Set* (2019) [zbiór danych]. https://doi.org/10.24432/C5WC95 | 36 733 → 36 733 | 9 | cel `NOX`; `year` i drugi cel `CO` jako kolumny dodatkowe (nie cechy) |
| `bike_sharing` | Fanaee-T, H. (2013). *Bike Sharing* [zbiór danych]. https://doi.org/10.24432/C5W894 | 17 379 → 17 379 | 12 | plik godzinowy; usunięte `instant`, `dteday`, `casual`, `registered` (`casual + registered = cnt`) |
| `superconductivity` | Hamidieh, K. (2018). *Superconductivty Data* [zbiór danych]. https://doi.org/10.24432/C53P47 | 21 263 → 21 263 | 81 | cel `critical_temp` |
| `protein` | Rana, P. (2013). *Physicochemical Properties of Protein Tertiary Structure* [zbiór danych]. https://doi.org/10.24432/C5QW3H | 45 730 → 45 730 | 9 | cel `RMSD` |
| `online_news` | Fernandes, K., Vinagre, P., Cortez, P., Sernadela, P. (2015). *Online News Popularity* [zbiór danych]. https://doi.org/10.24432/C5NS3V | 39 644 → 39 644 | 58 | usunięte `url`, `timedelta`; cel `log1p(shares)` |
| `appliances_energy` | Candanedo, L. (2017). *Appliances Energy Prediction* [zbiór danych]. https://doi.org/10.24432/C5VC8G | 19 735 → 19 735 | 27 | usunięte `date` |
| `beijing_pm25` | Chen, S. (2015). *Beijing PM2.5* [zbiór danych]. https://doi.org/10.24432/C5JS49 | 43 824 → 41 757 | 11 | usunięte `No` i 2 067 wierszy bez `pm2.5` (cel) |
| `year_msd` | Bertin-Mahieux, T. (2011). *Year Prediction MSD* [zbiór danych]. https://doi.org/10.24432/C50K61 | 515 345 → 100 000 | 90 | cel: rok (kolumna 0); przycięte losowo |
| `ct_slices` | Graf, F., Kriegel, H.-P., Schubert, M., Poelsterl, S., Cavallaro, A. (2011). *Relative location of CT slices on axial axis* [zbiór danych]. https://doi.org/10.24432/C5CP6G | 53 500 → 53 500 | 384 | usunięte `patientId`; cel `reference` |
| `sgemm` | Paredes, E., Ballester-Ripoll, R. (2017). *SGEMM GPU kernel performance* [zbiór danych]. https://doi.org/10.24432/C5MK70 | 241 600 → 100 000 | 14 | cel `log` ze średniej `Run1..Run4 (ms)`, same pomiary usunięte; przycięte losowo |

„Przycięte warstwowo / losowo” to przycięcie do 100 000 wierszy z ziarnem `seed` z configu
(w manifeście: kolumna `seed`). Kodowanie klas `0..l−1` i nazwy cech `f0, f1, …` dotyczą
wszystkich zbiorów i nie są powtarzane w tabelach. Zbiory `adult`, `bank_marketing`
i `census_kdd` mają braki w kolumnach kategorycznych (kod −1), pozostałe nie mają braków.

### Odrzucone kandydaty

| Zbiór (UCI id) | Powód |
|---|---|
| CDC Diabetes Health Indicators (891) | licencja inna niż CC BY 4.0 |
| APS Failure at Scania Trucks (421) | braki w cechach liczbowych |
| Polish Companies Bankruptcy (365) | braki w cechach liczbowych |
| HIGGS (280) | ta sama dziedzina (fizyka cząstek, symulacje sygnał / tło) i ten sam autor co SUSY; 2,6 GB |
| Combined Cycle Power Plant (294) | < 10 000 wierszy |
| Wine Quality (186) | < 10 000 wierszy |
| Statlog (Landsat Satellite) (146) | < 10 000 wierszy |
| Spambase (94) | < 10 000 wierszy |
| Skin Segmentation (229) | trywialny: las klasyfikuje prawie bezbłędnie, więc wszystkie metody zgadzają się z nim od pierwszych drzew |
| Poker Hand (158) | prawie puste klasy (najrzadsze układy, np. poker królewski) |
| Nursery (76) | prawie puste klasy (klasa `recommend` ma 2 wiersze) |
| Metro Interstate Traffic Volume (492) | sensowne cechy trzeba dopiero zbudować ze znacznika czasu |

## Zbiory syntetyczne

[[generate_datasets]]: generatory scikit-learn, każdy zbiór z własnym ziarnem
`dataset_seed(name)` = `SeedSequence([seed, crc32(name)])`. Dzięki temu zbiory o tych samych
parametrach nie dzielą wierszy (wcześniej wspólne `random_state` sprawiało, że
`noisy_labels` i `outliers` miały 19 600 wspólnych wierszy z 20 000), a dodanie zbioru nie
zmienia pozostałych. Ziarna w tabeli są dla `seed = 1` (`config.toml`); pełne argumenty
generatorów: kolumna `params` manifestu i [[generate_datasets#Definicje zbiorów (stałe modułu)]].

Folder `sanity/` trzyma małe i kontrolne zbiory (`*_small`: 1 000 wierszy, `*_check`: 5 cech,
wszystkie informacyjne). Służą do szybkich sprawdzeń (configi `*_simple`, `*_params`), ale nie
wchodzą do folderów zadań, więc `datasets = ["generated/binary"]` ich nie bierze: są za łatwe
albo za małe, żeby coś mówić w porównaniu metod. W folderach zadań jest 8 zbiorów binarnych,
9 wieloklasowych i 6 regresyjnych.

| Zbiór | Folder | Generator | Wiersze | Cechy | Klasy | Ziarno (`seed = 1`) |
|---|---|---|---|---|---|---|
| `binary_large` | `binary` | `make_classification` | 500 000 | 20 | 2 | 4121317439 |
| `imbalanced` | `binary` | `make_classification` | 10 000 | 20 | 2 | 3472172402 |
| `binary_multi_features` | `binary` | `make_classification` | 50 000 | 100 | 2 | 1634061215 |
| `noisy_labels` | `binary` | `make_classification` | 20 000 | 20 | 2 | 1155660844 |
| `hard_nonlinear` | `binary` | `make_classification` | 20 000 | 10 | 2 | 2246766157 |
| `rare_event` | `binary` | `make_classification` | 200 000 | 30 | 2 | 3654615376 |
| `collinear_unscaled` | `binary` | `make_classification` | 20 000 | 40 | 2 | 3697969689 |
| `outliers` | `binary` | `make_classification` + outliery | 20 000 | 20 | 2 | 2664942125 |
| `multi_large` | `multiclass` | `make_classification` | 500 000 | 20 | 5 | 3630913305 |
| `multi_imbalanced` | `multiclass` | `make_classification` | 10 000 | 20 | 4 | 455918936 |
| `multi_multi_features` | `multiclass` | `make_classification` | 50 000 | 100 | 5 | 2192127886 |
| `multi_many_classes` | `multiclass` | `make_classification` | 50 000 | 30 | 20 | 4175897823 |
| `multi_noisy_labels` | `multiclass` | `make_classification` | 20 000 | 20 | 5 | 211298635 |
| `multi_hard_nonlinear` | `multiclass` | `make_classification` | 20 000 | 10 | 4 | 1466309187 |
| `multi_rare_class` | `multiclass` | `make_classification` | 200 000 | 30 | 3 | 2678037923 |
| `multi_collinear_unscaled` | `multiclass` | `make_classification` | 20 000 | 40 | 4 | 2993107932 |
| `multi_outliers` | `multiclass` | `make_classification` + outliery | 20 000 | 20 | 4 | 1216051201 |
| `reg_large` | `regression` | `make_regression` | 500 000 | 20 | | 3267105240 |
| `reg_multi_features` | `regression` | `make_regression` | 50 000 | 100 | | 2081375348 |
| `reg_noisy` | `regression` | `make_regression` | 20 000 | 20 | | 517873396 |
| `reg_collinear` | `regression` | `make_regression` | 20 000 | 40 | | 508342992 |
| `reg_outliers` | `regression` | `make_regression` + outliery | 20 000 | 20 | | 4218410825 |
| `reg_hard_nonlinear` | `regression` | `make_friedman1` | 20 000 | 10 | | 4127322124 |
| `binary_small` | `sanity` | `make_classification` | 1 000 | 10 | 2 | 3354236740 |
| `binary_check` | `sanity` | `make_classification` | 100 000 | 5 | 2 | 1393832876 |
| `multi_small` | `sanity` | `make_classification` | 1 000 | 10 | 4 | 1985965906 |
| `multi_check` | `sanity` | `make_classification` | 100 000 | 5 | 3 | 2222027488 |
| `reg_small` | `sanity` | `make_regression` | 1 000 | 10 | | 1858958108 |
| `reg_check` | `sanity` | `make_regression` | 100 000 | 5 | | 3555708458 |

„Outliery”: 2% wierszy z szumem o odchyleniu 10 × std cechy ([[generate_datasets#add_outliers]]).

## Ograniczenie: losowe podziały

Walidacja krzyżowa dzieli wiersze losowo. W części zbiorów wiersze nie są niezależne:
- `ct_slices`: 53 500 przekrojów od 97 pacjentów, a podział nie grupuje po pacjencie, więc
  przekroje tego samego pacjenta są w zbiorze uczącym i testowym;
- `eeg_eye_state`: jedno ciągłe nagranie EEG (128 Hz), sąsiednie próbki są prawie takie same,
  a podział nie uwzględnia czasu;
- podobnie, choć słabiej: `year_msd` (utwory tego samego wykonawcy po obu stronach podziału;
  autorzy zalecają stały podział), szeregi czasowe `occupancy`, `appliances_energy`,
  `beijing_pm25`, `bike_sharing`, `gas_turbine`.

Zawyża to jakość lasu (accuracy, R²) względem podziału grupowego albo czasowego, ale nie
wpływa na to, co benchmark mierzy przede wszystkim: zgodność metody wczesnego zatrzymania
z pełnym lasem na tym samym podziale i liczbę odpytanych drzew. Wyników jakości na tych
zbiorach nie należy porównywać z literaturą.
