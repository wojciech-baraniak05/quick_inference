# quick_inference

Benchmark szybkiej inferencji lasów losowych. Las z setkami drzew przy predykcji odpytuje
**każde** drzewo, nawet gdy po kilku wynik jest już przesądzony. Projekt mierzy, ile da się
zaoszczędzić, kończąc głosowanie wcześniej, i jak często skrócony wynik zgadza się
z pełnym lasem.

Pełna dokumentacja (po polsku) jest w [`docs/`](docs/Start.md) — to vault Obsidiana
(*Open folder as vault*), ale pliki czyta się też zwykłym podglądem Markdown.

## Metody

| Metoda | `type` | Jak decyduje o stopie | Opis |
|---|---|---|---|
| IB pruning | `ib_pruning` | P(lider wygra pełne głosowanie) ≥ `pi`, płaskie a priori, tablica progów z pliku | [Metoda IB pruning](docs/metody/Metoda%20IB%20pruning.md) |
| HYPER | `hyper` | jak IB, a priori rozkładu głosów szacowane z danych (out-of-bag) | [Metoda HYPER](docs/metody/Metoda%20HYPER.md) |
| GLEE | `glee` | gaussowski przedział ufności dla odsetka głosów lidera | [Metoda GLEE](docs/metody/Metoda%20GLEE.md) |
| MARGIN | `margin`, `margin_pi`, `margin_wc` | ranking drzew i stała liczba drzew `N*` z marginesu lasu (warianty własne: `N*` dobrane pod zgodność `pi` albo z pesymistycznego marginesu) | [Metoda MARGIN](docs/metody/Metoda%20MARGIN.md) |
| SOFTMAX (własna) | `softmax` | softmax głosów z temperaturą kalibrowaną na danych pod zgodność `pi` (dla dwóch klas: stały próg przewagi) | [Metoda SOFTMAX](docs/metody/Metoda%20SOFTMAX.md) |
| OWN (własna) | `own` | HYPER z a priori zmieszanym z jednostajnym, opcjonalnie + GLEE | [Metoda własna OWN](docs/metody/Metoda%20w%C5%82asna%20OWN.md) |
| regresja | `glee_reg`, `own_reg` (`ib_reg` w archiwum) | średnia pełnego lasu z ufnością `pi` nie dalej niż `delta` od bieżącej | [Metody regresyjne](docs/metody/Metody%20regresyjne.md) |

Odniesienia: `rf_sklearn` (`rf.predict`, soft voting), `full_voting` (hard voting
wszystkich drzew), `full_averaging` (regresja). Porównanie metod, ich gwarancji i kiedy
którą wybrać: [Przegląd metod](docs/metody/Przegl%C4%85d%20metod.md).

Źródła: Hernández-Lobato, Martínez-Muñoz, Suárez, *IEEE TPAMI* 31(2), 2009 (IB);
Soto, Suárez, Martínez-Muñoz, *NIPS* 2016 (HYPER); Basilico i in., *COMET*, ICDM 2011
(GLEE); Barbareschi, Emmanuele, *DSN-W* 2025 (MARGIN; warianty `margin_pi` i `margin_wc`
są własne). Metody własne (OWN, SOFTMAX), warianty regresyjne,
reguła pary dla wielu klas i zbiór walidacyjny pochodzą z dokumentu projektu.

## Instalacja

Wymagany Python 3.12 lub nowszy (przypięte numpy i scipy nie wspierają 3.11).

**Windows, jeden skrypt:**

```bat
setup_windows.bat
.venv\Scripts\activate
```

Skrypt tworzy (albo używa istniejącego) `.venv`, instaluje `requirements-dev.txt` (razem
z biblioteką `quick_inference` w trybie edytowalnym),
generuje zbiory syntetyczne do `data/generated/` i pobiera zbiory UCI do `data/real_data/`
(pomija pobieranie, gdy już są; `--force-download` pobiera ponownie; SUSY jest duży).

**Ręcznie (dowolny system):**

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt    # pakiety + biblioteka quick_inference jako pakiet edytowalny (-e .)
python -m data_generate.generate
python -m data_generate.download
```

## Szybki start

```sh
python -m benchmark                                     # ustawienia z config.toml
python -m benchmark configs/check/binary.toml           # szybkie sprawdzenie
python -m benchmark configs/agreement/binary/all.toml   # cel zgodności (wszystkie warianty metod)
python -m benchmark configs/agreement/binary/all.toml --resume  # bez zapisanych
python -m analysis2.binary_analysis                     # analiza z testami -> CSV w data/results/analysis2/binary/
python -m analysis2.binary_analysis.view                # notatnik z tabelami i wykresami tych CSV
python -m analysis2.binary_analysis.tradeoff            # wykresy WR a zgodność -> data/plots/ (PDF i PNG)
```

Configi mają dwa cele. **Zgodność** — `configs/agreement/{binary,multiclass,regression}/all.toml`:
wszystkie zbiory zadania (syntetyczne i rzeczywiste), 5 × 5 stratyfikowana walidacja
krzyżowa, wszystkie warianty metod (każda rodzina dla kilku `pi` i każda opcja osobno;
w wieloklasowej wybrany zestaw pięciu metod, w regresji mała pełna siatka),
jeden pomiar (`n_repeats = 1`, tylko `batch`), pełny las jako kontrola testów; na zbiorach
niezrównoważonych także las z `class_weight = "balanced"`. **Czas** — `configs/time/`
(binarne, wieloklasowe i regresja). Szybkie sprawdzenia: `configs/check/`
([Konfiguracja](docs/Konfiguracja.md#gotowe-konfiguracje),
[protokół](docs/Badania.md#protokół-końcowych-przebiegów)).

Biblioteka `quick_inference` (`src/quick_inference/`) zawiera tylko metody i tablice
progów IB; zależy od numpy, scipy i scikit-learn. Można jej używać bez reszty repozytorium:

```sh
pip install .                     # albo: pip install git+<adres repozytorium>
python -c "from quick_inference import Hyper"
```

Benchmark (`benchmark/`), skrypty danych (`data_generate/`) i analiza (`analysis2/`) nie są
instalowane: uruchamia się je z katalogu głównego repozytorium (`python -m benchmark`,
`python -m analysis2.binary_analysis`, ...). Ścieżki configu są liczone od bieżącego katalogu albo od
katalogu głównego. Komórki `# %%` w VS Code wymagają katalogu roboczego = katalog główny
(`"jupyter.notebookFileRoot": "${workspaceFolder}"`).

Domyślny `config.toml` porównuje `full_voting`, `IB_pi98`, `HYPER_pi98`, `GLEE_pi98_rand`,
`MARGIN_k0`, `MARGINPI_pi98`, `MARGINWC_pi98`, `OWN_lam0.5_pi98` i `OWN_lam0.5_pi98_glee`
na binarnych zbiorach syntetycznych (501 drzew, głębokość 5, 2 seedy × 5 foldów walidacji
krzyżowej); `rf_sklearn`
dochodzi po ustawieniu `sklearn_soft_voting = true`. Regresja: `task = "regression"`,
`datasets = ["generated/regression"]` i inny `out_file`. Wszystkie klucze:
[Konfiguracja](docs/Konfiguracja.md).

Wyniki trafiają do jednego pliku Parquet (`data/<out_file>`), wiersz na (przebieg,
scenariusz, metoda), z surowymi predykcjami i liczbami odpytanych drzew. Benchmark nie
liczy metryk — robi to `analysis2/` z pliku, więc nowa metryka obejmuje też stare przebiegi
([Formaty danych](docs/Formaty%20danych.md), [Jak prowadzić badania](docs/Badania.md)).

Testy: `pytest` z katalogu głównego ([Testy](docs/Testy.md)).

## Zbiory danych i licencje

- **Syntetyczne** (`data/generated/`): `data_generate.generate` (scikit-learn), każdy zbiór
  z własnym ziarnem wyliczonym z nazwy, więc zbiory nie dzielą wierszy; małe i kontrolne
  (`*_small`, `*_check`) w `data/generated/sanity/`.
- **Rzeczywiste** (`data/real_data/`): `data_generate.download` pobiera ok. 10 zbiorów na
  zadanie z [UCI Machine Learning Repository](https://archive.ics.uci.edu/), wyłącznie na
  licencji [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Licencja wymaga
  podania autorów, źródła i zmian: `data/real_data/manifest.csv` (tworzony przy
  pobieraniu) zawiera autorów, DOI, licencję i opis zmian każdego zbioru (np. przycięcie do
  100 000 wierszy, usunięte kolumny), a pełne cytowania są w
  [Zbiory danych](docs/Zbiory%20danych.md). Same dane nie są w repozytorium.

## Dokumentacja

| Dokument | Co zawiera |
|---|---|
| [docs/Start.md](docs/Start.md) | mapa całej dokumentacji |
| [docs/metody/](docs/metody/Przegl%C4%85d%20metod.md) | każda metoda: jak działa, co zmieniają parametry, czym różni się od artykułu, czego się spodziewać |
| [docs/Konfiguracja.md](docs/Konfiguracja.md) | `config.toml`: sekcje, klucze, zbiór walidacyjny, gotowe konfiguracje |
| [docs/Badania.md](docs/Badania.md) | typowe eksperymenty, czytanie wyników, batch a online, analiza i raport |
| [docs/Formaty danych.md](docs/Formaty%20danych.md) | zbiory wejściowe, tablice progów, plik wyników, kolumny metryk |
| [docs/Zbiory danych.md](docs/Zbiory%20danych.md) | zbiory syntetyczne i rzeczywiste: lista, licencje, cytowania, zmiany |
| [docs/Architektura.md](docs/Architektura.md) | warstwy kodu, przepływ danych, diagram sekwencji, hierarchia klas |
| [docs/kod/](docs/Start.md#moduły) | notatka na moduł: każda funkcja i klasa, szczegóły implementacji |
| [docs/Ograniczenia.md](docs/Ograniczenia.md), [docs/Decyzje projektowe.md](docs/Decyzje%20projektowe.md) | pułapki i uzasadnienia decyzji |
| [docs/Dodawanie metody.md](docs/Dodawanie%20metody.md) | jak dopisać własną metodę |
| [CHANGELOG.md](CHANGELOG.md) | historia zmian (po angielsku) |

## Układ repozytorium

```
config.toml                ustawienia badania (zbiory, benchmark, las, metody)
configs/                   gotowe konfiguracje: agreement/ (cel zgodności), time/ (cel czasu, pusty), check/ (szybkie sprawdzenie)
setup_windows.bat          venv + pakiety + zbiory
pyproject.toml             biblioteka quick_inference (pip install -e .) i ustawienia pytest
requirements.txt           pakiety biblioteki i benchmarku; requirements-dev.txt: + notebooki, wykresy, testy
data/
  generated/, real_data/   zbiory (generowane / pobierane, poza gitem)
  results/                 wyniki benchmarku (poza gitem)
src/quick_inference/       BIBLIOTEKA (instalowana): metody inferencji, moduł na metodę; nie zna configu
  tables/                  tablice progów IB pruning (.npz), dane pakietu
benchmark/                 config, pętla benchmarku (run.py), pomiar batch / online, zapis wyników, paths.py
data_generate/             generowanie i pobieranie zbiorów
analysis2/                 analiza pliku zgodności per zadanie: metryki, testy statystyczne, CSV + notatniki view.py
tests/                     pytest: biblioteka quick_inference (docs/Testy.md)
docs/                      dokumentacja (vault Obsidiana)
```
