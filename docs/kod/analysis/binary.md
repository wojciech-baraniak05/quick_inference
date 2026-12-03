---
tags: [moduł, analysis, statystyka]
źródło: analysis/binary.py
aliases: [binary.py, analiza binarna]
---

# binary — `analysis/binary.py`

Pełna analiza wyników **klasyfikacji binarnej** (`l == 2`): jakość, koszt, zgodność
z pełnym lasem (`full_voting`), szybkość i testy statystyczne równoważności (funkcje
z [[stat_tests]], te same co w [[report]]). Skrypt komórkowy (`# %%`) — w VS Code komórka
po komórce albo całość:

```powershell
python -m analysis.binary
```

## Ustawienia (na górze pliku)
| Stała | Rola |
|---|---|
| `FULL_FILE` | `data/results/agreement/binary.parquet` (cel zgodności), a dopóki go nie ma — starsze `binary_main.parquet` albo `binary_full.parquet` (podział train/test, `fold = 0`). Analiza jest na poziomie próbek i wczytuje plik w całości, więc przy pięciu seedach pracuje się na pliku testowym (`TEST_SEEDS`). Las z wagami (`class_weight`) jest odfiltrowany; przy `n_repeats = 1` wykresy czasu pokazują pojedyncze pomiary (komunikat) |
| `TEST_FILE` | `data/results/binary_test.parquet` — mały plik do szybkich analiz |
| `RESULTS_FILE` | który plik analizować (domyślnie `TEST_FILE`) |
| `TEST_SEEDS`, `REBUILD_TEST` | seedy pliku testowego (domyślnie `[1]`: przy walidacji krzyżowej wszystkie foldy seeda, czyli całe przejście) i wymuszenie jego odbudowy |
| `FILTERS` | zawężenie do jednego ustawienia, gdy plik ma kilka (np. `{"train_set": "train"}` przy `val_size > 0`); bez tego błąd wskazuje, które kolumny się różnią |
| `REF` | `full_voting` |
| `ALPHA = 0.05`, `EQ_MARGIN = 0.005` | poziom istotności, margines równoważności TOST (±0.5 pp) |
| `QUALITY_MODE = "batch"` | scenariusz dla jakości, zgodności i testów |

## Funkcje pomocnicze

### display (zastępcza)
Bez IPythona: zwykły `print` (`DataFrame.to_string()`).

### _find_root
Szuka katalogu głównego repo (tego z `analysis/metrics.py`) od pliku skryptu, a gdy
`__file__` nie istnieje (Interactive Window) — od katalogu roboczego w górę. Potem `src`
i `analysis/` trafiają na początek `sys.path`, żeby działały `import metrics` i pakiety z `src/`.

### show
`tight_layout`, `plt.show()`, `plt.close(fig)` — figury nie zbierają się w pamięci przy
uruchomieniu całości.

### title
Drukuje nagłówek sekcji `=== tekst ===`.

### confusion
```python
def confusion(y_true, y_pred, labels) -> np.ndarray
```
Macierz pomyłek (wiersze: prawdziwa, kolumny: przewidziana) przez `searchsorted`
i jeden `np.bincount` na indeksie `t * l + p`.

### _div
Dzielenie z `0.0` przy zerowym mianowniku.

### quality
```python
def quality(C, minority: int) -> dict
```
Metryki z macierzy pomyłek: `accuracy`, `bal_accuracy` (średni recall klas), `precision`,
`recall`, `f1` **dla klasy mniejszościowej** (tam błędy kosztują najwięcej), `f1_macro`,
`mcc` (korzysta z całej macierzy, nie premiuje zgadywania klasy większościowej).

### med_std
```python
def med_std(df, value, index, columns, scale=1.0, digits=4) -> pd.DataFrame
```
Tabela tekstowa „mediana ± std” wartości `value` w układzie `index × columns`.

### cd_diagram
```python
def cd_diagram(ranks, cd, label) -> None
```
Rysuje diagram różnic krytycznych: oś rang, metody po lewej / prawej, grube kreski łączą
maksymalne grupy metod o rozpiętości rang < CD (nierozróżnialne).

### make_test_file
```python
def make_test_file(src, dst, seeds) -> Path
```
Plik testowy: tylko przebiegi binarne (`l == 2`) i wybrane seedy (filtry
`read_parquet`), zapis przez `.tmp` i podmianę. Ostrzeżenie o brakujących seedach.

### sample_metrics
```python
def sample_metrics(raw) -> pd.DataFrame
```
Wiersz na (zbiór, seed, fold, tryb, metoda): [[#quality]] z [[#confusion]], zgodność z
`full_voting` (ogólna, zbalansowana po klasach prawdziwych i przewidzianych, na klasie
rzadkiej), anatomia niezgodności (`b` — rację ma metoda, `c` — pełny las; do McNemara)
i koszt osobno dla klasy rzadkiej / częstej.

## Sekcje skryptu
1. **Plik testowy** — [[#make_test_file]], jeśli trzeba.
2. **Wczytanie** — tylko `l == 2`, `FILTERS`; brak `fold` (starsze pliki) → 0; klucz
   przebiegu `KEY = (dataset, seed, fold)`; błąd przy duplikatach (klucz, mode, method);
   odrzucenie niekompletnych grup (porównania sparowane wymagają wszystkich metod);
   [[metrics#compute_metrics]].
3. **Sanity checks** — to samo `y_true` w przebiegu; predykcje `online` = prefiks `batch`;
   pary metod o identycznych predykcjach (`DUPLICATES`, wykluczane z testów rangowych).
4. **Balans klas** — klasa mniejszościowa per zbiór, [[#sample_metrics]], różnice `d_*`
   względem `full_voting` w tym samym przebiegu.
5. **Jakość** — tabele mediana ± std, heatmapy i boxploty Δ accuracy / bal_accuracy.
6. **Koszt** — `trees_*`, `saved_trees`, `us_per_tree`, koszt klasa rzadka / częsta,
   ECDF `n_used`.
7. **Zgodność** — `agree_full*`, minimum po przebiegach, zgodność parami metod, kto miał
   rację przy niezgodności.
8. **Szybkość** — `ms_per_sample`, `speedup_vs_full`, front Pareto szybkość / zgodność.
9. **Testy** ([[stat_tests]]; przejście = wszystkie foldy seeda, każda próbka raz):
   - 9.1 dokładny test dwumianowy `agree_full >= pi` per przejście (`pi_guarantee_table`,
     Holm per metoda),
   - 9.2 McNemar per przejście (`mcnemar_table`, Holm per metoda i seed, `reject_all`),
   - 9.3 TOST accuracy / bal_accuracy (`tost_table`: per zbiór z poprawką Nadeau–Bengio,
     po zbiorach bez poprawki),
   - 9.4 Friedman (F Imana–Davenporta) + post-hoc z `full_voting` i Nemenyi
     (`friedman_nemenyi`, [[#cd_diagram]]),
   - 9.5 Wilcoxon vs `full_voting` po zbiorach (`wilcoxon_vs_control`, Holm po k − 1,
     ostrzeżenie o mocy).
10. **Podsumowanie** — jedna tabela z najważniejszymi wynikami.
