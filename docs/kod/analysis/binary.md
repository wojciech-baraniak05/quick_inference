---
tags: [moduł, analysis, statystyka]
źródło: analysis/binary.py
aliases: [binary.py, analiza binarna]
---

# binary — `analysis/binary.py`

Pełna analiza wyników **klasyfikacji binarnej** (`l == 2`): jakość, koszt, zgodność
z pełnym lasem (`full_voting`), szybkość i testy statystyczne równoważności. Skrypt
komórkowy (`# %%`) — w VS Code komórka po komórce albo całość:

```powershell
python analysis/binary.py
```

## Ustawienia (na górze pliku)
| Stała | Rola |
|---|---|
| `FULL_FILE` | `data/results/classification_all.parquet` |
| `TEST_FILE` | `data/results/binary_test.parquet` — mały plik do szybkich analiz |
| `RESULTS_FILE` | który plik analizować (domyślnie `TEST_FILE`) |
| `TEST_SEEDS`, `REBUILD_TEST` | seedy pliku testowego i wymuszenie jego odbudowy |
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

### holm
```python
def holm(p) -> np.ndarray
```
Poprawka Holma (kontrola FWER): sortowanie p-wartości, mnożenie przez `(m - i)`,
skumulowane maksimum, obcięcie do 1. `NaN` zostaje `NaN`.

### tost
```python
def tost(d, eps, alpha=ALPHA) -> dict
```
Test równoważności **TOST** dla różnic sparowanych `d` (czy średnia leży w `±eps`) plus
dwustronny t-test różnicy. Zwraca `n, mean, ci_lo, ci_hi` (90% CI — dualny do TOST na
5%), `p_tost`, `p_diff`, werdykt: `equivalent` / `better` / `worse` / `inconclusive`
(`n<2` dla zbyt małej próby). Przypadek zerowej wariancji obsłużony osobno.

### med_std
```python
def med_std(df, value, index, columns, scale=1.0, digits=4) -> pd.DataFrame
```
Tabela tekstowa „mediana ± std” wartości `value` w układzie `index × columns`.

### critical_difference
```python
def critical_difference(k, n, alpha=ALPHA) -> float
```
Krytyczna różnica średnich rang w teście Nemenyiego (Demšar 2006):
`q_alpha / sqrt(2) * sqrt(k(k+1) / (6n))`, `q` z rozkładu studentyzowanego rozstępu.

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
Wiersz na (zbiór, seed, tryb, metoda): [[#quality]] z [[#confusion]], zgodność z
`full_voting` (ogólna, zbalansowana po klasach prawdziwych i przewidzianych, na klasie
rzadkiej), anatomia niezgodności (`b` — rację ma metoda, `c` — pełny las; do McNemara)
i koszt osobno dla klasy rzadkiej / częstej.

### wilcoxon_p
p-wartość testu Wilcoxona (`zero_method="zsplit"`); same zera → `1.0`.

## Sekcje skryptu
1. **Plik testowy** — [[#make_test_file]], jeśli trzeba.
2. **Wczytanie** — tylko `l == 2`; błąd przy duplikatach (dataset, seed, mode, method);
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
9. **Testy**:
   - 9.1 dokładny test dwumianowy `agree_full >= pi` per przebieg (Holm per metoda),
   - 9.2 McNemar per przebieg,
   - 9.3 TOST accuracy / bal_accuracy (per zbiór i po zbiorach),
   - 9.4 Friedman + Nemenyi ([[#critical_difference]], [[#cd_diagram]]),
   - 9.5 Wilcoxon vs `full_voting` po zbiorach.
10. **Podsumowanie** — jedna tabela z najważniejszymi wynikami.
