---
tags: [moduł, analysis, metryki]
źródło: analysis/metrics.py
aliases: [metrics.py]
---

# metrics — `analysis/metrics.py`

Metryki liczone z pliku wyników ([[storage]]). W pliku są tylko dane surowe, więc zmiana
albo nowa metryka obejmuje też stare przebiegi.

## Stałe
| Nazwa | Wartość |
|---|---|
| `REF_RF` | `"rf_sklearn"` |
| `REF_FULL` | `"full_voting"` (klasyfikacja) |
| `REF_FULL_REG` | `"full_averaging"` (regresja) |
| `REFS` | wszystkie trzy |

## method_metrics
```python
def method_metrics(names, y_true, Y, N, times, T, task, deltas=None) -> pd.DataFrame
```
Tabela metryk **jednego przebiegu w jednym scenariuszu**, wiersz na metodę. Wiersz `i`
macierzy `Y` (predykcje) i `N` (liczby drzew) oraz `times[i]` to metoda `names[i]`.

Odniesienia (`rf` → `rf_sklearn`, `full` → `full_voting` / `full_averaging`) — kolumny
`agree_*` i `speedup_vs_*` powstają tylko dla odniesień obecnych w przebiegu.

| Kolumny | Klasyfikacja | Regresja |
|---|---|---|
| jakość | `accuracy`, `precision`, `recall`, `f1` (macro, `zero_division=0`) | `mae`, `rmse`, `r2` |
| zgodność | `agree_{ref}` = odsetek tej samej klasy; `agree_{ref}_minclass` = najmniejsza po klasach odniesienia | `agree_{ref}` = `|y - y_ref| <= delta` metody (bez `delta`: `np.isclose`), `mad_{ref}`, `maxdiff_{ref}` |
| czas | `time_s`, `ms_per_sample`, `speedup_vs_{ref} = time_ref / time` | to samo |
| koszt | `trees_mean`, `trees_median`, `trees_min`, `trees_max`, `trees_frac = mean / T` | to samo |

## compute_metrics
```python
def compute_metrics(raw: pd.DataFrame) -> pd.DataFrame
```
Metryki dla tabeli z pliku wyników: **te same wiersze**, kolumny tablic (`y_true`,
`y_pred`, `n_used`) i `time_s` zamienione na metryki.
1. Sprawdza obecność kolumn `method, mode, time_s, T, task, y_true, y_pred, n_used`.
2. Grupuje po kolumnach przebiegu ([[storage#run_columns]]) + `mode`.
3. Ta sama metoda dwa razy w grupie → `ValueError` (brakuje kolumn rozróżniających
   przebiegi).
4. Dla grupy: `deltas` z kolumny `delta`, `np.stack` tablic → [[#method_metrics]],
   wynik dołączany po `method`.
5. Zachowuje oryginalny indeks i kolejność wierszy (`.loc[raw.index]`).

Tabelę można zawęzić do części zbiorów / seedów / scenariuszy, ale nie metod — bez
`full_voting` znikają `agree_full` i `speedup_vs_full`.

Używają: [[summary#main]], [[binary]].

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### Analiza — metryki z pliku wyników

Katalog `analysis/` (poza pakietem; moduły importują się nawzajem płasko, `import metrics`,
bo katalog skryptu jest na ścieżce) zależy od `quick_inference.benchmark` (układ pliku)
i `quick_inference.methods` (nazwy metod odniesienia), a nie odwrotnie: benchmark nie zna
metryk.

`metrics.py`:

- `method_metrics(names, y_true, Y, N, times, T, task, deltas)`: tabela jednego przebiegu
  w jednym scenariuszu, wiersz na metodę (wiersz `i` macierzy `Y`, `N` to metoda `names[i]`).
- `compute_metrics(raw)`: dla tabeli z pliku grupuje wiersze po kolumnach przebiegu
  i `mode`, składa tablice w macierze i woła `method_metrics`. Zwraca te same wiersze
  w tej samej kolejności, z metrykami zamiast tablic. Ta sama metoda dwa razy w jednej
  grupie oznacza, że brakuje kolumn rozróżniających przebiegi, i daje błąd.
- Kolumny porównania z metodą odniesienia (`agree_rf`, `speedup_vs_rf`, `agree_full`,
  `speedup_vs_full`) są tylko wtedy, gdy ta metoda jest w przebiegu, np. bez `rf_sklearn`
  przy `sklearn_soft_voting = false`. W regresji odniesieniem dla `*_full` jest
  `full_averaging` (`REF_FULL_REG`) zamiast `full_voting`.
- Regresja: `mae`, `rmse`, `r2`; `agree_*` to odsetek próbek, dla których
  `|y - y_odniesienia| <= delta` tej metody (dopełnienie „odsetka przekroczeń tolerancji”
  z dokumentu, więc tak jak w klasyfikacji porównuje się je z `pi`). Metody bez tolerancji
  (`rf_sklearn`, `full_averaging`) muszą dać ten sam wynik z dokładnością arytmetyki
  (`np.isclose`). `mad_*`, `maxdiff_*`: średnia i największa różnica bezwzględna.

`summary.py` (`python analysis/summary.py [plik]`, domyślnie `out_file` z configu):

- `aggregate(m, by, mode, stats)`: statystyki metryk po seedach, wiersz na
  (`by`..., metoda); `by=()` uśrednia po wszystkim.
- `group_columns(raw)`: `dataset` i ustawienia, które zmieniają się w obrębie jakiegoś
  zbioru (np. dwa `max_depth` w pliku), żeby przebiegi o różnych ustawieniach nie były
  uśredniane razem.
- `summary(m, by)`: tabele średnich dla każdego scenariusza (to, co wcześniej wypisywał
  benchmark); `check_pi(m, by)`: przebiegi z `agree_full < pi`.
- `print_at_agreement(m, targets, by)`: koszt metod przy tej samej zgodności (niżej);
  zgodności podaje się po ścieżce pliku, domyślnie każde `pi` z pliku.

`tradeoff.py`: porównanie przy tej samej zgodności. Metody o tym samym `pi` mają różne
gwarancje (`ib_reg`, `glee_reg`: dla każdej skali wyjść; `own_reg`: średnio; `k` w MARGIN
nie jest związane z `pi`), więc liczba drzew przy tym samym `pi` nie rozstrzyga, która
metoda jest tańsza. Rodzina metod (`method_family`: nazwa bez `_pi<poziom>` / `_k<k>`) daje
dla kilku `pi` / `k` punkty (zgodność, koszt) uśrednione po seedach. `cost_at` odczytuje
z krzywej niezdominowanej koszt (`trees_frac`, `ms_per_sample`) potrzebny do zadanej
zgodności: interpolacja, górna granica (`<=`, gdy już najtańszy punkt wystarcza) albo
`unreachable`. Wymaga w configu kilku bloków tej samej metody z różnym `pi` / `k`.
