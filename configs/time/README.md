# Cel CZAS

Configi mierzące sam czas predykcji. Zgodność i liczbę odpytanych drzew liczą configi
`configs/agreement/<zadanie>/all.toml` (`n_repeats = 1`, tylko `batch`).

Protokół (`docs/Badania.md`): kilka powtórzeń (`n_repeats`, czas = mediana), oba scenariusze
(`batch` i `online`), jedna sesja dla całego pliku bez `--resume` i ze `skip_existing = false`,
zasilanie sieciowe, bez innego obciążenia komputera.

| Plik | Co mierzy |
|---|---|
| `binary/real.toml` | 11 rzeczywistych zbiorów binarnych, 1 seed × 5 foldów, `n_repeats = 5`, `n_online = 500`, `rf_sklearn`; 16 wariantów przy `pi = 0.98`, kolejność `fixed`, kalibracja out-of-bag (IB, HYPER ± `prior_balance`, OWN `lam` 0.25 / 0.5 / 0.75, GLEE, MARGIN i MARGIN_WC `rule = "normal"` dla `k` −1 / 0 / 1 / 2) |

`multiclass/` i `regression/` czekają na configi.
