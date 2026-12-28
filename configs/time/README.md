# Cel CZAS

Configi mierzące sam czas predykcji. Zgodność i liczbę odpytanych drzew liczą configi
`configs/agreement/<zadanie>/all.toml` (`n_repeats = 1`, tylko `batch`).

Protokół (`docs/Badania.md`): kilka powtórzeń (`n_repeats`, czas = mediana), oba scenariusze
(`batch` i `online`), jedna sesja dla całego pliku bez `--resume` i ze `skip_existing = false`,
zasilanie sieciowe, bez innego obciążenia komputera.

| Plik | Co mierzy |
|---|---|
| `binary/real.toml` | 11 rzeczywistych zbiorów binarnych, 1 seed × 5 foldów, `n_repeats = 5`, `n_online = 500`, `rf_sklearn`; 17 wariantów przy `pi = 0.98`, kolejność `fixed`, kalibracja out-of-bag (IB, HYPER ± `prior_balance`, OWN `lam` 0.25 / 0.5 / 0.75, GLEE, MARGIN i MARGIN_WC `rule = "normal"` dla `k` −1 / 0 / 1 / 2, SOFTMAX) |
| `binary/bagging.toml` | to samo co `binary/real.toml` (zbiory, protokół, 17 wariantów), ale na baggingu regresji logistycznej i LinearSVC (501 członków, 70% cech), bez `rf_sklearn` |
| `binary/mlp.toml` | to samo na baggingu MLP16 (`early_stopping`); osobno, bo trening sieci wydłuża sesję o 1,5–3 h. Porównanie modeli: `speedup_vs_full` z każdego pliku osobno; czasy bezwzględne lasu i baggingu tylko z jednej sesji, więc `real.toml`, `bagging.toml` i `mlp.toml` uruchamiać jeden po drugim |
| `multiclass/all.toml` | 17 zbiorów wieloklasowych (9 syntetycznych, 8 rzeczywistych), 1 seed × 5 foldów, `n_repeats = 5`, `n_online = 500`, `rf_sklearn`; te same 25 bloków co w celu zgodności: IB (`multiclass` 2 / 3 / 4), HYPER i OWN (`multiclass = 2`, `lam` 0.25 / 0.5 / 0.75), GLEE dla `pi` 0.95 / 0.98, MARGIN i MARGIN_WC `rule = "normal"` dla `k` −1 / 0 / 1 / 2; kolejność `fixed`, kalibracja out-of-bag |
| `regression/all.toml` | 16 zbiorów regresji (6 syntetycznych, 10 rzeczywistych), 1 seed × 5 foldów, `n_repeats = 5`, `n_online = 500`, `rf_sklearn`; te same metody co w celu zgodności: GLEEREG i OWNREG (`t_oob` 5 / 20 / 50) dla `pi` 0.95 / 0.98 i `delta_std` 0.05 / 0.1 |
