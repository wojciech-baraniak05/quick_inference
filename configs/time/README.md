# Cel CZAS

Pusty, dopóki nie powstanie protokół pomiaru czasu. Podfoldery `binary/`, `multiclass/`
i `regression/` czekają na configi.

Zgodność i liczbę odpytanych drzew liczą configi `configs/agreement/<zadanie>/all.toml`
(`n_repeats = 1`, tylko `batch`). Ten cel ma mierzyć sam czas: kilka powtórzeń
(`n_repeats`), scenariusz `online`, jedna sesja bez `--resume` na nieobciążonym komputerze
(`docs/Badania.md`). Wybór metod i liczba seedów zostaną ustalone przy projektowaniu
protokołu.
