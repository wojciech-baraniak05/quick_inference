"""Najprostszy przykład użycia metod szybkiej inferencji lasu losowego.

Uruchomienie z katalogu głównego projektu:  python demo/demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # moduły z src/

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from methods import FullVoting, Glee, Hyper, IBPruning, MarginEarlyStop, Own

# 1. dane i las (501 drzew, 2 klasy - dla takiego lasu jest gotowa tablica IB w data/tablice)
X, y = make_classification(n_samples=5000, n_features=20, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
rf = RandomForestClassifier(n_estimators=501, max_depth=5, random_state=0, n_jobs=-1)
rf.fit(X_train, y_train)

# 2. metody: fit(las, dane uczące) -> predict_batch(X) zwraca (predykcje, liczba drzew)
methods = [
    FullVoting(),               # odniesienie: głosują wszystkie drzewa
    IBPruning(pi=0.98),
    Hyper(pi=0.98),
    Glee(pi=0.98),
    MarginEarlyStop(),
    Own(pi=0.98),
]

y_full, _ = methods[0].fit(rf).predict_batch(X_test)
print(f"{'metoda':<20} {'accuracy':>8} {'zgodność z pełnym':>18} {'śr. drzew':>10}")
for m in methods:
    m.fit(rf, X_train, y_train)
    y_pred, n_used = m.predict_batch(X_test)
    print(f"{m.name:<20} {(y_pred == y_test).mean():>8.4f} "
          f"{(y_pred == y_full).mean():>18.4f} {n_used.mean():>10.1f}")

# 3. jedna próbka naraz
label, n_trees = methods[1].predict_one(X_test[:1])
print(f"\n{methods[1].name}: próbka 0 -> klasa {label}, odpytano {n_trees} z {rf.n_estimators} drzew")
