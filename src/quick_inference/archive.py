"""Archiwum: metody wycofane z benchmarku. Nie ma ich w rejestrze (METHOD_TYPES) ani
w eksportach pakietu; import wprost: `from quick_inference.archive import IBRegression`.
Kod zostaje, żeby dało się odtworzyć stare wyniki. Powody wycofania:
docs/Decyzje projektowe.md, opis: docs/kod/methods/archive.md."""
from .regression import SequentialRegression, student_multiplier
from .types import FloatArray


class IBRegression(SequentialRegression):
    """Regresyjny IB pruning: przedział predykcyjny t-Studenta dla średniej pełnego lasu,
    c[t] = t_{t-1, (1+pi)/2} * sqrt((T - t) / (T * t)). t_min = 10, bo identyczne wyjścia
    głębokich drzew (S_t = 0) zatrzymywałyby próbkę po 2 drzewach
    (docs/kod/methods/archive.md).
    Wycofana (2026-12-05): po kalibracji pi_adj praktycznie to samo co GleeRegression;
    od 2026-12-14 żadna metoda z rejestru nie ma tej reguły (OwnRegression używa mnożnika
    GLEE)."""

    PREFIX = "IBREG"
    DEFAULT_T_MIN = 10

    def _multiplier(self, p: float) -> FloatArray:
        return student_multiplier(self.T, p, max(self.t_min, 2))

    def _calibrated_pi(self) -> float:
        return self._worst_case_pi("student")
