"""Uzupełnia kolumny method_type i params w plikach wyników zapisanych przed ich wprowadzeniem
(opis: docs/kod/backfill_params.md).

Uruchomienie z src/:
    python backfill_params.py ../data/results/binary_params.parquet [...] [--dry-run]
                              [--rev COMMIT]

Metody każdego wiersza są budowane ponownie z bloków [[methods]] pliku konfiguracji z kolumny
config, w wersji z commita z kolumny git_rev (git show), i dopasowywane po nazwie. Gdy
commit jest niedostępny albo miał niezacommitowane zmiany (-dirty), używany jest plik
z katalogu roboczego (z ostrzeżeniem: config mógł się od tamtej pory zmienić). Uzupełniane są
tylko wiersze bez params; niedopasowane zostają puste i są wypisywane."""
import argparse
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from data_paths import ROOT
from methods import InferenceMethod, build_method, method_type, params_json
from methods.regression import SklearnRFReg
from methods.voting import SklearnRF


def _git_show(rev: str, rel: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "show", f"{rev}:{rel}"],
                              capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def read_config(config: str, git_rev: str | None) -> tuple[dict[str, Any] | None, str]:
    """(config jako słownik albo None, skąd go wzięto). Ścieżka config jak w kolumnie config:
    względem katalogu głównego repozytorium albo bezwzględna."""
    path = Path(config)
    if not path.is_absolute():
        path = ROOT / path
    rel = (path.resolve().relative_to(ROOT).as_posix()
           if path.resolve().is_relative_to(ROOT) else None)
    if git_rev and rel is not None:
        clean = git_rev.removesuffix("-dirty")
        text = _git_show(clean, rel)
        if text is not None:
            source = f"{rel}@{clean}"
            if git_rev.endswith("-dirty"):
                source += " (dirty: uncommitted changes then, may differ)"
            return tomllib.loads(text), source
    if path.is_file():
        with path.open("rb") as f:
            return tomllib.load(f), f"{config} (working tree: may have changed since the run)"
    return None, f"{config} (not found)"


def legacy_names(method: InferenceMethod) -> list[str]:
    """Domyślne nazwy, które metoda miała w starszych wersjach kodu: przed 031242c
    multiclass = "pair" dawał przyrostek _pair (dziś _top2, jak multiclass = 2)."""
    if method.init_params.get("multiclass") == "pair" and "_top2" in method.name:
        return [method.name.replace("_top2", "_pair", 1)]
    return []


def methods_by_name(config: dict[str, Any], task: str) -> tuple[dict[str, InferenceMethod],
                                                                list[str]]:
    """{nazwa: metoda} z bloków [[methods]] zadania task (z rf_sklearn; metody z nazwą
    domyślną także pod nazwami z legacy_names) i błędy bloków, których obecny kod nie umie
    zbudować (np. usunięty parametr)."""
    found: dict[str, InferenceMethod] = {}
    rf = SklearnRFReg() if task == "regression" else SklearnRF()
    found[rf.name] = rf
    errors = []
    for spec in config.get("methods", []):
        try:
            m = build_method(spec)
        except ValueError as e:
            errors.append(f"{spec.get('name') or spec.get('type')}: {e}")
            continue
        if m.task == task:
            found[m.name] = m
            if "name" not in spec:
                for alias in legacy_names(m):
                    found.setdefault(alias, m)
    return found, errors


def backfill(table: pd.DataFrame, rev: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """(tabela z uzupełnionymi method_type i params, komunikaty). Wiersze, które już mają
    params, zostają bez zmian. rev: commit, z którego czytać configi zamiast git_rev wierszy
    (gdy config z git_rev nie był zacommitowany, a późniejszy commit go ma)."""
    out = table.copy()
    for col in ("method_type", "params"):
        if col not in out:
            out[col] = None
        out[col] = out[col].astype(object)
    todo = out["params"].isna()
    log: list[str] = []
    if not todo.any():
        return out, ["all rows already have params"]
    if "config" not in out:
        return out, [f"{int(todo.sum())} rows without params and no config column: "
                     f"cannot backfill"]
    keys = out.loc[todo].reindex(columns=["config", "git_rev", "task"])
    keys = keys.astype(object).where(keys.notna(), None)
    for (config, git_rev, task), idx in keys.groupby(["config", "git_rev", "task"],
                                                     dropna=False).groups.items():
        rows = out.loc[idx]
        if config is None or pd.isna(config):
            log.append(f"{len(rows)} rows without config: left empty")
            continue
        task = task if isinstance(task, str) else "classification"
        cfg, source = read_config(config, rev or (git_rev if isinstance(git_rev, str)
                                                  else None))
        if cfg is None:
            log.append(f"{source}: {len(rows)} rows left empty")
            continue
        found, errors = methods_by_name(cfg, task)
        log += [f"{source}: cannot build {e}" for e in errors]
        hit = rows["method"].isin(found)
        for i, name in rows.loc[hit, "method"].items():
            out.at[i, "method_type"] = method_type(found[name])
            out.at[i, "params"] = params_json(found[name])
        missing = ", ".join(f"{k!r}: {v}"
                            for k, v in rows.loc[~hit, "method"].value_counts().items())
        log.append(f"{source}: filled {int(hit.sum())} rows"
                   + (f", unmatched {{{missing}}}" if missing else ""))
    return out, log


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("files", nargs="+", help="results files (.parquet)")
    p.add_argument("--dry-run", action="store_true", help="only report, do not write")
    p.add_argument("--rev", help="read configs at this commit instead of each row's git_rev")
    a = p.parse_args(argv)
    unmatched = 0
    for f in map(Path, a.files):
        table = pd.read_parquet(f)
        out, log = backfill(table, a.rev)
        print(f"{f}:")
        for line in log:
            print(f"  {line}")
        left = int(out["params"].isna().sum())
        unmatched += left
        print(f"  rows without params: {left} of {len(out)}")
        if not a.dry_run and not out["params"].equals(table.get("params")):
            tmp = f.with_name(f.name + ".tmp")
            out.to_parquet(tmp, index=False, compression="zstd")
            tmp.replace(f)
            print("  written")
    return 1 if unmatched else 0


if __name__ == "__main__":
    sys.exit(main())
