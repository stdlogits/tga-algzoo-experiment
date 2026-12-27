"""Batch mechanistic decompile + detranspile export pipeline for HF model exports.

Walks `<export_dir>/index.json` (AlgZoo twins) and `<export_dir>/census_index.json`
(census models), decompiles each seed's `simplified.etaoin` into an optimized
`program.shrdlu` + standalone verified `program.py` + provenance `decompile.json`,
and writes an aggregated `<export_dir>/decompile_index.json` with zero host paths.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from .. import shrdlu
from ..decompile import DecompileConfig, decompile
from ..etaoin import asm
from ..runtime import parse_eval_dtype
from ..shrdlu import opt as shrdlu_opt
from ..transpile.shrdlu_to_py import verify_detranspiled
from .tasks import TASK_REGISTRY, sample_inputs


def _json_safe(obj: Any) -> Any:
    """Convert numpy/scalar values into strict JSON-serializable primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        fv = float(obj)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _infer_seed_id(seed_dir: Path, cfg_doc: dict[str, Any], fallback: int) -> int:
    if cfg_doc.get("seed") is not None:
        return int(cfg_doc["seed"])
    name = seed_dir.name
    if name.startswith("seed") and name[4:].isdigit():
        return int(name[4:])
    return int(fallback)


def decompile_seed_dir(
    seed_dir: Path | str,
    task: str,
    *,
    n_samples: int = 256,
    seed: int = 0,
    dtype: str = "fp32",
    device: str = "cpu",
    simplify_first: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Decompile `simplified.etaoin` in `seed_dir` into `program.shrdlu`, `program.py`, and `decompile.json`."""
    sd = Path(seed_dir)
    json_path = sd / "decompile.json"
    shrdlu_path = sd / "program.shrdlu"
    py_path = sd / "program.py"

    if not overwrite and json_path.exists() and shrdlu_path.exists():
        try:
            cached = json.loads(json_path.read_text())
        except (OSError, json.JSONDecodeError):
            cached = None
        if (
            isinstance(cached, dict)
            and not cached.get("error")
            and cached.get("n_samples") == int(n_samples)
            and cached.get("eval_seed") == int(seed)
            and cached.get("dtype") == str(dtype)
            and (cached.get("py_verified") is not True or py_path.exists())
        ):
            return cached

    etaoin_path = sd / "simplified.etaoin"
    if not etaoin_path.exists():
        raise FileNotFoundError(f"Missing simplified.etaoin in {sd}")

    t0 = time.perf_counter()
    lst = asm.parse(etaoin_path.read_text())

    cfg_doc: dict[str, Any] = {}
    cfg_path = sd / "config.json"
    if cfg_path.exists():
        cfg_doc = json.loads(cfg_path.read_text())
    model_cfg = cfg_doc.get("model_config") if isinstance(cfg_doc.get("model_config"), dict) else {}

    seq_len = int(model_cfg.get("seq_len") or lst.n)
    input_range = model_cfg.get("input_range")
    if input_range is None:
        input_range = lst.vocab
    model_seed = _infer_seed_id(sd, cfg_doc, seed)

    g = torch.Generator(device="cpu").manual_seed(seed)
    if task in TASK_REGISTRY:
        x, _, _ = sample_inputs(task, seq_len, n_samples, generator=g, input_range=input_range)
    elif input_range is not None:
        x = torch.randint(0, int(input_range), (n_samples, seq_len), dtype=torch.long, generator=g)
    else:
        x = torch.randn((n_samples, seq_len), dtype=torch.float32, generator=g)

    eval_dt = parse_eval_dtype(dtype) or torch.float32
    res = decompile(
        lst,
        x,
        config=DecompileConfig(
            simplify_first=simplify_first,
            seed=seed,
            dtype=eval_dt,
            device=device,
        ),
    )

    opt_prog = shrdlu_opt.simplify_shrdlu(res.program)
    issues = list(shrdlu.check_program(opt_prog))
    shrdlu_path.write_text(shrdlu.format_program(opt_prog))

    x_val = x[x.shape[0] // 2 :]
    py_src: str | None = None
    py_verified: bool | None = None
    py_error: str | None = None

    if not issues:
        try:
            v = verify_detranspiled(opt_prog, x_val, simplify=False)
            if bool(v.get("exact")):
                py_verified = True
                py_src = str(v["code"])
            else:
                py_verified = False
                py_error = (
                    f"verify mismatch: agree={float(v.get('agree', 0.0)):.4f}, "
                    f"max_abs_err={float(v.get('max_abs_err', 0.0)):.3e}"
                )
        except Exception as exc:
            py_verified = False
            py_error = f"verify: {type(exc).__name__}: {exc}"
    else:
        py_verified = None
        py_error = f"skipped detranspile: {len(issues)} check_program issue(s)"

    if py_verified is True and py_src is not None:
        py_path.write_text(py_src)
    elif py_path.exists():
        py_path.unlink()

    elapsed_s = round(time.perf_counter() - t0, 3)
    program_dof = int(shrdlu.program_dof(opt_prog))
    bank_dof = int(res.stats.get("bank_dof", 0))
    active_units = int(res.stats.get("active_units", res.stats.get("units_lifted", 0)))
    edges_traced = int(res.stats.get("edges_traced", 0))
    eval_agree = None if res.eval_agree is None else float(res.eval_agree)
    hole_fraction = float(res.hole_fraction)

    doc = _json_safe(
        {
            "task": task,
            "arch": lst.arch,
            "seed": model_seed,
            "n_samples": int(n_samples),
            "eval_seed": int(seed),
            "dtype": str(dtype),
            "eval_agree": eval_agree,
            "hole_fraction": hole_fraction,
            "check_issues": issues,
            "py_verified": py_verified,
            "py_error": py_error,
            "program_dof": program_dof,
            "bank_dof": bank_dof,
            "active_units": active_units,
            "edges_traced": edges_traced,
            "elapsed_s": elapsed_s,
            "stats": res.stats,
            "provenance": res.provenance,
        }
    )
    json_path.write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def _decompile_worker(
    job: tuple[str, str, str, int, int, int, str, str, bool, int],
) -> tuple[str, int, dict[str, Any]]:
    (
        seed_dir_str,
        cell_path,
        task,
        model_seed,
        n_samples,
        sample_seed,
        dtype,
        device,
        overwrite,
        threads,
    ) = job
    if threads > 0:
        torch.set_num_threads(threads)
    res = decompile_seed_dir(
        Path(seed_dir_str),
        task,
        n_samples=n_samples,
        seed=sample_seed,
        dtype=dtype,
        device=device,
        simplify_first=False,
        overwrite=overwrite,
    )
    return cell_path, model_seed, res


def _select_cell_seeds(cell_entry: dict[str, Any], *, best_only: bool) -> list[tuple[int, str]]:
    cell_path = str(cell_entry["path"])
    raw_seeds = cell_entry.get("seeds") or []
    best_seed = cell_entry.get("best_seed")

    entries: list[tuple[int, str]] = []
    for s in raw_seeds:
        s_id = int(s["seed"])
        s_rel = str(s.get("path") or f"{cell_path}/seed{s_id}")
        entries.append((s_id, s_rel))

    if not entries:
        if best_seed is not None:
            s_id = int(best_seed)
            return [(s_id, f"{cell_path}/seed{s_id}")]
        return []

    if best_only:
        if best_seed is not None:
            bs = int(best_seed)
            for s_id, s_rel in entries:
                if s_id == bs:
                    return [(s_id, s_rel)]
        return [entries[0]]

    return entries


def _sanitize_error_msg(exc: BaseException, root: Path | None = None) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    if root is not None:
        for prefix in (str(root.resolve()), str(root)):
            if prefix:
                msg = msg.replace(prefix + "/", "").replace(prefix, "<export_dir>")
    return msg


def _error_seed_doc(
    task: str,
    model_seed: int,
    exc: BaseException,
    *,
    root: Path | None = None,
) -> dict[str, Any]:
    err_msg = _sanitize_error_msg(exc, root=root)
    return _json_safe(
        {
            "task": task,
            "arch": "",
            "seed": int(model_seed),
            "error": err_msg,
            "eval_agree": None,
            "hole_fraction": 1.0,
            "check_issues": [],
            "py_verified": False,
            "py_error": f"worker: {err_msg}",
            "program_dof": 0,
            "bank_dof": 0,
            "active_units": 0,
            "edges_traced": 0,
            "elapsed_s": 0.0,
            "stats": {},
            "provenance": [],
        }
    )


def _compact_seed_row(seed_id: int, rel_seed_path: str, doc: dict[str, Any]) -> dict[str, Any]:
    stats = doc.get("stats") if isinstance(doc.get("stats"), dict) else {}
    sym_eval = stats.get("symbolic_eval") if isinstance(stats.get("symbolic_eval"), dict) else {}
    pass_name = stats.get("pass")
    sym_active = sym_eval.get("symbolic_active_pos_frac")

    row: dict[str, Any] = {
        "seed": int(seed_id),
        "path": rel_seed_path,
        "eval_agree": doc.get("eval_agree"),
        "hole_fraction": doc.get("hole_fraction"),
        "check_issues": list(doc.get("check_issues") or []),
        "py_verified": doc.get("py_verified"),
        "py_error": doc.get("py_error"),
        "program_dof": int(doc.get("program_dof", 0)),
        "bank_dof": int(doc.get("bank_dof", 0)),
        "active_units": int(doc.get("active_units", 0)),
        "edges_traced": int(doc.get("edges_traced", 0)),
        "elapsed_s": doc.get("elapsed_s"),
    }
    if pass_name is not None:
        row["pass"] = str(pass_name)
    if sym_active is not None:
        row["symbolic_active_pos_frac"] = float(sym_active)
    if doc.get("error") is not None:
        row["error"] = str(doc["error"])
    return row


def _seed_pass(s: dict[str, Any]) -> str | None:
    p = s.get("pass")
    if p is not None:
        return str(p)
    stats = s.get("stats")
    if isinstance(stats, dict) and stats.get("pass") is not None:
        return str(stats["pass"])
    return None


def _seed_active_pos_frac(s: dict[str, Any]) -> float | None:
    v = s.get("symbolic_active_pos_frac")
    if v is not None:
        return float(v)
    stats = s.get("stats")
    if isinstance(stats, dict):
        if stats.get("symbolic_active_pos_frac") is not None:
            return float(stats["symbolic_active_pos_frac"])
        sym_eval = stats.get("symbolic_eval")
        if isinstance(sym_eval, dict) and sym_eval.get("symbolic_active_pos_frac") is not None:
            return float(sym_eval["symbolic_active_pos_frac"])
    return None


def _summarize_cells(cell_rows: list[dict[str, Any]]) -> dict[str, Any]:
    n_cells = len(cell_rows)
    n_seeds = 0
    n_zero_hole = 0
    n_agree_90 = 0
    n_agree_94 = 0
    n_solved = 0
    n_solved_zero_hole = 0
    n_full_hole = 0
    n_check_issues = 0
    n_py_ok = 0
    n_errors = 0
    tasks_solved: set[str] = set()
    tasks_solved_zero_hole: set[str] = set()
    by_task: dict[str, dict[str, Any]] = {}

    for cell in cell_rows:
        task = str(cell["task"])
        t_rec = by_task.setdefault(
            task,
            {
                "n_cells": 0,
                "n_seeds": 0,
                "n_zero_hole": 0,
                "n_agree_90": 0,
                "n_agree_94": 0,
                "n_solved": 0,
                "n_solved_zero_hole": 0,
                "n_full_hole": 0,
                "n_check_issues": 0,
                "n_py_ok": 0,
                "n_errors": 0,
                "best_agree": None,
                "min_hole_fraction": None,
            },
        )
        t_rec["n_cells"] += 1

        for s in cell["seeds"]:
            n_seeds += 1
            t_rec["n_seeds"] += 1

            ag = s.get("eval_agree")
            hf = float(s.get("hole_fraction") if s.get("hole_fraction") is not None else 1.0)
            issues = s.get("check_issues") or []
            py_ok = s.get("py_verified") is True
            has_error = bool(s.get("error"))
            pass_name = _seed_pass(s)
            active_frac = _seed_active_pos_frac(s)
            is_partial_active_fallback = (
                pass_name == "dual_lens"
                and active_frac is not None
                and active_frac < 0.90
            )

            if has_error:
                n_errors += 1
                t_rec["n_errors"] += 1
            if hf <= 1e-9:
                n_zero_hole += 1
                t_rec["n_zero_hole"] += 1
            if hf >= 1.0 - 1e-9:
                n_full_hole += 1
                t_rec["n_full_hole"] += 1
            if ag is not None and not is_partial_active_fallback:
                ag_f = float(ag)
                if ag_f >= 0.90:
                    n_agree_90 += 1
                    t_rec["n_agree_90"] += 1
                if ag_f >= 0.94:
                    n_agree_94 += 1
                    t_rec["n_agree_94"] += 1
                    if hf < 0.50:
                        n_solved += 1
                        t_rec["n_solved"] += 1
                        tasks_solved.add(task)
                    if hf <= 1e-9:
                        n_solved_zero_hole += 1
                        t_rec["n_solved_zero_hole"] += 1
                        tasks_solved_zero_hole.add(task)
                if t_rec["best_agree"] is None or ag_f > t_rec["best_agree"]:
                    t_rec["best_agree"] = ag_f
            if t_rec["min_hole_fraction"] is None or hf < t_rec["min_hole_fraction"]:
                t_rec["min_hole_fraction"] = hf
            if issues:
                n_check_issues += 1
                t_rec["n_check_issues"] += 1
            if py_ok:
                n_py_ok += 1
                t_rec["n_py_ok"] += 1

    return {
        "n_cells": n_cells,
        "n_seeds": n_seeds,
        "n_zero_hole": n_zero_hole,
        "n_agree_90": n_agree_90,
        "n_agree_94": n_agree_94,
        "n_solved": n_solved,
        "n_solved_zero_hole": n_solved_zero_hole,
        "n_full_hole": n_full_hole,
        "n_check_issues": n_check_issues,
        "n_py_ok": n_py_ok,
        "n_errors": n_errors,
        "tasks_solved": sorted(tasks_solved),
        "tasks_solved_zero_hole": sorted(tasks_solved_zero_hole),
        "by_task": {k: by_task[k] for k in sorted(by_task)},
    }


def _fmt_progress(idx: int, total: int, rel_seed_path: str, doc: dict[str, Any]) -> str:
    if doc.get("error"):
        return f"[{idx}/{total}] {rel_seed_path}: ERROR {doc['error']}"
    ag = doc.get("eval_agree")
    ag_s = f"{float(ag):.3f}" if ag is not None else "n/a"
    hf = doc.get("hole_fraction")
    hf_s = f"{float(hf) * 100:.1f}%" if hf is not None else "n/a"
    py_s = str(doc.get("py_verified"))
    el = float(doc.get("elapsed_s") or 0.0)
    return f"[{idx}/{total}] {rel_seed_path}: agree={ag_s}, holes={hf_s}, py_ok={py_s}, {el:.1f}s"


def export_decompiled(
    export_dir: str | Path = "export/tga-algzoo",
    *,
    suite: str = "all",
    best_only: bool = True,
    tasks: list[str] | None = None,
    cells: list[str] | None = None,
    workers: int = 8,
    threads: int = 1,
    n_samples: int = 256,
    seed: int = 0,
    dtype: str = "fp32",
    device: str = "cpu",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Decompile and detranspile exported models and write `<export_dir>/decompile_index.json`."""
    if suite not in ("all", "zoo", "census"):
        raise ValueError(f"Unknown suite {suite!r}; expected 'all', 'zoo', or 'census'")

    root = Path(export_dir)
    suite_specs: list[tuple[str, Path]] = []
    if suite in ("all", "zoo"):
        suite_specs.append(("zoo", root / "index.json"))
    if suite in ("all", "census"):
        suite_specs.append(("census", root / "census_index.json"))

    task_filter = set(tasks) if tasks else None
    cell_filter = set(cells) if cells else None

    loaded_cells: list[tuple[str, dict[str, Any]]] = []
    seen_cell_paths: set[str] = set()
    any_index_found = False

    for s_name, idx_path in suite_specs:
        if not idx_path.exists():
            if suite != "all":
                raise FileNotFoundError(f"Missing {idx_path.name} in {root}")
            continue
        any_index_found = True
        rows = json.loads(idx_path.read_text())
        for entry in rows:
            cell_path = str(entry["path"])
            if cell_path in seen_cell_paths:
                continue
            if task_filter is not None and entry.get("task") not in task_filter:
                continue
            if cell_filter is not None and (
                entry.get("cell") not in cell_filter and cell_path not in cell_filter
            ):
                continue
            seen_cell_paths.add(cell_path)
            loaded_cells.append((s_name, entry))

    if not any_index_found:
        raise FileNotFoundError(f"No index.json or census_index.json found in {root}")

    # Collect deduplicated (path, seed) jobs while preserving cell -> seeds mapping.
    jobs: list[tuple[str, str, str, int, int, int, str, str, bool, int]] = []
    job_rel_paths: dict[tuple[str, int], str] = {}
    cell_seed_plans: list[tuple[str, dict[str, Any], list[tuple[int, str]]]] = []

    for s_name, entry in loaded_cells:
        cell_path = str(entry["path"])
        task = str(entry["task"])
        selected = _select_cell_seeds(entry, best_only=best_only)
        cell_seed_plans.append((s_name, entry, selected))
        for s_id, s_rel in selected:
            key = (cell_path, s_id)
            if key in job_rel_paths:
                continue
            job_rel_paths[key] = s_rel
            jobs.append(
                (
                    str(root / s_rel),
                    cell_path,
                    task,
                    s_id,
                    n_samples,
                    seed,
                    dtype,
                    device,
                    overwrite,
                    threads,
                )
            )

    results: dict[tuple[str, int], dict[str, Any]] = {}
    total = len(jobs)

    if total > 0:
        if workers > 1 and total > 1:
            mp_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                fut_to_job = {pool.submit(_decompile_worker, j): j for j in jobs}
                for done_i, fut in enumerate(as_completed(fut_to_job), start=1):
                    j = fut_to_job[fut]
                    c_path, task, s_id = j[1], j[2], j[3]
                    try:
                        res_c_path, res_s_id, doc = fut.result()
                    except Exception as exc:
                        res_c_path, res_s_id = c_path, s_id
                        doc = _error_seed_doc(task, s_id, exc, root=root)
                    results[(res_c_path, res_s_id)] = doc
                    print(_fmt_progress(done_i, total, job_rel_paths[(res_c_path, res_s_id)], doc), flush=True)
        else:
            if threads > 0:
                torch.set_num_threads(threads)
            for done_i, j in enumerate(jobs, start=1):
                c_path, task, s_id = j[1], j[2], j[3]
                try:
                    res_c_path, res_s_id, doc = _decompile_worker(j)
                except Exception as exc:
                    res_c_path, res_s_id = c_path, s_id
                    doc = _error_seed_doc(task, s_id, exc, root=root)
                results[(res_c_path, res_s_id)] = doc
                print(_fmt_progress(done_i, total, job_rel_paths[(res_c_path, res_s_id)], doc), flush=True)

    cell_rows: list[dict[str, Any]] = []
    for s_name, entry, selected in cell_seed_plans:
        cell_path = str(entry["path"])
        model_cfg = entry.get("model_config") if isinstance(entry.get("model_config"), dict) else {}
        seed_rows = [
            _compact_seed_row(s_id, s_rel, results[(cell_path, s_id)])
            for s_id, s_rel in selected
            if (cell_path, s_id) in results
        ]
        if not seed_rows:
            continue

        best_seed = entry.get("best_seed")
        rep = next((s for s in seed_rows if best_seed is not None and s["seed"] == int(best_seed)), seed_rows[0])
        cell_rec: dict[str, Any] = {
            "suite": s_name,
            "cell": str(entry.get("cell") or cell_path.replace("/", "_")),
            "path": cell_path,
            "task": str(entry["task"]),
            "arch": str(entry.get("arch") or model_cfg.get("arch") or ""),
            "seq_len": int(entry.get("seq_len") or model_cfg.get("seq_len") or 0),
            "d_model": int(entry.get("d_model") or model_cfg.get("d_model") or entry.get("arc_hidden_size") or 0),
            "best_seed": int(best_seed) if best_seed is not None else rep["seed"],
            "eval_agree": rep["eval_agree"],
            "hole_fraction": rep["hole_fraction"],
            "check_issues": rep["check_issues"],
            "py_verified": rep["py_verified"],
            "py_error": rep["py_error"],
            "program_dof": rep["program_dof"],
            "bank_dof": rep["bank_dof"],
            "active_units": rep["active_units"],
            "edges_traced": rep["edges_traced"],
            "seeds": seed_rows,
        }
        if rep.get("error") is not None:
            cell_rec["error"] = rep["error"]
        cell_rows.append(cell_rec)

    out_path = root / "decompile_index.json"
    is_filtered = (suite != "all") or (tasks is not None) or (cells is not None)
    if is_filtered and out_path.exists():
        try:
            existing_doc = json.loads(out_path.read_text())
        except (OSError, json.JSONDecodeError):
            existing_doc = None
        if isinstance(existing_doc, dict) and isinstance(existing_doc.get("cells"), list):
            merged_by_key: dict[tuple[str, str], dict[str, Any]] = {}
            for old_cell in existing_doc["cells"]:
                if isinstance(old_cell, dict) and "suite" in old_cell and "path" in old_cell:
                    merged_by_key[(str(old_cell["suite"]), str(old_cell["path"]))] = old_cell
            for new_cell in cell_rows:
                merged_by_key[(str(new_cell["suite"]), str(new_cell["path"]))] = new_cell
            cell_rows = list(merged_by_key.values())

    cell_rows.sort(key=lambda r: (r["suite"], r["path"]))

    overall = _summarize_cells(cell_rows)
    by_suite: dict[str, dict[str, Any]] = {}
    for s_name in ("zoo", "census"):
        sub = [c for c in cell_rows if c["suite"] == s_name]
        if sub or suite == s_name:
            by_suite[s_name] = _summarize_cells(sub)

    suites_present = {str(c["suite"]) for c in cell_rows}
    summary_suite = "all" if len(suites_present) > 1 else suite

    index_doc = _json_safe(
        {
            "summary": {
                "suite": summary_suite,
                "best_only": best_only,
                "n_samples": n_samples,
                "seed": seed,
                "dtype": dtype,
                **overall,
                "by_suite": by_suite,
            },
            "cells": cell_rows,
        }
    )

    out_path.write_text(json.dumps(index_doc, indent=2) + "\n")
    return index_doc


__all__ = ["decompile_seed_dir", "export_decompiled"]
