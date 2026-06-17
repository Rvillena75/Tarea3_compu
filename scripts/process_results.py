#!/usr/bin/env python3
"""Process NMF experiment JSON files into CSV, Markdown tables and plots."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


PROFILE_KEYS = ["gram_H", "AH", "solve_W", "gram_W", "ATW", "solve_H", "error"]


def analysis_subset(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    main = [r for r in rows if r["kind"] == "main_sweep"]
    if main:
        return main
    if not rows:
        return []
    max_size = max(r["m"] * r["n"] for r in rows)
    largest = [r for r in rows if r["m"] * r["n"] == max_size]
    largest64 = [r for r in largest if r.get("dtype") == "float64"]
    return largest64 or largest


def as_int(value: Any, default: int | None = None) -> int | None:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_float(value: Any, default: float = math.nan) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_runs(paths: list[Path]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for path in paths:
        files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
        for file in files:
            try:
                with file.open("r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[warn] skipping {file}: {exc}")
                continue
            runs.append(flatten_run(data, file))
    return runs


def flatten_run(data: dict[str, Any], source: Path) -> dict[str, Any]:
    config = data.get("config", {})
    result = data.get("result", {})
    profile = data.get("profile", {})
    final_norms = result.get("final_norms", {})
    initial_norms = result.get("initial_norms", {})

    pr = as_int(config.get("pr"), 1) or 1
    pc = as_int(config.get("pc"), 1) or 1
    processes = as_int(config.get("processes"), pr * pc) or (pr * pc)
    threads = as_int(config.get("slurm_cpus_per_task"))
    if threads is None:
        threads = as_int(config.get("omp_num_threads"), 1) or 1
    total_cpus = processes * threads
    label = config.get("experiment_label") or f"{pr}x{pc}_T{threads}"
    kind = config.get("experiment_kind") or "local_or_manual"

    row = {
        "source": str(source),
        "label": label,
        "kind": kind,
        "m": as_int(config.get("m"), 0) or 0,
        "n": as_int(config.get("n"), 0) or 0,
        "k": as_int(config.get("k"), 0) or 0,
        "dtype": config.get("dtype") or "",
        "pr": pr,
        "pc": pc,
        "processes": processes,
        "threads": threads,
        "total_cpus": total_cpus,
        "nodes": as_int(config.get("slurm_job_num_nodes"), 1) or 1,
        "ntasks_per_socket": config.get("ntasks_per_socket") or "",
        "iterations": as_int(result.get("iterations"), 0) or 0,
        "total_time": as_float(result.get("total_time")),
        "time_per_iter": as_float(result.get("time_per_iter")),
        "generation_time": as_float(result.get("generation_time")),
        "error_rel": as_float(result.get("error_rel")),
        "norm_A_initial": as_float(initial_norms.get("norm_A")),
        "norm_W_initial": as_float(initial_norms.get("norm_W")),
        "norm_H_initial": as_float(initial_norms.get("norm_H")),
        "norm_A": as_float(final_norms.get("norm_A")),
        "norm_W": as_float(final_norms.get("norm_W")),
        "norm_H": as_float(final_norms.get("norm_H")),
        "slurm_job_id": config.get("slurm_job_id") or "",
        "nodelist": config.get("slurm_nodelist") or "",
    }
    for key in PROFILE_KEYS + ["iteration_total"]:
        row[f"profile_{key}"] = as_float(profile.get(key), 0.0)
    return row


def sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    label = str(row["label"])
    cfg_num = 999
    if label.startswith("c"):
        head = label.split("_", 1)[0][1:]
        if head.isdigit():
            cfg_num = int(head)
    return (str(row["kind"]), cfg_num, row["pr"], row["pc"], row["threads"], label)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def md_table(rows: list[list[Any]], headers: list[str]) -> str:
    def fmt(value: Any) -> str:
        if isinstance(value, float):
            if math.isnan(value):
                return ""
            if abs(value) >= 100:
                return f"{value:.2f}"
            if abs(value) >= 1:
                return f"{value:.4f}"
            return f"{value:.3e}"
        return str(value)

    table = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        table.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(table)


def write_tables(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# Tablas de resultados NMF")
    lines.append("")
    lines.append(f"Archivos procesados: {len(rows)}")
    lines.append("")

    if not rows:
        lines.append("No hay resultados JSON disponibles todavia.")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    main_rows = [
        [
            r["label"],
            r["kind"],
            r["dtype"],
            r["pr"],
            r["pc"],
            r["threads"],
            r["processes"],
            r["total_cpus"],
            r["nodes"],
            r["iterations"],
            r["total_time"],
            r["time_per_iter"],
            r["error_rel"],
            r["norm_A"],
            r["norm_W"],
            r["norm_H"],
        ]
        for r in rows
    ]
    lines.append("## Resumen por corrida")
    lines.append("")
    lines.append(
        md_table(
            main_rows,
            [
                "label",
                "tipo",
                "dtype",
                "pr",
                "pc",
                "T",
                "p",
                "CPUs",
                "nodos",
                "iter",
                "tiempo_total_s",
                "tiempo_iter_s",
                "error_rel",
                "norm_A",
                "norm_W",
                "norm_H",
            ],
        )
    )
    lines.append("")

    analysis_rows = analysis_subset(rows)
    best = min(analysis_rows, key=lambda r: r["time_per_iter"])
    profile_total = best.get("profile_iteration_total", 0.0) or sum(best.get(f"profile_{k}", 0.0) for k in PROFILE_KEYS)
    profile_rows = []
    for key in PROFILE_KEYS:
        value = best.get(f"profile_{key}", 0.0)
        profile_rows.append([key, value, 100.0 * value / profile_total if profile_total else math.nan])
    lines.append("## Perfil de la mejor corrida")
    lines.append("")
    lines.append(f"Mejor corrida por tiempo por iteracion: `{best['label']}`.")
    lines.append("")
    lines.append(md_table(profile_rows, ["fase", "tiempo_s", "porcentaje"]))
    lines.append("")

    four_proc = [r for r in rows if r["processes"] == 4 and r["kind"] == "main_sweep"]
    if four_proc:
        lines.append("## Comparacion de forma de grilla con 4 procesos")
        lines.append("")
        lines.append(
            md_table(
                [[r["label"], r["pr"], r["pc"], r["threads"], r["time_per_iter"], r["error_rel"]] for r in four_proc],
                ["label", "pr", "pc", "T", "tiempo_iter_s", "error_rel"],
            )
        )
        lines.append("")

    numa = [r for r in rows if r["kind"] == "numa"]
    if numa:
        lines.append("## Comparacion NUMA")
        lines.append("")
        lines.append(
            md_table(
                [[r["label"], r["ntasks_per_socket"], r["time_per_iter"], r["total_time"], r["error_rel"]] for r in numa],
                ["label", "ntasks_per_socket", "tiempo_iter_s", "tiempo_total_s", "error_rel"],
            )
        )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def annotate_bars(ax: Any, bars: Any) -> None:
    for bar in bars:
        height = bar.get_height()
        if math.isfinite(height):
            ax.annotate(
                f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )


def plot_total_time(rows: list[dict[str, Any]], out: Path) -> None:
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    labels = [str(r["label"]) for r in rows]
    values = [r["total_time"] for r in rows]
    bars = ax.bar(range(len(rows)), values, color="#3b82f6")
    ax.set_ylabel("Tiempo total [s]")
    ax.set_title("Tiempo total por configuracion")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, rotation=60, ha="right")
    annotate_bars(ax, bars)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_time_per_iter(rows: list[dict[str, Any]], out: Path) -> None:
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    labels = [str(r["label"]) for r in rows]
    values = [r["time_per_iter"] for r in rows]
    bars = ax.bar(range(len(rows)), values, color="#16a34a")
    ax.set_ylabel("Tiempo por iteracion [s]")
    ax.set_title("Tiempo por iteracion por configuracion")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, rotation=60, ha="right")
    annotate_bars(ax, bars)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_speedup(rows: list[dict[str, Any]], out: Path) -> None:
    main = [r for r in rows if math.isfinite(r["total_time"])]
    if not main:
        return
    base_candidates = [r for r in main if r["total_cpus"] == 1]
    base = min(base_candidates or main, key=lambda r: r["total_time"])
    t1 = base["total_time"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for grid in sorted({f"{r['pr']}x{r['pc']}" for r in main}):
        group = sorted([r for r in main if f"{r['pr']}x{r['pc']}" == grid], key=lambda r: r["total_cpus"])
        ax.plot(
            [r["total_cpus"] for r in group],
            [t1 / r["total_time"] for r in group],
            marker="o",
            label=grid,
        )
    max_cpu = max(r["total_cpus"] for r in main)
    ax.plot([1, max_cpu], [1, max_cpu], "--", color="gray", label="ideal")
    ax.set_xlabel("CPUs totales")
    ax.set_ylabel("Speedup vs. mejor corrida de 1 CPU")
    ax.set_title("Speedup fuerte")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_profile(rows: list[dict[str, Any]], out: Path) -> None:
    if not rows:
        return
    best = min(rows, key=lambda r: r["time_per_iter"])
    values = [best.get(f"profile_{key}", 0.0) for key in PROFILE_KEYS]
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(PROFILE_KEYS, values, color="#f97316")
    ax.set_ylabel("Tiempo acumulado [s]")
    ax.set_title(f"Perfil de fases: {best['label']}")
    ax.tick_params(axis="x", rotation=35)
    annotate_bars(ax, bars)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_grid_shape(rows: list[dict[str, Any]], out: Path) -> None:
    group = [r for r in rows if r["processes"] == 4 and r["kind"] == "main_sweep"]
    if not group:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for t in sorted({r["threads"] for r in group}):
        rows_t = sorted([r for r in group if r["threads"] == t], key=lambda r: (r["pr"], r["pc"]))
        ax.plot([f"{r['pr']}x{r['pc']}" for r in rows_t], [r["time_per_iter"] for r in rows_t], marker="o", label=f"T={t}")
    ax.set_xlabel("Forma de grilla pr x pc")
    ax.set_ylabel("Tiempo por iteracion [s]")
    ax.set_title("Efecto de la forma de grilla con 4 procesos")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_numa(rows: list[dict[str, Any]], out: Path) -> None:
    numa = [r for r in rows if r["kind"] == "numa"]
    if not numa:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [str(r["label"]).replace("c", "", 1) for r in numa]
    values = [r["time_per_iter"] for r in numa]
    bars = ax.bar(range(len(numa)), values, color="#9333ea")
    ax.set_ylabel("Tiempo por iteracion [s]")
    ax.set_title("Comparacion NUMA")
    ax.set_xticks(range(len(numa)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    annotate_bars(ax, bars)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_plots(rows: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    main = analysis_subset(rows)
    plot_total_time(main, out_dir / "time_total.png")
    plot_time_per_iter(main, out_dir / "time_per_iter.png")
    plot_speedup(main, out_dir / "speedup.png")
    plot_profile(main, out_dir / "profile_best.png")
    plot_grid_shape(rows, out_dir / "grid_shape_4proc.png")
    plot_numa(rows, out_dir / "numa.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process NMF result JSON files")
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        default=None,
        help="JSON file or directory. Can be passed multiple times.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("results/processed"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    inputs = args.input or [Path("results/cluster/json"), Path("results/smoke")]
    rows = sorted(load_runs(inputs), key=sort_key)
    write_csv(rows, args.out_dir / "results.csv")
    write_tables(rows, args.out_dir / "tables.md")
    write_plots(rows, args.out_dir / "plots")
    print(f"processed {len(rows)} result files into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
