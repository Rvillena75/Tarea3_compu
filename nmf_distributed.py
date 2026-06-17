#!/usr/bin/env python3
"""Distributed NMF by ALS on a 2D MPI process grid.

Each MPI rank (i, j) owns A_ij, W_i and H_j.  The implementation follows the
2D block matrix-vector pattern from the course notes: partial dense products
are computed with NumPy/BLAS locally and combined with MPI collectives on row
or column communicators.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from mpi4py import MPI as _MPI
except ImportError:  # Allows local p=1 smoke tests on machines without MPI.
    _MPI = None

import numpy as np


MPI = _MPI


class SerialComm:
    """Small subset of mpi4py used for local single-process smoke tests."""

    def Get_rank(self) -> int:
        return 0

    def Get_size(self) -> int:
        return 1

    def Split(self, color: int, key: int) -> "SerialComm":
        _ = (color, key)
        return self

    def Barrier(self) -> None:
        return None

    def Bcast(self, buf: np.ndarray, root: int = 0) -> None:
        _ = (buf, root)
        return None

    def Allreduce(self, sendbuf: np.ndarray, recvbuf: np.ndarray, op: Any = None) -> None:
        _ = op
        np.copyto(recvbuf, sendbuf)

    def Reduce(self, sendbuf: np.ndarray, recvbuf: np.ndarray | None, op: Any = None, root: int = 0) -> None:
        _ = (op, root)
        if recvbuf is not None:
            np.copyto(recvbuf, sendbuf)


def wtime() -> float:
    if MPI is not None:
        return MPI.Wtime()
    return time.perf_counter()


@dataclass(frozen=True)
class Grid:
    pr: int
    pc: int
    row: int
    col: int
    row_comm: Any
    col_comm: Any


@dataclass(frozen=True)
class Block:
    start: int
    stop: int

    @property
    def size(self) -> int:
        return self.stop - self.start


def block_bounds(length: int, parts: int, index: int) -> Block:
    """Return a balanced contiguous block [start, stop)."""

    q, r = divmod(length, parts)
    start = index * q + min(index, r)
    stop = start + q + (1 if index < r else 0)
    return Block(start=start, stop=stop)


def create_grid(comm: Any, pr: int, pc: int) -> Grid:
    rank = comm.Get_rank()
    size = comm.Get_size()
    if pr <= 0 or pc <= 0:
        raise ValueError("pr and pc must be positive")
    if pr * pc != size:
        raise ValueError(f"pr*pc must equal MPI size ({pr}*{pc} != {size})")

    row = rank // pc
    col = rank % pc

    # Same convention requested in the assignment statement.
    row_comm = comm.Split(row, col)
    col_comm = comm.Split(col, row)

    return Grid(pr=pr, pc=pc, row=row, col=col, row_comm=row_comm, col_comm=col_comm)


def dtype_from_name(name: str) -> np.dtype:
    if name == "float32":
        return np.dtype(np.float32)
    if name == "float64":
        return np.dtype(np.float64)
    raise ValueError("dtype must be float32 or float64")


def generate_factor_rows(n_rows: int, k: int, seed: int, block: Block, dtype: np.dtype) -> np.ndarray:
    """Generate a deterministic row slice of a globally seeded random matrix."""

    rng = np.random.default_rng(seed)
    full = rng.random((n_rows, k)).astype(np.float32, copy=False)
    if dtype == np.dtype(np.float64):
        full = full.astype(np.float64, copy=False)
    return np.ascontiguousarray(full[block.start : block.stop])


def generate_A_block(
    m: int,
    n: int,
    k_true: int,
    seed: int,
    row_block: Block,
    col_block: Block,
    dtype: np.dtype,
) -> np.ndarray:
    """Generate only A_ij while matching the serial generator for float32."""

    rng_w = np.random.default_rng(seed)
    w_true = rng_w.random((m, k_true)).astype(np.float32, copy=False)

    rng_h = np.random.default_rng(seed + 1)
    h_true = rng_h.random((n, k_true)).astype(np.float32, copy=False)

    a_block = w_true[row_block.start : row_block.stop] @ h_true[col_block.start : col_block.stop].T
    a_block = a_block.astype(np.float32, copy=False)

    for local_r, global_r in enumerate(range(row_block.start, row_block.stop)):
        rng_noise = np.random.default_rng(seed * 1000 + global_r)
        noise_row = rng_noise.random(n).astype(np.float32, copy=False)
        a_block[local_r, :] += (0.01 * noise_row[col_block.start : col_block.stop]).astype(np.float32)

    np.maximum(a_block, np.float32(0.0), out=a_block)
    if dtype == np.dtype(np.float64):
        return np.ascontiguousarray(a_block.astype(np.float64))
    return np.ascontiguousarray(a_block)


def allreduce_sum(comm: Any, local: np.ndarray) -> np.ndarray:
    send = np.ascontiguousarray(local)
    recv = np.empty_like(send)
    op = MPI.SUM if MPI is not None else None
    comm.Allreduce(send, recv, op=op)
    return recv


def reduce_max_to_root(comm: Any, local: np.ndarray, root: int = 0) -> np.ndarray | None:
    send = np.ascontiguousarray(local)
    recv = np.empty_like(send) if comm.Get_rank() == root else None
    op = MPI.MAX if MPI is not None else None
    comm.Reduce(send, recv, op=op, root=root)
    return recv


def distributed_hth(H_j: np.ndarray, row_comm: Any) -> np.ndarray:
    """Compute global H.T @ H on each row communicator."""

    local = H_j.astype(np.float64, copy=False).T @ H_j.astype(np.float64, copy=False)
    return allreduce_sum(row_comm, local)


def distributed_wtw(W_i: np.ndarray, col_comm: Any) -> np.ndarray:
    """Compute global W.T @ W on each column communicator."""

    local = W_i.astype(np.float64, copy=False).T @ W_i.astype(np.float64, copy=False)
    return allreduce_sum(col_comm, local)


def distributed_ah(A_ij: np.ndarray, H_j: np.ndarray, row_comm: Any) -> np.ndarray:
    """Compute W_tilde_i = sum_j A_ij H_j."""

    local = A_ij @ H_j
    return allreduce_sum(row_comm, local)


def distributed_atw(A_ij: np.ndarray, W_i: np.ndarray, col_comm: Any) -> np.ndarray:
    """Compute H_tilde_j = sum_i A_ij.T W_i."""

    local = A_ij.T @ W_i
    return allreduce_sum(col_comm, local)


def solve_nonnegative(gram: np.ndarray, rhs: np.ndarray, eps: float, dtype: np.dtype) -> np.ndarray:
    """Solve gram X = rhs.T and project the transposed result to R_+."""

    k = gram.shape[0]
    system = gram + eps * np.eye(k, dtype=np.float64)
    x = np.linalg.solve(system, rhs.astype(np.float64, copy=False).T)
    result = np.maximum(0.0, x.T)
    return np.ascontiguousarray(result.astype(dtype, copy=False))


def local_error_sq(A_ij: np.ndarray, W_i: np.ndarray, H_j: np.ndarray, chunk_rows: int) -> float:
    total = np.float64(0.0)
    n_rows = A_ij.shape[0]
    ht = H_j.T
    for start in range(0, n_rows, chunk_rows):
        stop = min(start + chunk_rows, n_rows)
        recon = W_i[start:stop] @ ht
        diff = recon.astype(np.float64, copy=False)
        diff -= A_ij[start:stop].astype(np.float64, copy=False)
        total += np.sum(diff * diff, dtype=np.float64)
    return float(total)


def distributed_error(A_ij: np.ndarray, W_i: np.ndarray, H_j: np.ndarray, comm: Any, chunk_rows: int) -> float:
    local = np.array([local_error_sq(A_ij, W_i, H_j, chunk_rows)], dtype=np.float64)
    global_sq = allreduce_sum(comm, local)
    return float(math.sqrt(max(global_sq[0], 0.0)))


def distributed_norms(
    A_ij: np.ndarray,
    W_i: np.ndarray,
    H_j: np.ndarray,
    grid: Grid,
    comm: Any,
) -> dict[str, float]:
    """Return global Frobenius norms without double-counting replicated W/H."""

    local = np.array(
        [
            np.sum(A_ij.astype(np.float64, copy=False) ** 2, dtype=np.float64),
            np.sum(W_i.astype(np.float64, copy=False) ** 2, dtype=np.float64) if grid.col == 0 else 0.0,
            np.sum(H_j.astype(np.float64, copy=False) ** 2, dtype=np.float64) if grid.row == 0 else 0.0,
            np.sum(A_ij.astype(np.float64, copy=False), dtype=np.float64),
            np.sum(W_i.astype(np.float64, copy=False), dtype=np.float64) if grid.col == 0 else 0.0,
            np.sum(H_j.astype(np.float64, copy=False), dtype=np.float64) if grid.row == 0 else 0.0,
        ],
        dtype=np.float64,
    )
    global_values = allreduce_sum(comm, local)
    return {
        "norm_A": float(math.sqrt(global_values[0])),
        "norm_W": float(math.sqrt(global_values[1])),
        "norm_H": float(math.sqrt(global_values[2])),
        "sum_A": float(global_values[3]),
        "sum_W": float(global_values[4]),
        "sum_H": float(global_values[5]),
    }


def add_time(profile: dict[str, float], key: str, start: float) -> None:
    profile[key] = profile.get(key, 0.0) + (wtime() - start)


def nmf_als_distributed(
    A_ij: np.ndarray,
    W_i: np.ndarray,
    H_j: np.ndarray,
    grid: Grid,
    comm: Any,
    tol: float,
    max_iter: int,
    eps: float,
    chunk_rows: int,
    verbose: bool,
) -> tuple[np.ndarray, np.ndarray, int, float, dict[str, float], list[dict[str, float]]]:
    rank = comm.Get_rank()
    dtype = W_i.dtype
    prev_err: float | None = None
    err = float("nan")
    profile: dict[str, float] = {}
    history: list[dict[str, float]] = []
    n_iter = max_iter

    for it in range(max_iter):
        iter_t0 = wtime()

        t0 = wtime()
        GH = distributed_hth(H_j, grid.row_comm)
        add_time(profile, "gram_H", t0)

        t0 = wtime()
        W_tilde = distributed_ah(A_ij, H_j, grid.row_comm)
        add_time(profile, "AH", t0)

        t0 = wtime()
        W_i = solve_nonnegative(GH, W_tilde, eps, dtype)
        add_time(profile, "solve_W", t0)

        t0 = wtime()
        GW = distributed_wtw(W_i, grid.col_comm)
        add_time(profile, "gram_W", t0)

        t0 = wtime()
        H_tilde = distributed_atw(A_ij, W_i, grid.col_comm)
        add_time(profile, "ATW", t0)

        t0 = wtime()
        H_j = solve_nonnegative(GW, H_tilde, eps, dtype)
        add_time(profile, "solve_H", t0)

        t0 = wtime()
        err = distributed_error(A_ij, W_i, H_j, comm, chunk_rows)
        add_time(profile, "error", t0)

        delta = abs(err - prev_err) / prev_err if prev_err is not None else float("inf")
        prev_err = err
        iter_time = wtime() - iter_t0
        profile["iteration_total"] = profile.get("iteration_total", 0.0) + iter_time

        history.append(
            {
                "iter": it + 1,
                "error": err,
                "delta": None if math.isinf(delta) else delta,
                "time": iter_time,
            }
        )
        if rank == 0 and verbose:
            print(f"iter={it + 1:03d} error={err:.8e} delta={delta:.3e} time={iter_time:.4f}s", flush=True)

        if delta < tol:
            n_iter = it + 1
            break

    return W_i, H_j, n_iter, err, profile, history


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distributed NMF ALS with a 2D MPI grid")
    parser.add_argument("--pr", type=int, required=True, help="Number of process rows")
    parser.add_argument("--pc", type=int, required=True, help="Number of process columns")
    parser.add_argument("--m", type=int, default=20000)
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--k-true", type=int, default=None)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--error-chunk-rows", type=int, default=2048)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def get_world_comm() -> Any:
    if MPI is not None:
        return MPI.COMM_WORLD
    return SerialComm()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    comm = get_world_comm()
    rank = comm.Get_rank()
    size = comm.Get_size()

    if MPI is None and args.pr * args.pc != 1:
        print("mpi4py is not installed; only --pr 1 --pc 1 local smoke runs are possible.", file=sys.stderr)
        return 2

    try:
        grid = create_grid(comm, args.pr, args.pc)
    except ValueError as exc:
        if rank == 0:
            print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    if args.m <= 0 or args.n <= 0 or args.k <= 0 or args.max_iter <= 0:
        if rank == 0:
            print("m, n, k and max_iter must be positive", file=sys.stderr)
        return 2
    if args.error_chunk_rows <= 0:
        if rank == 0:
            print("error-chunk-rows must be positive", file=sys.stderr)
        return 2

    dtype = dtype_from_name(args.dtype)
    k_true = args.k if args.k_true is None else args.k_true
    row_block = block_bounds(args.m, args.pr, grid.row)
    col_block = block_bounds(args.n, args.pc, grid.col)

    if rank == 0:
        threads = os.environ.get("OMP_NUM_THREADS", "not-set")
        print(
            f"[nmf] p={size} grid={args.pr}x{args.pc} m={args.m} n={args.n} "
            f"k={args.k} dtype={dtype.name} OMP_NUM_THREADS={threads}",
            flush=True,
        )

    gen_t0 = wtime()
    A_ij = generate_A_block(args.m, args.n, k_true, args.seed, row_block, col_block, dtype)
    W_i = generate_factor_rows(args.m, args.k, 99, row_block, dtype)
    H_j = generate_factor_rows(args.n, args.k, 999, col_block, dtype)
    generation_time = wtime() - gen_t0

    initial_norms = distributed_norms(A_ij, W_i, H_j, grid, comm)
    if rank == 0:
        print(
            "[nmf] initial "
            f"norm_A={initial_norms['norm_A']:.6f} "
            f"norm_W={initial_norms['norm_W']:.6f} "
            f"norm_H={initial_norms['norm_H']:.6f}",
            flush=True,
        )

    comm.Barrier()
    total_t0 = wtime()
    W_i, H_j, n_iter, err, profile_local, history = nmf_als_distributed(
        A_ij=A_ij,
        W_i=W_i,
        H_j=H_j,
        grid=grid,
        comm=comm,
        tol=args.tol,
        max_iter=args.max_iter,
        eps=args.eps,
        chunk_rows=args.error_chunk_rows,
        verbose=args.verbose,
    )
    comm.Barrier()
    total_time_local = wtime() - total_t0

    final_norms = distributed_norms(A_ij, W_i, H_j, grid, comm)
    error_rel = err / final_norms["norm_A"]

    profile_keys = ["gram_H", "AH", "solve_W", "gram_W", "ATW", "solve_H", "error", "iteration_total"]
    profile_vec = np.array([profile_local.get(key, 0.0) for key in profile_keys], dtype=np.float64)
    profile_max = reduce_max_to_root(comm, profile_vec, root=0)
    total_max = reduce_max_to_root(comm, np.array([total_time_local, generation_time], dtype=np.float64), root=0)

    if rank == 0:
        assert profile_max is not None
        assert total_max is not None
        profile = {key: float(value) for key, value in zip(profile_keys, profile_max)}
        total_time = float(total_max[0])
        max_generation_time = float(total_max[1])
        result = {
            "config": {
                "m": args.m,
                "n": args.n,
                "k": args.k,
                "k_true": k_true,
                "pr": args.pr,
                "pc": args.pc,
                "processes": size,
                "dtype": dtype.name,
                "tol": args.tol,
                "max_iter": args.max_iter,
                "seed": args.seed,
                "eps": args.eps,
                "error_chunk_rows": args.error_chunk_rows,
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
                "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_nodeid": os.environ.get("SLURM_NODEID"),
                "slurm_nodelist": os.environ.get("SLURM_NODELIST"),
                "slurm_job_num_nodes": os.environ.get("SLURM_JOB_NUM_NODES"),
                "slurm_ntasks": os.environ.get("SLURM_NTASKS"),
                "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
                "slurm_ntasks_per_node": os.environ.get("SLURM_NTASKS_PER_NODE"),
                "experiment_label": os.environ.get("EXPERIMENT_LABEL"),
                "experiment_kind": os.environ.get("EXPERIMENT_KIND"),
                "ntasks_per_socket": os.environ.get("NTASKS_PER_SOCKET"),
            },
            "result": {
                "iterations": n_iter,
                "total_time": total_time,
                "time_per_iter": total_time / n_iter,
                "generation_time": max_generation_time,
                "final_error": err,
                "error_rel": error_rel,
                "initial_norms": initial_norms,
                "final_norms": final_norms,
            },
            "profile": profile,
            "history": history,
            "runtime": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor(),
                "hostname": platform.node(),
                "numpy": np.__version__,
                "mpi4py_available": MPI is not None,
            },
        }

        print(
            "RESULT "
            f"m={args.m} n={args.n} k={args.k} pr={args.pr} pc={args.pc} "
            f"p={size} threads={os.environ.get('OMP_NUM_THREADS', 'not-set')} "
            f"iter={n_iter} total_time={total_time:.6f} "
            f"time_per_iter={total_time / n_iter:.6f} "
            f"error_rel={error_rel:.8e} "
            f"norm_A={final_norms['norm_A']:.8e} "
            f"norm_W={final_norms['norm_W']:.8e} "
            f"norm_H={final_norms['norm_H']:.8e}",
            flush=True,
        )

        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            with args.output_json.open("w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
                f.write("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
