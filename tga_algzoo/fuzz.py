"""Random programs, for testing the compiler and decompiler on more than the programs we wrote.

`random_program` draws a short program of the language (`program.py`) for a task: per-token maps,
counts, reductions and gathers over the sequences defined so far, then a return the task's
readout can hold. `fuzz` compiles a batch of them and reads every sequence off each compiled
model's residual stream against the program's own trace, so a failure names the statement whose
block went wrong.
"""

from __future__ import annotations

import random

import torch

from .program import Count, Gather, Let, Point, Program, Reduce, Seq, Value
from .tasks import get_task, input_vocab

FUZZ_TASKS = {  # task: n
    "sort": 5, "hist": 5, "mode": 6, "dyck": 6, "induction": 5, "argsort": 5, "2nd_argmax": 5,
}


class _Gen:
    def __init__(self, rng: random.Random, task: str, n: int):
        self.r, self.task, self.n = rng, task, n
        self.spec = get_task(task)
        self.discrete = self.spec.input_type == "discrete"
        self.vocab = input_vocab(task, n) if self.discrete else None
        self.cat = ["x"] if self.discrete else []   # sequences with few integer values
        self.num = [] if self.discrete else ["x"]   # other sequences
        self.k = 0

    def name(self, base: str) -> str:
        self.k += 1
        return f"{base}{self.k}"

    def seq(self, kinds=("cat", "num")) -> tuple[str, str]:
        pool = [(s, "cat") for s in self.cat if "cat" in kinds] + [(s, "num") for s in self.num if "num" in kinds]
        return self.r.choice(pool)

    # ------------------------------------------------------------------ per-token expressions (axis i)
    def cat_expr(self, depth: int = 2) -> str:
        """An expression with few integer values."""
        r = self.r
        if depth == 0 or r.random() < 0.3:
            c = r.random()
            if c < 0.6 and self.cat:
                return f"{r.choice(self.cat)}[i]"
            if c < 0.8:
                return r.choice(["i", "n - 1 - i", "(i + 1) % n"])
            return str(r.randint(0, 3))
        op = r.choice(["add", "mod", "cmp", "cmpnum", "if", "minmax", "table", "bool", "scale"])
        a = self.cat_expr(depth - 1)
        if op == "add":
            return f"{a} {r.choice(['+', '-'])} {self.cat_expr(depth - 1)}"
        if op == "scale":
            return f"{r.randint(2, 3)} * {a}"
        if op == "mod":
            return f"({a}) % {r.randint(2, 4)}"
        if op == "cmp":
            return f"({a} {r.choice(['==', '!=', '<', '>', '<=', '>='])} {self.cat_expr(depth - 1)})"
        if op == "cmpnum" and self.num:
            return f"({self.num_expr(depth - 1)} > {self.num_expr(depth - 1)})"
        if op == "if":
            return f"({a} if {self.cat_expr(depth - 1)} > {r.randint(0, 2)} else {self.cat_expr(depth - 1)})"
        if op == "minmax":
            return f"{r.choice(['min', 'max'])}({a}, {r.randint(0, 3)})"
        if op == "table":
            m = r.randint(2, 4)
            tab = {v: r.randint(0, 3) for v in range(m)}
            return f"{tab}[min(max({a}, 0), {m - 1})]"
        if op == "bool":
            return f"({self.cat_expr(depth - 1)} > 0 {r.choice(['and', 'or'])} {self.cat_expr(depth - 1)} > 0)"
        return a

    def num_expr(self, depth: int = 2) -> str:
        """An expression of the numerical sequences (and categoricals)."""
        r = self.r
        if not self.num:
            return self.cat_expr(depth)
        if depth == 0 or r.random() < 0.35:
            return f"{r.choice(self.num)}[i]"
        op = r.choice(["lin", "maxmin", "abs", "ifc", "prod", "sq", "gate"])
        a = self.num_expr(depth - 1)
        if op == "lin":
            return f"{a} {r.choice(['+', '-'])} {round(r.uniform(0.5, 2), 2)} * {self.num_expr(depth - 1)}"
        if op == "maxmin":
            return f"{r.choice(['max', 'min'])}({a}, {self.num_expr(depth - 1)})"
        if op == "abs":
            return f"abs({a})"
        if op == "ifc":
            return f"({a} if {self.cat_expr(1)} > 0 else {self.num_expr(depth - 1)})"
        if op == "prod":
            return f"{a} * {self.num_expr(depth - 1)}"
        if op == "sq":
            return f"({a}) ** 2"
        return f"{a} * {self.cat_expr(1)}"

    # ------------------------------------------------------------------ predicates (axes i, k)
    def pred(self) -> str:
        r = self.r
        parts = []
        for _ in range(r.choice([1, 1, 2])):
            c = r.random()
            if c < 0.35 and self.cat:
                s, t = r.choice(self.cat), r.choice(self.cat)
                parts.append(f"{s}[k] {r.choice(['==', '!=', '<', '>'])} {t}[i]")
            elif c < 0.5 and self.num:
                s = r.choice(self.num)
                parts.append(f"{s}[k] {r.choice(['<', '>'])} {s}[i]")
            elif c < 0.75:
                parts.append(r.choice(["k < i", "k <= i", "k != i", "k > i", "k == i - 1", "k == n - 1 - i"]))
            elif self.cat:
                s = r.choice(self.cat)
                parts.append(f"{s}[k] {r.choice(['==', '>', '<'])} {r.randint(0, 2)}")
            else:
                parts.append("k != i")
        return f" {r.choice(['and', 'or'])} ".join(parts) if len(parts) > 1 else parts[0]

    # ------------------------------------------------------------------ statements
    def stmt(self):
        r = self.r
        kind = r.choice(["let", "let", "count", "count", "reduce", "reduce", "gather"])
        if kind == "let":
            if self.num and r.random() < 0.4:
                st = Let(self.name("u"), self.num_expr())
                self.num.append(st.name)
                return st
            st = Let(self.name("c"), self.cat_expr())
            self.cat.append(st.name)
            return st
        if kind == "count":
            st = Count(self.name("n"), self.pred())
            self.cat.append(st.name)
            return st
        if kind == "gather":
            src, sk = self.seq()
            at = r.choice(["i - 1", "n - 1 - i", "(i + 1) % n", "0", "n - 1"] +
                          [f"{s}[i]" for s in self.cat if s != "x" or self.discrete])
            nm = self.name("g")
            (self.cat if sk == "cat" else self.num).append(nm)
            return Gather(nm, src, at)
        how = r.choice(["max", "min", "argmax", "argmin", "mean"])
        src, sk = self.seq()
        default = r.choice([0, -1]) if how in ("argmax", "argmin") else 0
        st = Reduce(self.name("r"), how, f"{src}[k]", self.pred(), default)
        if how in ("argmax", "argmin"):
            self.cat.append(st.name)
        else:
            (self.num if (how == "mean" or sk == "num") else self.cat).append(st.name)
        return st

    def ret(self, stmts: list):
        r, spec, n = self.r, self.spec, self.n
        classes = spec.n_classes(n, self.vocab)
        if spec.task_type != "dist":
            s = r.choice(self.num + self.cat)
            return stmts, Value(f"{s}[j]")
        if spec.readout == "last" and classes == n and r.random() < 0.5:
            parts = [f"{r.choice(['', '-'])}{self.seq()[0]}[j]" for _ in range(r.choice([1, 1, 2]))]
            return stmts, Point(parts[0] if len(parts) == 1 else "(" + ", ".join(parts) + ")")
        out = self.name("out")
        stmts.append(Let(out, f"({self.cat_expr()}) % {classes}"))
        return stmts, (Seq if spec.readout == "all" else Value)(f"{out}[j]")


def random_program(seed: int, task: str | None = None, n: int | None = None, n_stmts: tuple = (2, 5)) -> Program:
    rng = random.Random(seed)
    task = task or rng.choice(sorted(FUZZ_TASKS))
    n = n or FUZZ_TASKS.get(task, 5)
    g = _Gen(rng, task, n)
    stmts = [g.stmt() for _ in range(rng.randint(*n_stmts))]
    stmts, ret = g.ret(stmts)
    return Program(task, n, stmts, ret, f"fuzz{seed}")


def _ok_values(prog: Program, x: torch.Tensor) -> bool:
    """Programs whose values stay finite and small."""
    tr = prog.trace(x)
    for v in tr.values():
        v = v.double()
        if not bool(torch.isfinite(v).all()) or float(v.abs().max()) > 1e3:
            return False
    return True


def fuzz(n_programs: int = 200, seed0: int = 0, tol: float = 0.05) -> list[dict]:
    """Compile random programs and compare every sequence with the program's trace. A sequence fails
    when more than 0.5% of its tokens are off by more than `tol` times its spread (plus 0.05)."""
    from .compile import CompileError, check, trace_errors
    from .tasks import sample_batch, step_generator

    rows = []
    for seed in range(seed0, seed0 + n_programs):
        prog = random_program(seed)
        x = sample_batch(prog.task, prog.n, 2048, generator=step_generator(70_000 + seed, 0))[0]
        if not _ok_values(prog, x):
            rows.append({"seed": seed, "task": prog.task, "status": "skipped"})
            continue
        try:
            errs = trace_errors(prog)
        except CompileError as e:
            rows.append({"seed": seed, "task": prog.task, "status": "unsupported", "why": str(e)[:200]})
            continue
        bad = {k: v for k, v in errs.items() if v["bad"] > 0.005}
        row = {"seed": seed, "task": prog.task, "status": "ok" if not bad else "wrong", "bad": bad}
        if not bad:
            from .compile import compile_program
            row["check"] = check(prog, compile_program(prog), n_samples=8192)
        rows.append(row)
    return rows
