"""Programs over token sequences, in the shape a small TGA computes them.

A `Program` is a list of statements, each defining one per-token sequence, then a return. It is
written in Python syntax and prints as plain Python with `for` loops and `if` statements, which
runs on lists; the same program also runs batched on tensors, which is how it is checked against
a network and compiled into one (`compile.py`).

Statements (inside expressions, `x` is the input, `n` the length, and sequences are indexed by the
token they belong to: `i` for the token being defined, `k` for the token being looked at, `j` in
a return):

- `Count(name, where)`: `name[i]` = the number of tokens k with `where` (attention, then a map).
- `Reduce(name, how, of, where)`: `name[i]` = max / min / mean / sum of `of` over the tokens k
  with `where` (`default` if there are none) (attention).
- `Gather(name, of, at)`: `name[i] = of[at]`, following a pointer (attention to one key).
- `Let(name, expr)`: `name[i] = expr`, from token i's own sequences (an MLP or the embedding).

Returns:

- `Point(key)`: the token j with the largest `key` (a tuple compares lexicographically; the first
  such j). For tasks whose answer is a position.
- `Average(of, where)`: the mean of `of` over the tokens j with `where`. For scalar answers.
- `Sum(of)`: the sum of `of` over all tokens j, e.g. a weighted sum of values.
- `Decide(counts, tree)`: a decision tree over how many tokens have each flag in `counts` (0/1
  sequences), for answers read from a bag of token states. `tree` is {"return": a} or
  {"if": [name, t], "then": tree, "else": tree}, testing `sum(name) >= t`.
- `Value(of)`: `of` at the last token, for answers that are a value rather than a position.
- `Seq(of)`: `of` at every token, for tasks answered at every token (sorting, histograms).

Every statement carries an optional `note`: which layer and units carry it, printed as a comment.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

import torch


@dataclass
class Count:
    name: str
    where: str
    note: str = ""


@dataclass
class Reduce:
    name: str
    how: str  # max | min | mean | sum, or argmax | argmin (the position k)
    of: str
    where: str = "True"
    default: float = 0.0
    note: str = ""


@dataclass
class Gather:
    name: str
    of: str
    at: str
    note: str = ""


@dataclass
class Let:
    name: str
    expr: str
    note: str = ""


@dataclass
class Point:
    key: str
    note: str = ""


@dataclass
class Average:
    of: str
    where: str = "True"
    note: str = ""


@dataclass
class Sum:
    of: str
    note: str = ""


@dataclass
class Decide:
    counts: list
    tree: dict
    note: str = ""


@dataclass
class Value:
    of: str
    note: str = ""


@dataclass
class Seq:
    of: str
    note: str = ""


Stmt = Count | Reduce | Gather | Let
Ret = Point | Average | Sum | Decide | Value | Seq


def _tree_eval(tree: dict, c: dict[str, torch.Tensor], mask: torch.Tensor, out: torch.Tensor) -> None:
    if "return" in tree:
        out[mask] = tree["return"]
        return
    name, t = tree["if"]
    hit = c[name] >= t
    _tree_eval(tree["then"], c, mask & hit, out)
    _tree_eval(tree["else"], c, mask & ~hit, out)


def _tree_lines(tree: dict, depth: int) -> list[str]:
    pad = "    " * depth
    if "return" in tree:
        return [f"{pad}return {tree['return']}"]
    name, t = tree["if"]
    return ([f"{pad}if n_{name} >= {t}:"] + _tree_lines(tree["then"], depth + 1)
            + [f"{pad}else:"] + _tree_lines(tree["else"], depth + 1))


# ------------------------------------------------------------------------------------- batched evaluation
def _num(node):
    """Truth values are the integers 0 and 1, as in Python."""
    return ast.Call(ast.Name("_num", ast.Load()), [node], [])


class _Vectorize(ast.NodeTransformer):
    """Rewrite a Python expression over sequences into one over batched tensors."""

    def visit_Subscript(self, node):
        self.generic_visit(node)
        return ast.Call(ast.Name("_sub", ast.Load()), [node.value, node.slice], [])

    def visit_Compare(self, node):
        self.generic_visit(node)
        parts, left = [], node.left
        for op, right in zip(node.ops, node.comparators):
            if isinstance(op, (ast.In, ast.NotIn)):
                part = ast.Call(ast.Name("_isin", ast.Load()), [left, right], [])
                if isinstance(op, ast.NotIn):
                    part = ast.UnaryOp(ast.Invert(), part)
            else:
                part = ast.Compare(left, [op], [right])
            parts.append(part)
            left = right
        out = parts[0]
        for p in parts[1:]:
            out = ast.BinOp(out, ast.BitAnd(), p)
        return _num(out)

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        op = ast.BitAnd() if isinstance(node.op, ast.And) else ast.BitOr()
        out = ast.Call(ast.Name("_bool", ast.Load()), [node.values[0]], [])
        for v in node.values[1:]:
            out = ast.BinOp(out, op, ast.Call(ast.Name("_bool", ast.Load()), [v], []))
        return _num(out)

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Not):
            return _num(ast.UnaryOp(ast.Invert(), ast.Call(ast.Name("_bool", ast.Load()), [node.operand], [])))
        return node

    def visit_IfExp(self, node):
        self.generic_visit(node)
        return ast.Call(ast.Name("_where", ast.Load()), [node.test, node.body, node.orelse], [])

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "get":  # table.get(key, default)
            return ast.Call(ast.Name("_sub", ast.Load()), [node.func.value, *node.args], [])
        if isinstance(node.func, ast.Name) and node.func.id in ("min", "max", "abs", "int", "round"):
            node.func = ast.Name("_" + node.func.id, ast.Load())
        return node


_CODE: dict[str, object] = {}


class _Hoist(ast.NodeTransformer):
    """Replace large literal tables with names bound to their values, so compiling stays fast."""

    def __init__(self):
        self.consts = {}

    def visit_Dict(self, node):
        if len(node.keys) < 64:
            return self.generic_visit(node)
        name = f"_c{len(self.consts)}"
        self.consts[name] = ast.literal_eval(node)
        return ast.Name(name, ast.Load())


def _compiled(expr: str):
    """(code, constants) for an expression over sequences."""
    if expr not in _CODE:
        hoist = _Hoist()
        tree = hoist.visit(ast.parse(expr, mode="eval"))
        tree = ast.fix_missing_locations(_Vectorize().visit(tree))
        _CODE[expr] = (compile(tree, "<expr>", "eval"), hoist.consts)
    return _CODE[expr]


def _t(v, like: torch.Tensor) -> torch.Tensor:
    return v if isinstance(v, torch.Tensor) else torch.tensor(v, device=like.device)


class _Env:
    """Batched values: every sequence is [B, n]; index names are broadcastable aranges."""

    def __init__(self, x: torch.Tensor):
        self.B, self.n = x.shape
        self.seqs: dict[str, torch.Tensor] = {"x": x}
        self.device = x.device

    def ns(self, axes: str) -> dict:
        """Namespace for expressions over the given index names, e.g. 'ik' (query i, key k)."""
        n, dev = self.n, self.device
        X = self.seqs["x"]
        shape = [1] * (len(axes) + 1)
        ns = dict(self.seqs)
        for a_i, a in enumerate(axes):
            s = list(shape)
            s[a_i + 1] = n
            ns[a] = torch.arange(n, device=dev).view(s)
        B = self.B

        def _sub(V, I, default=0.0):
            if isinstance(V, dict):  # a table; keys it does not hold read `default`
                ints = all(isinstance(k, int) and k >= 0 for k in V)
                if ints and not isinstance(I, tuple) and not _t(I, X).is_floating_point():
                    I = _t(I, X).long()  # a lookup table over small non-negative integers
                    lut = torch.full((max(max(V) + 1, int(I.max()) + 1),), float(default), device=dev)
                    for key, val in V.items():
                        lut[key] = val
                    return lut[I.clamp_min(0)]
                # keys are numbers or tuples of numbers: each part snaps to the nearest key value
                # within a relative 1e-5, then rows match exactly
                cols = I if isinstance(I, tuple) else (I,)
                parts = torch.broadcast_tensors(*[_t(c, X).double().cpu() for c in cols])
                shape = parts[0].shape
                keys = torch.tensor([k if isinstance(k, tuple) else (k,) for k in V], dtype=torch.float64)
                keys = keys.reshape(len(V), -1)
                inf = torch.tensor([float("inf")], dtype=torch.float64)
                q = []
                for j, c in enumerate(parts):
                    kv = torch.cat([-inf, torch.unique(keys[:, j]), inf])
                    c = c.reshape(-1).contiguous()
                    at = torch.searchsorted(kv, c).clamp(1, len(kv) - 1)
                    lo, hi = kv[at - 1], kv[at]
                    pick = torch.where((c - lo).abs() <= (hi - c).abs(), lo, hi)
                    q.append(torch.where((c - pick).abs() <= 1e-5 * pick.abs().clamp_min(1.0), pick, inf))
                _, inv = torch.unique(torch.cat([keys, torch.stack(q, 1)]), dim=0, return_inverse=True)
                lut = torch.full((int(inv.max()) + 1,), float(default), dtype=torch.float64)
                lut[inv[: len(V)]] = torch.tensor([float(v) for v in V.values()], dtype=torch.float64)
                return lut[inv[len(V):]].reshape(shape).float().to(dev)
            I = _t(I, V).long()
            if I.dim() == 0:
                return V[:, I].view([B] + [1] * len(axes))
            I = I.expand([B] + list(I.shape[1:])) if I.shape[0] == 1 else I
            # broadcast I up to the full rank of the namespace
            while I.dim() < len(axes) + 1:
                I = I.unsqueeze(-1)
            return V.gather(1, I.reshape(B, -1).clamp(0, V.shape[1] - 1)).reshape(I.shape)

        def _isin(a, vals):
            a = _t(a, X)
            if a.dtype == torch.bool:
                a = a.long()
            return torch.isin(a, torch.tensor(list(vals), device=dev, dtype=a.dtype))

        ns.update(
            n=n,
            _sub=_sub,
            _isin=_isin,
            _bool=lambda v: _t(v, X).bool(),
            _where=lambda c, a, b: torch.where(_t(c, X).bool(), _t(a, X), _t(b, X)),
            _min=lambda a, b: torch.minimum(_t(a, X), _t(b, X)),
            _max=lambda a, b: torch.maximum(_t(a, X), _t(b, X)),
            _abs=lambda a: _t(a, X).abs(),
            _int=lambda a: _t(a, X).long(),
            _round=lambda a, d=0: torch.round(_t(a, X) * 10 ** d) / 10 ** d,
            _num=lambda a: _t(a, X).long() if _t(a, X).dtype == torch.bool else _t(a, X),
        )
        return ns

    def eval(self, expr: str, axes: str) -> torch.Tensor:
        code, consts = _compiled(expr)
        v = eval(code, {"__builtins__": {}}, {**self.ns(axes), **consts})
        return _t(v, self.seqs["x"]).expand([self.B] + [self.n] * len(axes))


@dataclass
class Program:
    """A program for one task and length. `run` is batched; `source` prints it as plain Python."""

    task: str
    n: int
    stmts: list = field(default_factory=list)
    ret: Ret | None = None
    name: str = "program"
    doc: str = ""

    def to_dict(self) -> dict:
        def one(s):
            d = {"type": type(s).__name__, **{k: v for k, v in s.__dict__.items()}}
            return d
        return {"task": self.task, "n": self.n, "name": self.name, "doc": self.doc,
                "stmts": [one(s) for s in self.stmts], "ret": one(self.ret) if self.ret is not None else None}

    @classmethod
    def from_dict(cls, d: dict) -> Program:
        kinds = {k.__name__: k for k in (Count, Reduce, Gather, Let, Point, Average, Sum, Decide, Value, Seq)}

        def one(e):
            e = dict(e)
            kind = kinds[e.pop("type")]
            return kind(**e)
        return cls(d["task"], d["n"], [one(e) for e in d["stmts"]], one(d["ret"]) if d["ret"] else None,
                   d.get("name", "program"), d.get("doc", ""))

    # --------------------------------------------------------------------------------- batched run
    def trace(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Every sequence the program defines, batched: name -> [B, n]."""
        env = _Env(x)
        for s in self.stmts:
            if isinstance(s, Count):
                env.seqs[s.name] = env.eval(s.where, "ik").long().sum(-1)
            elif isinstance(s, Reduce):
                w = env.eval(s.where, "ik").bool()
                of = env.eval(s.of, "ik").float()
                if s.how == "max":
                    v = of.masked_fill(~w, -float("inf")).amax(-1)
                elif s.how == "min":
                    v = of.masked_fill(~w, float("inf")).amin(-1)
                elif s.how in ("argmax", "argmin"):
                    sgn = 1.0 if s.how == "argmax" else -1.0
                    v = (sgn * of).masked_fill(~w, -float("inf")).argmax(-1)
                elif s.how in ("mean", "sum"):
                    tot = (of * w).sum(-1)
                    v = tot / w.sum(-1).clamp_min(1) if s.how == "mean" else tot
                else:
                    raise ValueError(f"unknown reduction {s.how!r}")
                env.seqs[s.name] = torch.where(w.any(-1), v, torch.full_like(v, int(s.default) if s.how.startswith("arg") else s.default))
            elif isinstance(s, Gather):
                at = env.eval(s.at, "i").long()
                env.seqs[s.name] = env.seqs[s.of].gather(1, at.clamp(0, self.n - 1))
            elif isinstance(s, Let):
                env.seqs[s.name] = env.eval(s.expr, "i")
            else:
                raise TypeError(s)
        self._env = env
        return env.seqs

    def run(self, x: torch.Tensor) -> torch.Tensor:
        """The answer per input: an index (Point, Decide) or a float (Average, Sum)."""
        self.trace(x)
        env, r = self._env, self.ret
        if isinstance(r, Point):
            keys = [env.eval(e, "j") for e in _tuple_parts(r.key)]
            alive = torch.ones(env.B, self.n, dtype=torch.bool, device=x.device)
            for kv in keys:
                kv = kv.float().masked_fill(~alive, -float("inf"))
                alive &= kv == kv.amax(-1, keepdim=True)
            return alive.float().argmax(-1)
        if isinstance(r, Average):
            w = env.eval(r.where, "j").bool()
            of = env.eval(r.of, "j").float()
            return (of * w).sum(-1) / w.sum(-1).clamp_min(1)
        if isinstance(r, Sum):
            return env.eval(r.of, "j").float().sum(-1)
        if isinstance(r, Decide):
            c = {name: env.seqs[name].long().sum(-1) for name in r.counts}
            out = torch.zeros(env.B, dtype=torch.long, device=x.device)
            _tree_eval(r.tree, c, torch.ones(env.B, dtype=torch.bool, device=x.device), out)
            return out
        if isinstance(r, (Value, Seq)):
            v = env.eval(r.of, "j")
            v = v.long() if v.dtype == torch.bool else v
            return v[:, -1] if isinstance(r, Value) else v
        raise TypeError(r)

    # --------------------------------------------------------------------------------- printing
    def source(self) -> str:
        """The program as plain Python, with for loops and if statements."""
        L = [f"def {self.name}(x):"]
        if self.doc:
            L.append(f'    """{self.doc}"""')
        L.append("    n = len(x)")
        for s in self.stmts:
            L.append("")
            if s.note:
                L += [f"    # {line}" for line in s.note.splitlines()]
            if isinstance(s, Count):
                L += [f"    {s.name} = [0] * n",
                      "    for i in range(n):",
                      "        for k in range(n):",
                      f"            if {s.where}:",
                      f"                {s.name}[i] += 1"]
            elif isinstance(s, Reduce) and s.how in ("argmax", "argmin"):
                f = "max" if s.how == "argmax" else "min"
                rng = "range(n)" if s.where.strip() == "True" else f"(k for k in range(n) if {s.where})"
                dflt = "" if s.where.strip() == "True" else f", default={int(s.default)}"
                L += [f"    {s.name} = [0] * n",
                      "    for i in range(n):",
                      f"        {s.name}[i] = {f}({rng}, key=lambda k: {s.of}{dflt})"]
            elif isinstance(s, Reduce):
                cond = "" if s.where.strip() == "True" else f" if {s.where}"
                agg = {"max": "max", "min": "min", "sum": "sum", "mean": "mean"}[s.how]
                L += [f"    {s.name} = [0.0] * n",
                      "    for i in range(n):",
                      f"        vals = [{s.of} for k in range(n){cond}]",
                      (f"        {s.name}[i] = sum(vals) / len(vals) if vals else {s.default!r}" if agg == "mean"
                       else f"        {s.name}[i] = {agg}(vals) if vals else {s.default!r}")]
            elif isinstance(s, Gather):
                L += [f"    {s.name} = [{s.of}[{s.at}] for i in range(n)]"]
            elif isinstance(s, Let):
                L += [f"    {s.name} = [{s.expr} for i in range(n)]"]
        r = self.ret
        L.append("")
        if r.note:
            L += [f"    # {line}" for line in r.note.splitlines()]
        if isinstance(r, Point):
            parts = _tuple_parts(r.key)
            if len(parts) == 1 and _is_condition(parts[0]):
                L += ["    for j in range(n):",
                      f"        if {parts[0]}:",
                      "            return j",
                      "    return 0"]
            else:
                L += [f"    return max(range(n), key=lambda j: {r.key})"]
        elif isinstance(r, Average):
            cond = "" if r.where.strip() == "True" else f" if {r.where}"
            L += [f"    picked = [{r.of} for j in range(n){cond}]",
                  "    return sum(picked) / len(picked) if picked else 0.0"]
        elif isinstance(r, Sum):
            L += [f"    return sum({r.of} for j in range(n))"]
        elif isinstance(r, Decide):
            L += [f"    n_{name} = sum({name})" for name in r.counts]
            L += _tree_lines(r.tree, 1)
        elif isinstance(r, Value):
            L += ["    j = n - 1", f"    return {r.of}"]
        elif isinstance(r, Seq):
            L += [f"    return [{r.of} for j in range(n)]"]
        return "\n".join(L) + "\n"

    def as_function(self):
        """The printed source, executed: a plain-Python function of a list."""
        ns: dict = {}
        exec(self.source(), {"__builtins__": __builtins__}, ns)  # noqa: S102 (runs the printed program)
        return ns[self.name]


def _tuple_parts(expr: str) -> list[str]:
    tree = ast.parse(expr.strip(), mode="eval").body
    if isinstance(tree, ast.Tuple):
        return [ast.unparse(e) for e in tree.elts]
    return [expr.strip()]


def _is_condition(expr: str) -> bool:
    body = ast.parse(expr, mode="eval").body
    return isinstance(body, (ast.Compare, ast.BoolOp)) or (isinstance(body, ast.UnaryOp) and isinstance(body.op, ast.Not))



def check_source(prog: Program, x: torch.Tensor, n_check: int = 200) -> float:
    """Fraction of inputs on which the printed Python agrees with the batched run."""
    fn = prog.as_function()
    xs = x[:n_check]
    batched = prog.run(xs)
    agree = 0
    for row, b in zip(xs.tolist(), batched.tolist()):
        out = fn(row)
        if isinstance(b, list):
            agree += all((abs(o - v) < 1e-4) if isinstance(v, float) else (o == v) for o, v in zip(out, b))
        else:
            agree += (abs(out - b) < 1e-4) if isinstance(b, float) else (out == b)
    return agree / len(xs)
