"""shrdlu: a circuit-layer symbolic language for bTGA, Hybrid, and bGDN (docs/shrdlu.md).

Provides:
- `Program` AST, parser (`parse_program`), and canonical s-expression formatter (`format_program`),
  sharing `asm.read` with etaoin.
- Standard macro expansion (`expand_macros`) covering all macros in `docs/shrdlu.md`.
- Static validation (NoPE `pos` scoping, architecture/flag checks), structural type inference,
  and strict DOF counting (`expr_dof`, `program_dof`) for decompiler compression gates.
- Vectorized exact symbolic evaluator (`eval_program`) in PyTorch across all `btga`, `hybrid`,
  and `bgdn` primitives.
"""

from __future__ import annotations

import copy
import math
import weakref
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

import torch
import torch.nn.functional as F

from . import asm
from .tasks import _S3_TABLE

ARCHES = ("btga", "hybrid", "bgdn")
STREAM_TYPES = ("real", "bool", "enum", "pos", "vec", "phase", "store", "logits")

_DEFAULT_SYMBOLS: dict[str, int] = {
    "'broken": 0,
    "'open": 1,
    "'balanced": 2,
}

_CHAR_LITERALS: dict[str, int] = {
    "#\\space": ord(" "),
    "#\\newline": ord("\n"),
    "#\\tab": ord("\t"),
}

_BIN_ARITH = {"+", "-", "*", "/", "%", "modulo", "min", "max"}
_CMP_OPS = {"=", "<>", "<", "<=", ">", ">="}
_SOFT_CMP_OPS = {"=~", "<>~", "<~", ">~"}
_BOOL_OPS = {"not", "and", "or", "xor"}
_KERNEL_HEADS = {"select", "select~", "-select", "-select~", "ema~"}


# --- AST & parsing -------------------------------------------------------------------------------

@dataclass
class Program:
    """A parsed `.shrdlu` circuit program."""

    arch: str
    n: int
    vocab: int | None
    out: int
    readout: str
    causal: bool
    nope: bool
    body: list[Any]
    macros: dict[str, Any] = field(default_factory=dict)
    tokenizer: str | None = None

    def copy(self) -> Program:
        return Program(
            arch=self.arch,
            n=self.n,
            vocab=self.vocab,
            out=self.out,
            readout=self.readout,
            causal=self.causal,
            nope=self.nope,
            body=copy.deepcopy(self.body),
            macros=copy.deepcopy(self.macros),
            tokenizer=self.tokenizer,
        )


@lru_cache(maxsize=8)
def _load_hf_tokenizer(tokenizer_id: str) -> Any | None:
    """Try loading a cached HuggingFace tokenizer locally without network access."""
    try:
        from transformers import AutoTokenizer  # type: ignore

        return AutoTokenizer.from_pretrained(tokenizer_id, local_files_only=True)
    except Exception:
        return None


@lru_cache(maxsize=16384)
def _encode_hf_token_cached(tokenizer_id: str, text: str) -> tuple[int, ...]:
    """Bounded module-level cache for HuggingFace tokenizer single-string encodings."""
    tok_obj = _load_hf_tokenizer(tokenizer_id)
    if tok_obj is None:
        return ()
    return tuple(int(i) for i in tok_obj.encode(text, add_special_tokens=False))


_TOK_OBJ_CACHE: weakref.WeakKeyDictionary[Any, dict[str, tuple[int, ...]]] = weakref.WeakKeyDictionary()
_TOK_OBJ_CACHE_MAX = 16384


def _encode_with_tok_obj(tok_obj: Any, text: str) -> tuple[int, ...]:
    """Bounded weak-keyed cache for encodings on an explicit tokenizer instance."""
    try:
        cache = _TOK_OBJ_CACHE.get(tok_obj)
        if cache is None:
            cache = {}
            _TOK_OBJ_CACHE[tok_obj] = cache
        res = cache.get(text)
        if res is not None:
            return res
        ids = tuple(int(i) for i in tok_obj.encode(text, add_special_tokens=False))
        if len(cache) >= _TOK_OBJ_CACHE_MAX:
            cache.clear()
        cache[text] = ids
        return ids
    except TypeError:
        return tuple(int(i) for i in tok_obj.encode(text, add_special_tokens=False))


def token_literal(
    tid: int,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> str | int:
    """Render token ID `tid` as a lossless double-quoted string literal when possible, else int."""
    if decode_token is None:
        return int(tid)
    try:
        s = decode_token(int(tid))
    except Exception:
        return int(tid)
    if not isinstance(s, str) or not s or "\ufffd" in s:
        return int(tid)
    if encode_token is not None:
        try:
            ids = encode_token(s)
            if list(ids) != [int(tid)]:
                return int(tid)
        except Exception:
            return int(tid)
    return asm.quote_str(s)


def _is_tok_lit(x: Any) -> bool:
    return asm.is_str_lit(x)


def _is_target_list(obj: Any) -> bool:
    return isinstance(obj, list) and (
        not obj
        or not isinstance(obj[0], str)
        or _is_sym(obj[0])
        or _is_char(obj[0])
        or _is_tok_lit(obj[0])
    )


def _as_int(v: Any, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not float(v).is_integer():
        raise SyntaxError(f"{what} must be an integer, got {v!r}")
    return int(v)


def _is_sym(x: Any) -> bool:
    return isinstance(x, str) and x.startswith("'") and len(x) > 1


def _is_char(x: Any) -> bool:
    return isinstance(x, str) and x.startswith("#\\") and len(x) >= 3


def _char_code(x: str) -> int:
    if x in _CHAR_LITERALS:
        return _CHAR_LITERALS[x]
    if len(x) == 3:
        return ord(x[2])
    raise SyntaxError(f"unknown character literal {x!r}")


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def parse_program(text: str, *, vocab: int | None = None) -> Program:
    """Parse a `.shrdlu` program string into a `Program`."""
    forms = asm.read(text)
    if not forms:
        raise SyntaxError("empty shrdlu program")
    macros: dict[str, Any] = {}
    prog_form = None
    for f in forms:
        if not isinstance(f, list) or not f:
            raise SyntaxError(f"expected s-expression at top level, got {f!r}")
        if f[0] == "define-syntax":
            if len(f) != 3 or not isinstance(f[1], str):
                raise SyntaxError(f"malformed define-syntax: {f!r}")
            macros[f[1]] = f[2]
        elif f[0] in ARCHES:
            if prog_form is not None:
                raise SyntaxError("multiple top-level architecture forms in shrdlu program")
            prog_form = f
        else:
            raise SyntaxError(f"unexpected top-level form {f[0]!r}; expected one of {ARCHES}")
    if prog_form is None:
        raise SyntaxError(f"missing top-level architecture form ({', '.join(ARCHES)})")

    arch = prog_form[0]
    header_arity = {"n": (2,), "in": (2,), "out": (2,), "readout": (2,), "tokenizer": (2, 3)}
    header_flags = {"val", "causal", "nope"}
    head: dict[str, Any] = {}
    body_start = 1
    for idx in range(1, len(prog_form)):
        item = prog_form[idx]
        if isinstance(item, str) and item in header_flags:
            head[item] = item
            body_start = idx + 1
        elif isinstance(item, list) and item and isinstance(item[0], str) and item[0] in header_arity:
            if len(item) not in header_arity[item[0]]:
                raise SyntaxError(f"malformed header item {item!r}")
            head[item[0]] = item
            body_start = idx + 1
        else:
            body_start = idx
            break
    else:
        body_start = len(prog_form)

    for req in ("n", "readout"):
        if req not in head:
            raise SyntaxError(f"({arch} ...) requires ({req} ...)")

    tokenizer_id: str | None = None
    if "tokenizer" in head:
        if "in" in head or "val" in head:
            raise SyntaxError(f"({arch} ...) cannot combine (tokenizer ...) with (in ...) or val")
        raw_tid = head["tokenizer"][1]
        if not isinstance(raw_tid, str):
            raise SyntaxError(f"tokenizer ID must be a string, got {raw_tid!r}")
        tokenizer_id = asm.unquote_str(raw_tid) if asm.is_str_lit(raw_tid) else raw_tid
        if len(head["tokenizer"]) == 3:
            vocab_v: int | None = _as_int(head["tokenizer"][2], "tokenizer vocab")
        elif vocab is not None:
            vocab_v = int(vocab)
        else:
            hf_tok = _load_hf_tokenizer(tokenizer_id)
            vocab_v = int(len(hf_tok)) if hf_tok is not None else 0
        out_v = _as_int(head["out"][1], "out") if "out" in head else int(vocab_v)
    else:
        if "out" not in head:
            raise SyntaxError(f"({arch} ...) requires (out ...) or (tokenizer ...)")
        if ("in" in head) == ("val" in head):
            raise SyntaxError(f"({arch} ...) requires exactly one of (in V), (tokenizer \"ID\"), or val")
        vocab_v = _as_int(head["in"][1], "in") if "in" in head else None
        if vocab_v is not None and vocab_v < 1:
            raise SyntaxError(f"in vocab must be >= 1, got {vocab_v}")
        out_v = _as_int(head["out"][1], "out")
        if out_v < 1:
            raise SyntaxError(f"out must be >= 1, got {out_v}")

    n = _as_int(head["n"][1], "n")
    if n < 1:
        raise SyntaxError(f"n must be >= 1, got {n}")
    readout = head["readout"][1]
    if readout not in ("last", "all"):
        raise SyntaxError(f"readout must be 'last' or 'all', got {readout!r}")
    causal = "causal" in head
    nope = "nope" in head
    if arch in ("hybrid", "bgdn"):
        causal = True
        nope = True

    body = prog_form[body_start:]
    if not body:
        raise SyntaxError(f"({arch} ...) has an empty body")

    return Program(
        arch=arch,
        n=n,
        vocab=vocab_v,
        out=out_v,
        readout=readout,
        causal=causal,
        nope=nope,
        body=body,
        macros=macros,
        tokenizer=tokenizer_id,
    )


def _fmt_atom(x: Any) -> str:
    if isinstance(x, bool):
        return "#t" if x else "#f"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if x.is_integer() and abs(x) < 1e9:
            return str(int(x))
        return asm.num(x)
    return str(x)


_MULTILINE_HEADS = ("cond", "case", "combine", "let", "let*")


def _ast_min_len(expr: Any, budget: int) -> int:
    """Fast lower bound on formatted char length, aborting once it exceeds `budget`."""
    if not isinstance(expr, list):
        return len(_fmt_atom(expr))
    if not expr:
        return 2
    total = 2 + (len(expr) - 1)
    if total > budget:
        return total
    for e in expr:
        total += _ast_min_len(e, budget - total)
        if total > budget:
            return total
    return total


def _try_format_flat(expr: Any, budget: int, width: int) -> str | None:
    """Format `expr` flat iff its formatted length is `<= budget`; abort early otherwise."""
    if budget < 0:
        return None
    if not isinstance(expr, list):
        s = _fmt_atom(expr)
        return s if len(s) <= budget else None
    if not expr:
        return "()" if budget >= 2 else None
    if expr[0] in _MULTILINE_HEADS:
        if _ast_min_len(expr, budget) > budget:
            return None
        s = format_expr(expr, 0, width)
        return s if len(s) <= budget else None
    n = len(expr)
    if 2 + (n - 1) + n > budget:
        return None
    rem = budget - 2 - (n - 1)
    parts: list[str] = []
    for i, e in enumerate(expr):
        s = _try_format_flat(e, rem - (n - 1 - i), width)
        if s is None:
            return None
        parts.append(s)
        rem -= len(s)
    return "(" + " ".join(parts) + ")"


def format_expr(expr: Any, indent: int = 0, width: int = 104) -> str:
    """Format a shrdlu s-expression cleanly."""
    if not isinstance(expr, list):
        return _fmt_atom(expr)
    if not expr:
        return "()"
    if expr[0] not in _MULTILINE_HEADS:
        flat = _try_format_flat(expr, width - indent, width)
        if flat is not None:
            return flat
    head = format_expr(expr[0], 0, width)
    pad = " " * (indent + 2)
    if expr[0] in ("boost", "suppress") and len(expr) in (3, 4):
        c_s = format_expr(expr[1], 0, width)
        if indent + len(head) + 2 + len(c_s) <= width + 16:
            t_s = format_expr(expr[2], 0, width)
            w_s = (" " + format_expr(expr[3], 0, width)) if len(expr) == 4 else ""
            return f"({head} {c_s}\n{pad}{t_s}{w_s})"
    if expr[0] in ("define", "define-rep", "lambda") and len(expr) >= 3:
        sig = format_expr(expr[1], 0, width)
        rest = "\n".join(pad + format_expr(e, indent + 2, width) for e in expr[2:])
        return f"({head} {sig}\n{rest})"
    if expr[0] in ("let", "let*") and len(expr) >= 3 and isinstance(expr[1], list):
        bpad = " " * (indent + len(head) + 3)
        binds = ("\n" + bpad).join(format_expr(b, indent + len(head) + 3, width) for b in expr[1])
        rest = "\n".join(pad + format_expr(e, indent + 2, width) for e in expr[2:])
        return f"({head} ({binds})\n{rest})"
    if expr[0] in ("cond", "case", "combine"):
        has_head_arg = (expr[0] == "case") or (expr[0] == "combine" and len(expr) >= 2 and not isinstance(expr[1], list))
        first_idx = 2 if has_head_arg else 1
        prefix = f"({head} {format_expr(expr[1], 0, width)}" if has_head_arg else f"({head}"
        lines = [prefix]
        for clause in expr[first_idx:]:
            lines.append(pad + format_expr(clause, indent + 2, width))
        return "\n".join(lines) + ")"
    lines = [f"({head}"]
    for arg in expr[1:]:
        lines.append(pad + format_expr(arg, indent + 2, width))
    return "\n".join(lines) + ")"


def format_program(prog: Program) -> str:
    """Format a `Program` as canonical `.shrdlu` source text."""
    if prog.tokenizer:
        io_part = f"(tokenizer {asm.quote_str(prog.tokenizer)})"
    else:
        inp = f"(in {prog.vocab})" if prog.vocab is not None else "val"
        io_part = f"{inp} (out {prog.out})"
    flags = []
    if prog.causal:
        flags.append("causal")
    if prog.nope:
        flags.append("nope")
    flag_s = (" " + " ".join(flags)) if flags else ""
    header = f"({prog.arch} (n {prog.n}) {io_part} (readout {prog.readout}){flag_s}"
    lines = [header]
    for item in prog.body:
        lines.append("  " + format_expr(item, indent=2))
    return "\n".join(lines) + ")\n"


# --- Macro expansion -----------------------------------------------------------------------------

class _MacroExpander:
    """Hygienic macro expander with gensym temp names and let-binding to avoid duplicate eval."""

    def __init__(self, n: int, *, keep_in_set: bool = False, keep_combine_targets: bool = False) -> None:
        self.n = n
        self.keep_in_set = keep_in_set
        self.keep_combine_targets = keep_combine_targets
        self._gid = 0

    def _gen(self, prefix: str) -> str:
        name = f"_{prefix}{self._gid}"
        self._gid += 1
        return name

    @staticmethod
    def _is_atomic(expr: Any) -> bool:
        return not isinstance(expr, list)

    def _bind_once(self, expr: Any, prefix: str, make_body) -> Any:
        if self._is_atomic(expr):
            return make_body(expr)
        tmp = self._gen(prefix)
        return ["let", [[tmp, expr]], make_body(tmp)]

    def expand(self, expr: Any, *, in_score: bool = False) -> Any:
        if not isinstance(expr, list) or not expr:
            return expr
        head = expr[0]
        if not isinstance(head, str):
            return [self.expand(e, in_score=in_score) for e in expr]

        if head in ("quote", "?"):
            return copy.deepcopy(expr)
        if head in ("define", "define-rep"):
            if len(expr) != 3 or not isinstance(expr[1], str):
                raise SyntaxError(f"malformed {head}: {expr!r}")
            return [head, expr[1], self.expand(expr[2])]
        if head in ("let", "let*"):
            if len(expr) < 3 or not isinstance(expr[1], list):
                raise SyntaxError(f"malformed {head}: {expr!r}")
            binds = [[b[0], self.expand(b[1])] for b in expr[1]]
            body = [self.expand(e) for e in expr[2:]]
            return [head, binds, *body]
        if head == "lambda":
            if len(expr) < 3 or not isinstance(expr[1], list):
                raise SyntaxError(f"malformed lambda: {expr!r}")
            return ["lambda", list(expr[1]), *(self.expand(e) for e in expr[2:])]
        if head == "cond":
            out = ["cond"]
            for cl in expr[1:]:
                if not isinstance(cl, list) or len(cl) != 2:
                    raise SyntaxError(f"malformed cond clause: {cl!r}")
                t = "else" if cl[0] == "else" else self.expand(cl[0])
                out.append([t, self.expand(cl[1])])
            return out
        if head == "case":
            if len(expr) < 3:
                raise SyntaxError(f"malformed case: {expr!r}")
            out = ["case", self.expand(expr[1])]
            for cl in expr[2:]:
                if not isinstance(cl, list) or len(cl) != 2:
                    raise SyntaxError(f"malformed case clause: {cl!r}")
                out.append([copy.deepcopy(cl[0]), self.expand(cl[1])])
            return out

        if head == "even?" and len(expr) == 2:
            return ["=", ["%", self.expand(expr[1], in_score=in_score), 2], 0]
        if head == "odd?" and len(expr) == 2:
            return ["=", ["%", self.expand(expr[1], in_score=in_score), 2], 1]
        if head == "sq" and len(expr) == 2:
            x = self.expand(expr[1], in_score=in_score)
            return ["*", x, copy.deepcopy(x)] if in_score else self._bind_once(x, "sq", lambda v: ["*", v, v])
        if head == "diff":
            if len(expr) == 2:
                x = self.expand(expr[1], in_score=in_score)
                return self._bind_once(x, "df", lambda v: ["-", v, ["shift", 1, v]])
            if len(expr) == 3:
                k = self.expand(expr[1], in_score=in_score)
                x = self.expand(expr[2], in_score=in_score)
                return self._bind_once(x, "df", lambda v: ["-", v, ["shift", k, v]])
            raise SyntaxError(f"malformed diff: {expr!r}")
        if head == "quantize" and len(expr) == 3:
            x = self.expand(expr[1])
            kmax = _as_int(expr[2], "quantize kmax")
            return ["bin", x, [i + 0.5 for i in range(kmax)]]
        if head == "prefix-sum" and len(expr) == 2:
            return ["accum", 1, self.expand(expr[1])]
        if head == "step-index" and len(expr) == 1:
            return ["-", ["accum", 1, 1], 1]
        if head == "reset-count" and len(expr) == 2:
            rst = self.expand(expr[1])
            return self._bind_once(rst, "rc", lambda r: ["accum", ["if", r, 0, 1], ["if", r, 0, 1]])
        if head == "latch" and len(expr) in (3, 4):
            w = self.expand(expr[1])
            val = self.expand(expr[2])
            if len(expr) == 3:
                return self._bind_once(w, "lw", lambda wb: ["accum", ["if", wb, 0, 1], ["if", wb, val, 0]])
            init = self.expand(expr[3])
            return self._bind_once(
                w, "lw",
                lambda wb: [
                    "if",
                    ["fetch", ["select", ["key", wb]], wb, "#f"],
                    ["accum", ["if", wb, 0, 1], ["if", wb, val, 0]],
                    init,
                ],
            )
        if head == "latch~" and len(expr) == 3:
            g = self.expand(expr[1])
            val = self.expand(expr[2])
            return self._bind_once(g, "lg", lambda gb: ["accum~", ["-", 1, gb], ["*", gb, val]])
        if head == "mean" and len(expr) == 2:
            return ["fetch", "uniform", self.expand(expr[1])]
        if head == "frac" and len(expr) == 2:
            return ["fetch", "uniform", ["if", self.expand(expr[1]), 1, 0]]
        if head == "hist-of" and len(expr) == 2:
            s = self.expand(expr[1])
            c_var = self._gen("hc")
            return self._bind_once(s, "hs", lambda sv: ["gated-pool", "uniform", sv, ["lambda", [c_var], ["if", ["=", sv, c_var], 1, 0]]])
        if head == "causal-count" and len(expr) == 3:
            pred = self.expand(expr[1])
            kmax = _as_int(expr[2], "causal-count kmax")
            cuts = [["/", i + 0.5, ["+", "pos", 1]] for i in range(kmax)]
            f_var = self._gen("cf")
            return ["let", [[f_var, ["fetch", "uniform", ["if", pred, 1, 0]]]], ["bin", f_var, cuts]]
        if head == "high-pass~" and len(expr) == 3:
            lam = self.expand(expr[1])
            val = self.expand(expr[2])
            return self._bind_once(val, "hp", lambda v: ["-", v, ["fetch", ["ema~", lam], v]])
        if head == "cov~" and len(expr) == 3:
            s = self.expand(expr[1])
            v = self.expand(expr[2])
            return self._bind_once(
                s, "cs",
                lambda sb: self._bind_once(
                    v, "cv",
                    lambda vb: ["+", ["fetch", ["select~", ["key", sb]], vb], ["fetch", ["-select~", ["key", sb]], vb]],
                ),
            )
        if head == "exclude-self" and len(expr) == 2:
            return ["-", self.expand(expr[1]), ["one-hot", "pos"]]
        if head == "<>~" and len(expr) in (3, 4):
            args = [self.expand(a, in_score=in_score) for a in expr[1:]]
            return ["-", ["=~", *args]]
        if head == "exists?" and len(expr) == 2:
            pred = self.expand(expr[1])
            return self._bind_once(pred, "ex", lambda p: ["fetch", ["select", ["key", p]], p, "#f"])
        if head == "prefix-or" and len(expr) == 2:
            return self.expand(["exists?", expr[1]])
        if head == "prefix-or~" and len(expr) == 2:
            flag = self.expand(expr[1])
            return self._bind_once(flag, "po", lambda f: [">", ["fetch", ["select~", ["key", f]], ["if", f, 1, 0]], 0])
        if head == "gather" and len(expr) == 3:
            return ["fetch", ["select", ["=", self.expand(expr[1]), ["key", "pos"]]], self.expand(expr[2])]
        if head == "argmax-of" and len(expr) == 3:
            return ["fetch", ["select", ["key", self.expand(expr[1])]], self.expand(expr[2])]
        if head == "argmin-of" and len(expr) == 3:
            return ["fetch", ["select", ["-", ["key", self.expand(expr[1])]]], self.expand(expr[2])]
        if head == "max-of" and len(expr) == 2:
            x = self.expand(expr[1])
            return self._bind_once(x, "mx", lambda v: ["fetch", ["select", ["key", v]], v])
        if head == "max~" and len(expr) == 2:
            x = self.expand(expr[1])
            return self._bind_once(x, "mx", lambda v: ["fetch", ["select~", ["key", v]], v])
        if head == "first-where" and len(expr) == 4:
            return ["fetch", ["select", ["where", ["key", self.expand(expr[1])], ["-", ["key", "pos"]]]], self.expand(expr[2]), self.expand(expr[3])]
        if head == "last-where" and len(expr) == 4:
            return ["fetch", ["select", ["where", ["key", self.expand(expr[1])], ["key", "pos"]]], self.expand(expr[2]), self.expand(expr[3])]
        if head in ("attend", "attend~", "-attend", "-attend~") and len(expr) in (4, 5):
            ker_map = {"attend": "select", "attend~": "select~", "-attend": "-select", "-attend~": "-select~"}
            q_p = self.expand(expr[1], in_score=True)
            k_p = self.expand(expr[2], in_score=True)
            val = self.expand(expr[3])
            default = self.expand(expr[4]) if len(expr) == 5 else "'none"
            return ["fetch", [ker_map[head], ["where", ["steer", q_p, k_p], 1]], val, default]
        if head == "in?" and len(expr) == 3 and isinstance(expr[2], list):
            x = self.expand(expr[1], in_score=in_score)
            vals = [self.expand(v, in_score=in_score) for v in expr[2]]
            if not vals:
                return "#f"
            if len(vals) == 1:
                return ["=", x, vals[0]]
            if self.keep_in_set:
                return ["in?", x, vals]
            if in_score:
                return ["or", *[["=", copy.deepcopy(x), v] for v in vals]]
            return self._bind_once(x, "in", lambda xb: ["or", *[["=", xb, v] for v in vals]])
        if head == "combine":
            out_rules: list[Any] = []
            for rule in expr[1:]:
                if isinstance(rule, list) and len(rule) >= 3 and rule[0] in ("boost", "suppress"):
                    rk = rule[0]
                    tgt_arg = rule[2]
                    # Unwrap explicit `(out target)` wrapper (Option B)
                    wrapped_out = isinstance(tgt_arg, list) and len(tgt_arg) == 2 and tgt_arg[0] == "out"
                    tgt_inner = tgt_arg[1] if wrapped_out else tgt_arg
                    # Expand list-of-targets sugar: `(boost cond (out (c1 c2 ...)) [w])` or `(boost cond (c1 c2 ...) [w])`
                    if len(rule) in (3, 4) and _is_target_list(tgt_inner):
                        cond_e = self.expand(rule[1])
                        w_e = self.expand(rule[3]) if len(rule) == 4 else 1.0
                        if self.keep_combine_targets:
                            t_list = [self.expand(tgt) for tgt in tgt_inner]
                            out_rules.append([rk, cond_e, ["out", t_list] if wrapped_out else t_list, w_e])
                        else:
                            for tgt in tgt_inner:
                                t_exp = self.expand(tgt)
                                out_rules.append([rk, cond_e, ["out", t_exp] if wrapped_out else t_exp, w_e])
                        continue
                out_rules.append(self.expand(rule))
            return ["combine", *out_rules]
        if head == "scan" and len(expr) == 3:
            op = expr[1]
            cur = self.expand(expr[2])
            s0 = self._gen("sc")
            binds = [[s0, cur]]
            prev = s0
            step = 1
            while step < self.n:
                nxt = self._gen("sc")
                shifted = ["fetch", ["select", ["where", ["=", ["key", "pos"], ["-", "pos", step]], 1]], prev, 0]
                binds.append([nxt, [op, prev, shifted]])
                prev = nxt
                step *= 2
            return ["let*", binds, prev]

        if head in _KERNEL_HEADS:
            return [head, *(self.expand(a, in_score=True) for a in expr[1:])]
        return [head, *(self.expand(a, in_score=in_score) for a in expr[1:])]


def expand_macros(
    prog: Program,
    *,
    keep_in_set: bool = False,
    keep_combine_targets: bool = False,
) -> Program:
    """Expand all standard macros in `prog`, returning a core `Program`."""
    exp = _MacroExpander(prog.n, keep_in_set=keep_in_set, keep_combine_targets=keep_combine_targets)
    return Program(
        arch=prog.arch,
        n=prog.n,
        vocab=prog.vocab,
        out=prog.out,
        readout=prog.readout,
        causal=prog.causal,
        nope=prog.nope,
        body=[exp.expand(e) for e in prog.body],
        macros=copy.deepcopy(prog.macros) if prog.macros else {},
        tokenizer=prog.tokenizer,
    )


# --- Static validation & strict DOF counter ------------------------------------------------------

_CORE_HEADS = (
    _BIN_ARITH | _CMP_OPS | _SOFT_CMP_OPS | _BOOL_OPS | _KERNEL_HEADS
    | {
        "quote", "?", "define", "define-rep", "let", "let*", "lambda", "if", "cond", "case", "at",
        "key", "where", "lex", "when", "steer", "fetch", "gated-pool", "rank~",
        "shift", "accum", "accum~", "kv-store", "kv-get", "toggle", "scan-group",
        "one-hot", "cumsum-vec", "vec-ref", "argmax-vec", "argmin-vec",
        "abs", "bin", "combine", "out", "scale-temp",
    }
)


def _is_group_op(name: str) -> bool:
    return name in ("s3-mul", "d4-mul") or (
        name.startswith("z") and name.endswith("-add") and name[1:-4].isdigit() and int(name[1:-4]) >= 2
    )


def check_program(prog: Program, *, _already_expanded: bool = False) -> list[str]:
    """Validate scoping (including NoPE `pos` rules) and syntax; returns list of issues (empty = valid)."""
    issues: list[str] = []
    core = prog if _already_expanded else expand_macros(prog)
    bound: set[str] = {"n", "uniform"}
    if core.vocab is not None or core.tokenizer is not None:
        bound.add("in")
    else:
        bound.add("x")
    if not core.nope:
        bound.add("pos")

    def walk(e: Any, env: set[str], in_score: bool = False) -> None:
        if _is_num(e) or isinstance(e, bool) or _is_sym(e) or _is_char(e) or _is_tok_lit(e) or e in ("#t", "#f"):
            return
        if isinstance(e, str):
            if e not in env and not _is_group_op(e) and e != "else":
                if e == "pos" and core.nope:
                    issues.append("unbound 'pos' under nope (synthesize with (define pos (step-index)))")
                else:
                    issues.append(f"unbound identifier {e!r}")
            return
        if not isinstance(e, list) or not e:
            return
        h = e[0]
        if h == "in?" and len(e) == 3 and isinstance(e[2], list):
            walk(e[1], env, in_score=in_score)
            for v in e[2]:
                walk(v, env, in_score=in_score)
            return
        if not isinstance(h, str) or h not in _CORE_HEADS:
            issues.append(f"unknown shrdlu form {h!r}")
            return
        if h == "quote":
            return
        if h == "?":
            for clause in e[1:]:
                if isinstance(clause, list) and clause and clause[0] == "in":
                    for ident in clause[1:]:
                        if isinstance(ident, str) and ident not in env:
                            issues.append(f"unbound identifier {ident!r} in hole (?)")
            return
        if h in ("define", "define-rep"):
            walk(e[2], env)
            env.add(e[1])
            return
        if h == "let":
            for b in e[1]:
                walk(b[1], env)
            sub = set(env) | {b[0] for b in e[1]}
            for bdy in e[2:]:
                walk(bdy, sub)
            return
        if h == "let*":
            sub = set(env)
            for b in e[1]:
                walk(b[1], sub)
                sub.add(b[0])
            for bdy in e[2:]:
                walk(bdy, sub)
            return
        if h == "lambda":
            sub = set(env) | set(e[1])
            for bdy in e[2:]:
                walk(bdy, sub)
            return
        if h == "cond":
            for cl in e[1:]:
                if cl[0] != "else":
                    walk(cl[0], env)
                walk(cl[1], env)
            return
        if h == "case":
            walk(e[1], env)
            for cl in e[2:]:
                walk(cl[1], env)
            return
        if h == "key":
            if not in_score:
                issues.append("(key ...) used outside an attention score")
            for a in e[1:]:
                walk(a, env, in_score=True)
            return
        if h == "steer":
            if not in_score:
                issues.append("(steer ...) used outside an attention score")
            if len(e) not in (3, 4):
                issues.append(f"malformed steer: expected 2 or 3 args, got {len(e) - 1}")
            for a in e[1:]:
                walk(a, env, in_score=True)
            return
        if h == "bin":
            walk(e[1], env)
            for c in e[2]:
                walk(c, env)
            return
        if h == "out" and len(e) == 2:
            if _is_target_list(e[1]):
                for v in e[1]:
                    walk(v, env, in_score=in_score)
            else:
                walk(e[1], env, in_score=in_score)
            return
        if h == "combine":
            has_base = len(e) >= 2 and not (isinstance(e[1], list) and e[1] and e[1][0] in ("boost", "suppress", "copy", "?"))
            sub_env = (env | {"out"}) if has_base else env
            for rule in e[1:]:
                if isinstance(rule, list) and rule and rule[0] in ("boost", "suppress", "copy"):
                    for idx_a, a in enumerate(rule[1:]):
                        if rule[0] in ("boost", "suppress") and idx_a == 1 and len(rule) in (3, 4) and _is_target_list(a):
                            for v in a:
                                walk(v, sub_env)
                        else:
                            walk(a, sub_env)
                else:
                    walk(rule, sub_env)
            return
        sub_score = in_score or (h in _KERNEL_HEADS)
        for a in e[1:]:
            walk(a, env, in_score=sub_score)

    env = set(bound)
    for item in core.body:
        walk(item, env)
    return issues


def expr_dof(expr: Any) -> int:
    """Count scalar degrees of freedom of a shrdlu expression (strict compression gate for Stage 4)."""
    if isinstance(expr, bool) or _is_num(expr) or _is_sym(expr) or _is_char(expr) or _is_tok_lit(expr) or expr in ("#t", "#f"):
        return 1
    if isinstance(expr, str):
        return 0
    if not isinstance(expr, list) or not expr:
        return 0
    h = expr[0]
    if h == "?":
        return 0
    if h == "out" and len(expr) == 2:
        if _is_target_list(expr[1]):
            return sum(expr_dof(v) for v in expr[1])
        return expr_dof(expr[1])
    if h in ("define", "define-rep"):
        return expr_dof(expr[2])
    if h in ("let", "let*"):
        return sum(expr_dof(b[1]) for b in expr[1]) + sum(expr_dof(b) for b in expr[2:])
    if h == "lambda":
        return sum(expr_dof(b) for b in expr[2:])
    if h == "bin":
        return 1 + expr_dof(expr[1]) + sum(expr_dof(c) for c in expr[2])
    if h == "cond":
        return sum((0 if cl[0] == "else" else expr_dof(cl[0])) + expr_dof(cl[1]) + 1 for cl in expr[1:])
    if h == "case":
        pat_dof = sum((1 if cl[0] == "else" else (len(cl[0]) if isinstance(cl[0], list) else 1)) + expr_dof(cl[1]) for cl in expr[2:])
        return 1 + expr_dof(expr[1]) + pat_dof
    if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
        return 1 + expr_dof(expr[1]) + sum(expr_dof(v) for v in expr[2])
    if h in ("boost", "suppress") and len(expr) in (3, 4):
        tgt = expr[2]
        if isinstance(tgt, list) and len(tgt) == 2 and tgt[0] == "out":
            tgt = tgt[1]
        if _is_target_list(tgt):
            w_d = expr_dof(expr[3]) if len(expr) == 4 else 0
            return 1 + expr_dof(expr[1]) + sum(expr_dof(v) for v in tgt) + w_d
    return 1 + sum(expr_dof(a) for a in expr[1:])


def program_dof(prog: Program) -> int:
    """Total scalar degrees of freedom of a shrdlu `Program`."""
    return sum(expr_dof(e) for e in prog.body)


# --- Exact symbolic evaluator --------------------------------------------------------------------

@dataclass
class StreamVal:
    """Runtime value of a shrdlu stream over a batch `[B, T]`."""

    data: torch.Tensor               # [B, T] (scalar/enum/bool) or [B, T, K] (vec/logits)
    kind: str = "real"               # real | bool | enum | pos | vec | logits
    is_none: torch.Tensor | None = None  # [B, T] bool mask for `'none` sentinel
    domain: int | None = None        # cardinality for enum/pos/vec/logits
    # Optional sparse attention transport `(weights [B, T, T], key_ids [B, T])` for soft/multi-key enum fetch
    sparse_dist: tuple[torch.Tensor, torch.Tensor] | None = None


@dataclass
class KernelVal:
    """Evaluated attention kernel `[B, T, T]` plus match mask `[B, T]` and anti-pointer polarity."""

    weights: torch.Tensor            # [B, T, T] float64
    has_match: torch.Tensor          # [B, T] bool (False when `where` matched no key)
    anti: bool = False


@dataclass
class StoreVal:
    """Evaluated causal associative KV store (`bGDN` state)."""

    keys: torch.Tensor               # [B, T] long (-1 for 'none' / skip)
    vals: StreamVal                  # [B, T] or [B, T, K]
    decay: torch.Tensor              # [B, T] float64 in [0, 1]


@dataclass
class EvalResult:
    """Result of symbolically evaluating a `Program` on a batch `x`."""

    value: StreamVal
    preds: torch.Tensor              # [B, T] or [B] (long for classification, float for out==1)
    env: dict[str, Any]
    has_holes: bool = False


def _to_stream(val: Any, B: int, T: int, dev: torch.device, dt: torch.dtype) -> StreamVal:
    if isinstance(val, StreamVal):
        return val
    if isinstance(val, bool):
        return StreamVal(torch.full((B, T), 1.0 if val else 0.0, dtype=dt, device=dev), kind="bool", domain=2)
    if _is_num(val):
        return StreamVal(torch.full((B, T), float(val), dtype=dt, device=dev), kind="real")
    raise TypeError(f"cannot coerce {type(val).__name__} ({val!r}) to StreamVal")


def _broadcast_data(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if a.ndim == b.ndim:
        return a, b
    if a.ndim == 2 and b.ndim == 3:
        return a.unsqueeze(-1), b
    if a.ndim == 3 and b.ndim == 2:
        return a, b.unsqueeze(-1)
    raise ValueError(f"incompatible stream shapes {tuple(a.shape)} and {tuple(b.shape)}")


def _make_causal_mask(T: int, dev: torch.device) -> torch.Tensor:
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), 1)


def _group_table(op: str, dev: torch.device) -> torch.Tensor:
    if op == "s3-mul":
        return _S3_TABLE.to(dev)
    if op == "z2-add":
        return torch.tensor([[0, 1], [1, 0]], dtype=torch.long, device=dev)
    if op.startswith("z") and op.endswith("-add"):
        p = int(op[1:-4])
        r = torch.arange(p, device=dev)
        return (r[:, None] + r[None, :]) % p
    if op == "d4-mul":
        # Dihedral group D_4: 0..3 = rotations r^k, 4..7 = reflections s r^k
        tbl = torch.zeros(8, 8, dtype=torch.long, device=dev)
        for a in range(8):
            ra, fa = a % 4, a // 4
            for b in range(8):
                rb, fb = b % 4, b // 4
                if fb == 0:
                    rc, fc = (ra + rb) % 4, fa
                else:
                    rc, fc = (rb - ra) % 4, 1 - fa
                tbl[a, b] = fc * 4 + rc
        return tbl
    raise ValueError(f"unknown finite group op {op!r}")


_TEMPORAL_HEADS = _KERNEL_HEADS | {
    "fetch", "gated-pool", "rank~", "shift", "accum", "accum~",
    "kv-store", "kv-get", "toggle", "scan-group",
}


def _contains_free_ident(expr: Any, target: str, shadowed: frozenset[str] = frozenset()) -> bool:
    """Return True if identifier `target` appears free anywhere in `expr`."""
    if isinstance(expr, str):
        return expr == target and expr not in shadowed
    if not isinstance(expr, list) or not expr:
        return False
    h = expr[0]
    if h in ("quote", "?"):
        return False
    if not isinstance(h, str):
        return any(_contains_free_ident(a, target, shadowed) for a in expr)
    if h == "let" and len(expr) >= 3 and isinstance(expr[1], list):
        if any(_contains_free_ident(b[1], target, shadowed) for b in expr[1]):
            return True
        sub_sh = shadowed | frozenset(b[0] for b in expr[1])
        return any(_contains_free_ident(e, target, sub_sh) for e in expr[2:])
    if h == "let*" and len(expr) >= 3 and isinstance(expr[1], list):
        sub_sh = shadowed
        for b in expr[1]:
            if _contains_free_ident(b[1], target, sub_sh):
                return True
            sub_sh = sub_sh | frozenset((b[0],))
        return any(_contains_free_ident(e, target, sub_sh) for e in expr[2:])
    if h == "lambda" and len(expr) >= 3 and isinstance(expr[1], list):
        sub_sh = shadowed | frozenset(expr[1])
        return any(_contains_free_ident(e, target, sub_sh) for e in expr[2:])
    if h == "out" and len(expr) == 2:
        if _is_target_list(expr[1]):
            return any(_contains_free_ident(v, target, shadowed) for v in expr[1])
        return _contains_free_ident(expr[1], target, shadowed)
    if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
        return _contains_free_ident(expr[1], target, shadowed) or any(
            _contains_free_ident(v, target, shadowed) for v in expr[2]
        )
    if h == "cond":
        return any(
            (cl[0] != "else" and _contains_free_ident(cl[0], target, shadowed))
            or _contains_free_ident(cl[1], target, shadowed)
            for cl in expr[1:]
        )
    if h == "case" and len(expr) >= 3:
        return _contains_free_ident(expr[1], target, shadowed) or any(
            _contains_free_ident(cl[1], target, shadowed) for cl in expr[2:]
        )
    return any(_contains_free_ident(a, target, shadowed) for a in expr[1:])


def _reads_var_temporally(
    expr: Any, target: str, shadowed: frozenset[str] = frozenset(), in_temporal: bool = False
) -> bool:
    """Return True if identifier `target` is read free inside any temporal/cross-position operator."""
    if isinstance(expr, str):
        return in_temporal and expr == target and expr not in shadowed
    if not isinstance(expr, list) or not expr:
        return False
    h = expr[0]
    if h in ("quote", "?"):
        return False
    if not isinstance(h, str):
        return any(_reads_var_temporally(a, target, shadowed, in_temporal) for a in expr)
    if h == "let" and len(expr) >= 3 and isinstance(expr[1], list):
        if any(_reads_var_temporally(b[1], target, shadowed, in_temporal) for b in expr[1]):
            return True
        sub_sh = shadowed | frozenset(b[0] for b in expr[1])
        return any(_reads_var_temporally(e, target, sub_sh, in_temporal) for e in expr[2:])
    if h == "let*" and len(expr) >= 3 and isinstance(expr[1], list):
        sub_sh = shadowed
        for b in expr[1]:
            if _reads_var_temporally(b[1], target, sub_sh, in_temporal):
                return True
            sub_sh = sub_sh | frozenset((b[0],))
        return any(_reads_var_temporally(e, target, sub_sh, in_temporal) for e in expr[2:])
    if h == "lambda" and len(expr) >= 3 and isinstance(expr[1], list):
        sub_sh = shadowed | frozenset(expr[1])
        return any(_reads_var_temporally(e, target, sub_sh, in_temporal) for e in expr[2:])
    next_t = in_temporal or (h in _TEMPORAL_HEADS)
    if h == "out" and len(expr) == 2:
        if _is_target_list(expr[1]):
            return any(_reads_var_temporally(v, target, shadowed, next_t) for v in expr[1])
        return _reads_var_temporally(expr[1], target, shadowed, next_t)
    if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
        return _reads_var_temporally(expr[1], target, shadowed, next_t) or any(
            _reads_var_temporally(v, target, shadowed, next_t) for v in expr[2]
        )
    if h == "cond":
        return any(
            (cl[0] != "else" and _reads_var_temporally(cl[0], target, shadowed, next_t))
            or _reads_var_temporally(cl[1], target, shadowed, next_t)
            for cl in expr[1:]
        )
    if h == "case" and len(expr) >= 3:
        return _reads_var_temporally(expr[1], target, shadowed, next_t) or any(
            _reads_var_temporally(cl[1], target, shadowed, next_t) for cl in expr[2:]
        )
    return any(_reads_var_temporally(a, target, shadowed, next_t) for a in expr[1:])


def _contains_key_form(expr: Any) -> bool:
    """Return True if `expr` contains a `(key ...)` score subform."""
    if not isinstance(expr, list) or not expr:
        return False
    if expr[0] == "key":
        return True
    if expr[0] == "quote":
        return False
    return any(_contains_key_form(a) for a in expr[1:])


def slice_env(env: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    """Return a batch-sliced view (`[start:end]`) of an evaluated `shrdlu` environment."""
    out: dict[str, Any] = {}
    for k, v in env.items():
        if isinstance(v, StreamVal):
            out[k] = StreamVal(
                data=v.data[start:end],
                kind=v.kind,
                is_none=None if v.is_none is None else v.is_none[start:end],
                domain=v.domain,
                sparse_dist=(
                    None
                    if v.sparse_dist is None
                    else (v.sparse_dist[0][start:end], v.sparse_dist[1][start:end])
                ),
            )
        elif isinstance(v, KernelVal):
            out[k] = KernelVal(
                weights=v.weights[start:end],
                has_match=v.has_match[start:end],
                anti=v.anti,
            )
        elif isinstance(v, StoreVal):
            sv = v.vals
            out[k] = StoreVal(
                keys=v.keys[start:end],
                vals=StreamVal(
                    data=sv.data[start:end],
                    kind=sv.kind,
                    is_none=None if sv.is_none is None else sv.is_none[start:end],
                    domain=sv.domain,
                    sparse_dist=(
                        None
                        if sv.sparse_dist is None
                        else (sv.sparse_dist[0][start:end], sv.sparse_dist[1][start:end])
                    ),
                ),
                decay=v.decay[start:end],
            )
        else:
            out[k] = v
    return out


def eval_program(
    prog: Program,
    x: torch.Tensor,
    *,
    symbol_map: dict[str, int] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    vocab_size: int | None = None,
    soft_temp: float = 1.0,
    rank_tau: float = 0.01,
    dtype: torch.dtype = torch.float64,
    initial_env: dict[str, Any] | None = None,
    skip_check: bool = False,
) -> EvalResult:
    """Symbolically evaluate a `shrdlu` `Program` on input batch `x` `[B, T]`."""
    core = expand_macros(prog, keep_in_set=True, keep_combine_targets=True)
    if not skip_check:
        issues = check_program(core, _already_expanded=True)
        if issues:
            raise ValueError("invalid shrdlu program: " + "; ".join(issues))

    B, T = x.shape
    dev = x.device
    tok_obj = tokenizer
    hf_tok_id: str | None = None
    if tok_obj is None and encode_token is None and core.tokenizer:
        tok_obj = _load_hf_tokenizer(core.tokenizer)
        if tok_obj is not None:
            hf_tok_id = core.tokenizer
    elif encode_token is None and tok_obj is not None and core.tokenizer:
        if tok_obj is _load_hf_tokenizer(core.tokenizer):
            hf_tok_id = core.tokenizer

    enc_fn: Callable[[str], list[int] | tuple[int, ...]] | None = encode_token
    if enc_fn is None and hf_tok_id is not None:
        _tid = hf_tok_id
        enc_fn = lambda s: _encode_hf_token_cached(_tid, s)
    elif enc_fn is None and tok_obj is not None:
        _tobj = tok_obj
        enc_fn = lambda s: _encode_with_tok_obj(_tobj, s)

    out_dim = int(vocab_size) if vocab_size is not None else int(core.out)
    if out_dim <= 0 and tok_obj is not None:
        out_dim = int(len(tok_obj))
    if out_dim <= 0:
        out_dim = max(1, int(x.max().item()) + 1 if x.numel() else 1)
    vocab_dim = core.vocab
    if vocab_dim is not None and vocab_dim <= 0:
        vocab_dim = out_dim

    sym_table = dict(_DEFAULT_SYMBOLS)
    sym_table["'none"] = out_dim - 1
    if symbol_map:
        sym_table.update(symbol_map)

    tok_lit_cache: dict[str, int] = {}

    def _resolve_tok_lit(lit: str) -> int:
        cached = tok_lit_cache.get(lit)
        if cached is not None:
            return cached
        if enc_fn is None:
            raise ValueError(f"string token literal {lit} requires a tokenizer or encode_token")
        s = asm.unquote_str(lit)
        ids = enc_fn(s)
        if len(ids) != 1:
            raise ValueError(f"string token literal {lit} encoded to {list(ids)} (expected 1 token ID)")
        tid = int(ids[0])
        tok_lit_cache[lit] = tid
        return tid

    def _try_const_scalar(expr: Any) -> tuple[float, bool] | None:
        """If `expr` is a literal constant, return `(float_val, is_none)` without tensor allocation."""
        if expr == "#t":
            return (1.0, False)
        if expr == "#f":
            return (0.0, False)
        if _is_num(expr):
            return (float(expr), False)
        if _is_char(expr):
            return (float(_char_code(expr)), False)
        if _is_tok_lit(expr):
            return (float(_resolve_tok_lit(expr)), False)
        if _is_sym(expr):
            return (float(sym_table.get(expr, out_dim - 1)), expr == "'none")
        if isinstance(expr, list) and len(expr) == 2 and expr[0] == "quote":
            sym = f"'{expr[1]}"
            return (float(sym_table.get(sym, out_dim - 1)), sym == "'none")
        return None

    cmask = _make_causal_mask(T, dev) if core.causal else None
    has_holes = False
    _uniform_kernel: KernelVal | None = None

    def _get_uniform() -> KernelVal:
        nonlocal _uniform_kernel
        if _uniform_kernel is None:
            w = (
                (torch.tril(torch.ones(T, T, dtype=dtype, device=dev))
                 / torch.arange(1, T + 1, dtype=dtype, device=dev).unsqueeze(-1))
                if core.causal
                else torch.full((T, T), 1.0 / T, dtype=dtype, device=dev)
            ).unsqueeze(0).expand(B, T, T)
            _uniform_kernel = KernelVal(
                weights=w,
                has_match=torch.ones(B, T, dtype=torch.bool, device=dev),
                anti=False,
            )
        return _uniform_kernel

    env: dict[str, Any] = {
        "n": StreamVal(torch.full((B, T), float(T), dtype=dtype, device=dev), kind="real"),
    }
    if core.vocab is not None or core.tokenizer is not None:
        env["in"] = StreamVal(x.to(dtype), kind="enum", domain=vocab_dim)
    else:
        env["x"] = StreamVal(x.to(dtype), kind="real")
    if not core.nope:
        pos_t = torch.arange(T, dtype=dtype, device=dev).unsqueeze(0).expand(B, T).clone()
        env["pos"] = StreamVal(pos_t, kind="pos", domain=T)
    if initial_env:
        env.update(initial_env)

    def _eval_in_set_tensor(
        data: torch.Tensor,
        is_none: torch.Tensor | None,
        is_real: bool,
        vals_exprs: list[Any],
        eval_dyn_fn: Callable[[Any], tuple[torch.Tensor, torch.Tensor | None]],
    ) -> torch.Tensor:
        const_vals: list[float] = []
        has_none_lit = False
        dyn_exprs: list[Any] = []
        for ve in vals_exprs:
            cs = _try_const_scalar(ve)
            if cs is not None:
                if cs[1]:
                    has_none_lit = True
                else:
                    const_vals.append(cs[0])
            else:
                dyn_exprs.append(ve)

        if const_vals:
            uniq_vals = list(dict.fromkeys(const_vals))
            if is_real:
                if len(uniq_vals) <= 8:
                    c_t = torch.tensor(uniq_vals, dtype=dtype, device=dev)
                    m = (torch.abs(data.unsqueeze(-1) - c_t) < 1e-6).any(dim=-1)
                else:
                    c_sorted = torch.tensor(sorted(uniq_vals), dtype=dtype, device=dev)
                    idx = torch.searchsorted(c_sorted, data)
                    hi = c_sorted[idx.clamp_max(c_sorted.numel() - 1)]
                    lo = c_sorted[(idx - 1).clamp_min(0)]
                    m = (torch.abs(data - hi) < 1e-6) | (torch.abs(data - lo) < 1e-6)
            else:
                c_t = torch.tensor(uniq_vals, dtype=dtype, device=dev)
                m = torch.isin(data, c_t)
            if is_none is not None:
                m = m & (~is_none)
        else:
            m = torch.zeros(data.shape, dtype=torch.bool, device=dev)

        if has_none_lit and is_none is not None:
            m = m | is_none

        for de in dyn_exprs:
            dv, dn = eval_dyn_fn(de)
            if is_none is not None or dn is not None:
                na = torch.zeros_like(m) if is_none is None else is_none
                nb = torch.zeros_like(m) if dn is None else dn
                eq = (na & nb) | ((~na) & (~nb) & (torch.abs(data - dv) < 1e-6))
            else:
                eq = torch.abs(data - dv) < 1e-6
            m = m | eq
        return m

    # --- Score expression evaluator: returns (score[B,T,T], valid_mask[B,T,T] | None) ---
    def eval_score_val(expr: Any, loc: dict[str, Any], side: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Evaluate an expression inside a score to `[B, T, T]` (query axis 1, key axis 2)."""
        if isinstance(expr, list) and expr and expr[0] == "key":
            return eval_score_val(expr[1], loc, side="key")
        if isinstance(expr, list) and expr and expr[0] in ("+", "-", "*", "/"):
            args = [eval_score_val(a, loc, side)[0] for a in expr[1:]]
            op = expr[0]
            if op == "+":
                out = args[0]
                for a in args[1:]:
                    out = out + a
                return out, None
            if op == "-":
                if len(args) == 1:
                    return -args[0], None
                out = args[0]
                for a in args[1:]:
                    out = out - a
                return out, None
            if op == "*":
                out = args[0]
                for a in args[1:]:
                    out = out * a
                return out, None
            return args[0] / args[1], None
        if isinstance(expr, list) and expr and expr[0] in ("%", "modulo"):
            a = eval_score_val(expr[1], loc, side)[0]
            b = eval_score_val(expr[2], loc, side)[0]
            return torch.remainder(a, b), None
        sv = _to_stream(eval_expr(expr, loc), B, T, dev, dtype)
        if sv.data.ndim != 2:
            raise ValueError(f"score operand must be scalar stream, got shape {tuple(sv.data.shape)}")
        if side == "query":
            t = sv.data.unsqueeze(2).expand(B, T, T)
            nm = None if sv.is_none is None else sv.is_none.unsqueeze(2).expand(B, T, T)
        else:
            t = sv.data.unsqueeze(1).expand(B, T, T)
            nm = None if sv.is_none is None else sv.is_none.unsqueeze(1).expand(B, T, T)
        return t, nm

    def eval_score_pred(expr: Any, loc: dict[str, Any]) -> torch.Tensor:
        """Evaluate a boolean predicate inside a score to `[B, T, T]` bool."""
        if not isinstance(expr, list) or not expr:
            v, _ = eval_score_val(expr, loc, side="query")
            return v > 0.5
        h = expr[0]
        if h == "key":
            v, _ = eval_score_val(expr[1], loc, side="key")
            return v > 0.5
        if h == "not":
            return ~eval_score_pred(expr[1], loc)
        if h == "and":
            m = eval_score_pred(expr[1], loc)
            for a in expr[2:]:
                m = m & eval_score_pred(a, loc)
            return m
        if h == "or":
            m = eval_score_pred(expr[1], loc)
            for a in expr[2:]:
                m = m | eval_score_pred(a, loc)
            return m
        if h == "xor":
            m = eval_score_pred(expr[1], loc)
            for a in expr[2:]:
                m = m ^ eval_score_pred(a, loc)
            return m
        if h == "when":
            return eval_score_pred(expr[1], loc) & eval_score_pred(expr[2], loc)
        if h == "steer":
            q_v, _ = eval_score_val(expr[1], loc, side="query")
            k_v, _ = eval_score_val(expr[2], loc, side="key")
            return (q_v > 0.5) & (k_v > 0.5)
        if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
            lhs = expr[1]
            if isinstance(lhs, list) and len(lhs) == 2 and lhs[0] == "key" and not _contains_key_form(lhs[1]):
                if not any(_contains_key_form(v) for v in expr[2]):
                    sv = _to_stream(eval_expr(lhs[1], loc), B, T, dev, dtype)
                    m_bt = _eval_in_set_tensor(
                        sv.data, sv.is_none, sv.kind == "real", expr[2],
                        lambda de: ((_s := _to_stream(eval_expr(de, loc), B, T, dev, dtype)).data, _s.is_none),
                    )
                    return m_bt.unsqueeze(1).expand(B, T, T)
            elif not _contains_key_form(lhs) and not any(_contains_key_form(v) for v in expr[2]):
                sv = _to_stream(eval_expr(lhs, loc), B, T, dev, dtype)
                m_bt = _eval_in_set_tensor(
                    sv.data, sv.is_none, sv.kind == "real", expr[2],
                    lambda de: ((_s := _to_stream(eval_expr(de, loc), B, T, dev, dtype)).data, _s.is_none),
                )
                return m_bt.unsqueeze(2).expand(B, T, T)
            xv, xn = eval_score_val(lhs, loc, side="query")
            return _eval_in_set_tensor(
                xv, xn, True, expr[2],
                lambda de: eval_score_val(de, loc, side="query"),
            )
        if h in _CMP_OPS:
            vals = [eval_score_val(a, loc, side="query") for a in expr[1:]]
            m = torch.ones(B, T, T, dtype=torch.bool, device=dev)
            for (va, na), (vb, nb) in zip(vals, vals[1:]):
                if h == "=":
                    if na is not None or nb is not None:
                        na_ = torch.zeros_like(m) if na is None else na
                        nb_ = torch.zeros_like(m) if nb is None else nb
                        eq = (na_ & nb_) | ((~na_) & (~nb_) & (torch.abs(va - vb) < 1e-6))
                    else:
                        eq = torch.abs(va - vb) < 1e-6
                    m = m & eq
                elif h == "<>":
                    if na is not None or nb is not None:
                        na_ = torch.zeros_like(m) if na is None else na
                        nb_ = torch.zeros_like(m) if nb is None else nb
                        eq = (na_ & nb_) | ((~na_) & (~nb_) & (torch.abs(va - vb) < 1e-6))
                        m = m & (~eq)
                    else:
                        m = m & (torch.abs(va - vb) >= 1e-6)
                elif h == "<":
                    m = m & (va < vb - 1e-9)
                elif h == "<=":
                    m = m & (va <= vb + 1e-9)
                elif h == ">":
                    m = m & (va > vb + 1e-9)
                elif h == ">=":
                    m = m & (va >= vb - 1e-9)
            return m
        v, _ = eval_score_val(expr, loc, side="query")
        return v > 0.5

    def eval_score(expr: Any, loc: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Evaluate a score expression to `(score[B,T,T], where_mask[B,T,T] | None)`."""
        if _is_num(expr):
            return torch.full((B, T, T), float(expr), dtype=dtype, device=dev), None
        if not isinstance(expr, list) or not expr:
            v, _ = eval_score_val(expr, loc, side="query")
            return v, None
        h = expr[0]
        if h == "where":
            pred = eval_score_pred(expr[1], loc)
            sc, sub_m = eval_score(expr[2], loc)
            mask = pred if sub_m is None else (pred & sub_m)
            return sc, mask
        if h == "lex":
            # Lexicographic priority: normalize each component and weight exponentially
            acc = torch.zeros(B, T, T, dtype=dtype, device=dev)
            mask = None
            k = len(expr) - 1
            for idx, sub in enumerate(expr[1:]):
                s_i, m_i = eval_score(sub, loc)
                if m_i is not None:
                    mask = m_i if mask is None else (mask & m_i)
                span = (s_i.max() - s_i.min()).clamp_min(1.0)
                acc = acc + (s_i / span) * (100.0 ** (k - 1 - idx))
            return acc, mask
        if h == "when":
            q_p = eval_score_pred(expr[1], loc)
            k_p = eval_score_pred(expr[2], loc)
            return (q_p & k_p).to(dtype), None
        if h == "steer":
            # Split Q/K bilinear routing factor `w * q(i) * k(j)`: query arg on `i`, key arg on `j`!
            q_v, _ = eval_score_val(expr[1], loc, side="query")
            k_v, _ = eval_score_val(expr[2], loc, side="key")
            w_s = float(expr[3]) if len(expr) >= 4 else 1.0
            return (w_s * q_v * k_v).to(dtype), None
        if h in _CMP_OPS or h in _BOOL_OPS or h == "in?":
            return eval_score_pred(expr, loc).to(dtype), None
        if h in _SOFT_CMP_OPS:
            va, _ = eval_score_val(expr[1], loc, side="query")
            vb, _ = eval_score_val(expr[2], loc, side="query")
            w = float(expr[3]) if len(expr) >= 4 else 1.0
            if h == "=~":
                return -((va - vb) / w).pow(2), None
            if h == "<>~":
                return ((va - vb) / w).pow(2), None
            if h == "<~":
                return torch.sigmoid((vb - va) / w), None
            if h == ">~":
                return torch.sigmoid((va - vb) / w), None
        if h in ("+", "-", "*"):
            if h == "-" and len(expr) == 2:
                s, m = eval_score(expr[1], loc)
                return -s, m
            s0, m0 = eval_score(expr[1], loc)
            for sub in expr[2:]:
                si, mi = eval_score(sub, loc)
                if h == "+":
                    s0 = s0 + si
                elif h == "-":
                    s0 = s0 - si
                else:
                    s0 = s0 * si
                if mi is not None:
                    m0 = mi if m0 is None else (m0 & mi)
            return s0, m0
        if h == "key":
            v, _ = eval_score_val(expr[1], loc, side="key")
            return v, None
        v, _ = eval_score_val(expr, loc, side="query")
        return v, None

    def make_kernel(kind: str, args: list[Any], loc: dict[str, Any]) -> KernelVal:
        if kind == "ema~":
            lam = float(args[0])
            i_idx = torch.arange(T, dtype=dtype, device=dev).unsqueeze(1)
            j_idx = torch.arange(T, dtype=dtype, device=dev).unsqueeze(0)
            sc = -lam * (i_idx - j_idx)
            sc = sc.unsqueeze(0).expand(B, T, T).clone()
            sc = sc.masked_fill(_make_causal_mask(T, dev).unsqueeze(0), float("-inf"))
            return KernelVal(sc.softmax(-1), torch.ones(B, T, dtype=torch.bool, device=dev), anti=False)

        anti = kind.startswith("-")
        soft = kind.endswith("~")
        temp = float(_to_stream(eval_expr(args[1], loc), B, T, dev, dtype).data[0, 0].item()) if (soft and len(args) >= 2) else soft_temp
        valid = torch.ones(B, T, T, dtype=torch.bool, device=dev)
        if cmask is not None:
            valid = valid & (~cmask.unsqueeze(0))

        # Exact iterative tie-narrowing for hard `(select (lex s1 s2 ...))` (batch-independent!)
        lex_expr = args[0]
        if not soft and not anti and isinstance(lex_expr, list) and lex_expr and lex_expr[0] == "lex":
            cur_valid = valid.clone()
            for sub in lex_expr[1:]:
                s_i, m_i = eval_score(sub, loc)
                if m_i is not None:
                    cur_valid = cur_valid & m_i
                masked = s_i.masked_fill(~cur_valid, float("-inf"))
                row_max = masked.max(dim=-1, keepdim=True).values
                cur_valid = cur_valid & ((masked >= row_max - 1e-7) & torch.isfinite(row_max))
            has_match = cur_valid.any(dim=-1)
            cnt = cur_valid.sum(dim=-1, keepdim=True).clamp_min(1)
            w = torch.where(has_match.unsqueeze(-1), cur_valid.to(dtype) / cnt.to(dtype), torch.zeros(B, T, T, dtype=dtype, device=dev))
            return KernelVal(w, has_match, anti=False)

        sc, wmask = eval_score(args[0], loc)
        if wmask is not None:
            valid = valid & wmask
        has_match = valid.any(dim=-1)  # [B, T]
        if soft:
            eff_sc = -sc if anti else sc
            masked = eff_sc.masked_fill(~valid, float("-inf"))
            safe = torch.where(has_match.unsqueeze(-1), masked, torch.zeros_like(masked))
            w = (safe / max(1e-6, temp)).softmax(-1)
            w = torch.where(has_match.unsqueeze(-1), w, torch.zeros_like(w))
        elif anti:
            masked = sc.masked_fill(~valid, float("-inf"))
            row_max = masked.max(dim=-1, keepdim=True).values
            is_top = valid & ((masked >= row_max - 1e-7) & torch.isfinite(row_max))
            other = valid & (~is_top)
            any_other = other.any(dim=-1, keepdim=True)
            chosen = torch.where(any_other, other, valid)
            cnt = chosen.sum(dim=-1, keepdim=True).clamp_min(1)
            w = chosen.to(dtype) / cnt.to(dtype)
            w = torch.where(has_match.unsqueeze(-1), w, torch.zeros_like(w))
        else:
            masked = sc.masked_fill(~valid, float("-inf"))
            row_max = masked.max(dim=-1, keepdim=True).values
            is_top = valid & ((masked >= row_max - 1e-7) & torch.isfinite(row_max))
            cnt = is_top.sum(dim=-1, keepdim=True).clamp_min(1)
            w = is_top.to(dtype) / cnt.to(dtype)
            w = torch.where(has_match.unsqueeze(-1), w, torch.zeros_like(w))
        return KernelVal(w, has_match, anti=anti)

    # --- Main stream expression evaluator ---
    def eval_expr(expr: Any, loc: dict[str, Any], *, top_last_only: bool = False) -> Any:
        nonlocal has_holes
        if expr == "#t":
            return StreamVal(torch.ones(B, T, dtype=dtype, device=dev), kind="bool", domain=2)
        if expr == "#f":
            return StreamVal(torch.zeros(B, T, dtype=dtype, device=dev), kind="bool", domain=2)
        if _is_num(expr):
            return StreamVal(torch.full((B, T), float(expr), dtype=dtype, device=dev), kind="real")
        if _is_char(expr):
            return StreamVal(torch.full((B, T), float(_char_code(expr)), dtype=dtype, device=dev), kind="enum")
        if _is_tok_lit(expr):
            return StreamVal(torch.full((B, T), float(_resolve_tok_lit(expr)), dtype=dtype, device=dev), kind="enum", domain=vocab_dim)
        if _is_sym(expr):
            code = sym_table.get(expr, out_dim - 1)
            is_n = torch.ones(B, T, dtype=torch.bool, device=dev) if expr == "'none" else None
            return StreamVal(torch.full((B, T), float(code), dtype=dtype, device=dev), kind="enum", is_none=is_n)
        if isinstance(expr, str):
            if expr in loc:
                return loc[expr]
            if expr == "uniform":
                u = _get_uniform()
                env["uniform"] = u
                return u
            raise KeyError(f"unbound identifier {expr!r}")
        if not isinstance(expr, list) or not expr:
            raise SyntaxError(f"cannot evaluate {expr!r}")

        h = expr[0]
        if h == "quote":
            return eval_expr(f"'{expr[1]}", loc)
        if h == "?":
            has_holes = True
            return StreamVal(torch.zeros(B, T, dtype=dtype, device=dev), kind="real")
        if h in ("define", "define-rep"):
            val = eval_expr(expr[2], loc)
            loc[expr[1]] = val
            return val
        if h == "let":
            sub = dict(loc)
            vals = {b[0]: eval_expr(b[1], loc) for b in expr[1]}
            sub.update(vals)
            out_v = None
            for bdy in expr[2:]:
                out_v = eval_expr(bdy, sub)
            return out_v
        if h == "let*":
            sub = dict(loc)
            for b in expr[1]:
                sub[b[0]] = eval_expr(b[1], sub)
            out_v = None
            for bdy in expr[2:]:
                out_v = eval_expr(bdy, sub)
            return out_v

        # Attention kernels
        if h in _KERNEL_HEADS:
            return make_kernel(h, expr[1:], loc)

        # Fetch
        if h == "fetch":
            ker = eval_expr(expr[1], loc)
            if not isinstance(ker, KernelVal):
                raise TypeError(f"fetch expects a kernel, got {type(ker).__name__}")
            val = _to_stream(eval_expr(expr[2], loc), B, T, dev, dtype)
            default = _to_stream(eval_expr(expr[3], loc), B, T, dev, dtype) if len(expr) >= 4 else None

            sparse_dist = None
            if ker.anti:
                if val.kind in ("enum", "pos") and val.domain is not None and val.data.ndim == 2 and val.domain <= 1024:
                    # Anti-pointer over discrete codes: attend away and negate simplex -> argmax = winner
                    oh = F.one_hot(val.data.long().clamp(0, val.domain - 1), val.domain).to(dtype)
                    tr = -torch.matmul(ker.weights, oh)  # [B, T, domain]
                    res_data = tr.argmax(dim=-1).to(dtype)
                    res_kind, res_dom = val.kind, val.domain
                elif val.kind == "enum" and val.data.ndim == 2:
                    # Large-V anti-pointer: avoid [B, T, V] allocation; pick least-weighted valid key
                    w_tie = ker.weights.double() - torch.arange(T, device=dev, dtype=torch.float64)[None, None, :] * 1e-12
                    best_k = w_tie.argmin(dim=-1)
                    res_data = val.data.gather(1, best_k)
                    res_kind, res_dom = val.kind, val.domain
                else:
                    if val.data.ndim == 2:
                        res_data = -torch.matmul(ker.weights, val.data.unsqueeze(-1)).squeeze(-1)
                    else:
                        res_data = -torch.matmul(ker.weights, val.data)
                    res_kind, res_dom = val.kind, val.domain
            else:
                if val.data.ndim == 2 and val.kind == "enum":
                    # Never average discrete integer token IDs! Mask out `val.is_none` keys so `'none`
                    # values (e.g. `(shift 1 tok)` at k=0) never scatter onto token 0, and tie-break in fp64!
                    kw_eff = ker.weights
                    if val.is_none is not None:
                        kw_eff = kw_eff.masked_fill(val.is_none.unsqueeze(1), 0.0)
                    w_tie = kw_eff.double() + torch.arange(T, device=dev, dtype=torch.float64)[None, None, :] * 1e-12
                    best_k = w_tie.argmax(dim=-1)  # [B, T]
                    res_data = val.data.gather(1, best_k)
                    sparse_dist = (kw_eff, val.data.long())
                    res_kind, res_dom = val.kind, val.domain
                elif val.data.ndim == 2:
                    res_data = torch.matmul(ker.weights, val.data.unsqueeze(-1)).squeeze(-1)
                    res_kind, res_dom = val.kind, val.domain
                else:
                    res_data = torch.matmul(ker.weights, val.data)
                    res_kind, res_dom = val.kind, val.domain

            is_none = None
            if default is not None:
                hm = ker.has_match
                if res_data.ndim == 3:
                    hm_e = hm.unsqueeze(-1)
                    d_data = default.data.unsqueeze(-1) if default.data.ndim == 2 else default.data
                    res_data = torch.where(hm_e, res_data, d_data)
                else:
                    res_data = torch.where(hm, res_data, default.data)
                if sparse_dist is not None:
                    # Only preserve sparse_dist when unmatched positions fall back to `'none` (zero mass);
                    # if `default` is a real token value, drop to scalar or carry non-none default properly!
                    if default.is_none is not None and bool(default.is_none.all()):
                        sw, sk = sparse_dist
                        sparse_dist = (torch.where(hm.unsqueeze(-1), sw, torch.zeros_like(sw)), sk)
                    else:
                        sparse_dist = None
                if default.is_none is not None:
                    is_none = (~hm) & default.is_none
                elif val.is_none is not None:
                    is_none = hm & (torch.matmul(ker.weights, val.is_none.to(dtype).unsqueeze(-1)).squeeze(-1) > 0.5)
            elif val.is_none is not None:
                is_none = torch.matmul(ker.weights, val.is_none.to(dtype).unsqueeze(-1)).squeeze(-1) > 0.5
            return StreamVal(res_data, kind=res_kind, is_none=is_none, domain=res_dom, sparse_dist=sparse_dist)

        # Gated-pool
        if h == "gated-pool":
            ker = eval_expr(expr[1], loc)
            if not isinstance(ker, KernelVal):
                raise TypeError("gated-pool expects a kernel")
            by = _to_stream(eval_expr(expr[2], loc), B, T, dev, dtype)
            fn = expr[3]
            if not (isinstance(fn, list) and len(fn) == 3 and fn[0] == "lambda" and len(fn[1]) == 1):
                raise SyntaxError(f"gated-pool expects (lambda (c) body), got {fn!r}")
            param, fn_body = fn[1][0], fn[2]
            dom = by.domain if by.domain is not None else int(by.data.max().item()) + 1
            out_data = torch.zeros(B, T, dtype=dtype, device=dev)
            by_i = by.data.long()
            for c in torch.unique(by_i).tolist():
                if c < 0 or c >= dom:
                    continue
                sub = dict(loc)
                sub[param] = StreamVal(torch.full((B, T), float(c), dtype=dtype, device=dev), kind="enum", domain=dom)
                vc = _to_stream(eval_expr(fn_body, sub), B, T, dev, dtype)
                pooled = torch.matmul(ker.weights, vc.data.unsqueeze(-1)).squeeze(-1)
                if ker.anti:
                    pooled = -pooled
                out_data = torch.where(by_i == c, pooled, out_data)
            return StreamVal(out_data, kind="real")

        # Soft rank~ (0 = largest, 1 = 2nd largest, ...)
        if h == "rank~":
            v = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype).data
            # diff[b, i, j] = v[b, j] - v[b, i]
            diff = v.unsqueeze(1) - v.unsqueeze(2)
            # Exclude self (j == i) and future keys when causal
            valid = ~torch.eye(T, dtype=torch.bool, device=dev)
            if cmask is not None:
                valid = valid & (~cmask)
            gt = torch.sigmoid(diff / rank_tau) * valid.to(dtype).unsqueeze(0)
            return StreamVal(gt.sum(dim=-1), kind="real")

        # --- bGDN causal shifts and recurrent state ---
        if h == "shift":
            k = _as_int(eval_expr(expr[1], loc).data[0, 0].item(), "shift k")
            val = _to_stream(eval_expr(expr[2], loc), B, T, dev, dtype)
            pad = _to_stream(eval_expr(expr[3], loc), B, T, dev, dtype) if len(expr) >= 4 else None
            if k <= 0:
                return val
            if k >= T:
                if pad is not None:
                    return pad
                pn = torch.ones(B, T, dtype=torch.bool, device=dev) if val.kind in ("enum", "pos") else None
                return StreamVal(torch.zeros_like(val.data), kind=val.kind, is_none=pn, domain=val.domain)
            if pad is not None:
                p_data = pad.data[:, :k]
                p_none = pad.is_none[:, :k] if pad.is_none is not None else torch.zeros(B, k, dtype=torch.bool, device=dev)
            else:
                p_data = torch.zeros((B, k, *val.data.shape[2:]), dtype=dtype, device=dev)
                p_none = torch.ones(B, k, dtype=torch.bool, device=dev) if val.kind in ("enum", "pos") else None
            out_d = torch.cat([p_data, val.data[:, :-k]], dim=1)
            if val.is_none is not None or p_none is not None:
                vn = torch.zeros(B, T, dtype=torch.bool, device=dev) if val.is_none is None else val.is_none
                pn = torch.zeros(B, k, dtype=torch.bool, device=dev) if p_none is None else p_none
                out_n = torch.cat([pn, vn[:, :-k]], dim=1)
            else:
                out_n = None
            return StreamVal(out_d, kind=val.kind, is_none=out_n, domain=val.domain)

        if h in ("accum", "accum~"):
            val = _to_stream(eval_expr(expr[2], loc), B, T, dev, dtype)
            dec_const = _try_const_scalar(expr[1])
            out_kind = val.kind if val.kind != "bool" else "real"
            if dec_const is not None and not dec_const[1]:
                a_scalar: float | None = dec_const[0]
                dec_t: torch.Tensor | None = None
            else:
                dec_t = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype).data
                if T == 0:
                    return StreamVal(torch.zeros_like(val.data), kind=out_kind, domain=val.domain)
                a0 = float(dec_t[0, 0].item())
                a_scalar = a0 if bool((dec_t == a0).all()) else None

            if a_scalar is not None and a_scalar == 1.0:
                out_d = val.data.cumsum(dim=1)
            elif a_scalar is not None and a_scalar == 0.0:
                out_d = val.data.clone()
            elif a_scalar is not None and 0.0 < a_scalar < 1.0:
                idx_t = torch.arange(T, dtype=dtype, device=dev)
                diff_t = idx_t.unsqueeze(1) - idx_t.unsqueeze(0)
                W_toep = torch.where(
                    diff_t >= 0,
                    torch.pow(torch.tensor(a_scalar, dtype=dtype, device=dev), diff_t.clamp_min(0)),
                    torch.zeros(1, dtype=dtype, device=dev),
                )
                if val.data.ndim == 2:
                    out_d = torch.matmul(val.data, W_toep.T)
                else:
                    out_d = torch.matmul(W_toep, val.data)
            else:
                if dec_t is None:
                    dec_t = torch.full((B, T), float(a_scalar), dtype=dtype, device=dev)
                a_scan = dec_t.clone() if val.data.ndim == 2 else dec_t.unsqueeze(-1).clone()
                b_scan = val.data.clone()
                step = 1
                while step < T:
                    a_prev = a_scan[:, :-step].clone()
                    b_prev = b_scan[:, :-step].clone()
                    a_cur = a_scan[:, step:]
                    b_scan[:, step:] = a_cur * b_prev + b_scan[:, step:]
                    a_scan[:, step:] = a_cur * a_prev
                    step *= 2
                out_d = b_scan
            return StreamVal(out_d, kind=out_kind, domain=val.domain)

        if h == "kv-store":
            k_sv = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype)
            v_sv = _to_stream(eval_expr(expr[2], loc), B, T, dev, dtype)
            dec = (
                _to_stream(eval_expr(expr[3], loc), B, T, dev, dtype).data
                if len(expr) >= 4
                else torch.ones(B, T, dtype=dtype, device=dev)
            )
            keys_l = k_sv.data.long()
            if k_sv.is_none is not None:
                keys_l = torch.where(k_sv.is_none, torch.full_like(keys_l, -1), keys_l)
            return StoreVal(keys=keys_l, vals=v_sv, decay=dec)

        if h == "kv-get":
            st = eval_expr(expr[1], loc)
            if not isinstance(st, StoreVal):
                raise TypeError("kv-get expects a kv-store")
            q_sv = _to_stream(eval_expr(expr[2], loc), B, T, dev, dtype)
            default = _to_stream(eval_expr(expr[3], loc), B, T, dev, dtype) if len(expr) >= 4 else None
            q_l = q_sv.data.long()
            if q_sv.is_none is not None:
                q_l = torch.where(q_sv.is_none, torch.full_like(q_l, -1), q_l)
            v_tail = st.vals.data.shape[2:]
            is_disc_val = st.vals.kind in ("enum", "pos") and st.vals.data.ndim == 2
            val_none = st.vals.is_none

            wr = st.keys >= 0  # [B, T]
            if val_none is not None:
                wr = wr & (~val_none)
            is_reset = st.decay <= 1e-12  # [B, T]
            reset_prefix = is_reset.long().cumsum(dim=1)  # [B, T]
            tril = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))
            # valid[b, t, s]: s <= t, no reset in (s, t], keys[b, s] == q[b, t] >= 0, wr[b, s]
            valid = (
                tril.unsqueeze(0)
                & (reset_prefix.unsqueeze(2) == reset_prefix.unsqueeze(1))
                & (q_l.unsqueeze(2) == st.keys.unsqueeze(1))
                & (q_l.unsqueeze(2) >= 0)
                & wr.unsqueeze(1)
            )
            found = valid.any(dim=2)  # [B, T]
            s_idx = torch.arange(T, device=dev).view(1, 1, T)
            s_star = torch.where(valid, s_idx, -1).max(dim=2).values  # [B, T]
            s_safe = s_star.clamp_min(0)

            if st.vals.data.ndim == 2:
                gathered = st.vals.data.gather(1, s_safe)
            else:
                s_exp = s_safe.view(B, T, *([1] * len(v_tail))).expand(B, T, *v_tail)
                gathered = st.vals.data.gather(1, s_exp)

            if not is_disc_val and bool((st.decay != 1.0).any()):
                safe_dec = torch.where(is_reset, torch.ones_like(st.decay), st.decay)
                log_cum = torch.log(safe_dec.to(torch.float64)).cumsum(dim=1)
                cum_decay = torch.exp(log_cum - log_cum.gather(1, s_safe)).to(dtype)
                if gathered.ndim > 2:
                    cum_decay = cum_decay.view(B, T, *([1] * len(v_tail)))
                gathered = gathered * cum_decay

            found_exp = found if gathered.ndim == 2 else found.view(B, T, *([1] * len(v_tail)))
            out_d = torch.where(found_exp, gathered, torch.zeros_like(gathered))
            is_none = None
            if default is not None:
                fe = found if out_d.ndim == 2 else found.unsqueeze(-1)
                dd = default.data if default.data.ndim == out_d.ndim else default.data.unsqueeze(-1)
                out_d = torch.where(fe, out_d, dd)
                if default.is_none is not None:
                    is_none = (~found) & default.is_none
            else:
                is_none = ~found
            return StreamVal(out_d, kind=st.vals.kind, is_none=is_none, domain=st.vals.domain)

        if h == "toggle":
            flip = (_to_stream(eval_expr(expr[1], loc), B, T, dev, dtype).data > 0.5).long()
            init = int(_to_stream(eval_expr(expr[2], loc), B, T, dev, dtype).data[0, 0].item() > 0.5) if len(expr) >= 3 else 0
            out_d = ((flip.cumsum(dim=1) + init) % 2).to(dtype)
            return StreamVal(out_d, kind="bool", domain=2)

        if h == "scan-group":
            op = expr[1]
            if not isinstance(op, str):
                raise SyntaxError(f"scan-group expects group op name, got {op!r}")
            tbl = _group_table(op, dev)
            elem = _to_stream(eval_expr(expr[2], loc), B, T, dev, dtype).data.long()
            G = tbl.shape[0]
            init = int(_to_stream(eval_expr(expr[3], loc), B, T, dev, dtype).data[0, 0].item()) if len(expr) >= 4 else 0
            cur = elem.clamp(0, G - 1).clone()
            if T > 0:
                cur[:, 0] = tbl[init, cur[:, 0]]
                step = 1
                while step < T:
                    left = cur[:, :-step].clone()
                    right = cur[:, step:]
                    cur[:, step:] = tbl[left, right]
                    step *= 2
            return StreamVal(cur.to(dtype), kind="enum", domain=G)

        # --- Vector (vec) primitives ---
        if h == "one-hot":
            sv = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype)
            dom = sv.domain if sv.domain is not None else int(sv.data.max().item()) + 1
            oh = F.one_hot(sv.data.long().clamp(0, dom - 1), dom).to(dtype)
            return StreamVal(oh, kind="vec", domain=dom)
        if h == "cumsum-vec":
            sv = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype)
            return StreamVal(sv.data.cumsum(dim=-1), kind="vec", domain=sv.domain)
        if h == "vec-ref":
            v = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype)
            idx = _to_stream(eval_expr(expr[2], loc), B, T, dev, dtype).data.long()
            out_d = v.data.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
            return StreamVal(out_d, kind="real")
        if h == "argmax-vec":
            v = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype)
            return StreamVal(v.data.argmax(dim=-1).to(dtype), kind="enum", domain=v.data.shape[-1])
        if h == "argmin-vec":
            v = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype)
            return StreamVal(v.data.argmin(dim=-1).to(dtype), kind="enum", domain=v.data.shape[-1])

        # --- Local arithmetic, comparisons, booleans, bin ---
        if h in _BIN_ARITH:
            args = [_to_stream(eval_expr(a, loc), B, T, dev, dtype) for a in expr[1:]]
            if h == "-" and len(args) == 1:
                return StreamVal(-args[0].data, kind=args[0].kind, domain=args[0].domain)
            acc = args[0].data
            for a in args[1:]:
                acc, ad = _broadcast_data(acc, a.data)
                if h == "+":
                    acc = acc + ad
                elif h == "-":
                    acc = acc - ad
                elif h == "*":
                    acc = acc * ad
                elif h == "/":
                    acc = acc / ad
                elif h in ("%", "modulo"):
                    acc = torch.remainder(acc, ad)
                elif h == "min":
                    acc = torch.minimum(acc, ad)
                elif h == "max":
                    acc = torch.maximum(acc, ad)
            k_out = "vec" if acc.ndim == 3 else "real"
            return StreamVal(acc, kind=k_out, domain=acc.shape[-1] if acc.ndim == 3 else None)

        if h == "abs":
            sv = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype)
            return StreamVal(sv.data.abs(), kind=sv.kind, domain=sv.domain)

        if h == "in?" and len(expr) == 3 and isinstance(expr[2], list):
            sv = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype)
            m = _eval_in_set_tensor(
                sv.data, sv.is_none, sv.kind == "real", expr[2],
                lambda de: ((_s := _to_stream(eval_expr(de, loc), B, T, dev, dtype)).data, _s.is_none),
            )
            return StreamVal(m.to(dtype), kind="bool", domain=2)

        if h in _CMP_OPS:
            raw_ops: list[Any] = []
            for a in expr[1:]:
                cs = _try_const_scalar(a)
                if cs is not None:
                    raw_ops.append(cs)
                else:
                    raw_ops.append(_to_stream(eval_expr(a, loc), B, T, dev, dtype))
            m: torch.Tensor | None = None
            for a, b in zip(raw_ops, raw_ops[1:]):
                a_is_c = isinstance(a, tuple)
                b_is_c = isinstance(b, tuple)
                if a_is_c and b_is_c:
                    av, an = a
                    bv, bn = b
                    if h == "=":
                        ok = (an and bn) or ((not an) and (not bn) and abs(av - bv) < 1e-6)
                    elif h == "<>":
                        ok = not ((an and bn) or ((not an) and (not bn) and abs(av - bv) < 1e-6))
                    elif an or bn:
                        ok = False
                    elif h == "<":
                        ok = av < bv - 1e-9
                    elif h == "<=":
                        ok = av <= bv + 1e-9
                    elif h == ">":
                        ok = av > bv + 1e-9
                    else:
                        ok = av >= bv - 1e-9
                    step_m = torch.ones((B, T), dtype=torch.bool, device=dev) if ok else torch.zeros((B, T), dtype=torch.bool, device=dev)
                elif a_is_c or b_is_c:
                    if b_is_c:
                        sv, (cv, cn), flipped = a, b, False
                    else:
                        sv, (cv, cn), flipped = b, a, True
                    if h == "=":
                        if cn:
                            step_m = sv.is_none if sv.is_none is not None else torch.zeros((B, T), dtype=torch.bool, device=dev)
                        else:
                            step_m = torch.abs(sv.data - cv) < 1e-6
                            if sv.is_none is not None:
                                step_m = step_m & (~sv.is_none)
                    elif h == "<>":
                        if cn:
                            step_m = (~sv.is_none) if sv.is_none is not None else torch.ones((B, T), dtype=torch.bool, device=dev)
                        else:
                            step_m = torch.abs(sv.data - cv) >= 1e-6
                            if sv.is_none is not None:
                                step_m = step_m | sv.is_none
                    elif cn:
                        step_m = torch.zeros((B, T), dtype=torch.bool, device=dev)
                    else:
                        eff_h = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}[h] if flipped else h
                        if eff_h == "<":
                            step_m = sv.data < cv - 1e-9
                        elif eff_h == "<=":
                            step_m = sv.data <= cv + 1e-9
                        elif eff_h == ">":
                            step_m = sv.data > cv + 1e-9
                        else:
                            step_m = sv.data >= cv - 1e-9
                        if sv.is_none is not None:
                            step_m = step_m & (~sv.is_none)
                else:
                    if h == "=":
                        if a.is_none is not None or b.is_none is not None:
                            na = torch.zeros((B, T), dtype=torch.bool, device=dev) if a.is_none is None else a.is_none
                            nb = torch.zeros((B, T), dtype=torch.bool, device=dev) if b.is_none is None else b.is_none
                            step_m = (na & nb) | ((~na) & (~nb) & (torch.abs(a.data - b.data) < 1e-6))
                        else:
                            step_m = torch.abs(a.data - b.data) < 1e-6
                    elif h == "<>":
                        if a.is_none is not None or b.is_none is not None:
                            na = torch.zeros((B, T), dtype=torch.bool, device=dev) if a.is_none is None else a.is_none
                            nb = torch.zeros((B, T), dtype=torch.bool, device=dev) if b.is_none is None else b.is_none
                            eq = (na & nb) | ((~na) & (~nb) & (torch.abs(a.data - b.data) < 1e-6))
                            step_m = ~eq
                        else:
                            step_m = torch.abs(a.data - b.data) >= 1e-6
                    elif h == "<":
                        step_m = a.data < b.data - 1e-9
                    elif h == "<=":
                        step_m = a.data <= b.data + 1e-9
                    elif h == ">":
                        step_m = a.data > b.data + 1e-9
                    else:
                        step_m = a.data >= b.data - 1e-9
                    if h not in ("=", "<>"):
                        if a.is_none is not None:
                            step_m = step_m & (~a.is_none)
                        if b.is_none is not None:
                            step_m = step_m & (~b.is_none)
                m = step_m if m is None else (m & step_m)
            if m is None:
                m = torch.ones((B, T), dtype=torch.bool, device=dev)
            return StreamVal(m.to(dtype), kind="bool", domain=2)

        if h in _BOOL_OPS:
            args = [_to_stream(eval_expr(a, loc), B, T, dev, dtype).data > 0.5 for a in expr[1:]]
            if h == "not":
                return StreamVal((~args[0]).to(dtype), kind="bool", domain=2)
            m = args[0]
            for a in args[1:]:
                if h == "and":
                    m = m & a
                elif h == "or":
                    m = m | a
                else:
                    m = m ^ a
            return StreamVal(m.to(dtype), kind="bool", domain=2)

        if h == "bin":
            sv = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype).data
            cuts = expr[2]
            cnt = torch.zeros(B, T, dtype=torch.long, device=dev)
            for c in cuts:
                cv = _to_stream(eval_expr(c, loc), B, T, dev, dtype).data
                cnt = cnt + (sv >= cv).long()
            return StreamVal(cnt.to(dtype), kind="enum", domain=len(cuts) + 1)

        # --- Conditionals & scoping ---
        if h == "if":
            cond = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype).data > 0.5
            t_sv = _to_stream(eval_expr(expr[2], loc), B, T, dev, dtype)
            f_sv = _to_stream(eval_expr(expr[3], loc), B, T, dev, dtype)
            td, fd = _broadcast_data(t_sv.data, f_sv.data)
            ce = cond if td.ndim == 2 else cond.unsqueeze(-1)
            out_d = torch.where(ce, td, fd)
            if t_sv.is_none is not None or f_sv.is_none is not None:
                tn = torch.zeros(B, T, dtype=torch.bool, device=dev) if t_sv.is_none is None else t_sv.is_none
                fn = torch.zeros(B, T, dtype=torch.bool, device=dev) if f_sv.is_none is None else f_sv.is_none
                out_n = torch.where(cond, tn, fn)
            else:
                out_n = None
            dom = t_sv.domain if t_sv.domain is not None else f_sv.domain
            out_sd = None
            if t_sv.sparse_dist is not None and f_sv.is_none is not None and bool(f_sv.is_none.all()):
                sw, sk = t_sv.sparse_dist
                out_sd = (torch.where(cond.unsqueeze(-1), sw, torch.zeros_like(sw)), sk)
            elif f_sv.sparse_dist is not None and t_sv.is_none is not None and bool(t_sv.is_none.all()):
                sw, sk = f_sv.sparse_dist
                out_sd = (torch.where((~cond).unsqueeze(-1), sw, torch.zeros_like(sw)), sk)
            return StreamVal(out_d, kind=t_sv.kind, is_none=out_n, domain=dom, sparse_dist=out_sd)

        if h == "cond":
            # Evaluate bottom-up so earlier clauses take priority
            clauses = expr[1:]
            out_sv = None
            for cl in reversed(clauses):
                val = _to_stream(eval_expr(cl[1], loc), B, T, dev, dtype)
                if cl[0] == "else":
                    out_sv = val
                else:
                    cond = _to_stream(eval_expr(cl[0], loc), B, T, dev, dtype).data > 0.5
                    if out_sv is None:
                        out_sv = StreamVal(torch.zeros_like(val.data), kind=val.kind, domain=val.domain)
                    vd, od = _broadcast_data(val.data, out_sv.data)
                    ce = cond if vd.ndim == 2 else cond.unsqueeze(-1)
                    out_d = torch.where(ce, vd, od)
                    if val.is_none is not None or out_sv.is_none is not None:
                        vn = torch.zeros(B, T, dtype=torch.bool, device=dev) if val.is_none is None else val.is_none
                        on = torch.zeros(B, T, dtype=torch.bool, device=dev) if out_sv.is_none is None else out_sv.is_none
                        out_n = torch.where(cond, vn, on)
                    else:
                        out_n = None
                    out_sv = StreamVal(out_d, kind=val.kind, is_none=out_n, domain=val.domain or out_sv.domain)
            assert out_sv is not None
            return out_sv

        if h == "case":
            key_sv = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype).data
            out_sv = None
            for cl in reversed(expr[2:]):
                val = _to_stream(eval_expr(cl[1], loc), B, T, dev, dtype)
                if cl[0] == "else":
                    out_sv = val
                else:
                    pats = cl[0] if isinstance(cl[0], list) else [cl[0]]
                    cond = torch.zeros(B, T, dtype=torch.bool, device=dev)
                    for p in pats:
                        pv = _to_stream(eval_expr(p, loc), B, T, dev, dtype).data
                        cond = cond | (torch.abs(key_sv - pv) < 1e-6)
                    if out_sv is None:
                        out_sv = StreamVal(torch.zeros_like(val.data), kind=val.kind, domain=val.domain)
                    vd, od = _broadcast_data(val.data, out_sv.data)
                    ce = cond if vd.ndim == 2 else cond.unsqueeze(-1)
                    out_sv = StreamVal(torch.where(ce, vd, od), kind=val.kind, domain=val.domain or out_sv.domain)
            assert out_sv is not None
            return out_sv

        if h == "at":
            pos_p = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype).data > 0.5
            val = _to_stream(eval_expr(expr[2], loc), B, T, dev, dtype)
            pe = pos_p if val.data.ndim == 2 else pos_p.unsqueeze(-1)
            out_sd = None
            if val.sparse_dist is not None:
                sw, sk = val.sparse_dist
                out_sd = (torch.where(pos_p.unsqueeze(-1), sw, torch.zeros_like(sw)), sk)
            return StreamVal(torch.where(pe, val.data, torch.zeros_like(val.data)), kind=val.kind, domain=val.domain, sparse_dist=out_sd)

        if h == "out" and len(expr) == 2:
            sv_o = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype)
            return StreamVal(sv_o.data, kind=sv_o.kind, domain=out_dim, is_none=sv_o.is_none, sparse_dist=sv_o.sparse_dist)

        # --- Distributions & temperature ---
        if h == "combine":
            rules = expr[1:]
            n_rules = len(rules)
            # Precompute whether `"out"` appears free in any subsequent rule
            need_out_after = [False] * n_rules
            any_out_after = False
            for r_i in range(n_rules - 1, -1, -1):
                need_out_after[r_i] = any_out_after
                if not any_out_after and _contains_free_ident(rules[r_i], "out"):
                    any_out_after = True

            last_only = (
                top_last_only
                and core.readout == "last"
                and (not any_out_after or not any(_reads_var_temporally(r, "out") for r in rules))
            )
            T_eff = 1 if last_only else T
            logits = torch.zeros(B, T_eff, out_dim, dtype=dtype, device=dev)
            comb_loc = loc
            for r_i, rule in enumerate(rules):
                if isinstance(rule, list) and rule and rule[0] == "?":
                    has_holes = True
                    continue
                if not isinstance(rule, list):
                    sv_b = eval_expr(rule, comb_loc)
                    if sv_b.data.ndim == 3 and sv_b.data.shape[-1] == out_dim:
                        logits.add_(sv_b.data[:, -1:, :] if last_only else sv_b.data)
                        if need_out_after[r_i]:
                            comb_loc = dict(comb_loc)
                            out_id = logits.argmax(dim=-1).to(dtype)
                            comb_loc["out"] = StreamVal(out_id.expand(B, T) if last_only else out_id, kind="enum", domain=out_dim)
                    continue
                if not rule:
                    continue
                rk = rule[0]
                if rk not in ("boost", "suppress", "copy"):
                    sv_b = eval_expr(rule, comb_loc)
                    if sv_b.data.ndim == 3 and sv_b.data.shape[-1] == out_dim:
                        logits.add_(sv_b.data[:, -1:, :] if last_only else sv_b.data)
                        if need_out_after[r_i]:
                            comb_loc = dict(comb_loc)
                            out_id = logits.argmax(dim=-1).to(dtype)
                            comb_loc["out"] = StreamVal(out_id.expand(B, T) if last_only else out_id, kind="enum", domain=out_dim)
                    continue
                if rk in ("boost", "suppress"):
                    sign = 1.0 if rk == "boost" else -1.0
                    # Fast path for target lists `(out (c1 ... ck))` or `(c1 ... ck)`
                    if len(rule) in (3, 4):
                        tgt_arg = rule[2]
                        wrapped_out = isinstance(tgt_arg, list) and len(tgt_arg) == 2 and tgt_arg[0] == "out"
                        tgt_inner = tgt_arg[1] if wrapped_out else tgt_arg
                        if isinstance(tgt_inner, list) and _is_target_list(tgt_inner):
                            if not tgt_inner:
                                continue
                            cond_full = _to_stream(eval_expr(rule[1], comb_loc), B, T, dev, dtype).data
                            cond_t = cond_full[:, -1:] if last_only else cond_full
                            if len(rule) == 4:
                                wc = _try_const_scalar(rule[3])
                                w = wc[0] if wc is not None else float(_to_stream(eval_expr(rule[3], comb_loc), B, T, dev, dtype).data[0, 0].item())
                            else:
                                w = 1.0
                            delta = (sign * w) * cond_t
                            const_ids: list[int] | None = []
                            for te in tgt_inner:
                                cs = _try_const_scalar(te)
                                if cs is None:
                                    const_ids = None
                                    break
                                const_ids.append(max(0, min(out_dim - 1, int(cs[0]))))
                            if const_ids is not None:
                                if len(const_ids) == 1:
                                    logits[:, :, const_ids[0]].add_(delta)
                                else:
                                    idx_t = torch.tensor(const_ids, dtype=torch.long, device=dev)
                                    logits.index_add_(2, idx_t, delta.unsqueeze(-1).expand(B, T_eff, len(const_ids)))
                            else:
                                dyn_idx = []
                                for te in tgt_inner:
                                    td_i = _to_stream(eval_expr(te, comb_loc), B, T, dev, dtype).data
                                    if last_only:
                                        td_i = td_i[:, -1:]
                                    dyn_idx.append(td_i.long().clamp(0, out_dim - 1))
                                idx_btk = torch.stack(dyn_idx, dim=-1)
                                logits.scatter_add_(2, idx_btk, delta.unsqueeze(-1).expand(B, T_eff, len(dyn_idx)))
                            continue

                    if len(rule) == 2:
                        # Unconditional 1-arg `(suppress target)` / `(boost target)` (weight 1.0)
                        cond_t = torch.ones(B, T_eff, dtype=dtype, device=dev)
                        tgt_expr = rule[1]
                        w = 1.0
                        tgt = None
                    elif len(rule) == 3:
                        r1 = _to_stream(eval_expr(rule[1], comb_loc), B, T, dev, dtype)
                        if r1.kind == "bool":
                            cond_t = r1.data[:, -1:] if last_only else r1.data
                            tgt_expr = rule[2]
                            w = 1.0
                            tgt = None
                        else:
                            cond_t = torch.ones(B, T_eff, dtype=dtype, device=dev)
                            tgt = r1
                            tgt_expr = None
                            wc = _try_const_scalar(rule[2])
                            w = wc[0] if wc is not None else float(_to_stream(eval_expr(rule[2], comb_loc), B, T, dev, dtype).data[0, 0].item())
                    else:
                        cond_full = _to_stream(eval_expr(rule[1], comb_loc), B, T, dev, dtype).data
                        cond_t = cond_full[:, -1:] if last_only else cond_full
                        tgt_expr = rule[2]
                        wc = _try_const_scalar(rule[3])
                        w = wc[0] if wc is not None else float(_to_stream(eval_expr(rule[3], comb_loc), B, T, dev, dtype).data[0, 0].item())
                        tgt = None

                    if tgt is None and tgt_expr is not None:
                        unwrapped = tgt_expr[1] if (isinstance(tgt_expr, list) and len(tgt_expr) == 2 and tgt_expr[0] == "out") else tgt_expr
                        cs_t = _try_const_scalar(unwrapped)
                        if cs_t is not None:
                            c_id = max(0, min(out_dim - 1, int(cs_t[0])))
                            logits[:, :, c_id].add_(cond_t, alpha=sign * w)
                            continue
                        tgt = _to_stream(eval_expr(tgt_expr, comb_loc), B, T, dev, dtype)

                    assert tgt is not None
                    if tgt.data.ndim == 2:
                        td = tgt.data[:, -1:] if last_only else tgt.data
                        tgt_idx = td.long().clamp(0, out_dim - 1).unsqueeze(-1)
                        logits.scatter_add_(2, tgt_idx, (sign * w * cond_t).to(dtype).unsqueeze(-1))
                    else:
                        td = tgt.data[:, -1:, :] if last_only else tgt.data
                        logits.add_(td * (sign * w * cond_t).unsqueeze(-1))
                elif rk == "copy":
                    src = _to_stream(eval_expr(rule[1], comb_loc), B, T, dev, dtype)
                    if len(rule) >= 3:
                        wc = _try_const_scalar(rule[2])
                        w = wc[0] if wc is not None else float(_to_stream(eval_expr(rule[2], comb_loc), B, T, dev, dtype).data[0, 0].item())
                    else:
                        w = 1.0
                    if src.sparse_dist is not None:
                        sw, sk = src.sparse_dist  # sw: [B, T, T], sk: [B, T]
                        sw_use = sw[:, -1:, :] if last_only else sw
                        in_rng = (sk >= 0) & (sk < out_dim)
                        sw_eff = sw_use.to(dtype) * in_rng.unsqueeze(1).to(dtype)
                        if src.is_none is not None:
                            sn = src.is_none[:, -1:] if last_only else src.is_none
                            sw_eff = torch.where(sn.unsqueeze(-1), torch.zeros_like(sw_eff), sw_eff)
                        sk_idx = sk.clamp(0, out_dim - 1).unsqueeze(1).expand(B, T_eff, T)
                        logits.scatter_add_(2, sk_idx, w * sw_eff)
                    elif src.data.ndim == 2:
                        sd = src.data[:, -1:] if last_only else src.data
                        tok_l = sd.long()
                        in_rng = (tok_l >= 0) & (tok_l < out_dim)
                        w_mask = in_rng.to(dtype) * w
                        if src.is_none is not None:
                            sn = src.is_none[:, -1:] if last_only else src.is_none
                            w_mask = torch.where(sn, torch.zeros_like(w_mask), w_mask)
                        logits.scatter_add_(2, tok_l.clamp(0, out_dim - 1).unsqueeze(-1), w_mask.unsqueeze(-1))
                    else:
                        sd = src.data[:, -1:, :] if last_only else src.data
                        logits.add_(sd, alpha=w)
            return StreamVal(logits, kind="logits", domain=out_dim)

        if h == "scale-temp":
            lg = _to_stream(eval_expr(expr[1], loc), B, T, dev, dtype)
            temp = _to_stream(eval_expr(expr[2], loc), B, T, dev, dtype).data.clamp_min(1e-6)
            te = temp if lg.data.ndim == 2 else temp.unsqueeze(-1)
            return StreamVal(lg.data / te, kind=lg.kind, domain=lg.domain)

        raise SyntaxError(f"unknown shrdlu form {h!r}")

    last_val = None
    n_body = len(core.body)
    for b_idx, form in enumerate(core.body):
        last_val = eval_expr(form, env, top_last_only=(b_idx == n_body - 1))
    final_sv = _to_stream(last_val, B, T, dev, dtype)

    # Slice readout="last" vs "all"
    if core.readout == "last":
        out_data = final_sv.data[:, -1]
    else:
        out_data = final_sv.data

    if out_dim == 1 and out_data.ndim <= 2:
        preds = out_data.float()
    elif out_data.ndim == (2 if core.readout == "last" else 3):
        preds = out_data.argmax(dim=-1)
    else:
        preds = out_data.round().long()
        if final_sv.is_none is not None:
            none_m = final_sv.is_none[:, -1] if core.readout == "last" else final_sv.is_none
            preds = torch.where(none_m, torch.full_like(preds, out_dim - 1), preds)

    return EvalResult(value=final_sv, preds=preds, env=env, has_holes=has_holes)
