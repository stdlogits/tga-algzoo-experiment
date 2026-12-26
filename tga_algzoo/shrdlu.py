"""shrdlu (v4): a circuit-layer symbolic language for bTGA, Hybrid, and bGDN (docs/shrdlu.md).

Clean-sheet v4 implementation covering:
- `Program` AST, parser (`parse_program`), and canonical s-expression formatter (`format_program`,
  `format_expr`), sharing `asm.read` with `etaoin`.
- Hygienic, zero-`lambda` standard macro expansion (`expand_macros`) covering all macros in
  `docs/shrdlu.md`.
- Static typechecker and architecture legality validator (`check_program`, `infer_types`) over
  the 5 structural types (`real`, `bool`, `int`, `vec`, `dict`).
- Strict DOF counting (`expr_dof`, `program_dof`) for decompiler compression gates.
- Vectorized exact symbolic reference evaluator (`eval_program`) in PyTorch.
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
STREAM_TYPES = ("real", "bool", "int", "vec", "dict")

_FOLD_OPS = frozenset({"+", "*", "max", "min", "and", "or"})
_CORE_FOLD_OPS = frozenset({"+", "*", "max", "and"})
_CMP_OPS = frozenset({"=", "<>", "<", "<=", ">", ">="})
_SOFT_CMP_OPS = frozenset({"=~", "<~"})

_CORE_FORMS = frozenset(
    {
        # Bindings & control
        "define",
        "let",
        "let*",
        "if",
        "if~",
        # Local history
        "prev",
        # Causal scans
        "scan",
        "scan~",
        "scan-dict",
        "scan-dict~",
        "scan-group",
        # Global attention
        "attend",
        "attend~",
        "at",
        # Vectors, indexing, casts & intrinsics
        "vec",
        "vec-of",
        "len",
        "domain",
        "real",
        "int",
        "ref",
        "argmax",
        # Arithmetic, logic & comparisons
        "+",
        "-",
        "*",
        "/",
        "div",
        "%",
        "max",
        "=",
        "<",
        "=~",
        "<~",
        "paired?",
        "not",
        "and",
        # Honest hole
        "?",
    }
)

_MACRO_FORMS = frozenset(
    {
        "cond",
        "case",
        "<>",
        ">",
        "<=",
        ">=",
        "or",
        "min",
        "abs",
        "argmin",
        "none?",
        "cumsum",
        "dot",
        "one-hot",
        "bin",
        "cur-pos",
        "cur-len",
        "window",
        "ngram?",
        "prefix-sum",
        "prefix-count",
        "prefix-any?",
        "prefix-parity",
        "step-index",
        "since",
        "latch",
        "latch~",
        "ema",
        "dict-lookup",
        "mean",
        "sum",
        "frac",
        "count",
        "exists?",
        "gather",
        "lookup",
        "lookup-last",
        "argmax-of",
        "max-of",
        "rank",
        "kth-largest",
        "prev-same",
        "window-argmax",
        "ptr-hop",
        "hist",
        "count-of",
        "mode",
        "cdf",
        "vote",
        "->",
        "in?",
        "between?",
    }
)


# --- Group multiplication tables -----------------------------------------------------------------

def _build_d4_table() -> torch.Tensor:
    """D_4 multiplication table: 0..3 = r^k, 4..7 = s*r^k with r^4 = s^2 = e, rs = s r^{-1}."""
    tab = torch.zeros((8, 8), dtype=torch.long)
    for a in range(8):
        ra, fa = a % 4, a // 4
        for b in range(8):
            rb, fb = b % 4, b // 4
            if fb == 0:
                rc, fc = (ra + rb) % 4, fa
            else:
                # (s^fa r^ra)(s r^rb) = s^{fa+1} r^{rb - ra}
                rc, fc = (rb - ra) % 4, 1 - fa
            tab[a, b] = fc * 4 + rc
    return tab


_D4_TABLE = _build_d4_table()


# --- Tokenizer helpers ---------------------------------------------------------------------------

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
    tok_obj = _load_hf_tokenizer(tokenizer_id)
    if tok_obj is None:
        return ()
    return tuple(int(i) for i in tok_obj.encode(text, add_special_tokens=False))


_TOK_OBJ_CACHE: weakref.WeakKeyDictionary[Any, dict[str, tuple[int, ...]]] = weakref.WeakKeyDictionary()
_TOK_OBJ_CACHE_MAX = 16384


def _encode_with_tok_obj(tok_obj: Any, text: str) -> tuple[int, ...]:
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
    tok_id: int,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
) -> str | int:
    """Render integer token id as a round-trip-safe double-quoted string literal when possible."""
    tid = int(tok_id)
    if decode_token is None:
        return tid
    try:
        s = decode_token(tid)
    except Exception:
        return tid
    if not isinstance(s, str) or not s:
        return tid
    if encode_token is not None:
        try:
            enc = encode_token(s)
            if isinstance(enc, int):
                if enc != tid:
                    return tid
            elif isinstance(enc, (list, tuple)):
                if len(enc) != 1 or int(enc[0]) != tid:
                    return tid
            else:
                return tid
        except Exception:
            return tid
    return asm.quote_str(s)


# --- Atom predicates -----------------------------------------------------------------------------

def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_int_val(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) or (
        isinstance(x, float) and math.isfinite(x) and x.is_integer()
    )


def _as_int(x: Any, what: str) -> int:
    if not _is_int_val(x):
        raise SyntaxError(f"{what} must be an integer, got {x!r}")
    return int(x)


def _is_sym(x: Any) -> bool:
    return isinstance(x, str) and len(x) >= 2 and x[0] == "'"


def _is_bool_lit(x: Any) -> bool:
    return isinstance(x, bool) or x in ("#t", "#f")


def _is_neg_inf(x: Any) -> bool:
    return (isinstance(x, float) and math.isinf(x) and x < 0) or x == "-inf"


def _is_literal(x: Any) -> bool:
    return _is_num(x) or _is_bool_lit(x) or _is_sym(x) or asm.is_str_lit(x) or _is_neg_inf(x)


# --- Structural types ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Type:
    """Static structural type of a shrdlu v4 stream."""

    kind: str  # "real" | "bool" | "int" | "vec" | "dict"
    domain: int | None = None
    length: int | None = None
    elem: str | None = None  # "real" | "bool" | "int" for vec
    key_type: Type | None = None
    val_type: Type | None = None
    dict_mode: str | None = None

    def is_real_like(self) -> bool:
        return self.kind == "real" or (self.kind == "vec" and self.elem == "real")

    def is_discrete(self) -> bool:
        return self.kind in ("int", "bool") or (self.kind == "vec" and self.elem in ("int", "bool"))

    def is_numeric_scalar(self) -> bool:
        return self.kind in ("real", "int", "bool")

    def matches(self, other: Type) -> bool:
        if self.kind != other.kind:
            return False
        if self.kind == "vec":
            if self.length is not None and other.length is not None and self.length != other.length:
                return False
            if self.elem is not None and other.elem is not None and self.elem != other.elem:
                return False
        return True

    def __str__(self) -> str:
        if self.kind == "int":
            return f"(int {self.domain})" if self.domain is not None else "int"
        if self.kind == "vec":
            el = f":{self.elem}" if self.elem else ""
            ln = str(self.length) if self.length is not None else "?"
            return f"(vec {ln}{el})"
        return self.kind


T_REAL = Type("real")
T_BOOL = Type("bool")


def t_int(domain: int | None = None) -> Type:
    return Type("int", domain=domain)


def t_vec(length: int | None, elem: str = "real") -> Type:
    return Type("vec", length=length, elem=elem)


def t_dict(key_type: Type | None = None, val_type: Type | None = None, mode: str = "overwrite") -> Type:
    return Type("dict", key_type=key_type, val_type=val_type, dict_mode=mode)


# --- Program AST, parser & formatter -------------------------------------------------------------

@dataclass
class Program:
    """A parsed `.shrdlu` v4 circuit program."""

    arch: str                               # "btga" | "hybrid" | "bgdn"
    n: int
    vocab: int | None                       # None for continuous `val` or unresolved tokenizer
    out: int | None                         # None for `(out real)` or unresolved tokenizer
    readout: str                            # "last" | "all"
    body: list[Any]
    bidirectional: bool = False             # only valid on `btga`
    ape: bool = False                       # only valid on `btga`
    out_kind: str = "int"                   # "int" | "int_none" | "labels" | "real" | "tokenizer"
    out_labels: tuple[str, ...] = ()        # e.g. ("'broken", "'open", "'balanced")
    blocks: tuple[int, int] | None = None   # optional (B, K)
    tokenizer: str | None = None
    macros: dict[str, Any] = field(default_factory=dict)

    @property
    def causal(self) -> bool:
        return not self.bidirectional

    @property
    def nope(self) -> bool:
        return not self.ape

    @property
    def label_map(self) -> dict[str, int]:
        return {lbl: i for i, lbl in enumerate(self.out_labels)}

    @property
    def none_class_index(self) -> int | None:
        if self.out_kind == "int_none" and self.out is not None:
            return self.out - 1
        return None

    def copy(self) -> Program:
        return Program(
            arch=self.arch,
            n=self.n,
            vocab=self.vocab,
            out=self.out,
            readout=self.readout,
            body=copy.deepcopy(self.body),
            bidirectional=self.bidirectional,
            ape=self.ape,
            out_kind=self.out_kind,
            out_labels=self.out_labels,
            blocks=self.blocks,
            tokenizer=self.tokenizer,
            macros=copy.deepcopy(self.macros),
        )


def _read_shrdlu(text: str) -> list[Any]:
    """Read shrdlu s-expressions using asm._TOKEN, preserving `int` (`1`) vs `float` (`1.0`, `-inf`)."""
    stack: list[list[Any]] = [[]]
    cur = stack[0]
    for tok in asm._TOKEN.findall(text):
        if tok[0] == ";":
            continue
        if tok == "(":
            nxt: list[Any] = []
            stack.append(nxt)
            cur = nxt
        elif tok == ")":
            if len(stack) == 1:
                raise SyntaxError("unexpected )")
            done = stack.pop()
            cur = stack[-1]
            cur.append(done)
        elif tok[0] == '"':
            cur.append(tok)
        elif tok[0] in asm._NUM_CHARS:
            if "." not in tok and "e" not in tok and "E" not in tok and "inf" not in tok.lower():
                try:
                    cur.append(int(tok))
                    continue
                except ValueError:
                    pass
            try:
                cur.append(float(tok))
            except ValueError:
                cur.append(tok)
        else:
            cur.append(tok)
    if len(stack) != 1:
        raise SyntaxError("unbalanced parentheses")
    return stack[0]


def parse_program(text: str) -> Program:
    """Parse a `.shrdlu` v4 source string into a `Program`."""
    forms = _read_shrdlu(text)
    if not forms:
        raise SyntaxError("empty shrdlu program")
    macros: dict[str, Any] = {}
    prog_form = None
    for f in forms:
        if not isinstance(f, list) or not f:
            raise SyntaxError(f"expected top-level form, got {f!r}")
        if f[0] == "define-syntax":
            if len(f) < 3 or not isinstance(f[1], str):
                raise SyntaxError(f"malformed define-syntax: {f!r}")
            macros[f[1]] = f[2:]
        elif f[0] in ARCHES:
            if prog_form is not None:
                raise SyntaxError("multiple top-level architecture forms in shrdlu file")
            prog_form = f
        else:
            raise SyntaxError(f"unexpected top-level form {f[0]!r}")
    if prog_form is None:
        raise SyntaxError("missing top-level btga/hybrid/bgdn form")

    arch = prog_form[0]
    n: int | None = None
    vocab: int | None = None
    has_val = False
    tokenizer: str | None = None
    out: int | None = None
    out_kind: str = "int"
    out_labels: tuple[str, ...] = ()
    has_out = False
    readout: str | None = None
    bidirectional = False
    ape = False
    blocks: tuple[int, int] | None = None

    idx = 1
    while idx < len(prog_form):
        item = prog_form[idx]
        if item == "val":
            if has_val or vocab is not None or tokenizer is not None:
                raise SyntaxError("duplicate input specification")
            has_val = True
            idx += 1
        elif item == "bidirectional":
            if arch != "btga":
                raise SyntaxError(f"`bidirectional` is only allowed on btga, not {arch}")
            bidirectional = True
            idx += 1
        elif item == "ape":
            if arch != "btga":
                raise SyntaxError(f"`ape` is only allowed on btga, not {arch}")
            ape = True
            idx += 1
        elif item in ("causal", "nope"):
            raise SyntaxError(
                f"flag `{item}` was removed in shrdlu v4 (all architectures default to causal NoPE; "
                f"use `bidirectional` and/or `ape` on btga)"
            )
        elif isinstance(item, list) and item and item[0] == "n":
            if len(item) != 2:
                raise SyntaxError(f"expected (n N), got {item!r}")
            n = _as_int(item[1], "n")
            if n < 1:
                raise SyntaxError(f"n must be >= 1, got {n}")
            idx += 1
        elif isinstance(item, list) and item and item[0] == "in":
            if len(item) != 2:
                raise SyntaxError(f"expected (in V), got {item!r}")
            if has_val or vocab is not None or tokenizer is not None:
                raise SyntaxError("duplicate input specification")
            vocab = _as_int(item[1], "in")
            if vocab < 1:
                raise SyntaxError(f"in vocab must be >= 1, got {vocab}")
            idx += 1
        elif isinstance(item, list) and item and item[0] == "tokenizer":
            if len(item) != 2 or not asm.is_str_lit(item[1]):
                raise SyntaxError(f'expected (tokenizer "ID"), got {item!r}')
            if has_val or vocab is not None or tokenizer is not None:
                raise SyntaxError("duplicate input specification")
            tokenizer = asm.unquote_str(item[1])
            idx += 1
        elif isinstance(item, list) and item and item[0] == "out":
            if has_out:
                raise SyntaxError("duplicate (out ...) specification")
            has_out = True
            if len(item) == 2 and item[1] == "real":
                out = None
                out_kind = "real"
            elif len(item) == 2 and isinstance(item[1], list):
                if not item[1] or not all(isinstance(s, str) and not _is_sym(s) for s in item[1]):
                    raise SyntaxError(f"expected (out (sym0 sym1 ...)), got {item!r}")
                out_labels = tuple(f"'{s}" for s in item[1])
                out = len(out_labels)
                out_kind = "labels"
            elif len(item) == 2:
                out = _as_int(item[1], "out")
                if out < 1:
                    raise SyntaxError(f"out must be >= 1, got {out}")
                out_kind = "int"
            elif len(item) == 3 and item[2] == "none":
                base_c = _as_int(item[1], "out")
                if base_c < 1:
                    raise SyntaxError(f"out must be >= 1, got {base_c}")
                out = base_c + 1
                out_kind = "int_none"
            else:
                raise SyntaxError(f"malformed (out ...) header: {item!r}")
            idx += 1
        elif isinstance(item, list) and item and item[0] == "readout":
            if len(item) != 2 or item[1] not in ("last", "all"):
                raise SyntaxError(f"expected (readout last|all), got {item!r}")
            readout = item[1]
            idx += 1
        elif isinstance(item, list) and item and item[0] == "blocks":
            if len(item) != 3:
                raise SyntaxError(f"expected (blocks B K), got {item!r}")
            B, K = _as_int(item[1], "blocks B"), _as_int(item[2], "blocks K")
            if B < 1 or K < 1:
                raise SyntaxError(f"(blocks B K) requires B >= 1, K >= 1, got {(B, K)}")
            if arch == "hybrid" and K < 2:
                raise SyntaxError(f"hybrid (blocks B K) requires K >= 2, got {K}")
            blocks = (B, K)
            idx += 1
        else:
            break

    body = prog_form[idx:]
    if n is None:
        raise SyntaxError(f"{arch} header requires (n N)")
    if not (has_val or vocab is not None or tokenizer is not None):
        raise SyntaxError(f"{arch} header requires (in V), (tokenizer \"ID\"), or val")
    if readout is None:
        raise SyntaxError(f"{arch} header requires (readout last|all)")
    if not has_out:
        if tokenizer is None:
            raise SyntaxError(f"{arch} header requires (out ...) unless (tokenizer \"ID\") is set")
        out_kind = "tokenizer"
    if not body:
        raise SyntaxError(f"{arch} program has empty body")

    return Program(
        arch=arch,
        n=n,
        vocab=vocab,
        out=out,
        readout=readout,
        body=body,
        bidirectional=bidirectional,
        ape=ape,
        out_kind=out_kind,
        out_labels=out_labels,
        blocks=blocks,
        tokenizer=tokenizer,
        macros=macros,
    )


def _fmt_atom(x: Any) -> str:
    if isinstance(x, bool):
        return "#t" if x else "#f"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if math.isinf(x):
            return "-inf" if x < 0 else "inf"
        if x.is_integer() and abs(x) < 1e9:
            return f"{int(x)}.0"
        return f"{x:g}"
    return str(x)


def format_expr(expr: Any, indent: int = 0, width: int = 96) -> str:
    """Format a shrdlu s-expression cleanly."""
    if not isinstance(expr, list):
        return _fmt_atom(expr)
    if not expr:
        return "()"
    flat = "(" + " ".join(format_expr(e, 0, width) for e in expr) + ")"
    if indent + len(flat) <= width:
        return flat
    head = format_expr(expr[0], 0, width)
    if head in ("define", "let", "let*", "cond", "case", "attend", "attend~", "vec-of", "->"):
        sub_indent = indent + 2
        pad = "\n" + " " * sub_indent
        if head in ("define", "attend", "attend~", "vec-of") and len(expr) >= 3:
            first = format_expr(expr[1], 0, width)
            rest = [format_expr(e, sub_indent, width) for e in expr[2:]]
            return f"({head} {first}{pad}" + pad.join(rest) + ")"
        rest = [format_expr(e, sub_indent, width) for e in expr[1:]]
        return f"({head}{pad}" + pad.join(rest) + ")"
    sub_indent = indent + len(head) + 2
    pad = "\n" + " " * sub_indent
    rest = [format_expr(e, sub_indent, width) for e in expr[1:]]
    return f"({head} " + pad.join(rest) + ")"


def format_program(prog: Program, width: int = 96) -> str:
    """Format a `Program` back to canonical `.shrdlu` v4 source."""
    hdr = [prog.arch, f"(n {prog.n})"]
    if prog.tokenizer is not None:
        hdr.append(f"(tokenizer {asm.quote_str(prog.tokenizer)})")
    elif prog.vocab is not None:
        hdr.append(f"(in {prog.vocab})")
    else:
        hdr.append("val")

    if prog.out_kind == "real":
        hdr.append("(out real)")
    elif prog.out_kind == "labels":
        lbls = " ".join(s.lstrip("'") for s in prog.out_labels)
        hdr.append(f"(out ({lbls}))")
    elif prog.out_kind == "int_none" and prog.out is not None:
        hdr.append(f"(out {prog.out - 1} none)")
    elif prog.out_kind == "int" and prog.out is not None:
        hdr.append(f"(out {prog.out})")

    hdr.append(f"(readout {prog.readout})")
    if prog.arch == "btga":
        if prog.bidirectional:
            hdr.append("bidirectional")
        if prog.ape:
            hdr.append("ape")
    if prog.blocks is not None:
        hdr.append(f"(blocks {prog.blocks[0]} {prog.blocks[1]})")

    lines = ["(" + " ".join(hdr)]
    for stmt in prog.body:
        lines.append("  " + format_expr(stmt, indent=2, width=width))
    lines[-1] += ")"
    return "\n".join(lines) + "\n"


# --- Hygienic standard macro expansion -----------------------------------------------------------

def _subst_var(expr: Any, var: str, val: Any) -> Any:
    """Capture-avoiding substitution of `var -> val` for static compile-time `vec-of` unrolling."""
    if expr == var:
        return val
    if not isinstance(expr, list) or not expr:
        return expr
    h = expr[0]
    if h == "vec-of" and len(expr) == 3 and isinstance(expr[1], list) and expr[1][0] == var:
        return [h, [expr[1][0], _subst_var(expr[1][1], var, val)], expr[2]]
    if h in ("attend", "attend~") and len(expr) >= 2 and expr[1] == [var]:
        return expr
    if h in ("let", "let*") and len(expr) >= 3 and isinstance(expr[1], list):
        shadowed = any(isinstance(b, list) and b[:1] == [var] for b in expr[1])
        if shadowed:
            return expr
    return [_subst_var(e, var, val) for e in expr]


class _MacroExpander:
    """Hygienic v4 macro expander (zero `lambda`, fresh binders for nested `attend`/`vec-of`)."""

    def __init__(self, prog: Program) -> None:
        self.prog = prog
        self._counter = 0

    def _fresh(self, prefix: str) -> str:
        self._counter += 1
        return f"_{prefix}{self._counter}"

    def _cur_pos(self) -> Any:
        if self.prog.ape:
            return "pos"
        if self.prog.arch == "btga":
            raise SyntaxError("(cur-pos) is illegal on NoPE btga (requires `ape`)")
        return ["-", ["scan", 1, 1], 1]

    def _cur_len(self) -> Any:
        if self.prog.bidirectional:
            return "n"
        return ["+", self._cur_pos(), 1]

    def _is_cur_pos_expr(self, expr: Any) -> bool:
        if expr == "pos" and self.prog.ape:
            return True
        if isinstance(expr, list) and expr == ["cur-pos"]:
            return True
        if not self.prog.ape and expr == ["-", ["scan", 1, 1], 1]:
            return True
        return False

    def _as_static_int(self, expr: Any, what: str) -> int:
        if _is_int_val(expr):
            return int(expr)
        if expr == "n":
            return int(self.prog.n)
        if expr == "out" and self.prog.out is not None:
            return int(self.prog.out)
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h == "+" and len(expr) == 3:
                return self._as_static_int(expr[1], what) + self._as_static_int(expr[2], what)
            if h == "-" and len(expr) == 3:
                return self._as_static_int(expr[1], what) - self._as_static_int(expr[2], what)
            if h == "div" and len(expr) == 3:
                return self._as_static_int(expr[1], what) // self._as_static_int(expr[2], what)
        raise SyntaxError(f"{what} must be a compile-time integer, got {expr!r}")

    def expand_body(self, body: list[Any]) -> list[Any]:
        return [self.expand(e) for e in body]

    def expand(self, expr: Any) -> Any:
        if not isinstance(expr, list) or not expr:
            return expr
        head = expr[0]
        if not isinstance(head, str):
            return [self.expand(e) for e in expr]

        # Special forms that introduce bindings or literal clauses
        if head == "define":
            if len(expr) != 3 or not isinstance(expr[1], str):
                raise SyntaxError(f"malformed define: {expr!r}")
            return ["define", expr[1], self.expand(expr[2])]

        if head in ("let", "let*"):
            if len(expr) < 3 or not isinstance(expr[1], list):
                raise SyntaxError(f"malformed {head}: {expr!r}")
            binds = []
            for b in expr[1]:
                if not isinstance(b, list) or len(b) != 2 or not isinstance(b[0], str):
                    raise SyntaxError(f"malformed {head} binding: {b!r}")
                binds.append([b[0], self.expand(b[1])])
            return [head, binds, *(self.expand(b) for b in expr[2:])]

        if head == "?":
            return copy.deepcopy(expr)

        if head == "vec-of":
            if len(expr) != 3 or not isinstance(expr[1], list) or len(expr[1]) != 2:
                raise SyntaxError(f"expected (vec-of (i C) body), got {expr!r}")
            var, bound = expr[1]
            exp_bound = self.expand(bound)
            try:
                return ["vec-of", [var, exp_bound], self.expand(expr[2])]
            except SyntaxError:
                # If `body` uses `var` as a compile-time integer parameter (e.g. `ptr-hop`), unroll small static `vec-of`!
                C = self._as_static_int(exp_bound, "vec-of bound")
                if C > 64:
                    raise
                return ["vec", *(self.expand(_subst_var(expr[2], var, ci)) for ci in range(C))]

        if head in ("attend", "attend~"):
            if len(expr) not in (4, 5) or not isinstance(expr[1], list) or len(expr[1]) != 1:
                raise SyntaxError(f"expected ({head} (j) score val [default]), got {expr!r}")
            jvar = expr[1][0]
            out = [head, [jvar], self.expand(expr[2]), self.expand(expr[3])]
            if len(expr) == 5:
                out.append(self.expand(expr[4]))
            return out

        if head == "at":
            if len(expr) != 3 or not isinstance(expr[1], str):
                raise SyntaxError(f"expected (at j expr), got {expr!r}")
            return ["at", expr[1], self.expand(expr[2])]

        # Branching macros: cond & case
        if head == "cond":
            if len(expr) < 2:
                raise SyntaxError(f"malformed cond: {expr!r}")
            clauses = expr[1:]
            last = clauses[-1]
            if not (isinstance(last, list) and len(last) == 2 and last[0] == "else"):
                raise SyntaxError("cond requires a final (else expr) clause")
            res = self.expand(last[1])
            for cl in reversed(clauses[:-1]):
                if not isinstance(cl, list) or len(cl) != 2:
                    raise SyntaxError(f"malformed cond clause: {cl!r}")
                res = ["if", self.expand(cl[0]), self.expand(cl[1]), res]
            return res

        if head == "case":
            if len(expr) < 3:
                raise SyntaxError(f"malformed case: {expr!r}")
            val_e = self.expand(expr[1])
            clauses = expr[2:]
            last = clauses[-1]
            if not (isinstance(last, list) and len(last) == 2 and last[0] == "else"):
                raise SyntaxError("case requires a final (else expr) clause")
            vname = self._fresh("cv")
            res = self.expand(last[1])
            for cl in reversed(clauses[:-1]):
                if not isinstance(cl, list) or len(cl) != 2:
                    raise SyntaxError(f"malformed case clause: {cl!r}")
                pat, body = cl[0], self.expand(cl[1])
                if isinstance(pat, list) and pat[:1] == ["vec"]:
                    cond_e = self.expand(["in?", vname, pat])
                else:
                    cond_e = ["=", vname, self.expand(pat)]
                res = ["if", cond_e, body, res]
            return ["let", [[vname, val_e]], res]

        # Thread-first pipe
        if head == "->":
            if len(expr) < 2:
                raise SyntaxError(f"malformed ->: {expr!r}")
            steps = expr[2:]
            # Balance long pure additive score chains `(-> t0 (+ t1) (+ t2) ...)` into an O(log N)-depth tree
            # so large LM programs with hundreds/thousands of circuits never hit Python's recursion limit.
            if len(steps) > 32 and all(isinstance(s, list) and len(s) == 2 and s[0] == "+" for s in steps):
                terms = [self.expand(expr[1]), *(self.expand(s[1]) for s in steps)]
                while len(terms) > 1:
                    nxt: list[Any] = []
                    for i in range(0, len(terms), 2):
                        if i + 1 < len(terms):
                            nxt.append(["+", terms[i], terms[i + 1]])
                        else:
                            nxt.append(terms[i])
                    terms = nxt
                return terms[0]
            acc = expr[1]
            for step in steps:
                if isinstance(step, list) and step:
                    acc = [step[0], acc, *step[1:]]
                else:
                    acc = [step, acc]
            return self.expand(acc)

        # Derived comparisons, logic & extrema
        if head == "none?":
            if len(expr) != 2:
                raise SyntaxError(f"expected (none? x), got {expr!r}")
            return ["=", self.expand(expr[1]), "'none"]

        if head == "<>":
            if len(expr) != 3:
                raise SyntaxError(f"expected (<> a b), got {expr!r}")
            return ["not", ["=", self.expand(expr[1]), self.expand(expr[2])]]

        if head == ">":
            if len(expr) != 3:
                raise SyntaxError(f"expected (> a b), got {expr!r}")
            return ["<", self.expand(expr[2]), self.expand(expr[1])]

        if head == "<=":
            if len(expr) != 3:
                raise SyntaxError(f"expected (<= a b), got {expr!r}")
            a, b = self.expand(expr[1]), self.expand(expr[2])
            return ["and", ["vec", ["not", ["=", a, "'none"]], ["not", ["=", b, "'none"]], ["not", ["<", b, a]]]]

        if head == ">=":
            if len(expr) != 3:
                raise SyntaxError(f"expected (>= a b), got {expr!r}")
            a, b = self.expand(expr[1]), self.expand(expr[2])
            return ["and", ["vec", ["not", ["=", a, "'none"]], ["not", ["=", b, "'none"]], ["not", ["<", a, b]]]]

        if head == "or":
            if len(expr) == 3:
                return ["not", ["and", ["not", self.expand(expr[1])], ["not", self.expand(expr[2])]]]
            if len(expr) == 2:
                v = self.expand(expr[1])
                iv = self._fresh("i")
                return ["not", ["and", ["vec-of", [iv, ["len", v]], ["not", ["ref", v, iv]]]]]
            raise SyntaxError(f"expected (or a b) or (or v), got {expr!r}")

        if head == "min":
            if len(expr) == 3:
                return ["-", ["max", ["-", self.expand(expr[1])], ["-", self.expand(expr[2])]]]
            if len(expr) == 2:
                return ["-", ["max", ["-", self.expand(expr[1])]]]
            raise SyntaxError(f"expected (min a b) or (min v), got {expr!r}")

        if head == "abs":
            if len(expr) != 2:
                raise SyntaxError(f"expected (abs x), got {expr!r}")
            x = self.expand(expr[1])
            return ["max", x, ["-", x]]

        if head == "argmin":
            if len(expr) != 2:
                raise SyntaxError(f"expected (argmin v), got {expr!r}")
            return ["argmax", ["-", self.expand(expr[1])]]

        # Vector helpers
        if head == "cumsum":
            if len(expr) != 2:
                raise SyntaxError(f"expected (cumsum v), got {expr!r}")
            v = self.expand(expr[1])
            iv = self._fresh("i")
            kv = self._fresh("k")
            return ["vec-of", [iv, ["len", v]], ["+", ["vec-of", [kv, ["+", iv, 1]], ["ref", v, kv]]]]

        if head == "dot":
            if len(expr) != 3:
                raise SyntaxError(f"expected (dot u v), got {expr!r}")
            return ["+", ["*", self.expand(expr[1]), self.expand(expr[2])]]

        if head == "one-hot":
            if len(expr) not in (2, 3):
                raise SyntaxError(f"expected (one-hot tok [C]), got {expr!r}")
            tok = self.expand(expr[1])
            C = self.expand(expr[2]) if len(expr) == 3 else "out"
            cv = self._fresh("c")
            return ["vec-of", [cv, C], ["real", ["if", ["=", cv, tok], 1, 0]]]

        if head == "bin":
            if len(expr) != 3:
                raise SyntaxError(f"expected (bin x cutpoints), got {expr!r}")
            x = self.expand(expr[1])
            cs = self.expand(expr[2])
            mv = self._fresh("m")
            ge = self.expand([">=", x, ["ref", cs, mv]])
            return ["+", ["vec-of", [mv, ["len", cs]], ["if", ge, 1, 0]]]

        if head == "in?":
            if len(expr) != 3:
                raise SyntaxError(f"expected (in? x vals), got {expr!r}")
            x = self.expand(expr[1])
            vals = self.expand(expr[2])
            iv = self._fresh("i")
            return self.expand(["or", ["vec-of", [iv, ["len", vals]], ["=", x, ["ref", vals, iv]]]])

        if head == "between?":
            if len(expr) != 4:
                raise SyntaxError(f"expected (between? lo x hi), got {expr!r}")
            lo, x, hi = self.expand(expr[1]), self.expand(expr[2]), self.expand(expr[3])
            return ["and", self.expand(["<=", lo, x]), self.expand(["<=", x, hi])]

        # Position & local windows
        if head == "cur-pos":
            if len(expr) != 1:
                raise SyntaxError(f"expected (cur-pos), got {expr!r}")
            return self._cur_pos()

        if head == "cur-len":
            if len(expr) != 1:
                raise SyntaxError(f"expected (cur-len), got {expr!r}")
            return self._cur_len()

        if head == "window":
            if len(expr) != 3:
                raise SyntaxError(f"expected (window k x), got {expr!r}")
            k = self._as_static_int(expr[1], "window k")
            x = self.expand(expr[2])
            iv = self._fresh("i")
            return ["vec-of", [iv, k], ["prev", x, iv]]

        if head == "ngram?":
            if len(expr) != 3:
                raise SyntaxError(f"expected (ngram? pat x), got {expr!r}")
            pat = self.expand(expr[1])
            x = self.expand(expr[2])
            iv = self._fresh("i")
            return [
                "and",
                ["vec-of", [iv, ["len", pat]], ["=", ["prev", x, ["-", ["-", ["len", pat], 1], iv]], ["ref", pat, iv]]],
            ]

        # Running state & associative dict
        if head == "prefix-sum":
            if len(expr) != 2:
                raise SyntaxError(f"expected (prefix-sum x), got {expr!r}")
            return ["scan", 1, self.expand(expr[1])]

        if head == "prefix-count":
            if len(expr) != 2:
                raise SyntaxError(f"expected (prefix-count pred), got {expr!r}")
            return ["scan", 1, ["if", self.expand(expr[1]), 1, 0]]

        if head == "prefix-any?":
            if len(expr) != 2:
                raise SyntaxError(f"expected (prefix-any? pred), got {expr!r}")
            return ["<", 0, ["scan", 1, ["if", self.expand(expr[1]), 1, 0]]]

        if head == "prefix-parity":
            if len(expr) != 2:
                raise SyntaxError(f"expected (prefix-parity pred), got {expr!r}")
            return ["<", 0, ["scan", ["if", self.expand(expr[1]), -1, 1], 0, -1]]

        if head == "step-index":
            if len(expr) != 1:
                raise SyntaxError(f"expected (step-index), got {expr!r}")
            return ["-", ["scan", 1, 1], 1]

        if head == "since":
            if len(expr) != 2:
                raise SyntaxError(f"expected (since reset?), got {expr!r}")
            r = self.expand(expr[1])
            return ["scan", ["if", r, 0, 1], ["if", r, 0, 1]]

        if head == "latch":
            if len(expr) not in (3, 4):
                raise SyntaxError(f"expected (latch write? val [init]), got {expr!r}")
            w = self.expand(expr[1])
            v = self.expand(expr[2])
            d = ["scan-dict", 1, ["if", w, 0, "'none"], v]
            if len(expr) == 4:
                return ["ref", d, 0, self.expand(expr[3])]
            return ["ref", d, 0]

        if head == "latch~":
            if len(expr) != 3:
                raise SyntaxError(f"expected (latch~ gate val), got {expr!r}")
            g = self.expand(expr[1])
            v = self.expand(expr[2])
            return ["scan~", ["-", 1.0, g], ["*", g, v]]

        if head == "ema":
            if len(expr) != 3:
                raise SyntaxError(f"expected (ema decay val), got {expr!r}")
            d = self.expand(expr[1])
            v = self.expand(expr[2])
            return ["scan~", d, ["*", ["-", 1.0, d], v]]

        if head == "dict-lookup":
            if len(expr) not in (4, 5):
                raise SyntaxError(f"expected (dict-lookup k v q [def]), got {expr!r}")
            k, v, q = self.expand(expr[1]), self.expand(expr[2]), self.expand(expr[3])
            out = ["ref", ["scan-dict", 1, k, v], q]
            if len(expr) == 5:
                out.append(self.expand(expr[4]))
            return out

        # Attention, search, pointers & histograms
        if head == "mean":
            if len(expr) != 2:
                raise SyntaxError(f"expected (mean x), got {expr!r}")
            jv = self._fresh("j")
            return ["attend", [jv], 0, ["real", ["at", jv, self.expand(expr[1])]]]

        if head == "sum":
            if len(expr) != 2:
                raise SyntaxError(f"expected (sum x), got {expr!r}")
            return ["*", self.expand(["mean", expr[1]]), self._cur_len()]

        if head == "frac":
            if len(expr) != 2:
                raise SyntaxError(f"expected (frac pred), got {expr!r}")
            return self.expand(["mean", ["if", expr[1], 1.0, 0.0]])

        if head == "count":
            if len(expr) != 2:
                raise SyntaxError(f"expected (count pred), got {expr!r}")
            return ["int", ["*", self.expand(["frac", expr[1]]), self._cur_len()]]

        if head == "exists?":
            if len(expr) != 2:
                raise SyntaxError(f"expected (exists? pred), got {expr!r}")
            jv = self._fresh("j")
            return ["attend", [jv], ["if", ["at", jv, self.expand(expr[1])], 0, float("-inf")], "#t", "#f"]

        if head == "gather":
            if len(expr) not in (3, 4):
                raise SyntaxError(f"expected (gather arr idx [def]), got {expr!r}")
            arr = self.expand(expr[1])
            idx = self.expand(expr[2])
            if len(expr) == 3 and self._is_cur_pos_expr(idx):
                return arr
            jv = self._fresh("j")
            out = ["attend", [jv], ["if", ["=", idx, ["at", jv, self._cur_pos()]], 0, float("-inf")], ["at", jv, arr]]
            if len(expr) == 4:
                out.append(self.expand(expr[3]))
            return out

        if head == "lookup":
            if len(expr) not in (4, 5):
                raise SyntaxError(f"expected (lookup k v q [def]), got {expr!r}")
            k, v, q = self.expand(expr[1]), self.expand(expr[2]), self.expand(expr[3])
            jv = self._fresh("j")
            out = ["attend", [jv], ["if", ["=", q, ["at", jv, k]], 0, float("-inf")], ["at", jv, v]]
            if len(expr) == 5:
                out.append(self.expand(expr[4]))
            return out

        if head == "lookup-last":
            if len(expr) not in (4, 5):
                raise SyntaxError(f"expected (lookup-last k v q [def]), got {expr!r}")
            k, v, q = self.expand(expr[1]), self.expand(expr[2]), self.expand(expr[3])
            jv = self._fresh("j")
            out = [
                "attend",
                [jv],
                ["if", ["=", q, ["at", jv, k]], ["at", jv, self._cur_pos()], float("-inf")],
                ["at", jv, v],
            ]
            if len(expr) == 5:
                out.append(self.expand(expr[4]))
            return out

        if head == "argmax-of":
            if len(expr) != 3:
                raise SyntaxError(f"expected (argmax-of score val), got {expr!r}")
            jv = self._fresh("j")
            return ["attend", [jv], ["at", jv, self.expand(expr[1])], ["at", jv, self.expand(expr[2])]]

        if head == "max-of":
            if len(expr) != 2:
                raise SyntaxError(f"expected (max-of x), got {expr!r}")
            return self.expand(["argmax-of", expr[1], expr[1]])

        if head == "rank":
            if len(expr) != 2:
                raise SyntaxError(f"expected (rank x), got {expr!r}")
            x = self.expand(expr[1])
            jv = self._fresh("j")
            return ["int", ["*", ["attend", [jv], 0, ["real", ["if", ["<", ["at", jv, x], x], 1, 0]]], self._cur_len()]]

        if head == "kth-largest":
            if len(expr) != 3:
                raise SyntaxError(f"expected (kth-largest k x), got {expr!r}")
            if not self.prog.bidirectional:
                raise SyntaxError("(kth-largest k x) requires `bidirectional`")
            k = self.expand(expr[1])
            x = self.expand(expr[2])
            rk = self.expand(["rank", ["-", x]])
            jv = self._fresh("j")
            return [
                "attend",
                [jv],
                ["if", ["=", ["at", jv, rk], ["-", k, 1]], 0, float("-inf")],
                ["at", jv, self._cur_pos()],
            ]

        if head == "prev-same":
            if len(expr) not in (3, 4):
                raise SyntaxError(f"expected (prev-same s val [def]), got {expr!r}")
            s, val = self.expand(expr[1]), self.expand(expr[2])
            cp = self._cur_pos()
            jv = self._fresh("j")
            cond = ["and", ["<", ["at", jv, cp], cp], ["=", s, ["at", jv, s]]]
            out = ["attend", [jv], ["if", cond, ["at", jv, cp], float("-inf")], ["at", jv, val]]
            if len(expr) == 4:
                out.append(self.expand(expr[3]))
            return out

        if head == "window-argmax":
            if len(expr) != 3:
                raise SyntaxError(f"expected (window-argmax k x), got {expr!r}")
            k, x = self.expand(expr[1]), self.expand(expr[2])
            cp = self._cur_pos()
            jv = self._fresh("j")
            cond = self.expand(["between?", ["-", cp, ["-", k, 1]], ["at", jv, cp], cp])
            return ["attend", [jv], ["if", cond, ["at", jv, x], float("-inf")], ["at", jv, cp]]

        if head == "ptr-hop":
            if len(expr) != 4:
                raise SyntaxError(f"expected (ptr-hop k ptr next-ptr), got {expr!r}")
            k = self._as_static_int(expr[1], "ptr-hop k")
            if k < 0:
                raise SyntaxError(f"ptr-hop k must be >= 0, got {k}")
            ptr = self.expand(expr[2])
            nxt = self.expand(expr[3])
            return self._expand_ptr_hop(k, ptr, nxt)

        if head == "hist":
            if len(expr) != 2:
                raise SyntaxError(f"expected (hist s), got {expr!r}")
            s = self.expand(expr[1])
            return self.expand(["mean", ["one-hot", s, ["domain", s]]])

        if head == "count-of":
            if len(expr) != 2:
                raise SyntaxError(f"expected (count-of s), got {expr!r}")
            s = self.expand(expr[1])
            jv = self._fresh("j")
            return ["int", ["*", ["attend", [jv], 0, ["real", ["if", ["=", s, ["at", jv, s]], 1, 0]]], self._cur_len()]]

        if head == "mode":
            if len(expr) != 2:
                raise SyntaxError(f"expected (mode s), got {expr!r}")
            return ["argmax", self.expand(["hist", expr[1]])]

        if head == "cdf":
            if len(expr) != 2:
                raise SyntaxError(f"expected (cdf s), got {expr!r}")
            return self.expand(["cumsum", ["hist", expr[1]]])

        if head == "vote":
            if len(expr) not in (3, 4):
                raise SyntaxError(f"expected (vote cond targets [w]), got {expr!r}")
            cond = self.expand(expr[1])
            targets = self.expand(expr[2])
            w = self.expand(expr[3]) if len(expr) == 4 else 1.0
            cv = self._fresh("c")
            return ["*", ["vec-of", [cv, "out"], ["real", ["if", self.expand(["in?", cv, targets]), 1, 0]]], ["real", ["if", cond, w, 0]]]

        return [head, *(self.expand(a) for a in expr[1:])]

    def _expand_ptr_hop(self, k: int, ptr: Any, nxt: Any) -> Any:
        if k == 0:
            return ptr
        if k == 1:
            return self.expand(["gather", nxt, ptr])
        if k % 2 == 0:
            fn = self._fresh("hop")
            step = self.expand(["gather", nxt, nxt])
            return ["let", [[fn, step]], self._expand_ptr_hop(k // 2, ptr, fn)]
        return self._expand_ptr_hop(k - 1, self.expand(["gather", nxt, ptr]), nxt)


def expand_macros(prog: Program) -> Program:
    """Return a copy of `prog` with all standard v4 macros expanded into core forms."""
    out = prog.copy()
    exp = _MacroExpander(out)
    out.body = exp.expand_body(out.body)
    return out


# --- Static typechecker & architecture legality validator ----------------------------------------

class _TypeChecker:
    def __init__(self, prog: Program, vocab_size: int | None = None) -> None:
        self.prog = prog
        self.issues: list[str] = []
        self.vocab_size = vocab_size if vocab_size is not None else prog.vocab
        self.out_size = prog.out if prog.out is not None else self.vocab_size
        self.labels = prog.label_map
        self.env: dict[str, Type] = {"n": t_int(prog.n + 1)}
        if self.out_size is not None:
            self.env["out"] = t_int(self.out_size + 1)
        if prog.vocab is not None or prog.tokenizer is not None:
            self.env["in"] = t_int(self.vocab_size)
        else:
            self.env["x"] = T_REAL
        if prog.ape:
            self.env["pos"] = t_int(prog.n)
        self.static_ints: dict[str, int] = {"n": prog.n}
        if self.out_size is not None:
            self.static_ints["out"] = self.out_size

    def _err(self, msg: str) -> None:
        self.issues.append(msg)

    def _static_int(self, expr: Any, env_s: dict[str, int]) -> int | None:
        if _is_int_val(expr):
            return int(expr)
        if isinstance(expr, str) and expr in env_s:
            return env_s[expr]
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h == "+" and len(expr) == 3:
                a, b = self._static_int(expr[1], env_s), self._static_int(expr[2], env_s)
                return None if a is None or b is None else a + b
            if h == "-" and len(expr) == 3:
                a, b = self._static_int(expr[1], env_s), self._static_int(expr[2], env_s)
                return None if a is None or b is None else a - b
            if h == "-" and len(expr) == 2:
                a = self._static_int(expr[1], env_s)
                return None if a is None else -a
            if h == "div" and len(expr) == 3:
                a, b = self._static_int(expr[1], env_s), self._static_int(expr[2], env_s)
                return None if a is None or b is None or b == 0 else a // b
            if h == "len" and len(expr) == 2:
                t = self._peek_type(expr[1])
                return t.length if t and t.kind == "vec" else None
            if h == "domain" and len(expr) == 2:
                t = self._peek_type(expr[1])
                return t.domain if t and t.kind == "int" else None
        return None

    def _peek_type(self, expr: Any) -> Type | None:
        saved = len(self.issues)
        t = self.infer(expr, dict(self.env), dict(self.static_ints), set(), False)
        del self.issues[saved:]
        return t

    def check_body(self, body: list[Any]) -> Type:
        env = dict(self.env)
        sints = dict(self.static_ints)
        last_t = T_REAL
        for i, form in enumerate(body):
            if isinstance(form, list) and form[:1] == ["define"]:
                if len(form) != 3 or not isinstance(form[1], str):
                    self._err(f"malformed define: {form!r}")
                    continue
                if i == len(body) - 1:
                    self._err("program body cannot end with a define")
                t = self.infer(form[2], env, sints, set(), False)
                env[form[1]] = t
                si = self._static_int(form[2], sints)
                if si is not None:
                    sints[form[1]] = si
            else:
                last_t = self.infer(form, env, sints, set(), False)
        self._check_output_type(last_t)
        return last_t

    def _check_output_type(self, t: Type) -> None:
        if self.prog.out_kind == "real":
            if t.kind not in ("real", "int", "bool"):
                self._err(f"(out real) expects scalar output, got {t}")
        elif t.kind == "vec":
            if self.out_size is not None and t.length is not None and t.length != self.out_size:
                self._err(f"output vec length {t.length} does not match out={self.out_size}")
        elif t.kind == "dict":
            self._err("program output cannot be a dict")

    def _parse_type_expr(self, expr: Any, sints: dict[str, int]) -> Type:
        if expr == "real":
            return T_REAL
        if expr == "bool":
            return T_BOOL
        if expr == "dict":
            return t_dict()
        if expr == "int":
            return t_int()
        if expr == "vec":
            return t_vec(None, "real")
        if isinstance(expr, list) and len(expr) == 2 and expr[0] == "int":
            c = self._static_int(expr[1], sints)
            return t_int(c)
        if isinstance(expr, list) and len(expr) == 2 and expr[0] == "vec":
            ln = self._static_int(expr[1], sints)
            return t_vec(ln, "real")
        self._err(f"invalid hole type {expr!r}")
        return T_REAL

    def infer(
        self,
        expr: Any,
        env: dict[str, Type],
        sints: dict[str, int],
        j_handles: set[str],
        in_score: bool,
    ) -> Type:
        # Atoms
        if _is_bool_lit(expr):
            return T_BOOL
        if _is_neg_inf(expr):
            return T_REAL
        if _is_num(expr):
            return t_int() if isinstance(expr, int) else T_REAL
        if asm.is_str_lit(expr):
            if self.prog.tokenizer is None:
                self._err(f"string token literal {expr} requires (tokenizer \"ID\")")
            return t_int(self.vocab_size)
        if _is_sym(expr):
            if expr == "'none":
                if in_score:
                    self._err("'none is forbidden in attend score (use -inf)")
                return t_int()
            if expr in self.labels:
                return t_int(self.prog.out)
            if expr in ("'overwrite", "'add", "'flip"):
                return t_int()
            self._err(f"unknown symbol literal {expr}")
            return t_int()
        if isinstance(expr, str):
            if expr in j_handles:
                self._err(f"position handle `{expr}` is opaque and only valid as the first argument to (at {expr} expr)")
                return t_int()
            if expr == "pos" and not self.prog.ape:
                self._err("`pos` is unbound without `ape`")
                return t_int(self.prog.n)
            if expr in env:
                return env[expr]
            self._err(f"unbound identifier {expr!r}")
            return T_REAL
        if not isinstance(expr, list) or not expr:
            self._err(f"unexpected expression {expr!r}")
            return T_REAL

        h = expr[0]
        if not isinstance(h, str):
            self._err(f"non-symbol head {h!r}")
            return T_REAL
        if h not in _CORE_FORMS:
            self._err(f"unknown shrdlu form {h!r}")
            return T_REAL

        # Bindings
        if h in ("let", "let*"):
            if len(expr) < 3 or not isinstance(expr[1], list):
                self._err(f"malformed {h}")
                return T_REAL
            loc_env = dict(env)
            loc_sints = dict(sints)
            if h == "let":
                vals = [self.infer(b[1], env, sints, j_handles, in_score) for b in expr[1]]
                for b, vt in zip(expr[1], vals):
                    loc_env[b[0]] = vt
                    si = self._static_int(b[1], sints)
                    if si is not None:
                        loc_sints[b[0]] = si
            else:
                for b in expr[1]:
                    vt = self.infer(b[1], loc_env, loc_sints, j_handles, in_score)
                    loc_env[b[0]] = vt
                    si = self._static_int(b[1], loc_sints)
                    if si is not None:
                        loc_sints[b[0]] = si
            res = T_REAL
            for b in expr[2:]:
                res = self.infer(b, loc_env, loc_sints, j_handles, in_score)
            return res

        # Honest hole
        if h == "?":
            if len(expr) != 3:
                self._err(f"expected (? (from ...) (type T)), got {expr!r}")
                return T_REAL
            fr, tp = expr[1], expr[2]
            if not (isinstance(fr, list) and fr[:1] == ["from"]):
                self._err(f"expected (from ...) in hole, got {fr!r}")
            else:
                for arg in fr[1:]:
                    self.infer(arg, env, sints, j_handles, False)
            if not (isinstance(tp, list) and len(tp) == 2 and tp[0] == "type"):
                self._err(f"expected (type T) in hole, got {tp!r}")
                return T_REAL
            return self._parse_type_expr(tp[1], sints)

        # Static intrinsics & casts
        if h == "len":
            if len(expr) != 2:
                self._err(f"expected (len v), got {expr!r}")
                return t_int()
            vt = self.infer(expr[1], env, sints, j_handles, in_score)
            if vt.kind != "vec":
                self._err(f"(len ...) requires vec, got {vt}")
            return t_int()

        if h == "domain":
            if len(expr) != 2:
                self._err(f"expected (domain s), got {expr!r}")
                return t_int()
            st = self.infer(expr[1], env, sints, j_handles, in_score)
            if st.kind != "int":
                self._err(f"(domain ...) requires int, got {st}")
            return t_int()

        if h == "real":
            if len(expr) != 2:
                self._err(f"expected (real x), got {expr!r}")
                return T_REAL
            xt = self.infer(expr[1], env, sints, j_handles, in_score)
            if xt.kind == "vec":
                return t_vec(xt.length, "real")
            if xt.kind == "dict":
                self._err("cannot cast dict to real")
            return T_REAL

        if h == "int":
            if len(expr) != 2:
                self._err(f"expected (int x), got {expr!r}")
                return t_int()
            xt = self.infer(expr[1], env, sints, j_handles, in_score)
            if xt.kind not in ("real", "int", "bool"):
                self._err(f"(int ...) requires scalar, got {xt}")
            return t_int(xt.domain)

        # Local history
        if h == "prev":
            if len(expr) not in (2, 3, 4):
                self._err(f"expected (prev expr [k] [pad]), got {expr!r}")
                return T_REAL
            if self.prog.arch == "btga" and not self.prog.ape:
                self._err("`prev` requires `ape` on btga")
            xt = self.infer(expr[1], env, sints, j_handles, in_score)
            if xt.kind == "dict":
                self._err("`prev` does not accept dict")
            if len(expr) >= 3:
                kv = self._static_int(expr[2], sints)
                if kv is None or kv < 0:
                    self._err(f"`prev` lag k must be a compile-time integer >= 0, got {expr[2]!r}")
            if len(expr) == 4:
                self.infer(expr[3], env, sints, j_handles, in_score)
            return xt

        # Causal scans
        if h in ("scan", "scan~"):
            if self.prog.arch == "btga":
                self._err(f"`{h}` is forbidden on btga")
            if len(expr) not in (3, 4):
                self._err(f"expected ({h} decay val [init]), got {expr!r}")
                return T_REAL
            dt = self.infer(expr[1], env, sints, j_handles, False)
            vt = self.infer(expr[2], env, sints, j_handles, False)
            if not dt.is_numeric_scalar():
                self._err(f"`{h}` decay must be numeric scalar, got {dt}")
            if h == "scan~" and not (vt.is_real_like() or vt.kind in ("int", "bool")):
                self._err(f"`scan~` requires real or vec of real, got {vt}")
            if len(expr) == 4:
                self.infer(expr[3], env, sints, j_handles, False)
            if h == "scan~":
                return t_vec(vt.length, "real") if vt.kind == "vec" else T_REAL
            if vt.kind == "vec":
                return t_vec(vt.length, "real" if vt.elem == "real" else "int")
            return t_int() if vt.kind in ("int", "bool") and dt.kind in ("int", "bool") else T_REAL

        if h in ("scan-dict", "scan-dict~"):
            if self.prog.arch == "btga":
                self._err(f"`{h}` is forbidden on btga")
            if len(expr) not in (4, 5):
                self._err(f"expected ({h} decay key val [mode]), got {expr!r}")
                return t_dict()
            dt = self.infer(expr[1], env, sints, j_handles, False)
            kt = self.infer(expr[2], env, sints, j_handles, False)
            vt = self.infer(expr[3], env, sints, j_handles, False)
            mode = "overwrite"
            if len(expr) == 5:
                if expr[4] not in ("'overwrite", "'add", "'flip"):
                    self._err(f"`{h}` mode must be 'overwrite, 'add, or 'flip, got {expr[4]!r}")
                else:
                    mode = expr[4].lstrip("'")
            if not dt.is_numeric_scalar():
                self._err(f"`{h}` decay must be numeric scalar, got {dt}")
            if not (kt.kind == "int" or (kt.kind == "vec" and kt.elem in ("int", "bool"))):
                self._err(f"`{h}` key must be int or vec of int/bool, got {kt}")
            if h == "scan-dict~" and not vt.is_real_like():
                self._err(f"`scan-dict~` values must be real or vec of real, got {vt}")
            if mode == "flip" and not (vt.is_real_like() or _is_num(expr[3])):
                self._err(f"`{h}` 'flip mode requires real or vec of real values, got {vt}")
            if mode == "add" and vt.kind == "dict":
                self._err(f"`{h}` 'add mode does not accept dict values")
            out_vt = (
                (t_vec(vt.length, "real") if vt.kind == "vec" else T_REAL)
                if (h == "scan-dict~" or mode == "flip")
                else vt
            )
            return t_dict(kt, out_vt, mode)

        if h == "scan-group":
            if self.prog.arch == "btga":
                self._err("`scan-group` is forbidden on btga")
            if len(expr) not in (3, 4):
                self._err(f"expected (scan-group group elem [init]), got {expr!r}")
                return t_int()
            grp = expr[1]
            dom: int | None = None
            if grp == "s3-mul":
                dom = 6
            elif grp == "d4-mul":
                dom = 8
            elif isinstance(grp, list) and len(grp) == 2 and grp[0] == "mod+":
                dom = self._static_int(grp[1], sints)
                if dom is None or dom < 1:
                    self._err(f"(mod+ p) requires positive integer p, got {grp!r}")
            else:
                self._err(f"unknown scan-group {grp!r}")
            self.infer(expr[2], env, sints, j_handles, False)
            if len(expr) == 4:
                self.infer(expr[3], env, sints, j_handles, False)
            return t_int(dom)

        # Global attention
        if h in ("attend", "attend~"):
            if self.prog.arch == "bgdn":
                self._err(f"`{h}` is forbidden on bgdn")
            if len(expr) not in (4, 5) or not isinstance(expr[1], list) or len(expr[1]) != 1:
                self._err(f"expected ({h} (j) score val [default]), got {expr!r}")
                return T_REAL
            jvar = expr[1][0]
            sub_j = j_handles | {jvar}
            st = self.infer(expr[2], env, sints, sub_j, True)
            if st.kind not in ("real", "int", "bool"):
                self._err(f"`{h}` score must be scalar, got {st}")
            vt = self.infer(expr[3], env, sints, sub_j, False)
            if h == "attend~" and not vt.is_real_like():
                self._err(f"`attend~` values must be real or vec of real, got {vt}")
            if len(expr) == 5:
                self.infer(expr[4], env, sints, j_handles, False)
            return vt

        if h == "at":
            if self.prog.arch == "bgdn":
                self._err("`at` is forbidden on bgdn")
            if len(expr) != 3 or not isinstance(expr[1], str):
                self._err(f"expected (at j expr), got {expr!r}")
                return T_REAL
            if expr[1] not in j_handles:
                self._err(f"`at` handle {expr[1]!r} is not bound by an enclosing attend")
            return self.infer(expr[2], env, sints, j_handles, in_score)

        # Vectors & indexing
        if h == "vec":
            elems = expr[1:]
            if len(elems) > 64 and all(_is_num(e) and not _is_int_val(e) for e in elems):
                self._err("FM1 violation: large literal float array in (vec ...)")
            elem_kind: str | None = None
            for e in elems:
                et = self.infer(e, env, sints, j_handles, in_score)
                if et.kind in ("vec", "dict"):
                    self._err(f"vec elements must be scalars (no nested {et.kind})")
                elif elem_kind is None:
                    elem_kind = et.kind
                elif elem_kind != et.kind:
                    if "real" in (elem_kind, et.kind):
                        elem_kind = "real"
                    elif "int" in (elem_kind, et.kind):
                        elem_kind = "int"
            return t_vec(len(elems), elem_kind or "real")

        if h == "vec-of":
            if len(expr) != 3 or not isinstance(expr[1], list) or len(expr[1]) != 2:
                self._err(f"expected (vec-of (i C) body), got {expr!r}")
                return t_vec(None, "real")
            ivar, bound = expr[1]
            c_val = self._static_int(bound, sints)
            loc_env = dict(env)
            loc_env[ivar] = t_int(c_val)
            loc_sints = dict(sints)
            loc_sints[ivar] = 0
            bt = self.infer(expr[2], loc_env, loc_sints, j_handles, in_score)
            if bt.kind in ("vec", "dict"):
                self._err(f"vec-of body must be scalar, got {bt}")
            return t_vec(c_val, bt.kind if bt.kind in ("real", "bool", "int") else "real")

        if h == "ref":
            if len(expr) not in (3, 4):
                self._err(f"expected (ref container key [default]), got {expr!r}")
                return T_REAL
            ct = self.infer(expr[1], env, sints, j_handles, in_score)
            kt = self.infer(expr[2], env, sints, j_handles, in_score)
            dt = self.infer(expr[3], env, sints, j_handles, in_score) if len(expr) == 4 else None
            if ct.kind == "vec":
                if len(expr) == 4:
                    self._err("(ref vec idx) does not take a default")
                if kt.kind not in ("int", "bool"):
                    self._err(f"vec index must be int, got {kt}")
                return Type(ct.elem or "real")
            if ct.kind == "dict":
                if ct.val_type is not None:
                    return ct.val_type
                return dt if dt is not None else T_REAL
            self._err(f"`ref` requires vec or dict, got {ct}")
            return T_REAL

        if h == "argmax":
            if len(expr) != 2:
                self._err(f"expected (argmax v), got {expr!r}")
                return t_int()
            vt = self.infer(expr[1], env, sints, j_handles, in_score)
            if vt.kind != "vec":
                self._err(f"`argmax` requires vec, got {vt}")
            return t_int(vt.length)

        # Arithmetic, logic & comparisons
        if h == "not":
            if len(expr) != 2:
                self._err(f"expected (not b), got {expr!r}")
            self.infer(expr[1], env, sints, j_handles, in_score)
            return T_BOOL

        if h == "and":
            if len(expr) == 2:
                vt = self.infer(expr[1], env, sints, j_handles, in_score)
                if vt.kind != "vec":
                    self._err(f"1-arg `and` requires vec, got {vt}")
                return T_BOOL
            if len(expr) == 3:
                self.infer(expr[1], env, sints, j_handles, in_score)
                self.infer(expr[2], env, sints, j_handles, in_score)
                return T_BOOL
            self._err(f"`and` takes 1 vec or 2 operands (never variadic), got {len(expr) - 1}")
            return T_BOOL

        if h == "=":
            if len(expr) != 3:
                self._err(f"`=` is strictly binary, got {len(expr) - 1} args")
                return T_BOOL
            a = self.infer(expr[1], env, sints, j_handles, False)
            b = self.infer(expr[2], env, sints, j_handles, False)
            if a.kind == "vec" and b.kind == "vec":
                if a.length is not None and b.length is not None and a.length != b.length:
                    self._err(f"vec equality length mismatch: {a} vs {b}")
            elif (a.kind == "vec") != (b.kind == "vec"):
                if expr[2] != "'none" and expr[1] != "'none":
                    self._err(f"cannot compare {a} with {b}")
            return T_BOOL

        if h == "<":
            if len(expr) != 3:
                self._err(f"`<` is strictly binary, got {len(expr) - 1} args")
                return T_BOOL
            a = self.infer(expr[1], env, sints, j_handles, in_score)
            b = self.infer(expr[2], env, sints, j_handles, in_score)
            if not (a.is_numeric_scalar() and b.is_numeric_scalar()):
                self._err(f"`<` requires scalar operands, got {a} and {b}")
            return T_BOOL

        if h in ("=~", "<~"):
            if len(expr) not in (3, 4):
                self._err(f"`{h}` expects 2 or 3 arguments, got {len(expr) - 1}")
                return T_REAL
            for a in expr[1:]:
                self.infer(a, env, sints, j_handles, in_score)
            return T_REAL

        if h == "paired?":
            if len(expr) != 5:
                self._err(f"expected (paired? ks vs a b), got {expr!r}")
                return T_BOOL
            kt = self.infer(expr[1], env, sints, j_handles, in_score)
            vt = self.infer(expr[2], env, sints, j_handles, in_score)
            if kt.kind != "vec" or vt.kind != "vec":
                self._err(f"`paired?` ks and vs must be 1D vecs, got {kt} and {vt}")
            elif kt.length is not None and vt.length is not None and kt.length != vt.length:
                self._err(f"`paired?` ks/vs length mismatch: {kt.length} vs {vt.length}")
            self.infer(expr[3], env, sints, j_handles, in_score)
            self.infer(expr[4], env, sints, j_handles, in_score)
            return T_BOOL

        if h in ("+", "*", "max"):
            if len(expr) == 2:
                vt = self.infer(expr[1], env, sints, j_handles, in_score)
                if vt.kind != "vec":
                    self._err(f"1-arg `{h}` requires vec, got {vt}")
                    return T_REAL
                return Type(vt.elem or "real") if vt.elem != "bool" else t_int()
            if len(expr) == 3:
                a = self.infer(expr[1], env, sints, j_handles, in_score)
                b = self.infer(expr[2], env, sints, j_handles, in_score)
                return self._bin_arith_type(h, a, b)
            self._err(f"`{h}` takes 1 vec or 2 operands (never variadic), got {len(expr) - 1}")
            return T_REAL

        if h == "-":
            if len(expr) == 2:
                a = self.infer(expr[1], env, sints, j_handles, in_score)
                if a.kind == "vec":
                    return t_vec(a.length, "real" if a.elem == "real" else "int")
                return T_REAL if a.kind == "real" else t_int()
            if len(expr) == 3:
                a = self.infer(expr[1], env, sints, j_handles, in_score)
                b = self.infer(expr[2], env, sints, j_handles, in_score)
                return self._bin_arith_type("-", a, b)
            self._err(f"`-` takes 1 or 2 operands, got {len(expr) - 1}")
            return T_REAL

        if h == "/":
            if len(expr) != 3:
                self._err(f"`/` takes 2 operands, got {len(expr) - 1}")
                return T_REAL
            a = self.infer(expr[1], env, sints, j_handles, in_score)
            b = self.infer(expr[2], env, sints, j_handles, in_score)
            if a.kind == "vec" or b.kind == "vec":
                ln = a.length if a.kind == "vec" else b.length
                return t_vec(ln, "real")
            return T_REAL

        if h in ("div", "%"):
            if len(expr) != 3:
                self._err(f"`{h}` takes 2 operands, got {len(expr) - 1}")
                return t_int()
            self.infer(expr[1], env, sints, j_handles, in_score)
            p = self._static_int(expr[2], sints)
            if p is None or p < 1:
                self._err(f"`{h}` requires positive constant integer divisor, got {expr[2]!r}")
            return t_int(p if h == "%" else None)

        if h in ("if", "if~"):
            if len(expr) != 4:
                self._err(f"expected ({h} cond a b), got {expr!r}")
                return T_REAL
            self.infer(expr[1], env, sints, j_handles, False)
            at = self.infer(expr[2], env, sints, j_handles, in_score)
            bt = self.infer(expr[3], env, sints, j_handles, in_score)
            if h == "if~" and not (at.is_real_like() and bt.is_real_like()):
                # Allow numeric literal coercion (e.g., 0, 1) to real
                a_ok = at.is_real_like() or _is_num(expr[2])
                b_ok = bt.is_real_like() or _is_num(expr[3])
                if not (a_ok and b_ok):
                    self._err(f"`if~` branches must be real or vec of real, got {at} and {bt}")
            if at.kind == "vec" and bt.kind == "vec":
                if at.length is not None and bt.length is not None and at.length != bt.length:
                    self._err(f"`{h}` branch vec length mismatch: {at} vs {bt}")
                el = "real" if "real" in (at.elem, bt.elem) else (at.elem or bt.elem or "real")
                return t_vec(at.length or bt.length, el)
            if (at.kind == "vec") != (bt.kind == "vec"):
                self._err(f"`{h}` branch type mismatch: {at} vs {bt}")
                return at
            if at.kind == "real" or bt.kind == "real" or h == "if~":
                return T_REAL
            if at.kind == "int" and bt.kind == "int":
                dom = max(at.domain, bt.domain) if (at.domain is not None and bt.domain is not None) else None
                return t_int(dom)
            if at.kind == bt.kind:
                return at
            if at.is_numeric_scalar() and bt.is_numeric_scalar():
                return T_REAL if "real" in (at.kind, bt.kind) else t_int()
            self._err(f"`{h}` branch type mismatch: {at} vs {bt}")
            return at

        return T_REAL

    def _bin_arith_type(self, op: str, a: Type, b: Type) -> Type:
        if a.kind == "vec" and b.kind == "vec":
            if a.length is not None and b.length is not None and a.length != b.length:
                self._err(f"`{op}` vec length mismatch: {a} vs {b}")
            el = "real" if "real" in (a.elem, b.elem) else "int"
            return t_vec(a.length or b.length, el)
        if a.kind == "vec" and b.is_numeric_scalar():
            el = "real" if (a.elem == "real" or b.kind == "real") else "int"
            return t_vec(a.length, el)
        if b.kind == "vec" and a.is_numeric_scalar():
            el = "real" if (b.elem == "real" or a.kind == "real") else "int"
            return t_vec(b.length, el)
        if a.kind == "real" or b.kind == "real":
            return T_REAL
        return t_int()


def check_program(prog: Program, *, vocab_size: int | None = None) -> list[str]:
    """Validate syntax, macro expansion, architecture legality, and static types."""
    try:
        expanded = expand_macros(prog)
    except SyntaxError as exc:
        return [str(exc)]
    tc = _TypeChecker(expanded, vocab_size=vocab_size)
    tc.check_body(expanded.body)
    return tc.issues


def infer_types(prog: Program, *, vocab_size: int | None = None) -> tuple[Type, list[str]]:
    """Return `(output_type, issues)` for `prog`."""
    try:
        expanded = expand_macros(prog)
    except SyntaxError as exc:
        return T_REAL, [str(exc)]
    tc = _TypeChecker(expanded, vocab_size=vocab_size)
    out_t = tc.check_body(expanded.body)
    return out_t, tc.issues


# --- Strict DOF counting (FM1 guard) -------------------------------------------------------------

def expr_dof(expr: Any) -> int:
    """Count free symbolic parameters (degrees of freedom) in a shrdlu expression."""
    if _is_num(expr):
        if _is_neg_inf(expr):
            return 0
        if _is_int_val(expr) and abs(int(expr)) <= 2:
            return 0
        return 1
    if isinstance(expr, str):
        return 1 if asm.is_str_lit(expr) else 0
    if not isinstance(expr, list) or not expr:
        return 0
    h = expr[0]
    if h == "?":
        return 0
    if h == "define":
        return expr_dof(expr[2]) if len(expr) == 3 else 0
    if h in ("let", "let*"):
        tot = sum(expr_dof(b[1]) for b in expr[1] if isinstance(b, list) and len(b) == 2)
        return tot + sum(expr_dof(b) for b in expr[2:])
    return sum(expr_dof(a) for a in expr[1:])


def program_dof(prog: Program) -> int:
    """Total symbolic degrees of freedom across a program body."""
    return sum(expr_dof(stmt) for stmt in prog.body)


# --- Vectorized exact PyTorch symbolic evaluator -------------------------------------------------

@dataclass
class _ScalarDictState:
    """Compact tensor state for scalar-key `scan-dict` / `scan-dict~` streams."""

    dec: torch.Tensor               # [B, T] float64 (or eval dtype)
    key: torch.Tensor               # [B, T] int64
    key_none: torch.Tensor | None   # [B, T] bool or None
    val: torch.Tensor               # [B, T] or [B, T, L]
    val_none: torch.Tensor | None   # [B, T] bool or None (only when not val_is_vec)
    mode: str                       # "overwrite" | "add" | "flip"
    val_is_vec: bool
    use_real: bool
    _seg_cache: torch.Tensor | None = None
    _all_01_cache: bool | None = None
    _wmat_cache: torch.Tensor | None = None

    def __getitem__(self, sl: Any) -> _ScalarDictState:
        return _ScalarDictState(
            dec=self.dec[sl],
            key=self.key[sl],
            key_none=None if self.key_none is None else self.key_none[sl],
            val=self.val[sl],
            val_none=None if self.val_none is None else self.val_none[sl],
            mode=self.mode,
            val_is_vec=self.val_is_vec,
            use_real=self.use_real,
        )

    def to(self, dev: torch.device) -> _ScalarDictState:
        return _ScalarDictState(
            dec=self.dec.to(dev),
            key=self.key.to(dev),
            key_none=None if self.key_none is None else self.key_none.to(dev),
            val=self.val.to(dev),
            val_none=None if self.val_none is None else self.val_none.to(dev),
            mode=self.mode,
            val_is_vec=self.val_is_vec,
            use_real=self.use_real,
        )

    def _get_seg_and_flags(self) -> tuple[torch.Tensor, bool]:
        if self._seg_cache is None or self._all_01_cache is None:
            is_zero = self.dec == 0.0
            self._seg_cache = is_zero.to(torch.int64).cumsum(dim=1)
            self._all_01_cache = bool((is_zero | (self.dec == 1.0)).all().item())
        return self._seg_cache, self._all_01_cache

    def _get_wmat(self, b_start: int, b_end: int) -> torch.Tensor:
        B_full, T = self.dec.shape
        if b_start == 0 and b_end == B_full and self._wmat_cache is not None:
            return self._wmat_cache
        dec_c = self.dec[b_start:b_end]
        Bc = int(dec_c.shape[0])
        W = torch.zeros((Bc, T, T), dtype=dec_c.dtype, device=dec_c.device)
        if T > 0:
            W[:, 0, 0] = 1.0
            for t in range(1, T):
                W[:, t, :t] = W[:, t - 1, :t] * dec_c[:, t : t + 1]
                W[:, t, t] = 1.0
        if b_start == 0 and b_end == B_full:
            self._wmat_cache = W
        return W


@dataclass
class StreamVal:
    """Runtime value of a shrdlu stream over a batch `[B, T]` (or `[B, T, L]` for `vec`)."""

    data: torch.Tensor                  # [B, T] or [B, T, L]
    kind: str                           # "real" | "bool" | "int" | "vec" | "dict"
    is_none: torch.Tensor | None = None # [B, T] bool (for `int`) or [B, T, L] bool (for `vec` of `int`)
    domain: int | None = None
    elem: str | None = None             # "real" | "bool" | "int" for `vec`
    dict_state: Any = None              # list[list[dict[Any, Any]]] for `dict`
    dict_val_kind: str | None = None
    dict_val_elem: str | None = None
    dict_val_len: int | None = None
    dict_val_domain: int | None = None
    dict_mode: str | None = None

    def as_float(self) -> torch.Tensor:
        return self.data.to(torch.float64)

    def is_real_like(self) -> bool:
        return self.kind == "real" or (self.kind == "vec" and self.elem == "real")


@dataclass
class EvalResult:
    """Result of evaluating a shrdlu v4 program on an input batch."""

    value: StreamVal
    preds: torch.Tensor                 # [B] or [B, T] (int64 for discrete, float64 for real)
    logits: torch.Tensor | None = None  # [B, C] or [B, T, C] when returning a `vec` over `out`
    env: dict[str, StreamVal] = field(default_factory=dict)
    has_holes: bool = False


def _broadcast_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Broadcast two tensors of shape `[B, T]` / `[B, T, T]` / `[B, T, L]` / `[B, T, T, L]`."""
    return torch.broadcast_tensors(a, b)


def _combine_none(
    na: torch.Tensor | None, nb: torch.Tensor | None, shape: tuple[int, ...], dev: torch.device
) -> torch.Tensor | None:
    if na is None and nb is None:
        return None
    if na is None:
        return nb.expand(shape)
    if nb is None:
        return na.expand(shape)
    return na.expand(shape) | nb.expand(shape)


def slice_env(
    env: dict[str, StreamVal],
    sl: slice | int,
    stop: int | None = None,
) -> dict[str, StreamVal]:
    """Slice batch dimension 0 of every `StreamVal` in `env` without mutating the original.

    Accepts either `slice_env(env, sl)` where `sl` is a `slice`, or `slice_env(env, start, stop)`.
    """
    eff_sl = sl if isinstance(sl, slice) else slice(sl, stop)
    out: dict[str, StreamVal] = {}
    for k, sv in env.items():
        if isinstance(sv, StreamVal):
            out[k] = StreamVal(
                data=sv.data[eff_sl],
                kind=sv.kind,
                is_none=None if sv.is_none is None else sv.is_none[eff_sl],
                domain=sv.domain,
                elem=sv.elem,
                dict_state=None if sv.dict_state is None else sv.dict_state[eff_sl],
                dict_val_kind=sv.dict_val_kind,
                dict_val_elem=sv.dict_val_elem,
                dict_val_len=sv.dict_val_len,
                dict_val_domain=sv.dict_val_domain,
                dict_mode=sv.dict_mode,
            )
        else:
            out[k] = sv
    return out


def eval_program(
    prog: Program,
    x: torch.Tensor,
    *,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
    vocab_size: int | None = None,
    hole_fn: Callable[[list[StreamVal], Type], StreamVal] | None = None,
    dtype: torch.dtype = torch.float64,
    initial_env: dict[str, StreamVal] | None = None,
    skip_check: bool = False,
) -> EvalResult:
    """Evaluate a shrdlu v4 `Program` exactly on input batch `x` of shape `[B, T]`."""
    _ = skip_check
    expanded = expand_macros(prog)
    dev = x.device
    B, T = x.shape
    if T > prog.n:
        raise ValueError(f"input length {T} exceeds program n={prog.n}")

    tok_obj = tokenizer
    if tok_obj is None and prog.tokenizer is not None and encode_token is None:
        tok_obj = _load_hf_tokenizer(prog.tokenizer)

    eff_vocab = vocab_size
    if eff_vocab is None:
        if prog.vocab is not None:
            eff_vocab = prog.vocab
        elif tok_obj is not None and hasattr(tok_obj, "vocab_size"):
            eff_vocab = int(tok_obj.vocab_size)
    eff_out = prog.out if prog.out is not None else eff_vocab

    label_map = prog.label_map
    s3_tab = _S3_TABLE.to(dev)
    d4_tab = _D4_TABLE.to(dev)
    saw_hole = False

    def resolve_str_lit(lit: str) -> int:
        s = asm.unquote_str(lit)
        if encode_token is not None:
            enc = encode_token(s)
            if isinstance(enc, int):
                return enc
            if isinstance(enc, (list, tuple)) and len(enc) == 1:
                return int(enc[0])
            raise ValueError(f"token literal {lit} did not encode to a single token id: {enc!r}")
        if tok_obj is not None:
            ids = _encode_with_tok_obj(tok_obj, s)
            if len(ids) == 1:
                return ids[0]
            raise ValueError(f"token literal {lit} encoded to {ids}, expected 1 token")
        if prog.tokenizer is not None:
            ids = _encode_hf_token_cached(prog.tokenizer, s)
            if len(ids) == 1:
                return ids[0]
        raise ValueError(f"cannot resolve string token literal {lit} without tokenizer/encode_token")

    def make_const_scalar(val: float | int | bool, kind: str, domain: int | None = None, is_none_flag: bool = False) -> StreamVal:
        if kind == "bool":
            t = torch.full((B, T), bool(val), dtype=torch.bool, device=dev)
            return StreamVal(t, "bool")
        if kind == "int":
            t = torch.full((B, T), int(val), dtype=torch.long, device=dev)
            nm = torch.ones((B, T), dtype=torch.bool, device=dev) if is_none_flag else None
            return StreamVal(t, "int", is_none=nm, domain=domain)
        t = torch.full((B, T), float(val), dtype=dtype, device=dev)
        return StreamVal(t, "real")

    def default_for(kind: str, elem: str | None = None, length: int | None = None, domain: int | None = None) -> StreamVal:
        if kind == "int":
            return make_const_scalar(0, "int", domain=domain, is_none_flag=True)
        if kind == "bool":
            return make_const_scalar(False, "bool")
        if kind == "vec":
            L = length or 0
            if elem == "bool":
                return StreamVal(torch.zeros((B, T, L), dtype=torch.bool, device=dev), "vec", elem="bool")
            if elem == "int":
                return StreamVal(
                    torch.zeros((B, T, L), dtype=torch.long, device=dev),
                    "vec",
                    is_none=torch.ones((B, T, L), dtype=torch.bool, device=dev),
                    elem="int",
                )
            return StreamVal(torch.zeros((B, T, L), dtype=dtype, device=dev), "vec", elem="real")
        return make_const_scalar(0.0, "real")

    base_env: dict[str, StreamVal] = {
        "n": make_const_scalar(T, "int", domain=T + 1),
    }
    if eff_out is not None:
        base_env["out"] = make_const_scalar(eff_out, "int", domain=eff_out + 1)
    if prog.vocab is not None or prog.tokenizer is not None:
        base_env["in"] = StreamVal(x.to(torch.long), "int", domain=eff_vocab)
    else:
        base_env["x"] = StreamVal(x.to(dtype), "real")
    if prog.ape:
        pos_t = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0).expand(B, T).clone()
        base_env["pos"] = StreamVal(pos_t, "int", domain=prog.n)

    static_ints: dict[str, int] = {"n": T}
    if eff_out is not None:
        static_ints["out"] = eff_out

    def _eval_static_int(expr: Any, env: dict[str, StreamVal], sints: dict[str, int]) -> int:
        if _is_int_val(expr):
            return int(expr)
        if isinstance(expr, str) and expr in sints:
            return sints[expr]
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h == "+" and len(expr) == 3:
                return _eval_static_int(expr[1], env, sints) + _eval_static_int(expr[2], env, sints)
            if h == "-" and len(expr) == 3:
                return _eval_static_int(expr[1], env, sints) - _eval_static_int(expr[2], env, sints)
            if h == "-" and len(expr) == 2:
                return -_eval_static_int(expr[1], env, sints)
            if h == "div" and len(expr) == 3:
                return _eval_static_int(expr[1], env, sints) // _eval_static_int(expr[2], env, sints)
            if h == "len" and len(expr) == 2:
                sv = eval_expr(expr[1], env, sints, None)
                return int(sv.data.shape[-1])
            if h == "domain" and len(expr) == 2:
                sv = eval_expr(expr[1], env, sints, None)
                if sv.domain is None:
                    raise ValueError(f"(domain ...) called on int without static domain: {expr[1]!r}")
                return int(sv.domain)
        raise ValueError(f"expected compile-time integer, got {expr!r}")

    def _has_at(expr: Any, jvar: str) -> bool:
        if not isinstance(expr, list) or not expr:
            return False
        if expr[0] == "at" and len(expr) == 3 and expr[1] == jvar:
            return True
        if expr[0] in ("attend", "attend~") and len(expr) >= 2 and expr[1] == [jvar]:
            return False
        return any(_has_at(e, jvar) for e in expr[1:])

    def _expand_to_grid(sv: StreamVal, side: str) -> StreamVal:
        """Lift `[B, T, ...]` to `[B, T, T, ...]` on query (`side='q'`) or key (`side='k'`)."""
        d = sv.data
        nm = sv.is_none
        if sv.kind == "vec":
            if d.ndim == 3:  # [B, T, L]
                d = d.unsqueeze(2).expand(B, T, T, -1) if side == "q" else d.unsqueeze(1).expand(B, T, T, -1)
                if nm is not None:
                    nm = nm.unsqueeze(2).expand(B, T, T, -1) if side == "q" else nm.unsqueeze(1).expand(B, T, T, -1)
        else:
            if d.ndim == 2:  # [B, T]
                d = d.unsqueeze(2).expand(B, T, T) if side == "q" else d.unsqueeze(1).expand(B, T, T)
                if nm is not None:
                    nm = nm.unsqueeze(2).expand(B, T, T) if side == "q" else nm.unsqueeze(1).expand(B, T, T)
        return StreamVal(d, sv.kind, is_none=nm, domain=sv.domain, elem=sv.elem)

    def _align_grid(a: StreamVal, b: StreamVal, in_grid: bool) -> tuple[StreamVal, StreamVal]:
        if not in_grid:
            return a, b
        a_is_grid = (a.data.ndim == 4) if a.kind == "vec" else (a.data.ndim == 3)
        b_is_grid = (b.data.ndim == 4) if b.kind == "vec" else (b.data.ndim == 3)
        if a_is_grid and not b_is_grid:
            b = _expand_to_grid(b, "q")
        elif b_is_grid and not a_is_grid:
            a = _expand_to_grid(a, "q")
        return a, b

    def _vec_scalar_align(a: StreamVal, b: StreamVal) -> tuple[torch.Tensor, torch.Tensor, str, str | None, torch.Tensor | None]:
        """Align operands for arithmetic `+`, `-`, `*`, `/`, `max` (supports scalar/vec + grid)."""
        if a.kind == "vec" and b.kind == "vec":
            ad = a.as_float() if "real" in (a.elem, b.elem) else a.data.to(torch.long)
            bd = b.as_float() if "real" in (a.elem, b.elem) else b.data.to(torch.long)
            el = "real" if "real" in (a.elem, b.elem) else "int"
            nm = _combine_none(a.is_none, b.is_none, ad.shape, dev)
            return ad, bd, "vec", el, nm
        if a.kind == "vec" and b.kind != "vec":
            use_real = a.elem == "real" or b.kind == "real"
            ad = a.as_float() if use_real else a.data.to(torch.long)
            bd = (b.as_float() if use_real else b.data.to(torch.long)).unsqueeze(-1)
            bn = b.is_none.unsqueeze(-1) if b.is_none is not None else None
            nm = _combine_none(a.is_none, bn, ad.shape, dev)
            return ad, bd, "vec", ("real" if use_real else "int"), nm
        if b.kind == "vec" and a.kind != "vec":
            use_real = b.elem == "real" or a.kind == "real"
            bd = b.as_float() if use_real else b.data.to(torch.long)
            ad = (a.as_float() if use_real else a.data.to(torch.long)).unsqueeze(-1)
            an = a.is_none.unsqueeze(-1) if a.is_none is not None else None
            nm = _combine_none(an, b.is_none, bd.shape, dev)
            return ad, bd, "vec", ("real" if use_real else "int"), nm
        use_real = a.kind == "real" or b.kind == "real"
        ad = a.as_float() if use_real else a.data.to(torch.long)
        bd = b.as_float() if use_real else b.data.to(torch.long)
        nm = _combine_none(a.is_none, b.is_none, ad.shape, dev)
        return ad, bd, ("real" if use_real else "int"), None, nm

    def _eval_vec_of_fast(
        ivar: str, C: int, body: Any, env: dict[str, StreamVal], sints: dict[str, int], jvar: str | None
    ) -> StreamVal | None:
        """O(B*T) vectorized fast-paths for large-C `vec-of` (one-hot and sparse vote patterns)."""
        force_real = False
        inner = body
        if isinstance(inner, list) and len(inner) == 2 and inner[0] == "real":
            force_real = True
            inner = inner[1]
        # Pattern 1: (if (= ivar expr) hi lo) or (if (= expr ivar) hi lo)
        if isinstance(inner, list) and inner[:1] == ["if"] and len(inner) == 4:
            cond, hi_e, lo_e = inner[1], inner[2], inner[3]
            if _is_num(hi_e) and _is_num(lo_e) and isinstance(cond, list) and cond[:1] == ["="] and len(cond) == 3:
                other = None
                if cond[1] == ivar and not _mentions(cond[2], ivar):
                    other = cond[2]
                elif cond[2] == ivar and not _mentions(cond[1], ivar):
                    other = cond[1]
                if other is not None:
                    tok = eval_expr(other, env, sints, jvar)
                    use_real = force_real or (isinstance(hi_e, float) and not hi_e.is_integer()) or (
                        isinstance(lo_e, float) and not lo_e.is_integer()
                    )
                    out_dt = dtype if use_real else torch.long
                    out_el = "real" if use_real else "int"
                    shape = (*tok.data.shape, C)
                    res = torch.full(shape, float(lo_e) if use_real else int(lo_e), dtype=out_dt, device=dev)
                    valid = (tok.data >= 0) & (tok.data < C)
                    if tok.is_none is not None:
                        valid = valid & (~tok.is_none)
                    idx = tok.data.clamp(0, max(C - 1, 0)).unsqueeze(-1)
                    src = torch.where(
                        valid.unsqueeze(-1),
                        torch.full_like(idx, float(hi_e) if use_real else int(hi_e), dtype=out_dt),
                        torch.full_like(idx, float(lo_e) if use_real else int(lo_e), dtype=out_dt),
                    )
                    res.scatter_(-1, idx, src)
                    return StreamVal(res, "vec", elem=out_el)

            # Pattern 2: sparse `(vote ...)` expanded to `(if (not (and (vec-of (_i (len targets)) (not (= ivar (ref targets _i)))))) hi lo)`
            if _is_num(hi_e) and _is_num(lo_e):
                targets_expr = _match_expanded_in_set(cond, ivar)
                if targets_expr is not None:
                    tvec = eval_expr(targets_expr, env, sints, jvar)
                    use_real = force_real or (isinstance(hi_e, float) and not hi_e.is_integer()) or (
                        isinstance(lo_e, float) and not lo_e.is_integer()
                    )
                    out_dt = dtype if use_real else torch.long
                    out_el = "real" if use_real else "int"
                    base_shape = tvec.data.shape[:-1]
                    res = torch.full((*base_shape, C), float(lo_e) if use_real else int(lo_e), dtype=out_dt, device=dev)
                    tids = tvec.data.to(torch.long)
                    valid = (tids >= 0) & (tids < C)
                    if tvec.is_none is not None:
                        valid = valid & (~tvec.is_none)
                    clamped = tids.clamp(0, max(C - 1, 0))
                    hi_val = torch.full_like(clamped, float(hi_e) if use_real else int(hi_e), dtype=out_dt)
                    lo_val = torch.full_like(clamped, float(lo_e) if use_real else int(lo_e), dtype=out_dt)
                    res.scatter_(-1, clamped, torch.where(valid, hi_val, lo_val))
                    return StreamVal(res, "vec", elem=out_el)
        return None

    def _mentions(expr: Any, var: str) -> bool:
        if expr == var:
            return True
        if isinstance(expr, list):
            return any(_mentions(e, var) for e in expr)
        return False

    def _match_expanded_in_set(cond: Any, ivar: str) -> Any | None:
        """Recognize expanded `(in? ivar targets)` so 50k-vocab `vote` runs in O(B*T*K)."""
        # (not (and (vec-of (_i (len targets)) (not (= ivar (ref targets _i))))))
        # or (not (and (vec-of (_i1 (len (vec-of (_i2 (len targets)) (= ivar (ref targets _i2))))) (not (ref ... _i1)))))
        if not (isinstance(cond, list) and len(cond) == 2 and cond[0] == "not"):
            return None
        inner = cond[1]
        if not (isinstance(inner, list) and len(inner) == 2 and inner[0] == "and"):
            return None
        vo = inner[1]
        if not (isinstance(vo, list) and len(vo) == 3 and vo[0] == "vec-of"):
            return None
        bound = vo[1][1]
        if isinstance(bound, list) and len(bound) == 2 and bound[0] == "len":
            arr = bound[1]
            # Unwrap inner (vec-of (_j (len targets)) (= ivar (ref targets _j)))
            if isinstance(arr, list) and len(arr) == 3 and arr[0] == "vec-of":
                iv2, b2 = arr[1]
                body2 = arr[2]
                if (
                    isinstance(b2, list)
                    and len(b2) == 2
                    and b2[0] == "len"
                    and isinstance(body2, list)
                    and len(body2) == 3
                    and body2[0] == "="
                    and body2[1] == ivar
                    and isinstance(body2[2], list)
                    and body2[2] == ["ref", b2[1], iv2]
                ):
                    return b2[1]
        return None

    def eval_expr(expr: Any, env: dict[str, StreamVal], sints: dict[str, int], jvar: str | None) -> StreamVal:
        # Literals & variables
        if expr is True or expr == "#t":
            return make_const_scalar(True, "bool")
        if expr is False or expr == "#f":
            return make_const_scalar(False, "bool")
        if _is_neg_inf(expr):
            return make_const_scalar(float("-inf"), "real")
        if isinstance(expr, int) and not isinstance(expr, bool):
            return make_const_scalar(expr, "int")
        if isinstance(expr, float):
            return make_const_scalar(expr, "real")
        if asm.is_str_lit(expr):
            return make_const_scalar(resolve_str_lit(expr), "int", domain=eff_vocab)
        if _is_sym(expr):
            if expr == "'none":
                return make_const_scalar(0, "int", is_none_flag=True)
            if expr in label_map:
                return make_const_scalar(label_map[expr], "int", domain=eff_out)
            raise ValueError(f"unexpected symbol literal {expr!r}")
        if isinstance(expr, str):
            if expr in env:
                return env[expr]
            raise ValueError(f"unbound variable {expr!r}")

        if not isinstance(expr, list) or not expr:
            raise ValueError(f"malformed expression {expr!r}")
        h = expr[0]

        # Bindings
        if h in ("let", "let*"):
            loc = dict(env)
            ls = dict(sints)
            if h == "let":
                vals = [eval_expr(b[1], env, sints, jvar) for b in expr[1]]
                for b, v in zip(expr[1], vals):
                    loc[b[0]] = v
                    try:
                        ls[b[0]] = _eval_static_int(b[1], env, sints)
                    except Exception:
                        pass
            else:
                for b in expr[1]:
                    v = eval_expr(b[1], loc, ls, jvar)
                    loc[b[0]] = v
                    try:
                        ls[b[0]] = _eval_static_int(b[1], loc, ls)
                    except Exception:
                        pass
            res = None
            for b in expr[2:]:
                res = eval_expr(b, loc, ls, jvar)
            assert res is not None
            return res

        # Honest hole
        if h == "?":
            nonlocal saw_hole
            saw_hole = True
            args = [eval_expr(a, env, sints, jvar) for a in expr[1][1:]]
            tp = expr[2][1]
            if hole_fn is not None:
                tc = _TypeChecker(expanded, vocab_size=eff_vocab)
                t_obj = tc._parse_type_expr(tp, sints)
                return hole_fn(args, t_obj)
            if tp == "real":
                return default_for("real")
            if tp == "bool":
                return default_for("bool")
            if isinstance(tp, list) and tp[0] == "vec":
                ln = _eval_static_int(tp[1], env, sints)
                return default_for("vec", elem="real", length=ln)
            if isinstance(tp, list) and tp[0] == "int":
                dom = _eval_static_int(tp[1], env, sints)
                return default_for("int", domain=dom)
            return default_for("real")

        # Intrinsics & numeric casts
        if h == "len":
            sv = eval_expr(expr[1], env, sints, jvar)
            return make_const_scalar(int(sv.data.shape[-1]), "int")

        if h == "domain":
            sv = eval_expr(expr[1], env, sints, jvar)
            if sv.domain is None:
                raise ValueError(f"(domain ...) called on stream without static domain: {expr[1]!r}")
            return make_const_scalar(int(sv.domain), "int")

        if h == "real":
            sv = eval_expr(expr[1], env, sints, jvar)
            if sv.kind == "vec":
                return StreamVal(sv.data.to(dtype), "vec", is_none=sv.is_none, elem="real")
            return StreamVal(sv.data.to(dtype), "real", is_none=sv.is_none)

        if h == "int":
            sv = eval_expr(expr[1], env, sints, jvar)
            if sv.kind == "int":
                return sv
            if sv.kind == "bool":
                return StreamVal(sv.data.to(torch.long), "int", domain=2)
            return StreamVal(torch.round(sv.data).to(torch.long), "int", is_none=sv.is_none, domain=sv.domain)

        # Scope form `(at j expr)`
        if h == "at":
            target_j = expr[1]
            inner = eval_expr(expr[2], env, sints, None if target_j == jvar else jvar)
            return _expand_to_grid(inner, "k")

        # Local history `(prev expr [k] [pad])`
        if h == "prev":
            src = eval_expr(expr[1], env, sints, jvar)
            k = _eval_static_int(expr[2], env, sints) if len(expr) >= 3 else 1
            if k == 0:
                return src
            pad_sv = (
                eval_expr(expr[3], env, sints, jvar)
                if len(expr) == 4
                else default_for(src.kind, elem=src.elem, length=(src.data.shape[-1] if src.kind == "vec" else None), domain=src.domain)
            )
            if src.kind == "vec":
                L = src.data.shape[-1]
                out_d = pad_sv.data.to(src.data.dtype).clone()
                if k < T:
                    out_d[:, k:, :] = src.data[:, : T - k, :]
                out_n = None
                if src.is_none is not None or pad_sv.is_none is not None:
                    out_n = (
                        pad_sv.is_none.clone()
                        if pad_sv.is_none is not None
                        else torch.zeros((B, T, L), dtype=torch.bool, device=dev)
                    )
                    if k < T:
                        out_n[:, k:, :] = (
                            src.is_none[:, : T - k, :]
                            if src.is_none is not None
                            else False
                        )
                return StreamVal(out_d, "vec", is_none=out_n, elem=src.elem)
            out_d = pad_sv.data.to(src.data.dtype).clone()
            if k < T:
                out_d[:, k:] = src.data[:, : T - k]
            out_n = None
            if src.is_none is not None or pad_sv.is_none is not None:
                out_n = (
                    pad_sv.is_none.clone()
                    if pad_sv.is_none is not None
                    else torch.zeros((B, T), dtype=torch.bool, device=dev)
                )
                if k < T:
                    out_n[:, k:] = src.is_none[:, : T - k] if src.is_none is not None else False
            return StreamVal(out_d, src.kind, is_none=out_n, domain=src.domain)

        # Causal scans
        if h in ("scan", "scan~"):
            dec = eval_expr(expr[1], env, sints, jvar).as_float()
            val = eval_expr(expr[2], env, sints, jvar)
            init_sv = eval_expr(expr[3], env, sints, jvar) if len(expr) == 4 else None
            is_vec = val.kind == "vec"
            v_f = val.as_float()
            if is_vec:
                L = v_f.shape[-1]
                s = (
                    init_sv.as_float()[:, 0, :].clone()
                    if (init_sv is not None and init_sv.kind == "vec")
                    else (
                        init_sv.as_float()[:, 0:1].expand(B, L).clone()
                        if init_sv is not None
                        else torch.zeros((B, L), dtype=dtype, device=dev)
                    )
                )
                out = torch.empty((B, T, L), dtype=dtype, device=dev)
                for t in range(T):
                    s = dec[:, t : t + 1] * s + v_f[:, t, :]
                    out[:, t, :] = s
                return StreamVal(out, "vec", elem="real")
            s = init_sv.as_float()[:, 0].clone() if init_sv is not None else torch.zeros((B,), dtype=dtype, device=dev)
            out = torch.empty((B, T), dtype=dtype, device=dev)
            for t in range(T):
                s = dec[:, t] * s + v_f[:, t]
                out[:, t] = s
            is_int_scan = (
                h == "scan"
                and val.kind in ("int", "bool")
                and (init_sv is None or init_sv.kind in ("int", "bool"))
                and bool(((dec == -1) | (dec == 0) | (dec == 1)).all())
            )
            if is_int_scan:
                return StreamVal(torch.round(out).to(torch.long), "int")
            return StreamVal(out, "real")

        if h in ("scan-dict", "scan-dict~"):
            dec = eval_expr(expr[1], env, sints, jvar).as_float()
            key_sv = eval_expr(expr[2], env, sints, jvar)
            val_sv = eval_expr(expr[3], env, sints, jvar)
            mode = expr[4].lstrip("'") if len(expr) == 5 else "overwrite"
            val_is_vec = val_sv.kind == "vec"
            key_is_vec = key_sv.kind == "vec"
            val_len = int(val_sv.data.shape[-1]) if val_is_vec else None
            use_real = (h == "scan-dict~") or (mode == "flip") or val_sv.is_real_like()
            out_v_kind = "vec" if val_is_vec else ("real" if use_real else val_sv.kind)
            out_v_elem = ("real" if use_real else val_sv.elem) if val_is_vec else None
            v_t = val_sv.as_float() if use_real else val_sv.data

            # Fast vectorized tensor path for scalar keys & scalar/1D-vec values
            if not key_is_vec and val_sv.kind != "dict":
                k_long = key_sv.data.to(device=dev, dtype=torch.long)
                kn_t = None if key_sv.is_none is None else key_sv.is_none.to(device=dev, dtype=torch.bool)
                vn_t = (
                    None
                    if (val_sv.is_none is None or val_is_vec)
                    else val_sv.is_none.to(device=dev, dtype=torch.bool)
                )
                dict_state_obj: Any = _ScalarDictState(
                    dec=dec.to(device=dev),
                    key=k_long,
                    key_none=kn_t,
                    val=v_t.to(device=dev),
                    val_none=vn_t,
                    mode=mode,
                    val_is_vec=val_is_vec,
                    use_real=use_real,
                )
                return StreamVal(
                    torch.zeros((B, T), dtype=torch.long, device=dev),
                    "dict",
                    dict_state=dict_state_obj,
                    dict_val_kind=out_v_kind,
                    dict_val_elem=out_v_elem,
                    dict_val_len=val_len,
                    dict_val_domain=val_sv.domain,
                    dict_mode=mode,
                )

            # Composite-key fallback: store per-(b, t) snapshots in Python dicts
            k_cpu = key_sv.data.detach().cpu().tolist()
            kn_cpu = key_sv.is_none.detach().cpu().tolist() if key_sv.is_none is not None else None
            d_cpu = dec.detach().cpu().tolist()
            v_cpu = v_t.detach().cpu()
            vn_cpu = val_sv.is_none.detach().cpu().tolist() if val_sv.is_none is not None else None

            history: list[list[dict[Any, Any]]] = []
            for b in range(B):
                state: dict[Any, Any] = {}
                row_hist: list[dict[Any, Any]] = []
                for t in range(T):
                    dt = float(d_cpu[b][t])
                    if dt == 0.0:
                        state = {}
                    elif dt != 1.0:
                        state = {kk: vv * dt for kk, vv in state.items()}
                    # Extract key and check `'none` (or vec containing `'none`)
                    skip = False
                    if key_is_vec:
                        if kn_cpu is not None and any(kn_cpu[b][t]):
                            skip = True
                        ktup = tuple(int(z) for z in k_cpu[b][t])
                    else:
                        if kn_cpu is not None and kn_cpu[b][t]:
                            skip = True
                        ktup = int(k_cpu[b][t])
                    if not skip:
                        vt = v_cpu[b, t]
                        v_is_none = (vn_cpu[b][t] if (vn_cpu is not None and not val_is_vec) else False)
                        if mode == "overwrite":
                            if v_is_none:
                                state.pop(ktup, None)
                            else:
                                state[ktup] = vt.clone()
                        elif mode == "add":
                            if ktup in state:
                                state[ktup] = state[ktup] + vt
                            else:
                                state[ktup] = vt.clone()
                        elif mode == "flip":
                            prev_v = state.get(ktup)
                            if prev_v is None:
                                state[ktup] = 2.0 * vt
                            else:
                                state[ktup] = 2.0 * vt - prev_v
                    row_hist.append(dict(state))
                history.append(row_hist)

            return StreamVal(
                torch.zeros((B, T), dtype=torch.long, device=dev),
                "dict",
                dict_state=history,
                dict_val_kind=out_v_kind,
                dict_val_elem=out_v_elem,
                dict_val_len=val_len,
                dict_val_domain=val_sv.domain,
                dict_mode=mode,
            )

        if h == "scan-group":
            grp = expr[1]
            elem = eval_expr(expr[2], env, sints, jvar).data.to(torch.long)
            init_v = eval_expr(expr[3], env, sints, jvar).data[:, 0].to(torch.long) if len(expr) == 4 else torch.zeros((B,), dtype=torch.long, device=dev)
            out = torch.empty((B, T), dtype=torch.long, device=dev)
            if grp == "s3-mul":
                s = init_v.clone()
                for t in range(T):
                    s = s3_tab[s, elem[:, t] % 6]
                    out[:, t] = s
                return StreamVal(out, "int", domain=6)
            if grp == "d4-mul":
                s = init_v.clone()
                for t in range(T):
                    s = d4_tab[s, elem[:, t] % 8]
                    out[:, t] = s
                return StreamVal(out, "int", domain=8)
            if isinstance(grp, list) and len(grp) == 2 and grp[0] == "mod+":
                p = _eval_static_int(grp[1], env, sints)
                s = init_v.clone() % p
                for t in range(T):
                    s = (s + elem[:, t]) % p
                    out[:, t] = s
                return StreamVal(out, "int", domain=p)
            raise ValueError(f"unknown scan-group {grp!r}")

        # Global attention `(attend (j) score val [default])` / `(attend~ ...)`
        if h in ("attend", "attend~"):
            jname = expr[1][0]
            sc_sv = eval_expr(expr[2], env, sints, jname)
            val_sv = eval_expr(expr[3], env, sints, jname)
            def_sv = eval_expr(expr[4], env, sints, jvar) if len(expr) == 5 else None

            sc = sc_sv.as_float()
            if sc.ndim == 2:
                sc = sc.unsqueeze(2).expand(B, T, T).clone()
            else:
                sc = sc.clone()

            if not prog.bidirectional:
                fut = torch.triu(torch.ones((T, T), dtype=torch.bool, device=dev), diagonal=1)
                sc = sc.masked_fill(fut.unsqueeze(0), float("-inf"))

            valid = torch.isfinite(sc)
            has_any = valid.any(dim=-1)  # [B, T]

            # Lift val to grid [B, T, T] or [B, T, T, L]
            v_is_vec = val_sv.kind == "vec"
            v_grid = _expand_to_grid(val_sv, "q") if ((val_sv.data.ndim == 3) if v_is_vec else (val_sv.data.ndim == 2)) else val_sv

            if def_sv is None:
                def_sv = default_for(
                    val_sv.kind,
                    elem=val_sv.elem,
                    length=(val_sv.data.shape[-1] if v_is_vec else None),
                    domain=val_sv.domain,
                )

            if h == "attend~":
                safe_sc = torch.where(has_any.unsqueeze(-1), sc, torch.zeros_like(sc))
                w = torch.softmax(safe_sc, dim=-1) * valid.to(dtype)
                if v_is_vec:
                    out_d = (w.unsqueeze(-1) * v_grid.as_float()).sum(dim=2)
                    out_d = torch.where(has_any.unsqueeze(-1), out_d, def_sv.as_float())
                    return StreamVal(out_d, "vec", elem="real")
                out_d = (w * v_grid.as_float()).sum(dim=2)
                out_d = torch.where(has_any, out_d, def_sv.as_float())
                return StreamVal(out_d, "real")

            # Hard attend: winner-take-all
            max_sc = torch.where(has_any, sc.max(dim=-1).values, torch.zeros((B, T), dtype=dtype, device=dev))
            is_win = valid & (sc >= max_sc.unsqueeze(-1) - 1e-9)

            is_discrete = val_sv.kind in ("int", "bool") or (v_is_vec and val_sv.elem in ("int", "bool"))
            if is_discrete:
                # Break ties by smallest j
                j_star = is_win.to(torch.long).argmax(dim=-1)  # [B, T]
                if v_is_vec:
                    L = v_grid.data.shape[-1]
                    idx = j_star.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, L)
                    picked = v_grid.data.gather(2, idx).squeeze(2)
                    out_d = torch.where(has_any.unsqueeze(-1), picked, def_sv.data.to(picked.dtype))
                    out_n = None
                    if v_grid.is_none is not None or def_sv.is_none is not None:
                        pn = v_grid.is_none.gather(2, idx).squeeze(2) if v_grid.is_none is not None else torch.zeros_like(out_d, dtype=torch.bool)
                        dn = def_sv.is_none if def_sv.is_none is not None else torch.zeros_like(out_d, dtype=torch.bool)
                        out_n = torch.where(has_any.unsqueeze(-1), pn, dn)
                    return StreamVal(out_d, "vec", is_none=out_n, elem=val_sv.elem)
                idx = j_star.unsqueeze(-1)
                picked = v_grid.data.gather(2, idx).squeeze(2)
                out_d = torch.where(has_any, picked, def_sv.data.to(picked.dtype))
                out_n = None
                if v_grid.is_none is not None or def_sv.is_none is not None:
                    pn = v_grid.is_none.gather(2, idx).squeeze(2) if v_grid.is_none is not None else torch.zeros((B, T), dtype=torch.bool, device=dev)
                    dn = def_sv.is_none if def_sv.is_none is not None else torch.zeros((B, T), dtype=torch.bool, device=dev)
                    out_n = torch.where(has_any, pn, dn)
                return StreamVal(out_d, val_sv.kind, is_none=out_n, domain=val_sv.domain)

            # Continuous real / vec of real: average tied winners uniformly
            cnt = is_win.to(dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
            w = is_win.to(dtype) / cnt
            if v_is_vec:
                out_d = (w.unsqueeze(-1) * v_grid.as_float()).sum(dim=2)
                out_d = torch.where(has_any.unsqueeze(-1), out_d, def_sv.as_float())
                return StreamVal(out_d, "vec", elem="real")
            out_d = (w * v_grid.as_float()).sum(dim=2)
            out_d = torch.where(has_any, out_d, def_sv.as_float())
            return StreamVal(out_d, "real")

        # Vectors & indexing
        if h == "vec":
            if len(expr) == 1:
                return StreamVal(torch.zeros((B, T, 0), dtype=dtype, device=dev), "vec", elem="real")
            items = [eval_expr(e, env, sints, jvar) for e in expr[1:]]
            in_g = any(it.data.ndim == 3 for it in items)
            if in_g:
                items = [_expand_to_grid(it, "q") if it.data.ndim == 2 else it for it in items]
            kinds = {it.kind for it in items}
            if "real" in kinds:
                el = "real"
                stacked = torch.stack([it.as_float() for it in items], dim=-1)
                return StreamVal(stacked, "vec", elem=el)
            if "int" in kinds:
                el = "int"
                stacked = torch.stack([it.data.to(torch.long) for it in items], dim=-1)
                if any(it.is_none is not None for it in items):
                    nm = torch.stack(
                        [it.is_none if it.is_none is not None else torch.zeros_like(it.data, dtype=torch.bool) for it in items],
                        dim=-1,
                    )
                else:
                    nm = None
                return StreamVal(stacked, "vec", is_none=nm, elem=el)
            stacked = torch.stack([it.data.to(torch.bool) for it in items], dim=-1)
            return StreamVal(stacked, "vec", elem="bool")

        if h == "vec-of":
            ivar, bound = expr[1]
            C = _eval_static_int(bound, env, sints)
            body = expr[2]
            if C == 0:
                return StreamVal(torch.zeros((B, T, 0), dtype=dtype, device=dev), "vec", elem="real")
            fast = _eval_vec_of_fast(ivar, C, body, env, sints, jvar)
            if fast is not None:
                return fast
            items = []
            for ci in range(C):
                loc = dict(env)
                loc[ivar] = make_const_scalar(ci, "int", domain=C)
                ls = dict(sints)
                ls[ivar] = ci
                items.append(eval_expr(body, loc, ls, jvar))
            in_g = any(it.data.ndim == 3 for it in items)
            if in_g:
                items = [_expand_to_grid(it, "q") if it.data.ndim == 2 else it for it in items]
            kinds = {it.kind for it in items}
            if "real" in kinds:
                return StreamVal(torch.stack([it.as_float() for it in items], dim=-1), "vec", elem="real")
            if "int" in kinds:
                nm = (
                    torch.stack(
                        [it.is_none if it.is_none is not None else torch.zeros_like(it.data, dtype=torch.bool) for it in items],
                        dim=-1,
                    )
                    if any(it.is_none is not None for it in items)
                    else None
                )
                return StreamVal(torch.stack([it.data.to(torch.long) for it in items], dim=-1), "vec", is_none=nm, elem="int")
            return StreamVal(torch.stack([it.data.to(torch.bool) for it in items], dim=-1), "vec", elem="bool")

        if h == "ref":
            cont = eval_expr(expr[1], env, sints, jvar)
            key = eval_expr(expr[2], env, sints, jvar)
            if cont.kind == "vec":
                L = cont.data.shape[-1]
                k_idx = key.data.to(torch.long).clamp(0, max(L - 1, 0)).unsqueeze(-1)
                if cont.data.ndim == 4 and k_idx.ndim == 3:
                    k_idx = k_idx.unsqueeze(2).expand(B, T, T, 1)
                picked = cont.data.gather(-1, k_idx).squeeze(-1)
                nm = cont.is_none.gather(-1, k_idx).squeeze(-1) if cont.is_none is not None else None
                if key.is_none is not None:
                    nm = key.is_none if nm is None else (nm | key.is_none)
                return StreamVal(picked, cont.elem or "real", is_none=nm)

            if cont.kind == "dict":
                vkind = cont.dict_val_kind or "real"
                velem = cont.dict_val_elem
                vlen = cont.dict_val_len
                vdom = cont.dict_val_domain
                mode = cont.dict_mode or "overwrite"
                def_sv = (
                    eval_expr(expr[3], env, sints, jvar)
                    if (len(expr) == 4 and mode == "overwrite")
                    else default_for(vkind, elem=velem, length=vlen, domain=vdom)
                )
                if mode in ("add", "flip"):
                    def_sv = default_for("vec" if vkind == "vec" else "real", elem="real", length=vlen)

                k_is_vec = key.kind == "vec"
                if isinstance(cont.dict_state, _ScalarDictState) and not k_is_vec:
                    st = cont.dict_state
                    out_d = def_sv.data.to(dev).clone()
                    out_n = (
                        def_sv.is_none.to(dev).clone()
                        if def_sv.is_none is not None
                        else (torch.zeros_like(out_d, dtype=torch.bool) if vkind == "int" else None)
                    )
                    if B == 0 or T == 0:
                        return StreamVal(out_d, vkind, is_none=out_n, domain=vdom, elem=velem)

                    q_long = key.data.to(device=dev, dtype=torch.long)
                    q_valid = None if key.is_none is None else (~key.is_none.to(device=dev, dtype=torch.bool))
                    k_long = st.key if st.key.device == dev else st.key.to(dev)
                    k_valid = None if st.key_none is None else (~st.key_none.to(device=dev, dtype=torch.bool))
                    v_t = st.val if st.val.device == dev else st.val.to(dev)
                    v_none = None if st.val_none is None else st.val_none.to(device=dev, dtype=torch.bool)

                    seg, all_01 = st._get_seg_and_flags()
                    if seg.device != dev:
                        seg = seg.to(dev)
                    t_idx = torch.arange(T, device=dev)
                    causal = (t_idx[:, None] >= t_idx[None, :]).unsqueeze(0)
                    s_rank = (t_idx + 1).view(1, 1, T)
                    calc_dt = st.dec.dtype

                    b_step = max(1, 4_000_000 // max(1, T * T))
                    for bs in range(0, B, b_step):
                        be = min(B, bs + b_step)
                        Bc = be - bs
                        kc = k_long[bs:be]
                        qc = q_long[bs:be]
                        seg_c = seg[bs:be]
                        match = (kc[:, None, :] == qc[:, :, None]) & causal & (seg_c[:, :, None] == seg_c[:, None, :])
                        if k_valid is not None:
                            match = match & k_valid[bs:be, None, :]
                        if q_valid is not None:
                            match = match & q_valid[bs:be, :, None]

                        has_match = match.any(dim=-1)
                        if not bool(has_match.any().item()):
                            continue

                        vc = v_t[bs:be]
                        if st.mode == "overwrite":
                            last_s = (match.to(torch.int64) * s_rank).argmax(dim=-1)
                            b_idx = torch.arange(Bc, device=dev)[:, None].expand(Bc, T)
                            if v_none is not None:
                                hit = has_match & (~v_none[bs:be][b_idx, last_s])
                            else:
                                hit = has_match
                            gathered = vc[b_idx, last_s]
                            if not all_01:
                                W_c = st._get_wmat(bs, be)
                                if W_c.device != dev:
                                    W_c = W_c.to(dev)
                                fac = W_c[b_idx, t_idx[None, :].expand(Bc, T), last_s]
                                if st.val_is_vec:
                                    gathered = gathered.to(calc_dt) * fac.unsqueeze(-1)
                                else:
                                    gathered = gathered.to(calc_dt) * fac
                            hit_m = hit.unsqueeze(-1) if st.val_is_vec else hit
                            out_d[bs:be] = torch.where(hit_m, gathered.to(out_d.dtype), out_d[bs:be])
                            if out_n is not None:
                                out_n[bs:be] = torch.where(hit_m, False, out_n[bs:be])
                        elif st.mode == "add":
                            if all_01:
                                if (not st.use_real) and vc.dtype == torch.long and (not st.val_is_vec):
                                    summed = (match.to(torch.long) * vc[:, None, :]).sum(dim=-1)
                                elif st.val_is_vec:
                                    summed = torch.bmm(match.to(calc_dt), vc.to(calc_dt))
                                else:
                                    summed = (match.to(calc_dt) * vc.to(calc_dt)[:, None, :]).sum(dim=-1)
                            else:
                                W_c = st._get_wmat(bs, be)
                                if W_c.device != dev:
                                    W_c = W_c.to(dev)
                                w = torch.where(match, W_c, torch.zeros((), dtype=calc_dt, device=dev))
                                if st.val_is_vec:
                                    summed = torch.bmm(w, vc.to(calc_dt))
                                else:
                                    summed = (w * vc.to(calc_dt)[:, None, :]).sum(dim=-1)
                            hit_m = has_match.unsqueeze(-1) if st.val_is_vec else has_match
                            out_d[bs:be] = torch.where(hit_m, summed.to(out_d.dtype), out_d[bs:be])
                            if out_n is not None:
                                out_n[bs:be] = torch.where(hit_m, False, out_n[bs:be])
                        elif st.mode == "flip":
                            after_cnt = match.to(torch.int64).flip(-1).cumsum(-1).flip(-1) - 1
                            sign = torch.where((after_cnt & 1) == 0, 2.0, -2.0).to(calc_dt)
                            if all_01:
                                w = torch.where(match, sign, torch.zeros((), dtype=calc_dt, device=dev))
                            else:
                                W_c = st._get_wmat(bs, be)
                                if W_c.device != dev:
                                    W_c = W_c.to(dev)
                                w = torch.where(match, W_c * sign, torch.zeros((), dtype=calc_dt, device=dev))
                            if st.val_is_vec:
                                summed = torch.bmm(w, vc.to(calc_dt))
                            else:
                                summed = (w * vc.to(calc_dt)[:, None, :]).sum(dim=-1)
                            hit_m = has_match.unsqueeze(-1) if st.val_is_vec else has_match
                            out_d[bs:be] = torch.where(hit_m, summed.to(out_d.dtype), out_d[bs:be])
                            if out_n is not None:
                                out_n[bs:be] = torch.where(hit_m, False, out_n[bs:be])
                    return StreamVal(
                        out_d,
                        vkind,
                        is_none=out_n,
                        domain=vdom,
                        elem=velem,
                    )

                q_cpu = key.data.detach().cpu().tolist()
                qn_cpu = key.is_none.detach().cpu().tolist() if key.is_none is not None else None
                def_cpu = def_sv.data.detach().cpu()
                defn_cpu = def_sv.is_none.detach().cpu() if def_sv.is_none is not None else None

                out_d = def_cpu.clone()
                out_n = (
                    defn_cpu.clone()
                    if defn_cpu is not None
                    else (torch.zeros_like(out_d, dtype=torch.bool) if vkind == "int" else None)
                )
                hist = cont.dict_state
                for b in range(B):
                    for t in range(T):
                        miss = False
                        if k_is_vec:
                            if qn_cpu is not None and any(qn_cpu[b][t]):
                                miss = True
                            qtup = tuple(int(z) for z in q_cpu[b][t])
                        else:
                            if qn_cpu is not None and qn_cpu[b][t]:
                                miss = True
                            qtup = int(q_cpu[b][t])
                        if not miss and qtup in hist[b][t]:
                            val_t = hist[b][t][qtup]
                            out_d[b, t] = val_t.to(out_d.dtype)
                            if out_n is not None:
                                out_n[b, t] = False
                return StreamVal(
                    out_d.to(dev),
                    vkind,
                    is_none=None if out_n is None else out_n.to(dev),
                    domain=vdom,
                    elem=velem,
                )
            raise ValueError(f"`ref` requires vec or dict, got {cont.kind}")

        if h == "argmax":
            v = eval_expr(expr[1], env, sints, jvar)
            L = int(v.data.shape[-1])
            return StreamVal(v.as_float().argmax(dim=-1).to(torch.long), "int", domain=L)

        # Boolean ops
        if h == "not":
            a = eval_expr(expr[1], env, sints, jvar)
            return StreamVal(~a.data.to(torch.bool), "bool")

        if h == "and":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.data.shape[-1] == 0:
                    return make_const_scalar(True, "bool")
                return StreamVal(v.data.to(torch.bool).all(dim=-1), "bool")
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            return StreamVal(a.data.to(torch.bool) & b.data.to(torch.bool), "bool")

        # Comparisons
        if h == "=":
            # Handle `(none? non-int)` static `#f` rule cleanly!
            if expr[2] == "'none":
                a = eval_expr(expr[1], env, sints, jvar)
                if a.kind != "int":
                    return StreamVal(torch.zeros(a.data.shape[: (3 if a.data.ndim >= 3 and a.kind != "vec" else 2)], dtype=torch.bool, device=dev), "bool")
                if a.is_none is None:
                    return StreamVal(torch.zeros_like(a.data, dtype=torch.bool), "bool")
                return StreamVal(a.is_none.clone(), "bool")
            if expr[1] == "'none":
                return eval_expr(["=", expr[2], "'none"], env, sints, jvar)

            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            if a.kind == "vec" and b.kind == "vec":
                if a.elem == "real" or b.elem == "real":
                    eq = torch.isclose(a.as_float(), b.as_float(), atol=1e-7, rtol=1e-6)
                else:
                    eq = a.data.to(torch.long) == b.data.to(torch.long)
                if a.is_none is not None or b.is_none is not None:
                    na = a.is_none if a.is_none is not None else torch.zeros_like(eq)
                    nb = b.is_none if b.is_none is not None else torch.zeros_like(eq)
                    eq = torch.where(na | nb, na & nb, eq)
                return StreamVal(eq.all(dim=-1), "bool")
            if a.kind == "real" or b.kind == "real":
                eq = torch.isclose(a.as_float(), b.as_float(), atol=1e-7, rtol=1e-6)
            else:
                eq = a.data.to(torch.long) == b.data.to(torch.long)
            if a.is_none is not None or b.is_none is not None:
                na = a.is_none if a.is_none is not None else torch.zeros_like(eq)
                nb = b.is_none if b.is_none is not None else torch.zeros_like(eq)
                eq = torch.where(na | nb, na & nb, eq)
            return StreamVal(eq, "bool")

        if h == "<":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            lt = a.as_float() < b.as_float()
            nm = _combine_none(a.is_none, b.is_none, lt.shape, dev)
            if nm is not None:
                lt = lt & (~nm)
            return StreamVal(lt, "bool")

        if h == "=~":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            w = eval_expr(expr[3], env, sints, jvar).as_float() if len(expr) == 4 else 1.0
            diff = (a.as_float() - b.as_float()) / w
            return StreamVal(torch.exp(-(diff * diff)), "real")

        if h == "<~":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            w = eval_expr(expr[3], env, sints, jvar).as_float() if len(expr) == 4 else 1.0
            return StreamVal(torch.sigmoid((b.as_float() - a.as_float()) / w), "real")

        if h == "paired?":
            ks = eval_expr(expr[1], env, sints, None).data[0, 0].to(torch.long)  # [M]
            vs = eval_expr(expr[2], env, sints, None).data[0, 0].to(torch.long)  # [M]
            a, b = _align_grid(eval_expr(expr[3], env, sints, jvar), eval_expr(expr[4], env, sints, jvar), jvar is not None)
            ad = a.data.to(torch.long).unsqueeze(-1)
            bd = b.data.to(torch.long).unsqueeze(-1)
            hit = ((ad == ks) & (bd == vs)).any(dim=-1)
            nm = _combine_none(a.is_none, b.is_none, hit.shape, dev)
            if nm is not None:
                hit = hit & (~nm)
            return StreamVal(hit, "bool")

        # Arithmetic & folds
        if h == "+":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.data.shape[-1] == 0:
                    return make_const_scalar(0.0, "real")
                if v.elem == "real":
                    return StreamVal(v.as_float().sum(dim=-1), "real")
                nm = v.is_none.any(dim=-1) if v.is_none is not None else None
                return StreamVal(v.data.to(torch.long).sum(dim=-1), "int", is_none=nm)
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(ad + bd, rk, is_none=nm, elem=rel)

        if h == "-":
            if len(expr) == 2:
                a = eval_expr(expr[1], env, sints, jvar)
                if a.kind == "vec":
                    el = "real" if a.elem == "real" else "int"
                    d = -a.as_float() if el == "real" else -a.data.to(torch.long)
                    return StreamVal(d, "vec", is_none=a.is_none, elem=el)
                if a.kind == "real":
                    return StreamVal(-a.as_float(), "real", is_none=a.is_none)
                return StreamVal(-a.data.to(torch.long), "int", is_none=a.is_none)
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(ad - bd, rk, is_none=nm, elem=rel)

        if h == "*":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.data.shape[-1] == 0:
                    return make_const_scalar(1.0, "real")
                if v.elem == "real":
                    return StreamVal(v.as_float().prod(dim=-1), "real")
                nm = v.is_none.any(dim=-1) if v.is_none is not None else None
                return StreamVal(v.data.to(torch.long).prod(dim=-1), "int", is_none=nm)
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(ad * bd, rk, is_none=nm, elem=rel)

        if h == "/":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            if a.kind == "vec" and b.kind != "vec":
                return StreamVal(a.as_float() / b.as_float().unsqueeze(-1), "vec", elem="real")
            if b.kind == "vec" and a.kind != "vec":
                return StreamVal(a.as_float().unsqueeze(-1) / b.as_float(), "vec", elem="real")
            if a.kind == "vec" and b.kind == "vec":
                return StreamVal(a.as_float() / b.as_float(), "vec", elem="real")
            nm = _combine_none(a.is_none, b.is_none, a.data.shape, dev)
            return StreamVal(a.as_float() / b.as_float(), "real", is_none=nm)

        if h in ("div", "%"):
            a = eval_expr(expr[1], env, sints, jvar)
            p = _eval_static_int(expr[2], env, sints)
            ad = a.data.to(torch.long)
            if h == "div":
                res = torch.div(ad, p, rounding_mode="floor")
                return StreamVal(res, "int", is_none=a.is_none)
            res = torch.remainder(ad, p)
            return StreamVal(res, "int", is_none=a.is_none, domain=p)

        if h == "max":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.elem == "real":
                    return StreamVal(v.as_float().max(dim=-1).values, "real")
                nm = v.is_none.any(dim=-1) if v.is_none is not None else None
                return StreamVal(v.data.to(torch.long).max(dim=-1).values, "int", is_none=nm)
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(torch.maximum(ad, bd), rk, is_none=nm, elem=rel)

        # Control
        if h == "if":
            c = eval_expr(expr[1], env, sints, jvar)
            a = eval_expr(expr[2], env, sints, jvar)
            b = eval_expr(expr[3], env, sints, jvar)
            # Align grid dims across c, a, b
            if jvar is not None:
                is_g = (
                    (c.data.ndim == 3)
                    or ((a.data.ndim == 4) if a.kind == "vec" else (a.data.ndim == 3))
                    or ((b.data.ndim == 4) if b.kind == "vec" else (b.data.ndim == 3))
                )
                if is_g:
                    if c.data.ndim == 2:
                        c = _expand_to_grid(c, "q")
                    if (a.data.ndim == 3 if a.kind == "vec" else a.data.ndim == 2):
                        a = _expand_to_grid(a, "q")
                    if (b.data.ndim == 3 if b.kind == "vec" else b.data.ndim == 2):
                        b = _expand_to_grid(b, "q")
            cm = c.data.to(torch.bool)
            if a.kind == "vec" and b.kind == "vec":
                use_real = "real" in (a.elem, b.elem)
                ad = a.as_float() if use_real else a.data.to(torch.long if a.elem == "int" else torch.bool)
                bd = b.as_float() if use_real else b.data.to(ad.dtype)
                out_d = torch.where(cm.unsqueeze(-1), ad, bd)
                out_n = None
                if a.is_none is not None or b.is_none is not None:
                    an = a.is_none if a.is_none is not None else torch.zeros_like(out_d, dtype=torch.bool)
                    bn = b.is_none if b.is_none is not None else torch.zeros_like(out_d, dtype=torch.bool)
                    out_n = torch.where(cm.unsqueeze(-1), an, bn)
                return StreamVal(out_d, "vec", is_none=out_n, elem=("real" if use_real else (a.elem or b.elem)))

            # Preserve float when one branch is explicitly real (e.g. `1.0` / `0.0` or `-inf`)
            use_real = (a.kind == "real") or (b.kind == "real") or (
                isinstance(expr[2], float) and not expr[2].is_integer()
            ) or (isinstance(expr[3], float) and not expr[3].is_integer()) or (
                (expr[2] == 1.0 and expr[3] == 0.0 and isinstance(expr[2], float) and type(expr[2]) is float)
            )
            if a.kind == "bool" and b.kind == "bool":
                return StreamVal(torch.where(cm, a.data.to(torch.bool), b.data.to(torch.bool)), "bool")
            if a.kind == "real" or b.kind == "real":
                out_d = torch.where(cm, a.as_float(), b.as_float())
                out_n = None
                if a.is_none is not None or b.is_none is not None:
                    an = a.is_none if a.is_none is not None else torch.zeros_like(cm)
                    bn = b.is_none if b.is_none is not None else torch.zeros_like(cm)
                    out_n = torch.where(cm, an, bn)
                return StreamVal(out_d, "real", is_none=out_n)
            out_d = torch.where(cm, a.data.to(torch.long), b.data.to(torch.long))
            out_n = None
            if a.is_none is not None or b.is_none is not None:
                an = a.is_none if a.is_none is not None else torch.zeros_like(cm)
                bn = b.is_none if b.is_none is not None else torch.zeros_like(cm)
                out_n = torch.where(cm, an, bn)
            dom = max(a.domain, b.domain) if (a.domain is not None and b.domain is not None) else (a.domain or b.domain)
            return StreamVal(out_d, "int", is_none=out_n, domain=dom)

        if h == "if~":
            g = eval_expr(expr[1], env, sints, jvar).as_float().clamp(0.0, 1.0)
            a = eval_expr(expr[2], env, sints, jvar)
            b = eval_expr(expr[3], env, sints, jvar)
            if a.kind == "vec" and b.kind == "vec":
                return StreamVal(g.unsqueeze(-1) * a.as_float() + (1.0 - g.unsqueeze(-1)) * b.as_float(), "vec", elem="real")
            return StreamVal(g * a.as_float() + (1.0 - g) * b.as_float(), "real")

        raise ValueError(f"unsupported shrdlu core form {h!r}")

    env = dict(base_env)
    if initial_env:
        for k, sv in initial_env.items():
            if k in base_env:
                continue
            if isinstance(sv, StreamVal) and (
                sv.data.device != dev or (sv.is_none is not None and sv.is_none.device != dev)
            ):
                env[k] = StreamVal(
                    data=sv.data.to(dev),
                    kind=sv.kind,
                    is_none=None if sv.is_none is None else sv.is_none.to(dev),
                    domain=sv.domain,
                    elem=sv.elem,
                    dict_state=(
                        sv.dict_state.to(dev)
                        if isinstance(sv.dict_state, _ScalarDictState)
                        else sv.dict_state
                    ),
                    dict_val_kind=sv.dict_val_kind,
                    dict_val_elem=sv.dict_val_elem,
                    dict_val_len=sv.dict_val_len,
                    dict_val_domain=sv.dict_val_domain,
                    dict_mode=sv.dict_mode,
                )
            else:
                env[k] = sv
    sints = dict(static_ints)
    last_sv: StreamVal | None = None
    for stmt in expanded.body:
        if isinstance(stmt, list) and stmt[:1] == ["define"]:
            v = eval_expr(stmt[2], env, sints, None)
            env[stmt[1]] = v
            try:
                sints[stmt[1]] = _eval_static_int(stmt[2], env, sints)
            except Exception:
                pass
        else:
            last_sv = eval_expr(stmt, env, sints, None)
    assert last_sv is not None

    logits: torch.Tensor | None = None
    if last_sv.kind == "vec":
        logits = last_sv.as_float()
        preds_full = logits.argmax(dim=-1).to(torch.long)
    elif prog.out_kind == "real" or last_sv.kind == "real":
        preds_full = last_sv.as_float()
    elif last_sv.kind == "bool":
        preds_full = last_sv.data.to(torch.long)
    else:
        preds_full = last_sv.data.to(torch.long)
        if last_sv.is_none is not None and prog.none_class_index is not None:
            preds_full = torch.where(last_sv.is_none, torch.full_like(preds_full, prog.none_class_index), preds_full)

    if prog.readout == "last":
        preds = preds_full[:, -1]
        if logits is not None:
            logits = logits[:, -1, :]
    else:
        preds = preds_full

    return EvalResult(value=last_sv, preds=preds, logits=logits, env=env, has_holes=saw_hole)
