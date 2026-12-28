"""shrdlu v4 AST, constants, tokenizer helpers, parser, formatter, and value types."""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

import torch

from ..etaoin import asm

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
            body=_deep_copy_expr(self.body),
            bidirectional=self.bidirectional,
            ape=self.ape,
            out_kind=self.out_kind,
            out_labels=self.out_labels,
            blocks=self.blocks,
            tokenizer=self.tokenizer,
            macros=_deep_copy_expr(self.macros),
        )


def _deep_copy_expr(expr: Any) -> Any:
    """Iterative deep copy for s-expression lists and macro dicts (safe at depth 1200+)."""
    if not isinstance(expr, (list, dict)):
        return expr
    root: Any = [] if isinstance(expr, list) else {}
    stack: list[tuple[Any, Any]] = [(expr, root)]
    while stack:
        src, dst = stack.pop()
        if isinstance(src, list):
            for item in src:
                if isinstance(item, list):
                    child: Any = []
                    dst.append(child)
                    stack.append((item, child))
                elif isinstance(item, dict):
                    child = {}
                    dst.append(child)
                    stack.append((item, child))
                else:
                    dst.append(item)
        else:
            for k, v in src.items():
                if isinstance(v, list):
                    child = []
                    dst[k] = child
                    stack.append((v, child))
                elif isinstance(v, dict):
                    child = {}
                    dst[k] = child
                    stack.append((v, child))
                else:
                    dst[k] = v
    return root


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


def _try_flat(expr: Any, budget: int) -> str | None:
    """Format `expr` on a single line iff its length is `<= budget`; bails out in O(budget)."""
    if not isinstance(expr, list):
        s = _fmt_atom(expr)
        return s if len(s) <= budget else None
    if not expr:
        return "()" if budget >= 2 else None
    rem = budget - 2
    if rem < 0:
        return None
    parts: list[str] = []
    for i, e in enumerate(expr):
        if i > 0:
            rem -= 1
            if rem < 0:
                return None
        s = _try_flat(e, rem)
        if s is None:
            return None
        rem -= len(s)
        parts.append(s)
    return "(" + " ".join(parts) + ")"


def format_expr(expr: Any, indent: int = 0, width: int = 96) -> str:
    """Format a shrdlu s-expression cleanly in O(N) time (iterative, arbitrary AST depth)."""
    _BLOCK_HEADS = frozenset({"define", "let", "let*", "cond", "case", "attend", "attend~", "vec-of", "->"})
    _PAIR_HEADS = frozenset({"define", "attend", "attend~", "vec-of"})

    work: list[tuple[Any, ...]] = [("eval", expr, indent)]
    results: list[str] = []

    while work:
        task = work.pop()
        tag = task[0]
        if tag == "eval":
            node, ind = task[1], task[2]
            if not isinstance(node, list):
                results.append(_fmt_atom(node))
                continue
            if not node:
                results.append("()")
                continue
            flat = _try_flat(node, width - ind)
            if flat is not None:
                results.append(flat)
                continue
            head_node = node[0]
            head = _fmt_atom(head_node) if not isinstance(head_node, list) else format_expr(head_node, 0, width)
            if head in _BLOCK_HEADS:
                sub_indent = ind + 2
                pad = "\n" + " " * sub_indent
                if head in _PAIR_HEADS and len(node) >= 3:
                    rest_nodes = node[2:]
                    work.append(("build_pair", head, pad, len(rest_nodes)))
                    for child in reversed(rest_nodes):
                        work.append(("eval", child, sub_indent))
                    work.append(("eval", node[1], 0))
                else:
                    rest_nodes = node[1:]
                    work.append(("build_block", head, pad, len(rest_nodes)))
                    for child in reversed(rest_nodes):
                        work.append(("eval", child, sub_indent))
            else:
                sub_indent = ind + len(head) + 2
                pad = "\n" + " " * sub_indent
                rest_nodes = node[1:]
                work.append(("build_call", head, pad, len(rest_nodes)))
                for child in reversed(rest_nodes):
                    work.append(("eval", child, sub_indent))
        elif tag == "build_pair":
            head, pad, n_rest = task[1], task[2], task[3]
            total = 1 + n_rest
            vals = results[-total:]
            del results[-total:]
            results.append(f"({head} {vals[0]}{pad}" + pad.join(vals[1:]) + ")")
        elif tag == "build_block":
            head, pad, n_rest = task[1], task[2], task[3]
            vals = results[-n_rest:] if n_rest else []
            if n_rest:
                del results[-n_rest:]
            results.append(f"({head}{pad}" + pad.join(vals) + ")")
        elif tag == "build_call":
            head, pad, n_rest = task[1], task[2], task[3]
            vals = results[-n_rest:] if n_rest else []
            if n_rest:
                del results[-n_rest:]
            results.append(f"({head} " + pad.join(vals) + ")")
    return results[0]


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


# --- Runtime value containers --------------------------------------------------------------------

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

