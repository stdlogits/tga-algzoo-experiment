"""Self-contained multi-domain probe corpora for discovering algorithmic LM circuits.

Generic web prose concentrates RelP attribution on local lexical and syntactic rules, hiding
algorithmic subcircuits (bracket/indent counters, numeric manifolds, associative recall, state
machines, and cross-lingual mode switches) that fire strongly only on specific domains.

`make_probe_batches` tokenizes clean, diverse probe sets across five domains:
  - `code`: Python/Rust/JS snippets with nested brackets, indentation, variable bindings, control flow
  - `math`: single/multi-digit arithmetic, sequences, parity/modulo, inequalities
  - `structured`: JSON, HTML/XML tags, Markdown code fences/lists/tables, CSV/INI configs
  - `induction`: repeated multi-token names, key-value lookups, and recurring phrases
  - `multilingual`: parallel/contrasting short passages across English, French, Spanish, German, Italian, Portuguese
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch


PROBE_TEXTS: dict[str, list[str]] = {
    "code": [
        "def fib(n):\n    if n <= 1:\n        return n\n    a, b = 0, 1\n    for i in range(2, n + 1):\n        a, b = b, a + b\n    return b\n",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "fn sum_even(nums: &[i32]) -> i32 {\n    let mut total = 0;\n    for &x in nums {\n        if x % 2 == 0 {\n            total += x;\n        }\n    }\n    total\n}\n",
        "function flatten(items) {\n  const out = [];\n  for (const item of items) {\n    if (Array.isArray(item)) {\n      out.push(...flatten(item));\n    } else {\n      out.push(item);\n    }\n  }\n  return out;\n}\n",
        "class Stack:\n    def __init__(self):\n        self._data = []\n    def push(self, val):\n        self._data.append(val)\n    def pop(self):\n        if not self._data:\n            return None\n        return self._data.pop()\n",
        "def count_parens(s):\n    depth = 0\n    max_d = 0\n    for ch in s:\n        if ch == '(':\n            depth += 1\n            if depth > max_d:\n                max_d = depth\n        elif ch == ')':\n            depth -= 1\n    return depth, max_d\n",
        "fn merge_sorted(a: &[i64], b: &[i64]) -> Vec<i64> {\n    let (mut i, mut j) = (0, 0);\n    let mut res = Vec::with_capacity(a.len() + b.len());\n    while i < a.len() && j < b.len() {\n        if a[i] <= b[j] { res.push(a[i]); i += 1; } else { res.push(b[j]); j += 1; }\n    }\n    res\n}\n",
        "def matrix_mul(A, B):\n    rows, cols = len(A), len(B[0])\n    out = [[0] * cols for _ in range(rows)]\n    for i in range(rows):\n        for j in range(cols):\n            for k in range(len(B)):\n                out[i][j] += A[i][k] * B[k][j]\n    return out\n",
        "def invert_dict(mapping):\n    result = {}\n    for key, val in mapping.items():\n        if val not in result:\n            result[val] = []\n        result[val].append(key)\n    return result\n",
        "function debounce(fn, delay) {\n  let timer = null;\n  return (...args) => {\n    if (timer !== null) {\n      clearTimeout(timer);\n    }\n    timer = setTimeout(() => fn(...args), delay);\n  };\n}\n",
        "def parse_pairs(lines):\n    out = {}\n    for raw in lines:\n        line = raw.strip()\n        if not line or line.startswith('#'):\n            continue\n        k, v = line.split('=', 1)\n        out[k.strip()] = v.strip()\n    return out\n",
        "struct Point { x: f64, y: f64 }\nimpl Point {\n    fn dist(&self, other: &Point) -> f64 {\n        let dx = self.x - other.x;\n        let dy = self.y - other.y;\n        (dx * dx + dy * dy).sqrt()\n    }\n}\n",
        "def rle_encode(seq):\n    if not seq:\n        return []\n    out = [(seq[0], 1)]\n    for x in seq[1:]:\n        if x == out[-1][0]:\n            out[-1] = (x, out[-1][1] + 1)\n        else:\n            out.append((x, 1))\n    return out\n",
        "def nested_sum(tree):\n    if isinstance(tree, int):\n        return tree\n    total = 0\n    for child in tree:\n        total += nested_sum(child)\n    return total\n",
        "const cache = new Map();\nfunction memo(key, compute) {\n  if (cache.has(key)) {\n    return cache.get(key);\n  }\n  const val = compute(key);\n  cache.set(key, val);\n  return val;\n}\n",
        "def gcd(a, b):\n    while b != 0:\n        a, b = b, a % b\n    return abs(a)\ndef lcm(a, b):\n    return (a // gcd(a, b)) * b if a and b else 0\n",
    ],
    "math": [
        "0 + 1 = 1\n1 + 2 = 3\n2 + 3 = 5\n3 + 4 = 7\n4 + 5 = 9\n5 + 6 = 11\n6 + 7 = 13\n7 + 8 = 15\n8 + 9 = 17\n9 + 1 = 10\n",
        "10 - 1 = 9\n10 - 2 = 8\n10 - 3 = 7\n10 - 4 = 6\n10 - 5 = 5\n10 - 6 = 4\n10 - 7 = 3\n10 - 8 = 2\n10 - 9 = 1\n",
        "2 * 1 = 2\n2 * 2 = 4\n2 * 3 = 6\n2 * 4 = 8\n2 * 5 = 10\n2 * 6 = 12\n2 * 7 = 14\n2 * 8 = 16\n2 * 9 = 18\n",
        "3 * 1 = 3\n3 * 2 = 6\n3 * 3 = 9\n3 * 4 = 12\n3 * 5 = 15\n3 * 6 = 18\n3 * 7 = 21\n3 * 8 = 24\n3 * 9 = 27\n",
        "Count up: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20.\n",
        "Count down: 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0.\n",
        "Even numbers: 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30.\nOdd numbers: 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21.\n",
        "12 + 15 = 27\n23 + 14 = 37\n31 + 28 = 59\n45 + 12 = 57\n52 + 36 = 88\n64 + 25 = 89\n71 + 18 = 89\n",
        "98 - 43 = 55\n87 - 32 = 55\n76 - 21 = 55\n65 - 10 = 55\n54 - 23 = 31\n49 - 17 = 32\n38 - 14 = 24\n",
        "1 < 2 < 3 < 4 < 5 < 6 < 7 < 8 < 9\n9 > 8 > 7 > 6 > 5 > 4 > 3 > 2 > 1\n",
        "0 mod 3 = 0, 1 mod 3 = 1, 2 mod 3 = 2, 3 mod 3 = 0, 4 mod 3 = 1, 5 mod 3 = 2, 6 mod 3 = 0, 7 mod 3 = 1, 8 mod 3 = 2, 9 mod 3 = 0.\n",
        "Squares: 1^2 = 1, 2^2 = 4, 3^2 = 9, 4^2 = 16, 5^2 = 25, 6^2 = 36, 7^2 = 49, 8^2 = 64, 9^2 = 81, 10^2 = 100.\n",
        "Months: January (1), February (2), March (3), April (4), May (5), June (6), July (7), August (8), September (9), October (10), November (11), December (12).\n",
        "Days: Monday (1), Tuesday (2), Wednesday (3), Thursday (4), Friday (5), Saturday (6), Sunday (7).\nNext week: Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday.\n",
        "1 + 1 = 2, 2 + 2 = 4, 4 + 4 = 8, 8 + 8 = 16, 16 + 16 = 32, 32 + 32 = 64, 64 + 64 = 128, 128 + 128 = 256.\n",
        "Year sequence: 1995, 1996, 1997, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010.\n",
    ],
    "structured": [
        '{"user": {"id": 42, "name": "Alice", "roles": ["admin", "editor"], "active": true}, "meta": {"version": 3, "tags": ["a", "b"]}}\n',
        '{"items": [{"sku": "A1", "qty": 2, "price": 9.5}, {"sku": "B2", "qty": 5, "price": 4.0}], "total": 39.0}\n',
        "<html><head><title>Demo</title></head><body><div class=\"main\"><h1>Hello</h1><p>World</p></div></body></html>\n",
        "<config><database><host>localhost</host><port>5432</port></database><cache><enabled>true</enabled><ttl>60</ttl></cache></config>\n",
        "# Guide\n\n## Steps\n\n1. Install package\n2. Run tests\n3. Deploy build\n\n```python\nprint(\"ok\")\n```\n",
        "| Name | Score | Pass |\n| --- | --- | --- |\n| Ada | 98 | yes |\n| Bob | 84 | yes |\n| Eve | 61 | no |\n",
        "name,age,city,role\nalice,31,boston,engineer\nbob,28,seattle,designer\nclara,35,austin,manager\n",
        "[server]\nhost = 127.0.0.1\nport = 8080\nworkers = 4\n\n[logging]\nlevel = info\nformat = json\n",
        "((a + b) * (c - (d / e))) + [1, [2, [3, 4]], 5] + {k: (v + 1)}\n",
        '{"tree": {"val": 1, "left": {"val": 2, "left": null, "right": null}, "right": {"val": 3, "left": null, "right": null}}}\n',
        "<ul><li>First item<ul><li>Nested A</li><li>Nested B</li></ul></li><li>Second item</li></ul>\n",
        "Quote test: \"alpha\" said 'beta' inside (parentheses [and brackets {and braces}]) then closed.\n",
        "```json\n{\"status\": \"ok\", \"count\": 3, \"values\": [10, 20, 30]}\n```\nDone.\n",
        "- Section A\n  - Item A1\n    - Detail A1a\n  - Item A2\n- Section B\n  - Item B1\n",
        "SELECT id, name, score FROM users WHERE active = 1 AND score >= 80 ORDER BY score DESC LIMIT 10;\n",
        "BEGIN TRANSACTION;\nINSERT INTO ledger (acct, delta) VALUES ('cash', 100);\nCOMMIT;\n",
    ],
    "induction": [
        "The capital of Valdoria is Kestrel. Everyone in Valdoria visits Kestrel. Today we traveled to Valdoria to see Kestrel again.\n",
        "Key red maps to 17. Key blue maps to 42. Key green maps to 89. Lookup red -> 17. Lookup blue -> 42. Lookup green -> 89.\n",
        "Dr. Elena Vance discovered the silver comet. Later, Dr. Elena Vance published her paper on the silver comet.\n",
        "alpha beta gamma delta epsilon zeta. Again: alpha beta gamma delta epsilon zeta. Once more: alpha beta gamma delta.\n",
        "Box A holds copper. Box B holds quartz. Box C holds amber. Open Box A: copper. Open Box B: quartz. Open Box C: amber.\n",
        "In 2021, Northbridge built the glass tower. In 2022, Northbridge expanded the glass tower. By 2023, Northbridge lit the glass tower.\n",
        "Item 1: mango. Item 2: cedar. Item 3: topaz. Item 4: linen. Recall Item 1: mango. Recall Item 2: cedar. Recall Item 3: topaz.\n",
        "The quick silver fox jumped over the quiet cedar fence. Soon the quick silver fox jumped over the quiet cedar fence once again.\n",
        "Server oak runs port 7001. Server pine runs port 7002. Server elm runs port 7003. Check oak -> 7001, pine -> 7002, elm -> 7003.\n",
        "Marcus handed the brass compass to Lin. Lin kept the brass compass safe until Marcus asked for the brass compass back.\n",
        "Codeword: cobalt-seven-ridge. Confirm codeword: cobalt-seven-ridge. Final check of codeword: cobalt-seven-ridge.\n",
        "Player 1 chose knight. Player 2 chose bishop. Player 3 chose rook. Summary: Player 1 chose knight, Player 2 chose bishop, Player 3 chose rook.\n",
        "First sequence: 7 4 9 2 8 1. Repeat sequence: 7 4 9 2 8 1. Third copy: 7 4 9 2 8 1.\n",
        "Sensor north reads 21.4. Sensor south reads 18.9. Sensor west reads 24.0. Report: north 21.4, south 18.9, west 24.0.\n",
        "Author Mira Solis wrote The Lantern Atlas. Critics praised Mira Solis for The Lantern Atlas throughout the winter.\n",
        "Token foo binds to bar. Token baz binds to qux. Evaluate foo -> bar. Evaluate baz -> qux. Repeat foo -> bar, baz -> qux.\n",
    ],
    "multilingual": [
        "Bonjour tout le monde. Aujourd'hui il fait très beau à Paris et nous marchons près de la rivière avec nos amis.\n",
        "Les étudiants lisent des livres dans la bibliothèque pendant que la pluie tombe doucement sur les fenêtres.\n",
        "Hola a todos. Hoy hace mucho sol en Madrid y caminamos por el parque central después de desayunar juntos.\n",
        "Los niños juegan en la plaza mientras sus padres conversan sobre los libros nuevos y la música clásica.\n",
        "Guten Tag zusammen. Heute scheint die Sonne in Berlin und wir trinken Kaffee in einem kleinen Café am Fluss.\n",
        "Die Musiker spielen ein altes Lied im Garten, während die Gäste ruhig zuhören und den Abend genießen.\n",
        "Buongiorno a tutti. Oggi il cielo è azzurro a Firenze e visitiamo il museo antico prima di pranzo.\n",
        "Gli amici preparano una cena semplice con pane fresco, olio d'oliva, pomodori maturi e basilico verde.\n",
        "Olá a todos. Hoje o vento sopra suave em Lisboa e caminhamos pelas ruas antigas perto do mar.\n",
        "Os viajantes escrevem cartas longas sobre as montanhas, os rios tranquilos e as cidades históricas.\n",
        "Hello everyone. Today the weather is bright and clear, so we walked along the river and talked about our plans.\n",
        "The students read books in the quiet library while the rain tapped softly against the tall glass windows.\n",
        "Je pense que cette solution est simple, claire et rapide pour tous les utilisateurs du système.\n",
        "Creo que esta solución es sencilla, clara y rápida para todas las personas que trabajan en el proyecto.\n",
        "Ich glaube, dass diese Lösung einfach, klar und schnell für alle Menschen im gesamten Team ist.\n",
        "Penso che questa soluzione sia semplice, chiara e veloce per tutti coloro che usano il programma.\n",
    ],
}


def make_probe_batches(
    encode_fn: Callable[[str], list[int]],
    *,
    seq_len: int = 64,
    domains: list[str] | tuple[str, ...] | None = None,
    pad_token_id: int = 0,
) -> dict[str, torch.Tensor]:
    """Tokenize multi-domain probe corpora into `[B_dom, seq_len]` int64 tensors.

    Each passage is padded (by repeating or trailing `pad_token_id`) or truncated to `seq_len` so
    every domain yields a clean even-sized batch ready for held-out `[:vs]` / `[vs:]` peeling.
    """
    sel = list(PROBE_TEXTS.keys()) if domains is None else [d for d in domains if d in PROBE_TEXTS]
    out: dict[str, torch.Tensor] = {}
    for dom in sel:
        rows: list[list[int]] = []
        for txt in PROBE_TEXTS[dom]:
            ids = [int(t) for t in encode_fn(txt)]
            if not ids:
                ids = [int(pad_token_id)]
            while len(ids) < seq_len:
                ids = ids + ids
            rows.append(ids[:seq_len])
        if len(rows) % 2 == 1:
            rows = rows[:-1]
        if rows:
            out[dom] = torch.tensor(rows, dtype=torch.long)
    return out
