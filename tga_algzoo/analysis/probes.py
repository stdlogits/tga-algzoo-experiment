"""Self-contained multi-domain probe corpora for discovering algorithmic LM circuits.

Generic web prose concentrates RelP attribution on local lexical and syntactic rules, hiding
algorithmic subcircuits (bracket/indent counters, numeric manifolds, associative recall, state
machines, punctuation/quoting syntax, and cross-lingual mode switches) that fire strongly only
on specific domains.

`make_probe_batches` tokenizes clean, non-repeating probe windows across six domains:
  - `code`: Python/Rust/JS/TS/C/Go snippets with nested brackets, indentation, bindings, control flow
  - `math`: single/multi-digit arithmetic, algebra, sequences, parity/modulo, inequalities, units
  - `structured`: JSON, HTML/XML tags, Markdown fences/lists/tables, CSV/INI/YAML/SQL/logs
  - `induction`: repeated multi-token names, key-value lookups, recurring phrases, few-shot recall
  - `multilingual`: natural passages across English, French, Spanish, German, Italian, Portuguese, Dutch, Polish, Swedish
  - `syntax`: punctuation, capitalization, sentence boundaries, quotes, lists, parentheticals, contractions
"""

from __future__ import annotations

from collections.abc import Callable

import torch


PROBE_TEXTS: dict[str, list[str]] = {
    "code": [
        (
            "def fib(n):\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    a, b = 0, 1\n"
            "    for i in range(2, n + 1):\n"
            "        a, b = b, a + b\n"
            "    return b\n\n"
            "def fib_table(limit):\n"
            "    return [fib(k) for k in range(limit)]\n"
        ),
        (
            "def binary_search(arr, target):\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n"
        ),
        (
            "fn sum_even(nums: &[i32]) -> i32 {\n"
            "    let mut total = 0;\n"
            "    for &x in nums {\n"
            "        if x % 2 == 0 {\n"
            "            total += x;\n"
            "        }\n"
            "    }\n"
            "    total\n"
            "}\n\n"
            "fn count_positive(nums: &[i32]) -> usize {\n"
            "    nums.iter().filter(|&&v| v > 0).count()\n"
            "}\n"
        ),
        (
            "function flatten(items) {\n"
            "  const out = [];\n"
            "  for (const item of items) {\n"
            "    if (Array.isArray(item)) {\n"
            "      out.push(...flatten(item));\n"
            "    } else {\n"
            "      out.push(item);\n"
            "    }\n"
            "  }\n"
            "  return out;\n"
            "}\n"
        ),
        (
            "class Stack:\n"
            "    def __init__(self):\n"
            "        self._data = []\n"
            "    def push(self, val):\n"
            "        self._data.append(val)\n"
            "    def pop(self):\n"
            "        if not self._data:\n"
            "            return None\n"
            "        return self._data.pop()\n"
            "    def peek(self):\n"
            "        return self._data[-1] if self._data else None\n"
        ),
        (
            "def count_parens(s):\n"
            "    depth = 0\n"
            "    max_d = 0\n"
            "    for ch in s:\n"
            "        if ch == '(':\n"
            "            depth += 1\n"
            "            if depth > max_d:\n"
            "                max_d = depth\n"
            "        elif ch == ')':\n"
            "            depth -= 1\n"
            "            if depth < 0:\n"
            "                return -1, max_d\n"
            "    return depth, max_d\n"
        ),
        (
            "fn merge_sorted(a: &[i64], b: &[i64]) -> Vec<i64> {\n"
            "    let (mut i, mut j) = (0, 0);\n"
            "    let mut res = Vec::with_capacity(a.len() + b.len());\n"
            "    while i < a.len() && j < b.len() {\n"
            "        if a[i] <= b[j] { res.push(a[i]); i += 1; }\n"
            "        else { res.push(b[j]); j += 1; }\n"
            "    }\n"
            "    res.extend_from_slice(&a[i..]);\n"
            "    res.extend_from_slice(&b[j..]);\n"
            "    res\n"
            "}\n"
        ),
        (
            "def matrix_mul(A, B):\n"
            "    rows, cols = len(A), len(B[0])\n"
            "    inner = len(B)\n"
            "    out = [[0] * cols for _ in range(rows)]\n"
            "    for i in range(rows):\n"
            "        for j in range(cols):\n"
            "            acc = 0\n"
            "            for k in range(inner):\n"
            "                acc += A[i][k] * B[k][j]\n"
            "            out[i][j] = acc\n"
            "    return out\n"
        ),
        (
            "def invert_dict(mapping):\n"
            "    result = {}\n"
            "    for key, val in mapping.items():\n"
            "        if val not in result:\n"
            "            result[val] = []\n"
            "        result[val].append(key)\n"
            "    return {k: sorted(v) for k, v in result.items()}\n"
        ),
        (
            "function debounce(fn, delay) {\n"
            "  let timer = null;\n"
            "  return (...args) => {\n"
            "    if (timer !== null) {\n"
            "      clearTimeout(timer);\n"
            "    }\n"
            "    timer = setTimeout(() => {\n"
            "      timer = null;\n"
            "      fn(...args);\n"
            "    }, delay);\n"
            "  };\n"
            "}\n"
        ),
        (
            "def parse_pairs(lines):\n"
            "    out = {}\n"
            "    for raw in lines:\n"
            "        line = raw.strip()\n"
            "        if not line or line.startswith('#'):\n"
            "            continue\n"
            "        if '=' not in line:\n"
            "            continue\n"
            "        k, v = line.split('=', 1)\n"
            "        out[k.strip()] = v.strip()\n"
            "    return out\n"
        ),
        (
            "struct Point { x: f64, y: f64 }\n"
            "impl Point {\n"
            "    fn new(x: f64, y: f64) -> Self { Self { x, y } }\n"
            "    fn dist(&self, other: &Point) -> f64 {\n"
            "        let dx = self.x - other.x;\n"
            "        let dy = self.y - other.y;\n"
            "        (dx * dx + dy * dy).sqrt()\n"
            "    }\n"
            "}\n"
        ),
        (
            "def rle_encode(seq):\n"
            "    if not seq:\n"
            "        return []\n"
            "    out = [(seq[0], 1)]\n"
            "    for x in seq[1:]:\n"
            "        if x == out[-1][0]:\n"
            "            out[-1] = (x, out[-1][1] + 1)\n"
            "        else:\n"
            "            out.append((x, 1))\n"
            "    return out\n"
        ),
        (
            "def nested_sum(tree):\n"
            "    if isinstance(tree, (int, float)):\n"
            "        return tree\n"
            "    total = 0\n"
            "    for child in tree:\n"
            "        total += nested_sum(child)\n"
            "    return total\n"
        ),
        (
            "const cache = new Map();\n"
            "function memo(key, compute) {\n"
            "  if (cache.has(key)) {\n"
            "    return cache.get(key);\n"
            "  }\n"
            "  const val = compute(key);\n"
            "  cache.set(key, val);\n"
            "  return val;\n"
            "}\n"
        ),
        (
            "def gcd(a, b):\n"
            "    while b != 0:\n"
            "        a, b = b, a % b\n"
            "    return abs(a)\n\n"
            "def lcm(a, b):\n"
            "    return (a // gcd(a, b)) * b if a and b else 0\n"
        ),
        (
            "def quicksort(xs):\n"
            "    if len(xs) <= 1:\n"
            "        return xs\n"
            "    pivot = xs[len(xs) // 2]\n"
            "    left = [x for x in xs if x < pivot]\n"
            "    mid = [x for x in xs if x == pivot]\n"
            "    right = [x for x in xs if x > pivot]\n"
            "    return quicksort(left) + mid + quicksort(right)\n"
        ),
        (
            "def bfs_shortest_path(graph, start, goal):\n"
            "    queue = [(start, [start])]\n"
            "    seen = {start}\n"
            "    while queue:\n"
            "        node, path = queue.pop(0)\n"
            "        if node == goal:\n"
            "            return path\n"
            "        for nxt in graph.get(node, ()):\n"
            "            if nxt not in seen:\n"
            "                seen.add(nxt)\n"
            "                queue.append((nxt, path + [nxt]))\n"
            "    return None\n"
        ),
        (
            "int clamp_int(int val, int lo, int hi) {\n"
            "    if (val < lo) return lo;\n"
            "    if (val > hi) return hi;\n"
            "    return val;\n"
            "}\n\n"
            "unsigned int popcount_u32(unsigned int x) {\n"
            "    unsigned int c = 0;\n"
            "    while (x != 0) { x &= (x - 1); c++; }\n"
            "    return c;\n"
            "}\n"
        ),
        (
            "func uniqueStrings(items []string) []string {\n"
            "    seen := make(map[string]struct{}, len(items))\n"
            "    out := make([]string, 0, len(items))\n"
            "    for _, s := range items {\n"
            "        if _, ok := seen[s]; !ok {\n"
            "            seen[s] = struct{}{}\n"
            "            out = append(out, s)\n"
            "        }\n"
            "    }\n"
            "    return out\n"
            "}\n"
        ),
        (
            "interface CacheEntry<T> {\n"
            "  value: T;\n"
            "  expiresAt: number;\n"
            "}\n"
            "function getFresh<T>(map: Map<string, CacheEntry<T>>, key: string, now: number): T | null {\n"
            "  const entry = map.get(key);\n"
            "  if (!entry || entry.expiresAt <= now) return null;\n"
            "  return entry.value;\n"
            "}\n"
        ),
        (
            "def is_balanced(expr):\n"
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    stack = []\n"
            "    for ch in expr:\n"
            "        if ch in '([{':\n"
            "            stack.append(ch)\n"
            "        elif ch in pairs:\n"
            "            if not stack or stack.pop() != pairs[ch]:\n"
            "                return False\n"
            "    return len(stack) == 0\n"
        ),
        (
            "enum Token { Num(i64), Plus, Minus, Star, LParen, RParen }\n"
            "fn precedence(tok: &Token) -> u8 {\n"
            "    match tok {\n"
            "        Token::Plus | Token::Minus => 1,\n"
            "        Token::Star => 2,\n"
            "        _ => 0,\n"
            "    }\n"
            "}\n"
        ),
        (
            "async function fetchWithRetry(url, retries = 3) {\n"
            "  let lastErr = null;\n"
            "  for (let attempt = 0; attempt < retries; attempt++) {\n"
            "    try {\n"
            "      const res = await fetch(url);\n"
            "      if (res.ok) return await res.json();\n"
            "      lastErr = new Error(`HTTP ${res.status}`);\n"
            "    } catch (err) {\n"
            "      lastErr = err;\n"
            "    }\n"
            "  }\n"
            "  throw lastErr;\n"
            "}\n"
        ),
        (
            "def sliding_max(nums, k):\n"
            "    from collections import deque\n"
            "    dq, out = deque(), []\n"
            "    for i, x in enumerate(nums):\n"
            "        while dq and nums[dq[-1]] <= x:\n"
            "            dq.pop()\n"
            "        dq.append(i)\n"
            "        if dq[0] <= i - k:\n"
            "            dq.popleft()\n"
            "        if i >= k - 1:\n"
            "            out.append(nums[dq[0]])\n"
            "    return out\n"
        ),
        (
            "def topological_sort(edges, nodes):\n"
            "    indeg = {u: 0 for u in nodes}\n"
            "    adj = {u: [] for u in nodes}\n"
            "    for u, v in edges:\n"
            "        adj[u].append(v)\n"
            "        indeg[v] += 1\n"
            "    ready = [u for u in nodes if indeg[u] == 0]\n"
            "    order = []\n"
            "    while ready:\n"
            "        cur = ready.pop()\n"
            "        order.append(cur)\n"
            "        for nxt in adj[cur]:\n"
            "            indeg[nxt] -= 1\n"
            "            if indeg[nxt] == 0:\n"
            "                ready.append(nxt)\n"
            "    return order\n"
        ),
        (
            "class RingBuffer:\n"
            "    def __init__(self, cap):\n"
            "        self.buf = [None] * cap\n"
            "        self.head = 0\n"
            "        self.size = 0\n"
            "    def append(self, item):\n"
            "        idx = (self.head + self.size) % len(self.buf)\n"
            "        self.buf[idx] = item\n"
            "        if self.size < len(self.buf):\n"
            "            self.size += 1\n"
            "        else:\n"
            "            self.head = (self.head + 1) % len(self.buf)\n"
        ),
        (
            "def edit_distance(a, b):\n"
            "    dp = list(range(len(b) + 1))\n"
            "    for i, ca in enumerate(a, 1):\n"
            "        prev = dp[0]\n"
            "        dp[0] = i\n"
            "        for j, cb in enumerate(b, 1):\n"
            "            temp = dp[j]\n"
            "            cost = 0 if ca == cb else 1\n"
            "            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)\n"
            "            prev = temp\n"
            "    return dp[-1]\n"
        ),
        (
            "fn binary_pow(mut base: u64, mut exp: u64, modulus: u64) -> u64 {\n"
            "    let mut acc = 1 % modulus;\n"
            "    base %= modulus;\n"
            "    while exp > 0 {\n"
            "        if exp & 1 == 1 {\n"
            "            acc = (acc * base) % modulus;\n"
            "        }\n"
            "        base = (base * base) % modulus;\n"
            "        exp >>= 1;\n"
            "    }\n"
            "    acc\n"
            "}\n"
        ),
        (
            "def group_by(records, key_fn):\n"
            "    buckets = {}\n"
            "    for rec in records:\n"
            "        k = key_fn(rec)\n"
            "        buckets.setdefault(k, []).append(rec)\n"
            "    return buckets\n\n"
            "def chunk_list(xs, size):\n"
            "    return [xs[i:i + size] for i in range(0, len(xs), size)]\n"
        ),
        (
            "function deepEqual(a, b) {\n"
            "  if (a === b) return true;\n"
            "  if (typeof a !== 'object' || typeof b !== 'object' || !a || !b) return false;\n"
            "  const ka = Object.keys(a);\n"
            "  const kb = Object.keys(b);\n"
            "  if (ka.length !== kb.length) return false;\n"
            "  return ka.every((k) => Object.prototype.hasOwnProperty.call(b, k) && deepEqual(a[k], b[k]));\n"
            "}\n"
        ),
        (
            "def sieve_primes(limit):\n"
            "    if limit < 2:\n"
            "        return []\n"
            "    flags = [True] * (limit + 1)\n"
            "    flags[0] = flags[1] = False\n"
            "    p = 2\n"
            "    while p * p <= limit:\n"
            "        if flags[p]:\n"
            "            for mult in range(p * p, limit + 1, p):\n"
            "                flags[mult] = False\n"
            "        p += 1\n"
            "    return [i for i, ok in enumerate(flags) if ok]\n"
        ),
        (
            "class LRUCache:\n"
            "    def __init__(self, cap):\n"
            "        from collections import OrderedDict\n"
            "        self.cap = cap\n"
            "        self.od = OrderedDict()\n"
            "    def get(self, key):\n"
            "        if key not in self.od:\n"
            "            return -1\n"
            "        self.od.move_to_end(key)\n"
            "        return self.od[key]\n"
            "    def put(self, key, val):\n"
            "        self.od[key] = val\n"
            "        self.od.move_to_end(key)\n"
            "        if len(self.od) > self.cap:\n"
            "            self.od.popitem(last=False)\n"
        ),
        (
            "def partition_intervals(intervals):\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda p: (p[0], p[1]))\n"
            "    merged = [list(ordered[0])]\n"
            "    for start, end in ordered[1:]:\n"
            "        if start <= merged[-1][1]:\n"
            "            merged[-1][1] = max(merged[-1][1], end)\n"
            "        else:\n"
            "            merged.append([start, end])\n"
            "    return [tuple(m) for m in merged]\n"
        ),
    ],
    "math": [
        "0 + 1 = 1\n1 + 2 = 3\n2 + 3 = 5\n3 + 4 = 7\n4 + 5 = 9\n5 + 6 = 11\n6 + 7 = 13\n7 + 8 = 15\n8 + 9 = 17\n9 + 10 = 19\n10 + 11 = 21\n11 + 12 = 23\n12 + 13 = 25\n13 + 14 = 27\n14 + 15 = 29\n15 + 16 = 31\n",
        "20 - 1 = 19\n20 - 2 = 18\n20 - 3 = 17\n20 - 4 = 16\n20 - 5 = 15\n20 - 6 = 14\n20 - 7 = 13\n20 - 8 = 12\n20 - 9 = 11\n20 - 10 = 10\n20 - 11 = 9\n20 - 12 = 8\n20 - 13 = 7\n20 - 14 = 6\n20 - 15 = 5\n",
        "2 * 1 = 2\n2 * 2 = 4\n2 * 3 = 6\n2 * 4 = 8\n2 * 5 = 10\n2 * 6 = 12\n2 * 7 = 14\n2 * 8 = 16\n2 * 9 = 18\n2 * 10 = 20\n2 * 11 = 22\n2 * 12 = 24\n2 * 13 = 26\n2 * 14 = 28\n2 * 15 = 30\n",
        "3 * 1 = 3\n3 * 2 = 6\n3 * 3 = 9\n3 * 4 = 12\n3 * 5 = 15\n3 * 6 = 18\n3 * 7 = 21\n3 * 8 = 24\n3 * 9 = 27\n3 * 10 = 30\n3 * 11 = 33\n3 * 12 = 36\n3 * 13 = 39\n3 * 14 = 42\n3 * 15 = 45\n",
        "7 * 1 = 7\n7 * 2 = 14\n7 * 3 = 21\n7 * 4 = 28\n7 * 5 = 35\n7 * 6 = 42\n7 * 7 = 49\n7 * 8 = 56\n7 * 9 = 63\n7 * 10 = 70\n7 * 11 = 77\n7 * 12 = 84\n8 * 8 = 64\n9 * 9 = 81\n12 * 12 = 144\n",
        "Count up: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40.\n",
        "Count down: 40, 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0.\n",
        "Even numbers: 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40.\nOdd numbers: 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39.\n",
        "12 + 15 = 27\n23 + 14 = 37\n31 + 28 = 59\n45 + 12 = 57\n52 + 36 = 88\n64 + 25 = 89\n71 + 18 = 89\n83 + 16 = 99\n128 + 256 = 384\n347 + 582 = 929\n619 + 284 = 903\n",
        "98 - 43 = 55\n87 - 32 = 55\n76 - 21 = 55\n65 - 10 = 55\n54 - 23 = 31\n49 - 17 = 32\n38 - 14 = 24\n512 - 197 = 315\n1000 - 375 = 625\n840 - 295 = 545\n723 - 489 = 234\n",
        "1 < 2 < 3 < 4 < 5 < 6 < 7 < 8 < 9 < 10 < 11 < 12\n12 > 11 > 10 > 9 > 8 > 7 > 6 > 5 > 4 > 3 > 2 > 1\n-10 < -5 < -1 < 0 < 1 < 5 < 10\n",
        "0 mod 3 = 0, 1 mod 3 = 1, 2 mod 3 = 2, 3 mod 3 = 0, 4 mod 3 = 1, 5 mod 3 = 2, 6 mod 3 = 0, 7 mod 3 = 1, 8 mod 3 = 2, 9 mod 3 = 0.\n10 mod 4 = 2, 11 mod 4 = 3, 12 mod 4 = 0, 13 mod 4 = 1, 14 mod 4 = 2.\n",
        "Squares: 1^2 = 1, 2^2 = 4, 3^2 = 9, 4^2 = 16, 5^2 = 25, 6^2 = 36, 7^2 = 49, 8^2 = 64, 9^2 = 81, 10^2 = 100, 11^2 = 121, 12^2 = 144, 13^2 = 169, 14^2 = 196, 15^2 = 225.\n",
        "Cubes: 1^3 = 1, 2^3 = 8, 3^3 = 27, 4^3 = 64, 5^3 = 125, 6^3 = 216, 7^3 = 343, 8^3 = 512, 9^3 = 729, 10^3 = 1000.\nPowers of 2: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096.\n",
        "Months: January (1), February (2), March (3), April (4), May (5), June (6), July (7), August (8), September (9), October (10), November (11), December (12).\nQuarters: Q1 (Jan-Mar), Q2 (Apr-Jun), Q3 (Jul-Sep), Q4 (Oct-Dec).\n",
        "Days: Monday (1), Tuesday (2), Wednesday (3), Thursday (4), Friday (5), Saturday (6), Sunday (7).\nThree days after Tuesday is Friday. Two days before Monday is Saturday. Five days after Thursday is Tuesday.\n",
        "Prime numbers below 100: 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97.\nTwin primes: (3, 5), (5, 7), (11, 13), (17, 19), (29, 31), (41, 43), (59, 61), (71, 73).\n",
        "Fibonacci sequence: 0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987, 1597, 2584, 4181.\nTriangular numbers: 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120.\n",
        "Year sequence: 1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020.\n",
        "Fractions and decimals: 1/2 = 0.5, 1/4 = 0.25, 3/4 = 0.75, 1/5 = 0.2, 2/5 = 0.4, 3/5 = 0.6, 4/5 = 0.8, 1/8 = 0.125, 3/8 = 0.375, 5/8 = 0.625, 7/8 = 0.875, 1/10 = 0.1.\n",
        "Percentages: 10% of 250 = 25, 20% of 150 = 30, 25% of 80 = 20, 50% of 94 = 47, 75% of 120 = 90, 15% of 200 = 30, 5% of 600 = 30, 12.5% of 64 = 8.\n",
        "Solve linear equations:\n2x + 5 = 17 => 2x = 12 => x = 6.\n3x - 4 = 11 => 3x = 15 => x = 5.\n5x + 10 = 35 => 5x = 25 => x = 5.\n4(x - 2) = 20 => x - 2 = 5 => x = 7.\n7x + 3 = 31 => 7x = 28 => x = 4.\n",
        "Factorials: 0! = 1, 1! = 1, 2! = 2, 3! = 6, 4! = 24, 5! = 120, 6! = 720, 7! = 5040, 8! = 40320.\nBinomial coefficients C(5, k): 1, 5, 10, 10, 5, 1. C(6, k): 1, 6, 15, 20, 15, 6, 1.\n",
        "Division with remainders:\n17 = 5 * 3 + 2\n29 = 4 * 7 + 1\n43 = 6 * 7 + 1\n58 = 9 * 6 + 4\n73 = 8 * 9 + 1\n100 = 7 * 14 + 2\n125 = 11 * 11 + 4\n200 = 13 * 15 + 5\n",
        "Geometry formulas: A rectangle of width 7 and height 12 has perimeter 2*(7 + 12) = 38 and area 7 * 12 = 84. A right triangle with legs 3 and 4 has hypotenuse 5 and area 6. Legs 5 and 12 give hypotenuse 13 and area 30.\n",
        "Roman numerals: I=1, II=2, III=3, IV=4, V=5, VI=6, VII=7, VIII=8, IX=9, X=10, XX=20, XL=40, L=50, XC=90, C=100, CD=400, D=500, CM=900, M=1000, MMXXVI=2026.\n",
        "Unit conversions: 1 kilometer = 1000 meters = 100000 centimeters. 1 hour = 60 minutes = 3600 seconds. 1 day = 24 hours = 1440 minutes. 1 kilogram = 1000 grams. 0 C = 32 F, 20 C = 68 F, 100 C = 212 F.\n",
        "Binary and hexadecimal:\n0 = 0b0000 = 0x0, 5 = 0b0101 = 0x5, 10 = 0b1010 = 0xA, 15 = 0b1111 = 0xF, 16 = 0b10000 = 0x10, 31 = 0b11111 = 0x1F, 64 = 0x40, 128 = 0x80, 255 = 0xFF.\n",
        "Arithmetic progressions:\nStep +3: 1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34.\nStep +5: 2, 7, 12, 17, 22, 27, 32, 37, 42, 47, 52, 57.\nStep -4: 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10, 6, 2.\n",
        "Word problem: A baker makes 48 loaves in the morning and 36 loaves in the afternoon. She sells 59 loaves by evening, leaving 48 + 36 - 59 = 25 loaves. If each box holds 5 loaves, she fills 25 / 5 = 5 boxes.\n",
        "Logarithms and roots: log2(8) = 3, log2(32) = 5, log2(1024) = 10, log10(100) = 2, log10(10000) = 4. sqrt(49) = 7, sqrt(169) = 13, sqrt(256) = 16, sqrt(625) = 25.\n",
        "Order of operations:\n(3 + 5) * 4 = 32, whereas 3 + 5 * 4 = 23.\n(18 - 6) / 3 = 4, whereas 18 - 6 / 3 = 16.\n2 * (7 + 3^2) = 2 * 16 = 32.\n100 - 4 * (12 - 7) = 100 - 20 = 80.\n",
        "Mean and median: For [4, 8, 12, 16, 20], the sum is 60, the mean is 12, and the median is 12. For [2, 3, 5, 7, 11, 13], the sum is 41, the mean is 6.833, and the median is (5 + 7) / 2 = 6.\n",
        "Boolean algebra and parity: 0 XOR 0 = 0, 0 XOR 1 = 1, 1 XOR 0 = 1, 1 XOR 1 = 0. Parity of 10110 is odd (three ones). Parity of 110011 is even (four ones). NOT(A AND B) = (NOT A) OR (NOT B).\n",
        "4 * 1 = 4\n4 * 2 = 8\n4 * 3 = 12\n4 * 4 = 16\n4 * 5 = 20\n4 * 6 = 24\n4 * 7 = 28\n4 * 8 = 32\n4 * 9 = 36\n4 * 10 = 40\n4 * 11 = 44\n4 * 12 = 48\n5 * 7 = 35\n6 * 9 = 54\n9 * 11 = 99\n",
        "6 * 1 = 6\n6 * 2 = 12\n6 * 3 = 18\n6 * 4 = 24\n6 * 5 = 30\n6 * 6 = 36\n6 * 7 = 42\n6 * 8 = 48\n6 * 9 = 54\n6 * 10 = 60\n6 * 11 = 66\n6 * 12 = 72\n8 * 7 = 56\n8 * 9 = 72\n8 * 12 = 96\n",
        "Multi-digit multiplication: 12 * 13 = 156, 14 * 15 = 210, 16 * 17 = 272, 18 * 19 = 342, 21 * 22 = 462, 25 * 24 = 600, 32 * 15 = 480, 45 * 12 = 540, 125 * 8 = 1000.\n",
        "Greatest common divisor and least common multiple: gcd(12, 18) = 6 and lcm(12, 18) = 36. gcd(24, 36) = 12 and lcm(24, 36) = 72. gcd(35, 49) = 7 and lcm(35, 49) = 245. gcd(17, 29) = 1.\n",
        "Quadratic roots: x^2 - 5x + 6 = (x - 2)(x - 3) = 0 gives x = 2 or x = 3. x^2 - 9 = (x - 3)(x + 3) = 0 gives x = 3 or x = -3. x^2 + 6x + 9 = (x + 3)^2 = 0 gives x = -3.\n",
        "Systems of equations: If x + y = 14 and x - y = 4, adding gives 2x = 18 so x = 9 and y = 5. If 2a + b = 13 and a + b = 8, subtracting gives a = 5 and b = 3.\n",
        "Modular arithmetic: 17 mod 5 = 2, 23 mod 5 = 3, (17 + 23) mod 5 = 40 mod 5 = 0. 2^1 mod 7 = 2, 2^2 mod 7 = 4, 2^3 mod 7 = 1, 2^4 mod 7 = 2, 2^5 mod 7 = 4, 2^6 mod 7 = 1.\n",
        "Geometric series: 1 + 2 + 4 + 8 + 16 + 32 = 63 = 2^6 - 1. 1 + 3 + 9 + 27 + 81 = 121 = (3^5 - 1) / 2. 1/2 + 1/4 + 1/8 + 1/16 = 15/16 = 0.9375.\n",
        "Circle and sphere measurements: A circle of radius 5 has diameter 10, circumference 10*pi (~31.416), and area 25*pi (~78.540). A circle of radius 10 has area 100*pi (~314.159).\n",
        "Angles and triangles: The interior angles of any triangle sum to 180 degrees. An equilateral triangle has three 60-degree angles. A square has four 90-degree angles summing to 360 degrees. A regular hexagon has six 120-degree angles.\n",
        "Probability examples: Rolling one fair six-sided die gives P(even) = 3/6 = 1/2 and P(greater than 4) = 2/6 = 1/3. Rolling two dice gives 36 outcomes; P(sum = 7) = 6/36 = 1/6 and P(sum = 12) = 1/36.\n",
        "Combinatorics: Choosing 2 items from 5 gives C(5, 2) = 10 pairs. Permuting 4 distinct letters gives 4! = 24 arrangements. A binary string of length 8 has 2^8 = 256 possible states.\n",
        "Rates and distance: Traveling at 60 km/h for 2.5 hours covers 60 * 2.5 = 150 km. Covering 210 km in 3 hours requires an average speed of 210 / 3 = 70 km/h. At 5 meters per second, 100 meters takes 20 seconds.\n",
        "Compound interest: Investing 1000 at 10% annual growth yields 1100 after 1 year, 1210 after 2 years, 1331 after 3 years, and 1464.10 after 4 years. Doubling at 7% takes roughly 72 / 7 = 10.3 years.\n",
        "Signed arithmetic: (-7) + 12 = 5, (-7) + (-12) = -19, 8 - (-5) = 13, (-4) * 6 = -24, (-4) * (-6) = 24, (-48) / 8 = -6, (-48) / (-6) = 8, | -17 | = 17.\n",
        "Decimal arithmetic: 0.75 + 1.45 = 2.20, 3.60 - 1.85 = 1.75, 2.5 * 0.4 = 1.0, 1.25 * 0.8 = 1.0, 4.5 / 1.5 = 3.0, 0.12 * 100 = 12, 34.5 / 10 = 3.45.\n",
        "Matrix determinants: For [[2, 1], [3, 4]], det = 2*4 - 1*3 = 8 - 3 = 5. For [[5, 2], [7, 3]], det = 5*3 - 2*7 = 15 - 14 = 1. The identity [[1, 0], [0, 1]] has trace 2 and determinant 1.\n",
        "Vectors and dot products: For u = (3, 4) and v = (4, -3), ||u|| = 5, ||v|| = 5, and u . v = 3*4 + 4*(-3) = 0, so u and v are orthogonal. For a = (1, 2, 2), ||a|| = sqrt(1 + 4 + 4) = 3.\n",
        "Calendar arithmetic: January has 31 days, February has 28 (or 29 in leap years like 2020, 2024, 2028), April, June, September, and November have 30 days. A common year has 365 days = 52 weeks + 1 day.\n",
    ],
    "structured": [
        '{"user": {"id": 42, "name": "Alice", "roles": ["admin", "editor"], "active": true}, "meta": {"version": 3, "tags": ["a", "b", "c"], "region": "us-east"}}\n',
        '{"items": [{"sku": "A1", "qty": 2, "price": 9.5}, {"sku": "B2", "qty": 5, "price": 4.0}, {"sku": "C3", "qty": 1, "price": 15.25}], "subtotal": 54.25, "currency": "USD"}\n',
        "<html><head><title>Demo</title><meta charset=\"utf-8\"></head><body><div class=\"main\"><h1>Hello</h1><p>Welcome to the dashboard.</p><a href=\"/docs\">Docs</a></div></body></html>\n",
        "<config><database><host>localhost</host><port>5432</port><pool>16</pool></database><cache><enabled>true</enabled><ttl>60</ttl><max_mb>256</max_mb></cache></config>\n",
        "# Release Guide\n\n## Steps\n\n1. Install dependencies\n2. Run unit tests\n3. Tag release version\n4. Deploy build artifact\n\n```python\nprint(\"ok\")\n```\n",
        "| Name | Score | Rank | Pass |\n| --- | --- | --- | --- |\n| Ada | 98 | 1 | yes |\n| Bob | 84 | 2 | yes |\n| Clara | 79 | 3 | yes |\n| Eve | 61 | 4 | no |\n",
        "name,age,city,role,active\nalice,31,boston,engineer,true\nbob,28,seattle,designer,true\nclara,35,austin,manager,true\ndave,41,denver,analyst,false\n",
        "[server]\nhost = 127.0.0.1\nport = 8080\nworkers = 4\ntimeout = 30\n\n[logging]\nlevel = info\nformat = json\noutput = stdout\n",
        "((a + b) * (c - (d / e))) + [1, [2, [3, [4, 5]]], 6] + {k1: (v1 + 1), k2: (v2 * 2)}\n",
        '{"tree": {"val": 1, "left": {"val": 2, "left": {"val": 4, "left": null, "right": null}, "right": null}, "right": {"val": 3, "left": null, "right": {"val": 5, "left": null, "right": null}}}}\n',
        "<ul><li>First item<ul><li>Nested A</li><li>Nested B<ul><li>Deep B1</li></ul></li></ul></li><li>Second item</li><li>Third item</li></ul>\n",
        "Quote test: \"alpha\" said 'beta' inside (parentheses [and brackets {and braces}]) then closed cleanly without dangling delimiters.\n",
        "```json\n{\"status\": \"ok\", \"count\": 3, \"values\": [10, 20, 30], \"next\": null}\n```\nStatus verified.\n",
        "- Section A\n  - Item A1\n    - Detail A1a\n    - Detail A1b\n  - Item A2\n- Section B\n  - Item B1\n    - Detail B1a\n  - Item B2\n",
        "SELECT u.id, u.name, COUNT(o.id) AS orders, SUM(o.total) AS spend FROM users u LEFT JOIN orders o ON o.user_id = u.id WHERE u.active = 1 GROUP BY u.id, u.name ORDER BY spend DESC LIMIT 10;\n",
        "BEGIN TRANSACTION;\nINSERT INTO ledger (acct, delta, memo) VALUES ('cash', 100, 'deposit');\nUPDATE accounts SET balance = balance + 100 WHERE id = 'cash';\nCOMMIT;\n",
        "service:\n  name: billing-api\n  replicas: 3\n  ports:\n    - 8080\n    - 8443\n  env:\n    LOG_LEVEL: warn\n    RETRY_MAX: 5\n",
        "HTTP/1.1 200 OK\nContent-Type: application/json; charset=utf-8\nCache-Control: max-age=300, public\nETag: \"v4-9a81f2\"\nContent-Length: 148\n\n{\"ok\":true,\"uptime\":86412}\n",
        "2026-04-12T08:14:02Z INFO  http.server method=GET path=/api/v2/items status=200 latency_ms=14.2\n2026-04-12T08:14:03Z WARN  db.pool wait_ms=82.5 active=15 idle=1\n2026-04-12T08:14:04Z ERROR worker.job id=9918 err=\"timeout\"\n",
        "[package]\nname = \"metric-core\"\nversion = \"0.4.2\"\nedition = \"2024\"\n\n[dependencies]\nserde = { version = \"1.0\", features = [\"derive\"] }\ntokio = { version = \"1.38\", features = [\"rt-multi-thread\"] }\n",
        "--- a/src/config.py\n+++ b/src/config.py\n@@ -12,4 +12,5 @@\n DEFAULT_HOST = \"127.0.0.1\"\n-DEFAULT_PORT = 8000\n+DEFAULT_PORT = 8080\n+DEFAULT_WORKERS = 4\n MAX_RETRIES = 3\n",
        "@article{shannon1948,\n  author  = {Claude E. Shannon},\n  title   = {A Mathematical Theory of Communication},\n  journal = {Bell System Technical Journal},\n  year    = {1948},\n  volume  = {27},\n  pages   = {379--423}\n}\n",
        "<table><thead><tr><th>Metric</th><th>Baseline</th><th>Candidate</th><th>Delta</th></tr></thead><tbody><tr><td>Latency</td><td>14.2ms</td><td>11.8ms</td><td>-16.9%</td></tr><tr><td>Memory</td><td>512MB</td><td>384MB</td><td>-25.0%</td></tr></tbody></table>\n",
        "https://api.example.org:8443/v2/projects/alpha-7/runs?limit=50&offset=100&sort=created_desc#summary\n/var/log/services/worker-03/2026/04/events.jsonl.gz\n",
        "From: ops@example.org\nTo: team@example.org\nDate: Mon, 12 Apr 2026 09:00:00 +0000\nSubject: [Status] Nightly backup completed\n\nAll 14 shards verified with checksums matching.\n",
        '{"event": "checkout", "ts": 1744444800, "cart": [{"id": "bk-10", "n": 1}, {"id": "pn-04", "n": 3}], "flags": {"express": true, "gift": false}}\n',
        "CREATE TABLE metrics (\n  id INTEGER PRIMARY KEY,\n  name TEXT NOT NULL,\n  value REAL NOT NULL,\n  recorded_at TEXT DEFAULT CURRENT_TIMESTAMP\n);\nCREATE INDEX idx_metrics_name ON metrics(name);\n",
        "> [!NOTE]\n> Always run `pytest -q` before tagging a release.\n>\n> - Check lockfiles\n> - Verify changelog entries\n> - Confirm version bump\n",
        "id\tregion\tstatus\tlatency_ms\n101\tus-west\tok\t12.4\n102\teu-central\tok\t19.1\n103\tap-east\tdegraded\t88.7\n104\tus-east\tok\t9.8\n",
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<feed><title>Updates</title><entry><id>e-1</id><title>Launch</title><updated>2026-04-01</updated></entry><entry><id>e-2</id><title>Patch</title><updated>2026-04-05</updated></entry></feed>\n",
        "Makefile:\n.PHONY: all test clean\nall: build test\nbuild:\n\tpython3 -m build\ntest:\n\tpytest -q tests/\nclean:\n\trm -rf dist/ build/\n",
        '{"errors": [{"code": "E_VALIDATION", "field": "email", "message": "invalid format"}, {"code": "E_RANGE", "field": "port", "message": "must be between 1 and 65535"}]}\n',
        "env.local:\nDATABASE_URL=postgres://app:secret@db.internal:5432/prod\nREDIS_URL=redis://cache.internal:6379/0\nFEATURE_FLAGS=dark_mode,fast_search,export_v2\nLOG_FORMAT=structured\n",
        "graph LR\n  A[Ingest] --> B{Validate}\n  B -->|ok| C[Transform]\n  B -->|err| D[DeadLetter]\n  C --> E[(Warehouse)]\n",
        '{"pagination": {"page": 2, "per_page": 25, "total_pages": 8, "total_items": 194}, "data": [{"id": "item_26", "score": 0.912, "verified": true}, {"id": "item_27", "score": 0.884, "verified": false}]}\n',
        "<svg width=\"120\" height=\"80\" viewBox=\"0 0 120 80\"><rect x=\"4\" y=\"4\" width=\"112\" height=\"72\" rx=\"6\" fill=\"#f4f4f4\"/><circle cx=\"60\" cy=\"40\" r=\"20\" fill=\"#2a6df4\"/></svg>\n",
        "apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: search-indexer\n  namespace: prod\nspec:\n  replicas: 4\n  template:\n    spec:\n      containers:\n        - name: worker\n          image: registry.internal/indexer:2.14.0\n",
        "POST /v1/embeddings HTTP/1.1\nHost: api.example.com\nAuthorization: Bearer tok_live_918273\nContent-Type: application/json\n\n{\"model\": \"embed-v3\", \"input\": [\"alpha\", \"beta\", \"gamma\"]}\n",
        "UPDATE inventory SET reserved = reserved + 3, updated_at = NOW() WHERE sku = 'SKU-9021' AND available >= 3 RETURNING sku, available, reserved;\n",
        "[tool.pytest.ini_options]\nminversion = \"8.0\"\naddopts = \"-ra -q --strict-markers\"\ntestpaths = [\"tests\", \"integration\"]\nmarkers = [\"slow: marks slow integration tests\", \"gpu: requires CUDA or MPS\"]\n",
        "## Changelog\n\n### v1.8.0 (2026-03-14)\n- **Added**: streaming checkpoint export (`--format npz`)\n- **Fixed**: empty-mask division in tail metric\n- **Changed**: default chunk size from `128` to `256`\n",
        "timestamp,service,host,cpu_pct,mem_mb,p99_ms\n2026-04-12T10:00:00Z,api,web-01,42.3,1820,18.4\n2026-04-12T10:01:00Z,api,web-02,38.9,1765,16.1\n2026-04-12T10:02:00Z,worker,wrk-01,71.4,3120,54.8\n",
        "BEGIN:VCALENDAR\nVERSION:2.0\nBEGIN:VEVENT\nDTSTART:20260415T140000Z\nDTEND:20260415T150000Z\nSUMMARY:Architecture Review\nLOCATION:Room 4B\nEND:VEVENT\nEND:VCALENDAR\n",
        "{\"type\": \"object\", \"required\": [\"id\", \"email\"], \"properties\": {\"id\": {\"type\": \"integer\", \"minimum\": 1}, \"email\": {\"type\": \"string\", \"format\": \"email\"}, \"tags\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}}}}\n",
        "sequenceDiagram\n  Client->>Gateway: POST /jobs\n  Gateway->>Queue: enqueue(job_id)\n  Worker->>Queue: poll()\n  Worker-->>Store: write_result(job_id, ok)\n  Gateway-->>Client: 202 Accepted\n",
        "127.0.0.1 - frank [12/Apr/2026:10:15:32 +0000] \"GET /assets/app.bundle.js HTTP/2.0\" 200 48219 \"https://example.org/\" \"Mozilla/5.0\"\n127.0.0.1 - - [12/Apr/2026:10:15:33 +0000] \"GET /favicon.ico HTTP/2.0\" 304 0 \"-\" \"Mozilla/5.0\"\n",
        "FROM python:3.13-slim\nWORKDIR /app\nCOPY pyproject.toml uv.lock ./\nRUN pip install --no-cache-dir uv && uv sync --frozen --no-dev\nCOPY src/ ./src/\nENTRYPOINT [\"python\", \"-m\", \"app.server\", \"--port\", \"8080\"]\n",
        "<form action=\"/submit\" method=\"post\"><label for=\"email\">Email</label><input id=\"email\" name=\"email\" type=\"email\" required/><select name=\"plan\"><option value=\"free\">Free</option><option value=\"pro\" selected>Pro</option></select><button type=\"submit\">Save</button></form>\n",
        "WITH ranked AS (\n  SELECT dept, employee, salary, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC) AS rn\n  FROM payroll\n)\nSELECT dept, employee, salary FROM ranked WHERE rn <= 3;\n",
        "[alias]\n  st = status -sb\n  lg = log --oneline --graph --decorate -n 20\n  co = checkout\n  br = branch --sort=-committerdate\n[core]\n  autocrlf = false\n  editor = vim\n",
        "{\"metrics\": {\"loss\": 0.1428, \"acc\": 0.964, \"kl\": 0.0081}, \"hyperparams\": {\"lr\": 3e-4, \"batch\": 256, \"warmup\": 1000}, \"tags\": [\"baseline\", \"v4\", \"causal\"]}\n",
        "root/\n├── README.md\n├── pyproject.toml\n├── src/\n│   ├── core/\n│   │   ├── parser.py\n│   │   └── eval.py\n│   └── cli.py\n└── tests/\n    └── test_parser.py\n",
        "0 2 * * 1-5 /usr/local/bin/backup.sh --target s3://archive-prod/daily >> /var/log/backup.log 2>&1\n*/15 * * * * /usr/local/bin/healthcheck.sh --timeout 5 --notify ops\n",
        "S-expression AST: (define (area r) (* 3.14159 (* r r))) ; (let* ((x 10) (y (+ x 5))) (if (> y 12) (list x y) (quote none)))\n",
        "key_a: [10, 20, 30]\nkey_b:\n  nested_x: \"hello, world\"\n  nested_y: true\n  nested_z: null\nkey_c:\n  - {name: alpha, weight: 0.4}\n  - {name: beta, weight: 0.6}\n",
        "Content-Disposition: form-data; name=\"upload\"; filename=\"report_2026_04.csv\"\nContent-Type: text/csv\n\nmetric,value,unit\nthroughput,1420.5,tok/s\nmemory,6.4,GB\n",
        "Package: libfastmath-dev\nVersion: 2.3.1-4\nArchitecture: arm64\nDepends: libc6 (>= 2.34), libfastmath2 (= 2.3.1-4)\nDescription: High-precision vector math headers and static libraries\n",
        "{\"graph\": {\"nodes\": [{\"id\": 0, \"label\": \"in\"}, {\"id\": 1, \"label\": \"attn\"}, {\"id\": 2, \"label\": \"mlp\"}, {\"id\": 3, \"label\": \"out\"}], \"edges\": [[0, 1, 0.82], [1, 2, 0.67], [2, 3, 0.91]]}}\n",
        "diff --git a/docs/spec.md b/docs/spec.md\nindex 1a2b3c4..5d6e7f8 100644\n--- a/docs/spec.md\n+++ b/docs/spec.md\n@@ -4,2 +4,3 @@\n - Version: 4.0\n+- Status: stable\n - Encoding: UTF-8\n",
    ],
    "induction": [
        "The capital of Valdoria is Kestrel. Everyone in Valdoria visits Kestrel during the summer festival. Today we traveled across Valdoria to see Kestrel again, because Valdoria and Kestrel are inseparable.\n",
        "Key red maps to 17. Key blue maps to 42. Key green maps to 89. Key amber maps to 53. Lookup red -> 17. Lookup blue -> 42. Lookup green -> 89. Lookup amber -> 53. Repeat: blue -> 42, red -> 17.\n",
        "Dr. Elena Vance discovered the silver comet near Orion. Later, Dr. Elena Vance published her monograph on the silver comet. At the symposium, colleagues honored Dr. Elena Vance for tracking the silver comet.\n",
        "alpha beta gamma delta epsilon zeta eta theta. Again: alpha beta gamma delta epsilon zeta eta theta. Once more: alpha beta gamma delta epsilon zeta eta theta.\n",
        "Box A holds copper. Box B holds quartz. Box C holds amber. Box D holds cobalt. Open Box A: copper. Open Box B: quartz. Open Box C: amber. Open Box D: cobalt. Check Box B: quartz, Box D: cobalt.\n",
        "In 2021, Northbridge built the glass tower beside the harbor. In 2022, Northbridge expanded the glass tower with a library. By 2023, Northbridge lit the glass tower every evening.\n",
        "Item 1: mango. Item 2: cedar. Item 3: topaz. Item 4: linen. Item 5: coral. Recall Item 1: mango. Recall Item 2: cedar. Recall Item 3: topaz. Recall Item 4: linen. Recall Item 5: coral.\n",
        "The quick silver fox jumped over the quiet cedar fence at dawn. Soon the quick silver fox jumped over the quiet cedar fence once again, and by dusk the quick silver fox jumped over the quiet cedar fence a third time.\n",
        "Server oak runs port 7001. Server pine runs port 7002. Server elm runs port 7003. Server birch runs port 7004. Check oak -> 7001, pine -> 7002, elm -> 7003, birch -> 7004.\n",
        "Marcus handed the brass compass to Lin before the storm. Lin kept the brass compass dry inside her coat until Marcus asked for the brass compass back at the ridge.\n",
        "Codeword: cobalt-seven-ridge. Confirm codeword: cobalt-seven-ridge. Backup codeword: saffron-four-valley. Confirm backup codeword: saffron-four-valley. Final check: cobalt-seven-ridge and saffron-four-valley.\n",
        "Player 1 chose knight. Player 2 chose bishop. Player 3 chose rook. Player 4 chose queen. Summary: Player 1 chose knight, Player 2 chose bishop, Player 3 chose rook, Player 4 chose queen.\n",
        "First sequence: 7 4 9 2 8 1 6 3. Repeat sequence: 7 4 9 2 8 1 6 3. Third copy: 7 4 9 2 8 1 6 3. Fourth copy: 7 4 9 2 8 1 6 3.\n",
        "Sensor north reads 21.4. Sensor south reads 18.9. Sensor west reads 24.0. Sensor east reads 19.7. Report: north 21.4, south 18.9, west 24.0, east 19.7.\n",
        "Author Mira Solis wrote The Lantern Atlas in Lisbon. Critics praised Mira Solis for The Lantern Atlas throughout the winter, and readers still recommend Mira Solis and The Lantern Atlas.\n",
        "Token foo binds to bar. Token baz binds to qux. Token nix binds to lux. Evaluate foo -> bar. Evaluate baz -> qux. Evaluate nix -> lux. Repeat: foo -> bar, baz -> qux, nix -> lux.\n",
        "Station Harbormouth departs at 06:15. Station Cliffside departs at 06:42. Station Millbrook departs at 07:10. Timetable check: Harbormouth 06:15, Cliffside 06:42, Millbrook 07:10.\n",
        "Chef Mateo prepares saffron risotto. Chef Priya prepares cardamom tart. Chef Hannah prepares fennel soup. Tonight Chef Mateo prepares saffron risotto, Chef Priya prepares cardamom tart, and Chef Hannah prepares fennel soup.\n",
        "Folder alpha contains invoices. Folder beta contains blueprints. Folder gamma contains receipts. Folder delta contains contracts. Open alpha -> invoices, beta -> blueprints, gamma -> receipts, delta -> contracts.\n",
        "Captain Orin sailed the Starlight Heron across the northern strait. Every sailor admired Captain Orin and the Starlight Heron. When winter arrived, Captain Orin moored the Starlight Heron safely.\n",
        "Rule 1: cat -> feline. Rule 2: dog -> canine. Rule 3: owl -> avian. Rule 4: carp -> piscine. Apply: cat -> feline, dog -> canine, owl -> avian, carp -> piscine.\n",
        "Flight ZK-402 lands at Gate 12. Flight LM-118 lands at Gate 7. Flight QR-805 lands at Gate 19. Board update: ZK-402 Gate 12, LM-118 Gate 7, QR-805 Gate 19.\n",
        "In the workshop, Clara repaired the wooden loom. Clara oiled the gears of the wooden loom and tested the shuttle on the wooden loom until the wooden loom ran smoothly.\n",
        "Alias @dev points to 10.0.1.4. Alias @staging points to 10.0.2.9. Alias @prod points to 10.0.3.15. Resolve @dev -> 10.0.1.4, @staging -> 10.0.2.9, @prod -> 10.0.3.15.\n",
        "Exhibit A is the obsidian vase. Exhibit B is the gilded astrolabe. Exhibit C is the woven tapestry. Catalog check: Exhibit A obsidian vase, Exhibit B gilded astrolabe, Exhibit C woven tapestry.\n",
        "Pattern: red-circle, blue-square, green-triangle, yellow-star. Repeat pattern: red-circle, blue-square, green-triangle, yellow-star. Verify: red-circle, blue-square, green-triangle, yellow-star.\n",
        "Professor Tobias Lindqvist lectures on acoustic waveguides. Students enjoy Professor Tobias Lindqvist because Professor Tobias Lindqvist explains acoustic waveguides with live brass pipes.\n",
        "Account 4401 belongs to Juniper Labs. Account 4402 belongs to Alder Press. Account 4403 belongs to Willow Studio. Verify: 4401 -> Juniper Labs, 4402 -> Alder Press, 4403 -> Willow Studio.\n",
        "Recipe step one: toast the cumin seeds. Recipe step two: dice the roasted peppers. Recipe step three: fold in the yogurt. Recap: step one toast the cumin seeds, step two dice the roasted peppers, step three fold in the yogurt.\n",
        "Island Verbena exports sea salt. Island Mirella exports olive oil. Island Cinder exports volcanic glass. Trade ledger: Verbena -> sea salt, Mirella -> olive oil, Cinder -> volcanic glass.\n",
        "Variable width = 1280. Variable height = 720. Variable depth = 24. Variable rate = 60. Print summary: width = 1280, height = 720, depth = 24, rate = 60.\n",
        "The watchmaker Julian Kestrel built a brass barometer for the observatory. Years later, historians found Julian Kestrel's signature engraved inside the brass barometer at the observatory.\n",
        "Queue 1 handles thumbnails. Queue 2 handles transcripts. Queue 3 handles embeddings. Queue 4 handles notifications. Routing table: Queue 1 -> thumbnails, Queue 2 -> transcripts, Queue 3 -> embeddings, Queue 4 -> notifications.\n",
        "Phrase: quiet lanterns flicker over stone bridges. Echo: quiet lanterns flicker over stone bridges. Mirror: quiet lanterns flicker over stone bridges.\n",
        "Archivist Soren Halvorsen cataloged the emerald folio in Bergen. Years later, researchers cited Soren Halvorsen and the emerald folio in Bergen whenever they studied northern manuscripts.\n",
        "Color cyan pairs with 104. Color magenta pairs with 208. Color ochre pairs with 312. Color indigo pairs with 416. Query cyan -> 104, magenta -> 208, ochre -> 312, indigo -> 416.\n",
        "Dock 1 unloads timber. Dock 2 unloads granite. Dock 3 unloads wheat. Dock 4 unloads copper wire. Manifest check: Dock 1 timber, Dock 2 granite, Dock 3 wheat, Dock 4 copper wire.\n",
        "Botanist Nadia Okafor mapped the alpine orchid along Mount Cairn. Every spring, Nadia Okafor returns to Mount Cairn to measure the alpine orchid and photograph the alpine orchid.\n",
        "Code A1 -> Orion. Code B2 -> Lyra. Code C3 -> Cygnus. Code D4 -> Draco. Decode: A1 Orion, B2 Lyra, C3 Cygnus, D4 Draco. Repeat: C3 -> Cygnus, A1 -> Orion, D4 -> Draco.\n",
        "The twin brass bells of Old Belfry ring at noon. Visitors gather below Old Belfry to hear the twin brass bells, and postcards of Old Belfry always show the twin brass bells.\n",
        "Slot 0 holds delta. Slot 1 holds sigma. Slot 2 holds omega. Slot 3 holds kappa. Read Slot 0: delta. Read Slot 1: sigma. Read Slot 2: omega. Read Slot 3: kappa.\n",
        "Engineer Tessa Morales tuned the resonant cavity in Lab 9. After lunch, Tessa Morales rechecked the resonant cavity in Lab 9 and logged the final voltage of the resonant cavity.\n",
        "Train Red-7 stops at Meadowbrook. Train Blue-3 stops at Ironforge. Train Gold-9 stops at Saltmarsh. Schedule: Red-7 -> Meadowbrook, Blue-3 -> Ironforge, Gold-9 -> Saltmarsh.\n",
        "Mapping: north -> 0, east -> 90, south -> 180, west -> 270. Compass lookup: east is 90, west is 270, north is 0, south is 180. Verify: north 0, east 90, south 180, west 270.\n",
        "Musician Leo Tanaka composed Prelude for Glass Marimba in Kyoto. Audiences requested Prelude for Glass Marimba at every tour stop, applauding Leo Tanaka for Prelude for Glass Marimba.\n",
        "Cabinet K holds resistors. Cabinet L holds capacitors. Cabinet M holds inductors. Cabinet N holds diodes. Parts bin: Cabinet K resistors, Cabinet L capacitors, Cabinet M inductors, Cabinet N diodes.\n",
        "Sequence: willow, alder, aspen, spruce, cedar, larch. Copy: willow, alder, aspen, spruce, cedar, larch. Check again: willow, alder, aspen, spruce, cedar, larch.\n",
        "Channel 1 broadcasts weather. Channel 2 broadcasts jazz. Channel 3 broadcasts shipping alerts. Channel 4 broadcasts chess commentary. Tuner preset: 1 weather, 2 jazz, 3 shipping alerts, 4 chess commentary.\n",
        "Historian Amara Mensah restored the bronze astrolabe from Timbuktu. Museums borrowed the bronze astrolabe from Amara Mensah so students could inspect the bronze astrolabe up close.\n",
        "Tag [v1] uses sha-91a. Tag [v2] uses sha-42b. Tag [v3] uses sha-77c. Tag [v4] uses sha-05d. Release map: [v1] -> sha-91a, [v2] -> sha-42b, [v3] -> sha-77c, [v4] -> sha-05d.\n",
    ],
    "multilingual": [
        "Bonjour tout le monde. Aujourd'hui il fait très beau à Paris et nous marchons près de la rivière avec nos amis avant d'acheter du pain chaud à la boulangerie du coin.\n",
        "Les étudiants lisent des livres anciens dans la grande bibliothèque pendant que la pluie tombe doucement sur les fenêtres et que les lampes s'allument une à une.\n",
        "Hola a todos. Hoy hace mucho sol en Madrid y caminamos por el parque central después de desayunar juntos con café recién hecho y tostadas de aceite de oliva.\n",
        "Los niños juegan en la plaza mientras sus padres conversan sobre los libros nuevos, la música clásica y los viajes planeados para el próximo verano.\n",
        "Guten Tag zusammen. Heute scheint die Sonne über Berlin und wir trinken Kaffee in einem kleinen Café am Fluss, während die Boote langsam vorbeifahren.\n",
        "Die Musiker spielen ein altes Lied im ruhigen Garten, während die Gäste aufmerksam zuhören und den warmen Sommerabend gemeinsam genießen.\n",
        "Buongiorno a tutti. Oggi il cielo è azzurro sopra Firenze e visitiamo il museo antico prima di pranzo, poi attraversiamo il ponte vecchio a piedi.\n",
        "Gli amici preparano una cena semplice con pane fresco, olio d'oliva, pomodori maturi, aglio e basilico verde raccolto dal balcone.\n",
        "Olá a todos. Hoje o vento sopra suave em Lisboa e caminhamos pelas ruas antigas perto do mar, ouvindo o som dos elétricos subindo a colina.\n",
        "Os viajantes escrevem cartas longas sobre as montanhas nevadas, os rios tranquilos e as cidades históricas que descobriram ao longo da estrada.\n",
        "Hello everyone. Today the weather is bright and clear, so we walked along the river path and talked about our plans for the autumn workshop.\n",
        "The students read books in the quiet library while the rain tapped softly against the tall glass windows overlooking the courtyard.\n",
        "Je pense que cette solution est simple, claire et rapide pour tous les utilisateurs du système, même lorsque le volume de données augmente fortement.\n",
        "Creo que esta solución es sencilla, clara y rápida para todas las personas que trabajan en el proyecto, sin necesidad de cambiar la arquitectura actual.\n",
        "Ich glaube, dass diese Lösung einfach, klar und schnell für alle Menschen im gesamten Team ist, besonders bei großen und komplexen Aufgaben.\n",
        "Penso che questa soluzione sia semplice, chiara e veloce per tutti coloro che usano il programma ogni giorno in ufficio o da casa.\n",
        "Goedemorgen allemaal. Vandaag fietsen wij langs de grachten in Utrecht en stoppen onderweg bij een kleine markt voor verse appels en kaas.\n",
        "De bibliotheek blijft tot negen uur open zodat studenten rustig kunnen studeren en samen aan hun onderzoeksproject kunnen werken.\n",
        "Dzień dobry wszystkim. Dzisiaj pogoda w Krakowie jest słoneczna, więc idziemy na długi spacer po starym mieście i zatrzymujemy się na herbatę.\n",
        "W małej księgarni na rogu można znaleźć stare mapy, powieści historyczne oraz zbiory wierszy z różnych zakątków Europy.\n",
        "God morgon allihopa. I dag blåser en mild vind över vattnet i Stockholm och vi tar färjan ut till en lugn ö med röda trähus.\n",
        "På hösten blir kvällarna mörkare, så många tänder ljus vid fönstret och läser en bra bok med en varm kopp kaffe.\n",
        "Merhaba arkadaşlar. Bugün İstanbul'da hava çok güzel, bu yüzden boğaz kenarında yürüyüş yapıp çay içiyoruz ve martıları izliyoruz.\n",
        "Küçük kütüphanede eski haritalar, bilim kitapları ve farklı dillerden çevrilmiş öyküler düzenli raflarda duruyor.\n",
        "En hiver, les montagnes se couvrent de neige fraîche et les villages alpins retrouvent un silence paisible dès que la nuit tombe sur la vallée.\n",
        "En primavera, los jardines de Sevilla se llenan del aroma de azahar y las fuentes suenan con fuerza en cada patio interior.\n",
        "Am Wochenende fahren viele Familien mit dem Zug in die Berge, um auf gut markierten Wegen zu wandern und klare Luft zu atmen.\n",
        "Nel pomeriggio il treno regionale attraversa le colline verdi tra Bologna e Parma, fermandosi in piccoli paesi circondati da campi coltivati.\n",
        "No fim da tarde, os pescadores regressam ao porto pequeno com redes cheias e conversam junto ao cais enquanto o sol desce no horizonte.\n",
        "Parallel gloss: English 'water', French 'eau', Spanish 'agua', German 'Wasser', Italian 'acqua', Portuguese 'água', Dutch 'water', Polish 'woda', Swedish 'vatten'.\n",
        "Parallel gloss: English 'library', French 'bibliothèque', Spanish 'biblioteca', German 'Bibliothek', Italian 'biblioteca', Portuguese 'biblioteca', Dutch 'bibliotheek'.\n",
        "Cuando termina la lluvia, las calles empedradas reflejan las luces amarillas de las farolas y el aire huele a tierra mojada y pinos.\n",
        "Lorsque le concert s'achève, le public applaudit longuement les musiciens qui saluent ensemble avant de quitter la scène en souriant.\n",
        "Wenn der Herbst beginnt, färben sich die Blätter im Park golden und rot, und die Kinder sammeln Kastanien entlang der schmalen Wege.\n",
        "Chaque matin, le boulanger prépare des croissants dorés et des baguettes croustillantes pendant que le quartier s'éveille doucement sous la lumière pâle de l'aube.\n",
        "Nous avons visité un petit village au bord de la mer où les bateaux de pêche colorés se balancent calmement près du quai en pierre.\n",
        "En la librería del barrio antiguo descubrimos ediciones ilustradas, cuadernos cosidos a mano y mapas detallados de las costas del Mediterráneo.\n",
        "Por la mañana tomamos el tren hacia Granada para recorrer los jardines tranquilos, escuchar el sonido del agua y contemplar la sierra nevada.\n",
        "In der kleinen Werkstatt am Stadtrand repariert der Uhrmacher seit vierzig Jahren mechanische Taschenuhren mit großer Geduld und feinem Werkzeug.\n",
        "Nach dem langen Spaziergang durch den verschneiten Wald wärmen wir uns am Kamin auf und trinken heißen Tee mit Honig und Zitrone.\n",
        "Nel mercato rionale del sabato mattina i banchi traboccano di arance siciliane, carciofi freschi, formaggi stagionati e fiori di stagione.\n",
        "Durante il viaggio in treno lungo la costa ligure abbiamo visto piccoli borghi colorati affacciati sul mare azzurro tra ulivi e limoni.\n",
        "Na praça principal de Coimbra os estudantes reúnem-se ao fim do dia para tocar guitarra, conversar sobre livros e celebrar o fim dos exames.\n",
        "O comboio atravessa o vale do Douro entre vinhas em socalcos, pontes de pedra antiga e pequenas estações rodeadas de árvores frondosas.\n",
        "In het voorjaar bloeien de tulpenvelden in felle kleuren en rijden veel bezoekers met de fiets over de rustige landwegen langs de molens.\n",
        "Tijdens de vergadering bespraken de ingenieurs het nieuwe ontwerp voor het fietspad, met extra verlichting en duidelijke borden bij elke kruising.\n",
        "Wieczorem w Gdańsku spacerujemy wzdłuż Motławy, podziwiamy oświetlone kamienice i słuchamy cichego szumu wody przy starym żurawiu.\n",
        "Na targu owocowym kupiliśmy świeże truskawki, czereśnie, miód lipowy oraz chrupiący chleb na zakwasie prosto z lokalnej piekarni.\n",
        "Under sommaren seglar många familjer ut i skärgården för att bada från varma klippor, grilla vid stranden och njuta av de ljusa nätterna.\n",
        "På det lilla museet vid hamnen visas gamla sjökort, kompasser av mässing och fotografier från stadens tidiga historia vid kusten.\n",
        "Sabah erken saatte vapurla karşıya geçerken sıcak simit aldık, denizin üzerindeki hafif sisi izledik ve günün planlarını konuştuk.\n",
        "Anadolu'nun küçük kasabalarında taş evler, gölgeli avlular ve asırlık çınar ağaçları yaz sıcağında insanlara huzurlu bir serinlik sunar.\n",
        "In the quiet observatory on the hill, astronomers calibrate the spectrograph before twilight fades and the first bright stars appear overhead.\n",
        "At the Saturday farmers market, growers arrange crates of crisp apples, heirloom carrots, fresh herbs, and jars of wildflower honey on wooden tables.\n",
        "Parallel gloss: English 'bridge', French 'pont', Spanish 'puente', German 'Brücke', Italian 'ponte', Portuguese 'ponte', Dutch 'brug', Polish 'most', Swedish 'bro', Turkish 'köprü'.\n",
        "Parallel gloss: English 'mountain', French 'montagne', Spanish 'montaña', German 'Berg', Italian 'montagna', Portuguese 'montanha', Dutch 'berg', Polish 'góra', Swedish 'berg', Turkish 'dağ'.\n",
        "Parallel gloss: English 'book', French 'livre', Spanish 'libro', German 'Buch', Italian 'libro', Portuguese 'livro', Dutch 'boek', Polish 'książka', Swedish 'bok', Turkish 'kitap'.\n",
        "Le vent d'automne fait tourner les feuilles sèches dans la cour tandis que l'horloge du clocher sonne lentement cinq heures de l'après-midi.\n",
        "El arquitecto presentó los planos del nuevo centro cultural, destacando la luz natural, los patios abiertos y los materiales locales reciclados.\n",
        "Die Forscher vergleichen Messwerte aus drei verschiedenen Jahren, um langfristige Veränderungen im Wasserstand der alpinen Seen genau zu dokumentieren.\n",
        "La biblioteca civica organizza ogni giovedì sera incontri aperti al pubblico dedicati alla storia locale, alla fotografia e alla divulgazione scientifica.\n",
        "O museu marítimo expõe modelos detalhados de caravelas, instrumentos de navegação antigos e diários de bordo preservados com cuidado.\n",
        "Det nya tåget förbinder de två städerna på under två timmar, vilket gör det mycket enklare för pendlare att resa miljövänligt varje dag.\n",
        "De bakkerij op het plein gebruikt biologisch meel van een nabijgelegen molen en bakt elke ochtend tien verschillende soorten vers brood.\n",
    ],
    "syntax": [
        "Wait — did she really say, \"We'll leave at dawn, rain or shine,\" or was that someone else? Everyone paused, looked around the room, and laughed.\n",
        "Dr. O'Connor's report (published in late 2024; see Appendix B, pp. 14-19) noted three flaws: missing labels, stale caches, and unescaped quotes.\n",
        "It's easy to confuse \"it's\" (it is) with \"its\" (belonging to it); likewise, \"they're\", \"their\", and \"there\" trip up even careful editors.\n",
        "First, rinse the rice; second, simmer it gently for eighteen minutes; third, let it steam off the heat — don't lift the lid too early!\n",
        "\"I wouldn't've believed it,\" muttered Sam, \"if I hadn't seen the readout myself.\" Maya nodded, checking her notes: \"Neither would I.\"\n",
        "The committee reviewed proposals from Boston, Massachusetts; Austin, Texas; Portland, Oregon; and Madison, Wisconsin, before voting unanimously.\n",
        "Although the storm arrived ahead of schedule, the ferry's crew — calm, experienced, and well-prepared — docked safely without a single scratch.\n",
        "Please bring the following items: (1) a notebook, (2) two sharpened pencils, (3) a ruler, and (4) your signed permission slip.\n",
        "Who left the porch light on? Nobody answered. The house was silent except for the radiator's soft clank, clank, clank in the hallway.\n",
        "NASA, UNESCO, and the U.S.A. track global datasets; e.g., sea-surface temperatures, glacial retreat, and atmospheric CO2 (measured in ppm).\n",
        "Whenever you edit a quote inside another quote, use single marks: \"The manual says, 'Press Reset only after saving,'\" reminded the technician.\n",
        "My sisters' bicycles (all three of them!) were parked beside my brother's workbench, blocking the garage's side door completely.\n",
        "Short sentences create rhythm. Longer sentences, packed with subordinate clauses and appositives — especially when they circle back to an opening image — build momentum.\n",
        "Wait... is that true? Really?! I can't believe we've been overlooking such an obvious typo all week! Let's fix it right away.\n",
        "In formal prose, avoid comma splices; use a semicolon, a period, or a coordinating conjunction (for, and, nor, but, or, yet, so) instead.\n",
        "The actor — whose debut film, *Glass Harbor*, won two prizes — declined to comment, saying only, \"Read the script; it speaks for itself.\"\n",
        "Check every edge case: empty strings (\"\"), single-character inputs ('x'), negative zero (-0.0), and trailing punctuation like \"done.\"\n",
        "Because she'd already finished her shift, Hannah didn't mind staying ten extra minutes; however, she wouldn't miss the 6:15 p.m. train.\n",
        "Capitalization rules matter: \"We visited the Grand Canyon in northern Arizona, then drove west toward the Pacific Ocean in late October.\"\n",
        "Neither the violinists nor the cellist had seen the revised score — yet somehow, bar after bar, they stayed locked in tempo.\n",
        "Here's the catch: if you don't close a parenthetical remark (like this one, which contains an embedded aside [yes, really!]), readers lose track.\n",
        "\"Stop!\" yelled the crossing guard. The cyclist braked hard, skidded slightly on the wet leaves, and waved sheepishly: \"Sorry about that!\"\n",
        "Compare the two meanings: \"Let's eat, Grandma!\" invites dinner, while \"Let's eat Grandma!\" omits a crucial vocative comma.\n",
        "Mr. and Mrs. Alvarez live at 42 Elm St., Apt. 3B; their mail occasionally gets misrouted to 42 Elm Ave., two blocks south.\n",
        "We packed apples, pears, and plums; cheese, crackers, and olives; and two thermoses of hot cider for the afternoon hike.\n",
        "If it's already past midnight, you'd better turn off the monitor, save your drafts, and get some sleep — tomorrow's review starts at 8:30 a.m.\n",
        "The sign read: \"NO PARKING — Tow-Away Zone (Mon.–Fri., 7 a.m.–6 p.m.).\" Beneath it, someone had chalked a tiny question mark: \"?\"\n",
        "Titles take italics or quotes depending on scope: we read the chapter \"The Old Mill\" from the novel *Autumn Roads*.\n",
        "Contractions stack naturally in speech: \"He'll say he can't, she'll say she won't, and they'll insist they've never heard of it.\"\n",
        "When listing adjectives, coordinate ones take a comma (\"a long, winding road\"), while cumulative ones don't (\"a bright red wooden barn\").\n",
        "Question: What happens when an abbreviation ends a sentence, such as \"The meeting begins at 4 p.m.\"? Answer: Don't add a second period.\n",
        "Step aside, please! Notice how imperatives (\"Open the box.\", \"Keep left.\") drop the explicit subject \"you\" while staying grammatically complete.\n",
        "Hyphens disambiguate modifiers: a \"small-business owner\" runs a small business, whereas a \"small business owner\" might simply be short.\n",
        "Finally, check paragraph breaks and topic shifts. A clean transition — \"Meanwhile, across town...\" — signals that the narrative frame has changed.\n",
        "\"Don't forget,\" she called from the doorway, \"we're meeting at 7:30 — not 8:00 — and we'll need both keys!\" He waved back: \"Got it!\"\n",
        "Even though it hadn't rained since Tuesday, the trail's low spots (especially near the creek crossing) remained slick, muddy, and narrow.\n",
        "Look closely at the colon's job here: it introduces an explanation, a list, or a formal quotation — never separate a verb from its direct object with one.\n",
        "\"Why didn't you tell me?\" asked Devon, frowning. \"Because,\" replied Claire slowly, \"I wasn't sure you'd believe me until you saw the chart.\"\n",
        "Three cities topped the survey: Kyoto (for transit and walkability), Copenhagen (for cycling infrastructure), and Melbourne (for parks and cafés).\n",
        "Watch how apostrophes mark omitted letters in informal speech: 'tis, o'clock, rock 'n' roll, '90s music, and ne'er-do-well.\n",
        "Whenever a sentence begins with an introductory participial phrase, such as \"Having checked the seals twice,\" follow it with a comma and the true subject.\n",
        "Compare restrictive and nonrestrictive clauses: \"Students who study early score higher\" versus \"My cousins, who live in Denver, visit every July.\"\n",
        "Yes, the deadline's tight; no, we aren't cutting corners; and yes, everyone's already signed off on the revised schedule.\n",
        "Notice the nested brackets in scholarly edits: \"He [the governor] insisted that the bridge ('our lifeline,' as he termed it) would reopen by May.\"\n",
        "\"Wait a second!\" interrupted Priya. \"You're telling me that 'inflammable' and 'flammable' mean the exact same thing?\" \"Surprisingly, yes!\"\n",
        "Numbers in prose follow house style: spell out one through nine (e.g., three apples, seven chairs), and use numerals for 10, 42, or 1,250.\n",
        "The recipe's footnote warned: \"Do not substitute baking soda for baking powder — they're chemically distinct, and the cake won't rise properly!\"\n",
        "A well-placed dash — unlike a timid comma — stops the reader's eye cold, forcing a beat before the punchline lands.\n",
        "Did you notice the difference between \"a few friends\" (several, positive) and \"few friends\" (scarcely any, negative)? Tiny words carry huge weight.\n",
        "Let's double-check the plural possessives: the children's coats, the dogs' leashes, the alumni's donations, and James's (or James') guitar.\n",
        "When quoting poetry inline, slashes mark line breaks: \"Two roads diverged in a yellow wood, / And sorry I could not travel both.\"\n",
        "\"Excuse me, ma'am,\" said the usher politely, \"your seats — Row G, Numbers 14 and 15 — are just down the aisle on your left.\"\n",
        "Although he'd promised he wouldn't bring up politics, Uncle Ray couldn't resist asking, \"Well, what's everyone think of the new transit bond?\"\n",
        "Lists with internal commas demand semicolons: we invited Elena, our lead designer; Tariq, who manages logistics; and Mei, the acoustics consultant.\n",
        "Check subject-verb agreement across prepositional phrases: \"The box of vintage glass ornaments sits on the top shelf,\" not \"sit.\"\n",
        "\"Oh!\" she gasped, spotting the owl perched silently on the fencepost. \"Don't move — grab the camera, slowly, before it flies off!\"\n",
        "Parenthetical citations sit inside the sentence's terminal punctuation (Smith & Patel, 2025, p. 112), whereas standalone parenthetical sentences carry their own period. (See Chapter 4 for examples.)\n",
        "Ellipses indicate hesitation or trailing thought: \"I suppose we could try again... if everyone's willing... though it's already getting late.\"\n",
        "Parallel structure keeps prose crisp: she likes hiking steep ridges, baking sourdough loaves, and repairing old mechanical keyboards.\n",
        "Direct questions end with question marks (\"Where did they go?\"), whereas indirect questions end with periods (\"I wondered where they went.\").\n",
        "\"Well, well, well,\" chuckled the librarian, adjusting her spectacles, \"look who's finally returning a book that's only three weeks overdue!\"\n",
        "Compound numbers from twenty-one to ninety-nine take hyphens, as do spelled-out fractions used as modifiers (\"a two-thirds majority\").\n",
        "Beware dangling modifiers: \"Walking through the museum, the sculptures amazed us\" implies the sculptures walked; write \"Walking through the museum, we marveled at the sculptures.\"\n",
        "In dialogue, start a new paragraph whenever the speaker changes. That simple visual cue prevents confusion even without constant \"he said\" or \"she asked\" tags.\n",
    ],
}


def _resolve_separator(
    encode_fn: Callable[[str], list[int]],
    sep_token_id: int | None,
) -> list[int]:
    if sep_token_id is not None:
        return [int(sep_token_id)]
    for sep_str in ("\n\n", "\n"):
        ids = [int(t) for t in encode_fn(sep_str)]
        if ids:
            return ids
    return []


def make_probe_batches(
    encode_fn: Callable[[str], list[int]],
    *,
    seq_len: int = 64,
    domains: list[str] | tuple[str, ...] | None = None,
    pad_token_id: int = 0,
    sep_token_id: int | None = None,
    max_rows: int | None = None,
) -> dict[str, torch.Tensor]:
    """Tokenize multi-domain probe corpora into non-repeating `[B_dom, seq_len]` int64 tensors.

    Passages within each domain are concatenated with natural separator tokens (`sep_token_id`
    or encoded `"\\n\\n"`) and sliced into non-overlapping `seq_len` windows — never artificially
    repeating short passages (`ids + ids`). Always returns an even batch size per domain for
    clean `[:vs]` / `[vs:]` train/validation splits.
    """
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    sel = list(PROBE_TEXTS.keys()) if domains is None else [d for d in domains if d in PROBE_TEXTS]
    sep_ids = _resolve_separator(encode_fn, sep_token_id)
    out: dict[str, torch.Tensor] = {}

    for dom in sel:
        stream: list[int] = []
        for idx, txt in enumerate(PROBE_TEXTS[dom]):
            ids = [int(t) for t in encode_fn(txt.rstrip("\n"))]
            if not ids:
                continue
            if stream and sep_ids:
                stream.extend(sep_ids)
            stream.extend(ids)

        if not stream:
            continue

        rows: list[list[int]] = []
        n_full = len(stream) // seq_len
        for w in range(n_full):
            start = w * seq_len
            rows.append(stream[start : start + seq_len])

        if len(rows) == 0:
            # Extremely long seq_len (> entire domain stream): split into two distinct padded halves
            # rather than repeating tokens via `ids + ids`.
            mid = max(1, len(stream) // 2)
            part_a = stream[:mid]
            part_b = stream[mid:] if mid < len(stream) else []
            pad = int(pad_token_id)
            rows.append(part_a + [pad] * (seq_len - len(part_a)))
            rows.append(part_b + [pad] * (seq_len - len(part_b)))
        elif len(rows) == 1:
            # Single full window: add one distinct tail window (or right-padded remainder) so B_dom >= 2
            rem = stream[seq_len:]
            if rem:
                pad = int(pad_token_id)
                rows.append(rem[:seq_len] + [pad] * max(0, seq_len - len(rem)))
            else:
                # Stream length == seq_len exactly; split into two non-repeating padded halves
                mid = max(1, seq_len // 2)
                pad = int(pad_token_id)
                rows = [
                    stream[:mid] + [pad] * (seq_len - mid),
                    stream[mid:] + [pad] * mid,
                ]

        if max_rows is not None and max_rows > 0:
            cap = int(max_rows)
            if cap % 2 == 1 and cap > 1:
                cap -= 1
            rows = rows[:cap]

        if len(rows) > 1 and len(rows) % 2 == 1:
            rows = rows[:-1]

        if rows:
            out[dom] = torch.tensor(rows, dtype=torch.long)

    return out
