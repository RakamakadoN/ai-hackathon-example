"""Informatics subject programs (RU/KK): extract parameters, solve, and misconception models."""
from __future__ import annotations

import heapq
import itertools
import re
from fractions import Fraction
from functools import lru_cache

from . import Program

_MINUS = str.maketrans({"−": "-", "–": "-", "—": "-", "‑": "-", "‐": "-"})
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_MAXN = 10**12  # generic bound on sizes read from text


def _norm(t: str) -> str:
    return t.translate(_MINUS)


def _p(extract, solve, **bugs) -> Program:
    return Program(extract, solve, bugs)


# ---------------------------------------------------------------- subnet mask
def _mask_ok(octets) -> int | None:
    """Prefix length when the four octets form a contiguous mask, else None."""
    v = 0
    for o in octets:
        if not 0 <= o <= 255:
            return None
        v = v << 8 | o
    bits = bin(v)[2:].zfill(32)
    return bits.count("1") if re.fullmatch(r"1*0*", bits) else None


def _subnet_extract(task, lang):
    t = _norm(task)
    m = re.search(r"\d{1,3}(?:\.\d{1,3}){3}\s*/\s*(\d{1,2})(?!\d)", t)
    if m:
        p = int(m[1])
    else:
        quads = [tuple(map(int, q)) for q in re.findall(r"(?<![\d.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?!\d|\.\d)", t)]
        if not re.search(r"маск", t, re.I):
            return None
        masks = {_mask_ok(q) for q in quads} - {None}
        if len(masks) != 1:
            return None
        p = masks.pop()
    return {"prefix": p} if 0 <= p <= 30 else None


# -------------------------------------------------------------------- hex
def _hex_extract(task, lang):
    m = re.search(r"(?<![0-9A-Za-z])([0-9A-Fa-f]{1,16})\s*(?:₁₆|_\{?16\}?|\(16\))", task)
    return {"digits": m[1].upper()} if m else None


def _hex_bug(p):  # digits weighted with powers of 10 instead of 16
    return sum(int(c, 16) * 10**k for k, c in enumerate(reversed(p["digits"])))


# ------------------------------------------------------- information volume
def _volume_extract(task, lang):
    t = task.casefold()
    nums = [(m.start(), int(m[1])) for m in re.finditer(r"(\d+)\s*символ", t)]
    if len(nums) != 2:
        return None
    alpha = [m.start() for m in re.finditer(r"алфавит|әліпби|alphabet", t)]
    msg = [m.start() for m in re.finditer(r"сообщени|хабарлам|message", t)]
    (p1, a), (p2, b) = nums
    if alpha and msg:
        d = lambda p, ss: min(abs(p - s) for s in ss)
        if d(p1, alpha) + d(p2, msg) > d(p1, msg) + d(p2, alpha):
            a, b = b, a
    n, length = a, b
    return {"alphabet": n, "length": length} if 2 <= n <= _MAXN and 1 <= length <= _MAXN else None


def _volume(p, bits):
    return -(-p["length"] * bits // 8)


# ---------------------------------------------------------- recursive calls
def _rec_extract(task, lang):
    m = re.search(r"def\s+(\w+)\(n\):\s*return\s+(n|-?\d+)\s+if\s+n\s*(<=|<)\s*(-?\d+)\s+else\s+((?:\w+\(n-\d+\)\s*\+?\s*)+)", _norm(task))
    if not m:
        return None
    offs = [int(x) for x in re.findall(r"\(n-(\d+)\)", m[5])]
    calls = re.findall(rf"{m[1]}\((\d+)\)", task)
    if not offs or min(offs) < 1 or len(offs) > 4 or not calls:
        return None
    k = int(m[4]) + (m[3] == "<=")
    n = int(calls[-1])
    if n > 3000:
        return None
    return {"base": m[2], "k": k, "offs": offs, "n": n}


def _rec_tables(p):
    calls, val = [], []
    for i in range(p["n"] + 1):
        if i < p["k"]:
            calls.append(1)
            val.append(i if p["base"] == "n" else int(p["base"]))
        else:
            calls.append(1 + sum(calls[i - d] if i - d >= 0 else 1 for d in p["offs"]))
            val.append(sum(val[i - d] if i - d >= 0 else (i - d if p["base"] == "n" else int(p["base"])) for d in p["offs"]))
    return calls, val


# --------------------------------------------------------------- graph paths
def _graph_extract(task, lang):
    t = _norm(task)
    es = list(re.finditer(r"(?<![A-Za-z])([A-Z])\s*-\s*([A-Z])(?![A-Za-z])\s*[:=]\s*(\d+(?:[.,]\d+)?)", t))
    if not es or len(es) > 60:
        return None
    low = t.casefold()
    if re.search(r"неориент|бағдарланбаған|бағытталмаған", low):
        directed = False
    elif re.search(r"ориентир|бағдарланған|бағытталған", low):
        directed = True
    else:
        return None
    ends = re.findall(r"(?<![A-Za-z])[A-Z](?![A-Za-z])", t[es[-1].end():])
    if len(ends) != 2 or ends[0] == ends[1]:
        return None
    edges = [(m[1], m[2], Fraction(m[3].replace(",", "."))) for m in es]
    adj = _adj(edges, directed)
    if ends[1] not in _dijkstra(adj, ends[0]):
        return None
    return {"edges": edges, "directed": directed, "src": ends[0], "dst": ends[1]}


def _adj(edges, directed):
    adj = {}
    for a, b, w in edges:
        adj.setdefault(a, []).append((b, w))
        adj.setdefault(b, [])
        if not directed:
            adj[b].append((a, w))
    return adj


def _dijkstra(adj, s):
    dist, pq = {}, [(0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if u in dist:
            continue
        dist[u] = d
        for v, w in adj[u]:
            if v not in dist:
                heapq.heappush(pq, (d + w, v))
    return dist


def _shortest(p):
    d = _dijkstra(_adj(p["edges"], p["directed"]), p["src"])[p["dst"]]
    return int(d) if d.denominator == 1 else d


def _greedy(p):
    """Always walk the cheapest edge to an unvisited neighbour; ties give variants (<=3)."""
    adj, out, visits = _adj(p["edges"], p["directed"]), set(), 0

    def walk(u, total, seen):
        nonlocal visits
        visits += 1  # equal weights branch exponentially while `out` stays small
        if len(out) > 3 or visits > 2000:
            return
        if u == p["dst"]:
            out.add(total)
            return
        opts = [(w, v) for v, w in adj[u] if v not in seen]
        if not opts:
            return
        lo = min(w for w, _ in opts)
        for w, v in sorted(o for o in opts if o[0] == lo):
            walk(v, total + w, seen | {v})

    walk(p["src"], 0, {p["src"]})
    res = sorted(int(x) if x.denominator == 1 else x for x in out)
    return res[:3] if 0 < len(res) <= 3 and visits <= 2000 else None


# ------------------------------------------------------- loop operation count
_TOK = re.compile(r"\d+|\w+|//|[()+\-*]")


class _Budget(Exception):
    pass


def _expr(tokens, env):
    """Tiny evaluator: integers, names, + - * // and parentheses."""
    pos = 0

    def atom():
        nonlocal pos
        tk = tokens[pos]; pos += 1
        if tk == "(":
            v = add(); pos += 1
            return v
        if tk == "-":
            return -atom()
        return int(tk) if tk.isdigit() else env[tk]

    def mul():
        nonlocal pos
        v = atom()
        while pos < len(tokens) and tokens[pos] in ("*", "//"):
            op = tokens[pos]; pos += 1
            r = atom()
            v = v * r if op == "*" else v // r
        return v

    def add():
        nonlocal pos
        v = mul()
        while pos < len(tokens) and tokens[pos] in ("+", "-"):
            op = tokens[pos]; pos += 1
            r = mul()
            v = v + r if op == "+" else v - r
        return v

    return add()


def _parse_block(lines, i, indent):
    """Nested statement list from (indent, text) lines."""
    body = []
    while i < len(lines) and lines[i][0] >= indent:
        ind, text = lines[i]
        if ind != indent:
            raise ValueError
        i += 1
        if text.endswith(":"):
            sub, i = _parse_block(lines, i, lines[i][0]) if i < len(lines) and lines[i][0] > ind else ([], i)
            body.append((text[:-1].strip(), sub))
        else:
            body.append((text, None))
    return body, i


def _run(body, env, target, st, depth=0):
    for head, sub in body:
        st["steps"] += 1
        if st["steps"] > 1_500_000:
            raise _Budget
        if sub is None:
            m = re.fullmatch(r"(\w+)\s*(//=|\+=|-=|\*=|=)\s*(.+)", head)
            if not m:
                raise ValueError
            name, op, rhs = m.groups()
            v = _expr(_TOK.findall(rhs), env)
            if head.replace(" ", "") == target:
                st["hits"] += 1
                st["depth"] = depth
            env[name] = {"=": v, "+=": env.get(name, 0) + v, "-=": env.get(name, 0) - v,
                         "*=": env.get(name, 0) * v, "//=": env.get(name, 0) // v if v else 0}[op]
            if abs(env[name]) > 10**12:  # hostile growth such as i *= i
                raise ValueError
        elif (f := re.fullmatch(r"for\s+(\w+)\s+in\s+range\((.+)\)", head)):
            args = [_expr(_TOK.findall(a), env) for a in f[2].split(",")]
            if not 1 <= len(args) <= 3:
                raise ValueError
            for v in range(*args):
                st["steps"] += 1  # counted here too: an empty body must not be free
                if st["steps"] > 1_500_000:
                    raise _Budget
                env[f[1]] = v
                _run(sub, env, target, st, depth + 1)
        elif (w := re.fullmatch(r"while\s+([^<>\s][^<>]*)(<=|>=|<|>)(.+)", head)):
            ops = {"<": int.__lt__, "<=": int.__le__, ">": int.__gt__, ">=": int.__ge__}
            while ops[w[2]](_expr(_TOK.findall(w[1]), env), _expr(_TOK.findall(w[3]), env)):
                st["steps"] += 1
                if st["steps"] > 1_500_000:
                    raise _Budget
                _run(sub, env, target, st, depth + 1)
        else:
            raise ValueError


def _loops_eval(p):
    return _loops_cached(p["n"], tuple(p["code"]), p["target"])


@lru_cache(maxsize=64)  # one request evaluates the same loop for the solution and for each misconception
def _loops_cached(n, code, target):
    p = {"n": n, "code": code, "target": target}
    lines = [(len(l) - len(l.lstrip(" ")), l.strip()) for l in p["code"] if l.strip()]
    body, _ = _parse_block(lines, 0, lines[0][0])
    st = {"steps": 0, "hits": 0, "depth": 0}
    _run(body, {"n": p["n"]}, p["target"], st)
    return st


def _loops_extract(task, lang):
    t = _norm(task).replace("\t", "    ")
    head, _, code = t.partition("\n")
    m, tg = re.search(r"\bn\s*=\s*(\d+)", head), re.search(r"(\w+\s*\+=\s*\d+)", head)
    code = [l for l in code.split("\n") if l.strip()]
    if not (m and tg and code and int(m[1]) <= 100000):
        return None
    p = {"n": int(m[1]), "code": code, "target": tg[1].replace(" ", "")}
    try:
        st = _loops_eval(p)
    except (_Budget, ValueError, KeyError, IndexError, ZeroDivisionError, RecursionError):
        return None
    return p if st["hits"] else None


def _loops_bug(doubling):  # every enclosing loop is assumed to run n times
    def bug(p):
        if any(re.search(r"\*=|//=", l) for l in p["code"]) != doubling:
            return []
        return p["n"] ** _loops_eval(p)["depth"]
    return bug


# ------------------------------------------------------- raster image volume
def _raster_extract(task, lang):
    t = task.replace("х", "x").replace("*", "×")
    m = re.search(r"(\d+)\s*[×xX]\s*(\d+)", t)
    c = re.search(r"(\d+)\s*(?:цвет|түс)", t.casefold())
    if not (m and c) or not re.search(r"кбайт|кб\b|килобайт", task.casefold()):
        return None
    w, h, k = int(m[1]), int(m[2]), int(c[1])
    return {"w": w, "h": h, "colors": k} if w * h <= _MAXN and 2 <= k <= _MAXN else None


def _raster_bits(p):
    return (p["colors"] - 1).bit_length()


def _kb(x: Fraction):
    return int(x) if x.denominator == 1 else x


# ---------------------------------------------------------- two's complement
def _twos_extract(task, lang):
    t = _norm(task)
    b = re.search(r"(\d+)\s*-?\s*бит", t.casefold())
    if not b or not 2 <= int(b[1]) <= 64:
        return None
    rest = t[:b.start()] + " " + t[b.end():]
    nums = re.findall(r"(?<![\d.])(-?)\s*(\d+)(?![\d.])", rest)
    if len(nums) != 1:
        return None
    v = -int(nums[0][1]) if nums[0][0] else int(nums[0][1])
    bits = int(b[1])
    return {"value": v, "bits": bits} if -(1 << (bits - 1)) <= v < (1 << (bits - 1)) else None


def _twos_bug(p):  # inverts the bits but forgets to add one
    v, bits = p["value"], p["bits"]
    return format(((1 << bits) - 1 - (-v)) & ((1 << bits) - 1), f"0{bits}b") if v < 0 else format(v, f"0{bits}b")


# ------------------------------------------------------------ truth tables
_FTOK = re.compile(r"[A-Z]|[∧∨¬→↔⊕()]")


def _parse_formula(tokens):
    """Precedence: ¬ > ∧ > ∨,⊕ > → (right assoc) > ↔. Returns nested tuples."""
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def eat():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def atom():
        tk = eat()
        if tk == "¬":
            return ("not", atom())
        if tk == "(":
            e = eqv(); eat()
            return e
        if tk.isalpha() and tk.isupper():
            return ("var", tk)
        raise ValueError

    def conj():
        e = atom()
        while peek() == "∧":
            eat(); e = ("and", e, conj_rhs())
        return e

    def conj_rhs():
        return atom()

    def disj():
        e = conj()
        while peek() in ("∨", "⊕"):
            e = ("or" if eat() == "∨" else "xor", e, conj())
        return e

    def imp():
        e = disj()
        if peek() == "→":
            eat(); return ("imp", e, imp())
        return e

    def eqv():
        e = imp()
        while peek() == "↔":
            eat(); e = ("eqv", e, imp())
        return e

    e = eqv()
    if pos != len(tokens):
        raise ValueError
    return e


def _ev(e, env, imp_as_and):
    k = e[0]
    if k == "var":
        return env[e[1]]
    if k == "not":
        return not _ev(e[1], env, imp_as_and)
    a, b = _ev(e[1], env, imp_as_and), _ev(e[2], env, imp_as_and)
    return {"and": a and b, "or": a or b, "xor": a != b, "eqv": a == b,
            "imp": (a and b) if imp_as_and else (not a or b)}[k]


def _truth_extract(task, lang):
    runs = [m[0] for m in re.finditer(r"(?:[A-Z]|[∧∨¬→↔⊕()]|[ \t])+", task) if re.search(r"[A-Z]", m[0]) and re.search(r"[∧∨¬→↔⊕]", m[0])]
    if len(runs) != 1 or "→" not in runs[0] or re.search(r"лож|жалған", task, re.I):
        return None
    toks = _FTOK.findall(runs[0].strip().rstrip('(').lstrip(')'))  # drop prose parentheses touching the formula
    try:
        tree = _parse_formula(toks)
    except (ValueError, IndexError):
        return None
    vs = sorted({x for x in toks if x.isalpha()})
    low = task.casefold()
    m = re.search(r"(\d+|дв[ао]|три|төрт|үшеу|үш|екеу|екі)\s*(?:\)|айнымалы|переменн)", low) or re.search(r"(?:переменных|айнымалылар саны)\s*(\w+)", low)
    words = {"три": 3, "үшеу": 3, "үш": 3, "два": 2, "екі": 2, "екеу": 2, "четыре": 4, "төрт": 4}
    nv = (int(m[1]) if m[1].isdigit() else words.get(m[1])) if m else None
    if nv is None:
        nv = len(vs)
    if nv < len(vs) or nv > 6:
        return None
    return {"tree": tree, "vars": vs, "nvars": nv}


def _truth_count(p, imp_as_and):
    n = sum(_ev(p["tree"], dict(zip(p["vars"], bits)), imp_as_and)
            for bits in itertools.product((False, True), repeat=len(p["vars"])))
    return n * 2 ** (p["nvars"] - len(p["vars"]))


# ------------------------------------------------------------ bubble sort
def _bubble_extract(task, lang):
    m = re.search(r"\[([^\]]{1,400})\]", _norm(task))
    low = task.casefold()
    if re.search(r"проход|сравнени|салыстыру|өтуде|өтуінде", low):
        return None  # another quantity is asked for
    if not m or not re.fullmatch(r"\s*-?\d+(?:\s*,\s*-?\d+)*\s*", m[1]):
        return None
    arr = [int(x) for x in m[1].split(",")]
    if re.search(r"убыван|кему", low):
        desc = True
    elif re.search(r"возраст|өсу", low):
        desc = False
    else:
        return None
    return {"arr": arr, "desc": desc} if 1 <= len(arr) <= 200 else None


def _bubble(p):  # one swap per inversion
    a = p["arr"]
    return sum(1 for i in range(len(a)) for j in range(i + 1, len(a)) if (a[i] < a[j] if p["desc"] else a[i] > a[j]))


# ----------------------------------------------------------- binary search
def _bsearch_extract(task, lang):
    m = re.search(r"(\d+)\s*(?:элемент)", task.casefold())
    return {"n": int(m[1])} if m and 1 <= int(m[1]) <= _MAXN**2 else None


PROGRAMS = {
    "маска подсети": _p(
        _subnet_extract, lambda p: 2 ** (32 - p["prefix"]) - 2,
        subnet_reserved=lambda p: 2 ** (32 - p["prefix"])),
    "перевод из шестнадцатеричной системы": _p(
        _hex_extract, lambda p: int(p["digits"], 16), base_weights=_hex_bug),
    "информационный объём сообщения": _p(
        _volume_extract, lambda p: _volume(p, (p["alphabet"] - 1).bit_length()),
        bits_ceiling=lambda p: _volume(p, p["alphabet"].bit_length() - 1)),  # floor(log2) bits
    "число рекурсивных вызовов": _p(
        _rec_extract, lambda p: _rec_tables(p)[0][p["n"]],
        recursion_calls=lambda p: _rec_tables(p)[1][p["n"]]),  # reports the returned value
    "кратчайший путь в графе": _p(_graph_extract, _shortest, greedy_path=_greedy),
    "подсчёт числа операций в циклах": _p(
        _loops_extract, lambda p: _loops_eval(p)["hits"],
        triangular_loop=_loops_bug(False), log_loop=_loops_bug(True)),
    "объём растрового изображения": _p(
        _raster_extract, lambda p: _kb(Fraction(p["w"] * p["h"] * _raster_bits(p), 8 * 1024)),
        bits_vs_bytes=lambda p: _kb(Fraction(p["w"] * p["h"] * _raster_bits(p), 1024))),  # forgot /8
    "дополнительный код": _p(
        _twos_extract,
        lambda p: format(p["value"] & ((1 << p["bits"]) - 1), f"0{p['bits']}b"),
        twos_complement_plus_one=_twos_bug),
    "таблица истинности с импликацией": _p(
        _truth_extract, lambda p: _truth_count(p, False),
        implication_as_and=lambda p: _truth_count(p, True)),
    "число обменов в сортировке пузырьком": _p(
        _bubble_extract, _bubble,
        swaps_worst_case=lambda p: len(p["arr"]) * (len(p["arr"]) - 1) // 2),
    "двоичный поиск": _p(
        _bsearch_extract, lambda p: p["n"].bit_length(),
        binary_search_linear=lambda p: -(-p["n"] // 2)),
}
