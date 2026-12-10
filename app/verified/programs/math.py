"""Mathematics: parameters from RU/KK task text, the right answer, and one misconception per topic."""
from __future__ import annotations

import re
from fractions import Fraction as F
from functools import wraps
from math import ceil, comb, exp, floor, isqrt, perm, sqrt

from . import Program

_SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ˣ"
_SUP_MAP = str.maketrans(_SUP, "0123456789+-x")
_SUB_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉₋", "0123456789-")
_INT = r"-?\d{1,6}"
_NUM = r"-?\d{1,6}(?:\.\d{1,6}|/\d{1,6})?"


def _norm(task: str) -> str:
    """Lower case, ASCII digits/minus/powers, decimal points, Latin x and i in formulas."""
    t = re.sub(r"[−–—]", "-", task.lower()).translate(_SUB_MAP)
    t = re.sub(f"[{_SUP}]+", lambda m: "^" + m[0].translate(_SUP_MAP), t)
    t = t.replace("\\", "").replace("$", "").replace("{", "(").replace("}", ")")
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    t = re.sub(r"[’′`´]", "'", t).replace("pi", "π").replace("->", "→")
    t = re.sub(r"(?<![^\W\d_])х(?![^\W\d_])", "x", t)
    t = re.sub(r"(?<![^\W\d_])і(?![^\W\d_])", "i", t)
    return re.sub(r"\s+", " ", t)


def _extractor(fn):
    """Run an extractor on normalised text; anything unclear becomes None."""
    @wraps(fn)
    def run(task, language):
        if not isinstance(task, str) or len(task) > 1500:
            return None
        try:
            return fn(_norm(task))
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
    return run


def _int(s) -> int:
    return int(re.sub(r"\s", "", s)) if s and s.strip() else 0


def _coef(s) -> int:
    """Coefficient of x: '' -> 1, '-' -> -1, '3' -> 3."""
    s = re.sub(r"[\s*·]", "", s or "")
    return int(s + "1") if s in ("", "+", "-") else int(s)


def _single(pattern: str, text: str):
    """The only match of a pattern, else None."""
    found = list(re.finditer(pattern, text))
    return found[0] if len(found) == 1 else None


# log_B(x + a) + log_B(x + b) = c -------------------------------------------------
_LOG = r"(?:log_? ?\(?(\d{1,3})\)?|(lg)) ?\( ?x ?([+-] ?\d{1,4})? ?\)"


@_extractor
def _log_eq(t):
    m = _single(_LOG + r" ?\+ ?" + _LOG + r" ?= ?(\d{1,2})(?!\d|\.\d|/| ?[+*·/^x-])", t)
    if not m:
        return None
    b1, b2 = (10 if m[g + 1] else int(m[g]) for g in (1, 4))
    a, b, c = _int(m[3]), _int(m[6]), int(m[7])
    if b1 != b2 or b1 < 2 or c > 20:
        return None
    d = (a - b) ** 2 + 4 * b1 ** c  # discriminant of (x+a)(x+b) = B^c
    r = isqrt(d)
    if r * r != d:
        return None
    roots = [F(-(a + b) + s * r, 2) for s in (-1, 1)]
    return {"roots": roots, "ok": [x for x in roots if x + a > 0 and x + b > 0]}


def _roots_text(roots):
    return roots[0] if len(roots) == 1 else "; ".join(map(str, roots))


# definite integrals ---------------------------------------------------------------
_BOUNDS = rf"(?:∫|int) ?_? ?\(?({_INT})\)? ?\^ ?(?:\(({_INT})\)|({_INT})(?= |\())"


def _integrand(t):
    """(lower, upper, integrand without spaces) of the only integral in the text."""
    m = _single(_BOUNDS + r"([^∫=]{1,40}?)d ?x\b", t)
    if m:
        lo, hi, body = int(m[1]), int(m[2] or m[3]), m[4]
    else:
        m = _single(rf"(?:∫|int )([^∫=]{{1,40}}?)d ?x\b.{{0,20}}?\bот ({_INT}) до ({_INT})", t)
        if not m:
            return None
        lo, hi, body = int(m[2]), int(m[3]), m[1]
    if abs(lo) > 1000 or abs(hi) > 1000:
        return None
    return lo, hi, re.sub(r"[\s*·]", "", body)


@_extractor
def _power_integral(t):
    g = _integrand(t)
    m = g and re.fullmatch(r"\(?(-?\d{0,6})x(?:\^\(?(\d{1,2})\)?)?\)?", g[2])
    if not m:
        return None
    n = int(m[2] or 1)
    return {"lo": g[0], "hi": g[1], "c": _coef(m[1]), "n": n} if 1 <= n <= 30 else None


def _power_int(p, divisor):
    n = p["n"] + 1
    return F(p["c"] * (p["hi"] ** n - p["lo"] ** n), divisor)


@_extractor
def _parts_integral(t):
    g = _integrand(t)
    m = g and re.fullmatch(r"(-?\d{0,4})x\(?e\^(?:\(([+-]?\d{0,3})x\)|([+-]?\d{0,3})x)\)?", g[2])
    if not m:
        return None
    k = _coef(m[2] if m[2] is not None else m[3])
    if not k or max(abs(k * g[0]), abs(k * g[1])) > 60:
        return None
    return {"lo": g[0], "hi": g[1], "c": _coef(m[1]), "k": k}


def _parts(p, full):
    """[x e^(kx)/k] between the bounds, minus the integral of v du when full."""
    k = p["k"]
    return p["c"] * sum(s * exp(k * x) * (x / k - (1 / k**2 if full else 0))
                        for s, x in ((1, p["hi"]), (-1, p["lo"])))


# |(a + bi)^n| ----------------------------------------------------------------------
@_extractor
def _complex(t):
    m = _single(r"\( ?(-? ?\d{1,4}) ?([+-]) ?(\d{0,4}) ?[*·]? ?i ?\) ?\^ ?\(?(\d{1,2})\b", t)
    if not m or not re.search(r"модул", t):
        return None
    a, b, n = _int(m[1]), _coef(m[2] + m[3]), int(m[4])
    return {"a": a, "b": b, "n": n} if 1 <= n <= 20 else None


def _modulus(p):
    s = (p["a"] ** 2 + p["b"] ** 2) ** p["n"]
    r = isqrt(s)
    return r if r * r == s else sqrt(s)


# Bayes -------------------------------------------------------------------------------
@_extractor
def _bayes(t):
    v = {}
    for clause in re.split(r"[.,;?](?!\d)", t):
        found = re.findall(r"(\d{1,3}(?:\.\d{1,4})?) ?%", clause)
        negative = re.search(r"отрицат|теріс", clause)
        if not found:
            if negative:  # conditioning on a negative test is another problem
                return None
            continue
        x = F(found[0])
        if re.search(r"здоров|\bсау\b|ошибочн|қате|ложн|жалған|специфичн", clause):
            key, x = "fp", (100 - x if negative or "специфичн" in clause else x)
        elif re.search(r"страда|ауырады|болеет|болеют|распростран|таралған|насел|\bлюдей", clause):
            key = "prior"
        elif re.search(r"больн|болезн|выявл|обнаруж|науқас|ауру|анықта|чувствительн", clause) and not negative:
            key = "sens"
        else:
            return None
        if len(found) > 1 or key in v or not 0 <= x <= 100:
            return None
        v[key] = x
    if len(v) != 3 or not re.search(r"положительн|оң", t):
        return None
    return v if v["prior"] * v["sens"] + (100 - v["prior"]) * v["fp"] else None


def _posterior(p):
    hit = p["prior"] * p["sens"]
    return 100 * hit / (hit + (100 - p["prior"]) * p["fp"])


# geometric progression --------------------------------------------------------------
@_extractor
def _geometric(t):
    if not re.search(r"сумм|қосынды", t) or not re.search(r"геометр", t):
        return None
    gap = r"(?:(?!знаменат|еселі|бірінші|перв|алғашқы)[^\d-]){0,50}?"
    first = re.search(rf"(?:перв\w* член\w*{gap}|бірінші мүше\w*{gap}|\bb_?1 ?= ?)({_NUM})", t)
    ratio = re.search(rf"(?:знаменат\w*{gap}|еселі\w*{gap}|\bq ?= ?)({_NUM})", t)
    count = (re.search(r"(?:первых|алғашқы) (?:её |ее |его )?(\d{1,2})\b", t)
             or re.search(r"\b(\d{1,2}) (?:первых )?(?:член|мүше)", t))
    if not (first and ratio and count):
        return None
    b, q, n = F(first[1]), F(ratio[1]), int(count[1])
    return {"b": b, "q": q, "n": n} if 1 <= n <= 60 and abs(q) <= 1000 else None


def _geo_sum(p, n):
    return p["b"] * sum(p["q"] ** i for i in range(n))


# combinations -------------------------------------------------------------------------
@_extractor
def _choose(t):
    nums = re.findall(r"\d+(?:[./]\d+)?", t)
    if len(nums) != 2 or not re.search(r"выб[ои]?р|отобрать|таңда|ірікте|сочетан|терулер", t):
        return None
    # Roles, rows or an explicitly relevant order make it arrangements, not this task.
    if re.search(r"порядок\w*(?: \w+)? (?:важен|имеет|учит)|\bс учётом|ескерілсе|маңызды болса|"
                 r"председател|секретар|капитан|староста|президент|төраға|хатшы|размещен|повтор", t):
        return None
    n, k = max(map(int, nums)), min(map(int, nums))
    return {"n": n, "k": k} if 1 <= k <= n <= 1000 and k <= 50 else None


# lim x->0 sin(ax)/(bx) -----------------------------------------------------------------
@_extractor
def _limit(t):
    if not re.search(r"x ?→ ?0(?!\d|\.\d)", t):
        return None
    part = r"(arcsin|arctg|sin|tg|tan)? ?(?:\( ?(-?\d{0,4}) ?[*·]? ?x ?\)|(-?\d{0,4}) ?x)"
    m = _single(rf"(?<![\w^+*·/-]) ?{part} ?[/:] ?{part}(?! ?[\w^+*·/(-])", t)
    if not m or not (m[1] or m[4]):
        return None
    a, b = (_coef(m[g] if m[g] is not None else m[g + 1]) for g in (2, 5))
    return {"a": a, "b": b} if b else None


# derivative of (ax + b)^n at a point ---------------------------------------------------
@_extractor
def _chain(t):
    m = _single(r"= ?\(([^()=]{1,20})\) ?\^ ?\(?(\d{1,2})\b\)?(?! ?[+*·/(^\dx-])", t)
    x0 = _single(rf"[a-zф]' ?\( ?({_NUM}) ?\)", t) or _single(rf"\bx_?0? ?= ?({_NUM})", t)
    if not m or not x0:
        return None
    body, n = re.sub(r"[\s*·]", "", m[1]), int(m[2])
    line = re.fullmatch(r"(-?\d{0,4})x([+-]\d{1,4})?", body)
    if line:
        a, b = _coef(line[1]), _int(line[2])
    else:
        line = re.fullmatch(r"(-?\d{1,4})([+-]\d{0,4})x", body)
        if not line:
            return None
        a, b = _coef(line[2]), int(line[1])
    return {"a": a, "b": b, "n": n, "x": F(x0[1])} if 1 <= n <= 20 else None


def _outer(p):
    return p["n"] * (p["a"] * p["x"] + p["b"]) ** (p["n"] - 1)


# roots of sin(kx) = 0 or cos(kx) = 0 on a segment -------------------------------------
def _pi(s):
    """Multiple of pi: '0', '-π', '3π/2' -> Fraction."""
    s = re.sub(r"[\s*·]", "", s)
    if s == "0":
        return F(0)
    m = re.fullmatch(r"(-?\d{0,3})π(?:/(\d{1,3}))?", s)
    return F(_coef(m[1]), int(m[2] or 1)) if m else None


@_extractor
def _trig(t):
    m = _single(r"\b(sin|cos|tg|tan) ?\(? ?(\d{0,3}) ?[*·]? ?x ?\)? ?= ?0(?!\d|\.\d)", t)
    seg = _single(r"\[([^\[\];,]{1,12})[;,]([^\[\];,]{1,12})\]", t)
    if not m or not seg or re.search(r"[+\-−*·)\dx²]\s*$", t[:m.start()]) or not m[2]:
        return None
    k, lo, hi = _coef(m[2]), _pi(seg[1]), _pi(seg[2])
    if not k or lo is None or hi is None or lo > hi:
        return None
    half = F(1, 2) if m[1] == "cos" else 0
    return {"lo": k * lo - half, "hi": k * hi - half}  # roots are the integers in [lo, hi]


# Bernoulli trials ----------------------------------------------------------------------
@_extractor
def _bernoulli(t):
    p = re.search(r"вероятн|ықтимал", t) and _single(r"(?<![\d./])(\d{1,4}/\d{1,4}|0\.\d{1,4}|\d{1,2} ?%)(?![/%])", t)
    k = _single(r"(?:ровно|точно|дәл)(?: в)? (\d{1,3})\b(?![./]\d)", t)
    n = _single(r"(?<![\d./])(\d{1,3}) (?:независим|тәуелсіз|испытан|сынақ|опыт)", t)
    if not (p and k and n):
        return None
    s = p[1].replace(" ", "")
    p = F(s[:-1]) / 100 if s.endswith("%") else F(s)
    n, k = int(n[1]), int(k[1])
    return {"p": p, "n": n, "k": k} if 0 < p < 1 and 1 <= n <= 60 and k <= n else None


def _sequence(x):
    return x["p"] ** x["k"] * (1 - x["p"]) ** (x["n"] - x["k"])


# log_B(x + a) > c with 0 < B < 1 -------------------------------------------------------
@_extractor
def _log_ineq(t):
    m = _single(r"log ?_? ?\(?(0\.\d{1,3}|1/\d{1,3})\)? ?(?:\( ?x ?([+-] ?\d{1,4})? ?\)|x) ?"
                rf"(>=|<=|[<>≥≤⩾⩽]) ?({_INT})(?!\d|\.\d|/| ?[+*·/^x-])", t)
    if not m:
        return None
    base, c = F(m[1]), int(m[4])
    if not 0 < base < 1 or abs(c) > 20:
        return None
    start = -_int(m[2])  # edge of the domain
    return {"lo": start, "edge": start + base ** c, "gt": m[3] in (">", ">=", "≥", "⩾"),
            "strict": m[3] in "<>"}


def _interval(p, right_of_edge):
    edge = str(p["edge"])
    if right_of_edge:
        return f"{'(' if p['strict'] else '['}{edge}; +∞)"
    return f"({p['lo']}; {edge}{')' if p['strict'] else ']'}"


PROGRAMS = {
    # Forgets the domain check: keeps the extraneous root.
    "логарифмическое уравнение и ОДЗ": Program(
        _log_eq, lambda p: _roots_text(p["ok"]), {"log_domain": lambda p: _roots_text(p["roots"])}),
    # Divides by the old exponent n instead of n + 1.
    "определённый интеграл степенной функции": Program(
        _power_integral, lambda p: _power_int(p, p["n"] + 1),
        {"antiderivative_power": lambda p: _power_int(p, p["n"])}),
    # Takes |a| + |b| instead of sqrt(a^2 + b^2).
    "модуль степени комплексного числа": Program(
        _complex, _modulus, {"complex_modulus": lambda p: (abs(p["a"]) + abs(p["b"])) ** p["n"]}),
    # Ignores the base rate: answers P(+|ill).
    "формула Байеса": Program(_bayes, _posterior, {"bayes_base_rate": lambda p: p["sens"]}),
    # Adds one term too many.
    "сумма геометрической прогрессии": Program(
        _geometric, lambda p: _geo_sum(p, p["n"]),
        {"geometric_sum_terms": lambda p: _geo_sum(p, p["n"] + 1)}),
    # Counts arrangements although order does not matter.
    "сочетания и размещения": Program(
        _choose, lambda p: comb(p["n"], p["k"]), {"order_matters": lambda p: perm(p["n"], p["k"])}),
    # Applies sin t / t -> 1 without the coefficients.
    "замечательный предел": Program(
        _limit, lambda p: F(p["a"], p["b"]), {"limit_coefficients": lambda p: 1}),
    # Forgets the derivative of the inner function.
    "производная сложной функции": Program(
        _chain, lambda p: p["a"] * _outer(p), {"chain_rule": _outer}),
    # Drops the integral of v du.
    "интегрирование по частям": Program(
        _parts_integral, lambda p: _parts(p, True),
        {"by_parts_missing_term": lambda p: _parts(p, False)}),
    # Misses the roots at the ends of the segment.
    "тригонометрическое уравнение на отрезке": Program(
        _trig, lambda p: floor(p["hi"]) - ceil(p["lo"]) + 1,
        {"trig_roots_count": lambda p: max(0, ceil(p["hi"]) - floor(p["lo"]) - 1)}),
    # Probability of one given sequence, without C(n, k).
    "схема Бернулли": Program(
        _bernoulli, lambda x: comb(x["n"], x["k"]) * _sequence(x), {"binomial_coefficient": _sequence}),
    # Keeps the inequality sign for a base below 1.
    "логарифмическое неравенство с основанием меньше 1": Program(
        _log_ineq, lambda p: _interval(p, not p["gt"]),
        {"log_base_less_one": lambda p: _interval(p, p["gt"])}),
}
