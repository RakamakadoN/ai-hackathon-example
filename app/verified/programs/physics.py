"""Physics: parameter extraction (RU/KK), correct laws, and the misconceptions seen in learners.

Extraction finds quantities by unit and keyword, never by sentence template, and returns
None whenever the number of quantities or the question asked is not the expected one.
"""
from __future__ import annotations

import re
from fractions import Fraction as Fr
from functools import wraps
from math import exp, pi, radians, sin, sqrt

from . import Program

# A whole number: not part of an identifier (R1), a longer number, or a range. A minus must touch it.
_N = r"(?<![\w.,])(?:(?<!-)(?P<neg>-))?(?P<n>\d{1,9}(?:[.,]\d{1,9})?)(?!\d|[.,]\d)"
_END = r"(?![\w·*/^])"  # the unit ends here (not м/с², эВ·нм, Дж/моль)

# dimension -> {unit regex: factor to the base unit}; case-sensitive (В is volt, "в" is not)
_UNITS = {
    "kg": {r"кг|килограмм\w*": 1, r"г|грамм\w*": Fr(1, 1000)},
    "N/m": {r"Н/м": 1, r"кН/м": 1000, r"Н/см": 100},
    "m/s": {r"м/с": 1},
    "deg": {r"°|градус\w*": 1},
    "C": {r"°\s?[CС]|℃": 1},
    "eV": {r"эВ": 1},
    "nm": {r"нм|нанометр\w*": 1},
    "eV·nm": {r"эВ\s?[·*×]\s?нм": 1},
    "l": {r"л|литр\w*": 1},
    "mol": {r"моль": 1},
    "F": {r"мкФ": Fr(1, 10**6), r"нФ": Fr(1, 10**9), r"мФ": Fr(1, 1000), r"Ф": 1},
    "V": {r"В|вольт\w*": 1, r"кВ": 1000},
    "ohm": {r"[Оо]м\w*": 1, r"кОм\w*": 1000, r"МОм\w*": 10**6},
    "s": {r"с|сек|секунд\w*": 1, r"мс|миллисекунд\w*": Fr(1, 1000)},
    "cm": {r"см|сантиметр\w*": 1},
    "m": {r"м|метр\w*": 1},
}
_RX = {d: [(re.compile(rf"{_N}\s?(?:{u}){_END}"), Fr(k)) for u, k in us.items()]
       for d, us in _UNITS.items()}
_ANY = re.compile(_N)


def _clean(text: str) -> str:
    t = re.sub(r"[   ]", " ", text)
    t = re.sub(r"[−‑–](?=\d)", "-", t)                       # minus signs; an em dash stays a dash
    return re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", t)          # 10 000 -> 10000


def _value(m) -> Fr:
    v = Fr(m["n"].replace(",", "."))
    return -v if m["neg"] else v


def _found(t: str, dim: str | None = None) -> list[tuple[int, int, Fr]]:
    """(start, end, value) of every quantity of a dimension (every number without one)."""
    rx = _RX[dim] if dim else [(_ANY, 1)]
    return sorted((m.start(), m.end(), _value(m) * k) for r, k in rx for m in r.finditer(t))


def _one(t: str, dim: str) -> Fr:
    """The only quantity of this dimension, positive."""
    (_, _, v), = _found(t, dim)
    if v <= 0:
        raise ValueError
    return v


def _has(t: str, pattern: str) -> bool:
    return re.search(pattern, t, re.I) is not None


def _need(t: str, *patterns: str) -> None:
    if not all(_has(t, p) for p in patterns):
        raise ValueError


def _refuse(t: str, pattern: str) -> None:
    if _has(t, pattern):
        raise ValueError


def _extractor(f):
    """Clean the text; anything missing, repeated or out of range means None."""
    @wraps(f)
    def run(task, language):
        if not isinstance(task, str) or len(task) > 2000:
            return None
        try:
            return f(_clean(task))
        except (ValueError, ZeroDivisionError):
            return None
    return run


# --- spring pendulum -------------------------------------------------------------------------
@_extractor
def _spring(t):
    _need(t, r"период|перйод", r"пружин|серіппе")
    _refuse(t, r"частот|жиіл|миллисекунд")
    return {"m": _one(t, "kg"), "k": _one(t, "N/m")}


# --- projectile range ------------------------------------------------------------------------
@_extractor
def _range(t):
    _need(t, r"дальност|қашықты|алысты")
    _refuse(t, r"высот|биікті")
    g = re.search(rf"\bg\s*(?:=|≈)\s*{_N}", t)
    a = _one(t, "deg")
    if not g or not 0 < a < 90 or _value(g) <= 0:
        return None
    return {"v": _one(t, "m/s"), "a": a, "g": _value(g)}


# --- two parallel resistors in series with a third -------------------------------------------
@_extractor
def _resistors(t):
    _need(t, r"параллел", r"последоват|тізбектей", r"сопротивлен|кедергі", r"\d\s?Ом")
    _refuse(t, r"к[Оо]м|МОм|\d\s?(?:В|А)\b")
    q = _found(t)
    if len(q) != 3 or any(v <= 0 for *_, v in q):
        return None
    key = r"параллел|последоват|тізбектей"
    # the pair is the two neighbours with no connection word between them
    i, = [i for i in (0, 1) if not _has(t[q[i][1]:q[i + 1][0]], key)]
    lo, hi = q[i][0], q[i + 1][1]
    near = min(re.finditer(key, t, re.I),
               key=lambda m: lo - m.end() if m.end() <= lo else m.start() - hi)
    if not near[0].lower().startswith("параллел"):
        return None
    return {"r1": q[i][2], "r2": q[i + 1][2], "r3": q[2 if i == 0 else 0][2]}


# --- photoelectric effect --------------------------------------------------------------------
@_extractor
def _photo(t):
    _need(t, r"кинетик|кинетич", r"эВ")
    _refuse(t, r"красн\w+ границ|қызыл шек")
    work, hc = _one(t, "eV"), _one(t, "eV·nm")
    photon = hc / _one(t, "nm")
    return {"photon": photon, "work": work} if photon >= work else None


# --- ideal gas pressure ----------------------------------------------------------------------
@_extractor
def _gas(t):
    _need(t, r"давлен|қысым", r"кПа")
    (_, _, c), = _found(t, "C")
    if c <= -273:
        return None
    r = re.search(rf"\bR\s*(?:=|≈)\s*{_N}", t)
    return {"V": _one(t, "l"), "n": _one(t, "mol"), "c": c, "R": _value(r) if r else Fr("8.31")}


# --- capacitor discharge ---------------------------------------------------------------------
@_extractor
def _rc(t):
    _need(t, r"разряж|разряд", r"напряжен|кернеу")
    x = _one(t, "s") / (_one(t, "ohm") * _one(t, "F"))
    return {"U": _one(t, "V"), "x": float(x)}


# --- Carnot efficiency -----------------------------------------------------------------------
@_extractor
def _carnot(t):
    _need(t, r"КПД|коэффициент полезного|ПӘК|пайдалы әсер", r"процент|пайыз|%")
    (_, _, a), (_, _, b) = _found(t, "C")
    hot, cold = max(a, b), min(a, b)     # the heater is the hotter one by definition
    return {"hot": hot, "cold": cold} if hot > cold > -273 and hot > 0 else None


# --- thin converging lens, real image --------------------------------------------------------
@_extractor
def _lens(t):
    _need(t, r"линз", r"изображен|кескін")
    _refuse(t, r"рассеива|шашырат|увеличени|ұлғай|мним|жалған")
    q = _found(t, "cm")
    if len(q) != 2:
        return None
    word = re.search(r"фокус|\bF\s*=", t)
    after = [x for x in q if word and x[0] >= word.start()]
    focus = after[0] if after else q[1]
    if not word or (after and focus[0] - word.end() > 40):
        return None
    d = q[0] if focus is q[1] else q[1]
    return {"F": focus[2], "d": d[2]} if d[2] > focus[2] > 0 else None


# --- loop the loop ---------------------------------------------------------------------------
@_extractor
def _loop(t):
    _need(t, r"петл|тұзақ", r"высот|биікт", r"радиус|диаметр")
    _refuse(t, r"скорост|жылдамды")
    r = _one(t, "m")
    return {"r": r / 2 if _has(t, r"диаметр") else r}


# --- radioactive decay -----------------------------------------------------------------------
_TIME = re.compile(rf"{_N}\s?(?P<u>сут|тәулі|дн|ден|күн|час|сағ|мин|лет|год|жыл|сек|с\b)", re.I)
_SAME = {"тәулі": "сут", "дн": "сут", "ден": "сут", "күн": "сут", "сағ": "час",
         "лет": "год", "жыл": "год", "сек": "с"}


@_extractor
def _decay(t):
    _need(t, r"остан|нераспавш|не распад|ыдырамай|қалады", r"ядер|ядро")
    word = re.search(r"полураспад|жартылай\s+ыдырау", t, re.I)
    times = list(_TIME.finditer(t))
    nums = _found(t)
    if not word or len(times) != 2 or len(nums) != 3:
        return None
    if len({_SAME.get(m["u"].lower(), m["u"].lower()) for m in times}) != 1:
        return None
    half = next((m for m in times if m.start() > word.start()), times[-1])
    other, = [m for m in times if m is not half]
    n0, = [v for s, _, v in nums if s not in {m.start() for m in times}]
    if min(n0, _value(half), _value(other)) <= 0:
        return None
    return {"N": n0, "n": _value(other) / _value(half)}


def _decayed(p):
    n = p["n"]
    return p["N"] / 2 ** int(n) if n.denominator == 1 and n <= 64 else float(p["N"]) * 0.5 ** float(n)


# --- perfectly inelastic collision -----------------------------------------------------------
@_extractor
def _collision(t):
    _need(t, r"сцеп|неупруг|слип|вместе|ілініс|серпімсіз|бірге|жабыс", r"скорост|жылдамды")
    a, b = _found(t, "kg")
    v = _one(t, "m/s")
    rest = re.search(r"неподвижн\w*|поко\w*|тыныштық\w*|қозғалмай\w*", t, re.I)
    if not rest or min(a[2], b[2]) <= 0:
        return None
    # An attribute precedes its mass ("неподвижной тележкой 2 кг"), unless it directly follows
    # the mass ("8 кг тыныштықтағы арба") or is an adverb ("2 кг стоит неподвижно").
    before = [m for m in (a, b) if m[1] <= rest.start()]
    after = [m for m in (a, b) if m[0] >= rest.end()]
    trailing = rest[0].lower() in ("неподвижно", "покое", "покоится") or \
        bool(before) and not t[before[-1][1]:rest.start()].strip(" ,")
    target = (before[-1:] or after[:1]) if trailing else (after[:1] or before[-1:])
    still = target[0]
    moving = b if still is a else a
    return {"m": moving[2], "M": still[2], "v": v}


_share = lambda p: p["m"] / (p["m"] + p["M"])

PROGRAMS = {
    "период пружинного маятника": Program(
        _spring, lambda p: 2 * pi * sqrt(p["m"] / p["k"]),
        # mass and stiffness swapped under the root
        {"period_inverted": lambda p: 2 * pi * sqrt(p["k"] / p["m"])}),
    "дальность полёта тела, брошенного под углом": Program(
        _range, lambda p: float(p["v"] ** 2 / p["g"]) * sin(radians(2 * p["a"])),
        # sine of the angle instead of the doubled angle
        {"range_sin2alpha": lambda p: float(p["v"] ** 2 / p["g"]) * sin(radians(p["a"]))}),
    "смешанное соединение резисторов": Program(
        _resistors, lambda p: p["r1"] * p["r2"] / (p["r1"] + p["r2"]) + p["r3"],
        # everything added as if in series
        {"parallel_as_series": lambda p: p["r1"] + p["r2"] + p["r3"]}),
    "фотоэффект": Program(
        _photo, lambda p: p["photon"] - p["work"],
        # work function added instead of subtracted
        {"photoeffect_sign": lambda p: p["photon"] + p["work"]}),
    "уравнение Менделеева — Клапейрона": Program(
        _gas, lambda p: p["n"] * p["R"] * (p["c"] + 273) / p["V"],   # J/litre = kPa
        # Celsius put into the equation of state
        {"celsius_not_kelvin": lambda p: p["n"] * p["R"] * p["c"] / p["V"]}),
    "разрядка конденсатора": Program(
        _rc, lambda p: float(p["U"]) * exp(-p["x"]),
        # charging law instead of discharging
        {"rc_charge_vs_discharge": lambda p: float(p["U"]) * (1 - exp(-p["x"]))}),
    "КПД цикла Карно": Program(
        _carnot, lambda p: 100 * (p["hot"] - p["cold"]) / (p["hot"] + 273),
        # temperatures left in Celsius
        {"carnot_celsius": lambda p: 100 * (p["hot"] - p["cold"]) / p["hot"]}),
    "формула тонкой линзы": Program(
        _lens, lambda p: p["F"] * p["d"] / (p["d"] - p["F"]),
        # 1/f = 1/F + 1/d
        {"lens_formula_sign": lambda p: p["F"] * p["d"] / (p["d"] + p["F"])}),
    "мёртвая петля": Program(
        _loop, lambda p: p["r"] * Fr(5, 2),
        # height of the loop itself, no speed needed at the top
        {"loop_min_height": lambda p: p["r"] * 2}),
    "закон радиоактивного распада": Program(
        _decay, _decayed,
        # divided by twice the number of half-lives
        {"decay_linear": lambda p: p["N"] / (2 * p["n"])}),
    "неупругий удар": Program(
        _collision, lambda p: p["v"] * _share(p),
        # kinetic energy conserved instead of momentum
        {"energy_not_conserved": lambda p: float(p["v"]) * sqrt(_share(p))}),
}
