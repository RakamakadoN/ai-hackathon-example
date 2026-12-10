"""Chemistry subject programs (RU/KK): extract parameters, solve, and reproduce misconceptions.

Standard library only. Every extractor returns None when the text is unclear or out of bounds.
"""
from __future__ import annotations

import re
from fractions import Fraction
from math import log10, sqrt

from . import Program

# ---------------------------------------------------------------- text helpers
_TR = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺−–—  ", "0123456789" "0123456789" "-+---  ")
_NUM = r"[-+]?\d{1,12}(?:[.,]\d{1,12})?"
_NB = r"(?<![\d.,])"  # a number must not start in the middle of another one

AR = {  # atomic masses (school table)
    "H": 1, "Li": 7, "C": 12, "N": 14, "O": 16, "F": 19, "Na": 23, "Mg": 24, "Al": 27, "Si": 28,
    "P": 31, "S": 32, "Cl": Fraction(71, 2), "K": 39, "Ca": 40, "Cr": 52, "Mn": 55, "Fe": 56,
    "Cu": 64, "Zn": 65, "Br": 80, "Ag": 108, "I": 127, "Ba": 137, "Pb": 207,
}


def norm(text: str) -> str:
    return text.translate(_TR) if isinstance(text, str) and len(text) < 2000 else ""


def fr(s: str) -> Fraction:
    return Fraction(s.replace(",", ".").replace("+", ""))


def first(pattern: str, t: str, flags: int = 0):
    m = re.search(pattern, t, flags)
    return fr(m.group(1)) if m else None


def formula_comp(f: str):
    """Element counts of a formula such as Ca3(PO4)2 (None if malformed)."""
    if not 0 < len(f) <= 40 or not re.fullmatch(r"[A-Za-z0-9()]+", f):
        return None
    stack = [{}]
    for m in re.finditer(r"([A-Z][a-z]?)(\d{0,3})|(\()|\)(\d{0,3})|(.)", f):
        if m[1]:
            if m[1] not in AR:
                return None
            stack[-1][m[1]] = stack[-1].get(m[1], 0) + int(m[2] or 1)
        elif m[3]:
            stack.append({})
        elif m[5] is None:  # closing bracket
            if len(stack) < 2:
                return None
            top = stack.pop()
            for k, v in top.items():
                stack[-1][k] = stack[-1].get(k, 0) + v * int(m[4] or 1)
        else:
            return None
    return stack[0] if len(stack) == 1 and stack[0] else None


def occurrences(f: str, el: str) -> int:
    """How many times the element symbol is written in the formula (subscripts ignored)."""
    return len(re.findall(rf"{el}(?![a-z])", f))


def molar_mass(comp: dict) -> Fraction:
    return sum(Fraction(AR[e]) * n for e, n in comp.items())


def sci(pattern_prefix: str, t: str):
    """Number written as a·10^b after a prefix regex; plain number also accepted."""
    m = re.search(pattern_prefix + rf"\s*({_NUM})(?:\s*[·*×x]\s*10\s*\^?\s*\(?\s*([-+]?\d{{1,2}}))?", t)
    if not m:
        return None
    return fr(m[1]) * (Fraction(10) ** int(m[2]) if m[2] else 1)


def conc_values(t: str):
    return [fr(x) for x in re.findall(rf"{_NB}({_NUM})\s*моль\s*/\s*л", t)]


def small(x: Fraction | None, lo, hi) -> bool:
    return x is not None and lo <= x <= hi


# ---------------------------------------------------------------- 1. Faraday
_METALS = (  # (stem regex, symbol, M, default charge or None when ambiguous)
    (r"мед[ьиін]|мыс|(?-i:Cu(?![a-z]))", "Cu", Fraction(127, 2), 2),
    (r"желез|темір|(?-i:Fe(?![a-z]))", "Fe", 56, None),
    (r"алюмин|(?-i:Al(?![a-z]))", "Al", 27, 3),
    (r"никел|(?-i:Ni(?![a-z]))", "Ni", Fraction(587, 10), 2),
    (r"цинк|мырыш|(?-i:Zn(?![a-z]))", "Zn", Fraction(654, 10), 2),
    (r"серебр|күміс|(?-i:Ag(?![a-z]))", "Ag", 108, 1),
    (r"свинц|қорғасын|(?-i:Pb(?![a-z]))", "Pb", 207, 2),
)


def faraday_extract(task, lang):
    t = norm(task)
    cur = first(rf"{_NB}({_NUM})\s*[АAа]\b", t)
    time = None
    for unit, k in ((r"мин", 60), (r"сағат|час|ч\b|h\b", 3600), (r"сек|с\b|s\b", 1)):
        v = first(rf"{_NB}({_NUM})\s*(?:{unit})", t)
        if v is not None:
            time = v * k
            break
    metal = [m for m in _METALS if re.search(m[0], t, re.I)]
    if len(metal) != 1 or not small(cur, Fraction(1, 1000), 10**5) or not small(time, 1, 10**7):
        return None
    _, sym, mass, z = metal[0]
    ion = re.search(rf"{sym}\s*(\d)\+", t) or re.search(r"\((I{1,3}|IV)\)", t)  # Fe3+, (III)
    if ion:
        z = int(ion[1]) if ion[1].isdigit() else {"I": 1, "II": 2, "III": 3, "IV": 4}[ion[1]]
    if z is None:
        return None
    f = first(r"F\s*=\s*(" + _NUM + ")", t) or Fraction(96500)
    return {"I": cur, "t": time, "M": Fraction(mass), "z": z, "F": f}


PROG_FARADAY = Program(
    faraday_extract,
    lambda p: p["I"] * p["t"] * p["M"] / (p["z"] * p["F"]),
    {"faraday_charge_number": lambda p: p["I"] * p["t"] * p["M"] / p["F"]},  # ion charge ignored
)


# ---------------------------------------------------------------- 2. Hess
def hess_extract(task, lang):
    t = norm(task)
    seg = re.search(r":\s*(.*?)(?:\.\s|\.$)", t)
    if not seg:
        return None
    dh = {}
    for item in seg[1].split(";"):
        m = re.match(rf"\s*([A-Z][A-Za-z0-9()]*?)(?:\([^\W\d_]{{1,3}}\))?\s+({_NUM})", item)
        if m:
            dh[m[1]] = fr(m[2])
    fuels = [f for f in dh if f not in ("CO2", "H2O")]
    mass = first(rf"{_NB}({_NUM})\s*г(?![/\w])", t[seg.end():])
    if "CO2" not in dh or "H2O" not in dh or len(fuels) != 1 or not small(mass, Fraction(1, 100), 10**6):
        return None
    comp = formula_comp(fuels[0])
    if not comp or set(comp) - {"C", "H", "O"} or "C" not in comp or "H" not in comp:
        return None
    return {"c": comp["C"], "h": comp["H"], "o": comp.get("O", 0), "dh": dh, "fuel": fuels[0],
            "n": mass / molar_mass(comp)}


def _hess(p, nco2, nh2o):
    d = p["dh"]
    return p["n"] * (-(nco2 * d["CO2"] + nh2o * d["H2O"] - d[p["fuel"]]))


PROG_HESS = Program(
    hess_extract,
    lambda p: _hess(p, p["c"], Fraction(p["h"], 2)),
    {"hess_coefficients": lambda p: _hess(p, 1, 1)},  # stoichiometric coefficients dropped
)


# ---------------------------------------------------------------- 3. Equilibrium constant
_TERM = r"\d{0,2}[A-Z][A-Za-z0-9()]*"


def _side(tokens):
    out = []
    for tok in tokens:
        if tok == "+":
            continue
        m = re.fullmatch(rf"(\d{{0,2}})([A-Z][A-Za-z0-9()]*)", tok)
        if not m:
            break
        out.append((int(m[1] or 1), m[2]))
    return out


def kc_extract(task, lang):
    t = norm(task)
    arrow = re.search(r"⇌|<=>|⇄|↔|<->", t)
    if not arrow:
        return None
    left = _side(reversed(t[:arrow.start()].split()[-8:]))
    right = _side(t[arrow.end():].split()[:8])
    # walk the left side from the arrow outwards, keep original order
    left = left[::-1]
    conc = {k: fr(v) for k, v in re.findall(rf"\[([A-Za-z0-9()]+)\]\s*=\s*({_NUM})", t)}
    if not left or not right:
        return None
    species = left + right
    if any(s not in conc or conc[s] <= 0 for _, s in species) or len(set(s for _, s in species)) != len(species):
        return None
    return {"react": left, "prod": right, "conc": conc}


def _kc(p, exact=True):
    k = Fraction(1)
    for side, sign in ((p["prod"], 1), (p["react"], -1)):
        for nu, s in side:
            k *= p["conc"][s] ** ((nu if exact else 1) * sign)
    return k


PROG_KC = Program(kc_extract, _kc, {"kc_exponents": lambda p: _kc(p, False)})  # coefficients not used as powers


# ---------------------------------------------------------------- 4. Gas volume
def gas_extract(task, lang):
    t = norm(task)
    n = first(rf"{_NB}({_NUM})\s*моль(?![/\w·])", t)
    celsius = first(rf"{_NB}({_NUM})\s*°\s*[CС]", t)
    kelvin = first(rf"{_NB}({_NUM})\s*(?:К|K)\b(?!\s*\))", t) if celsius is None else None
    temp = celsius + 273 if celsius is not None else kelvin
    p = None
    for unit, k in ((r"кПа|kPa", 1), (r"МПа|MPa", 1000), (r"Па|Pa", Fraction(1, 1000)), (r"атм|atm", Fraction(101325, 1000))):
        v = first(rf"{_NB}({_NUM})\s*(?:{unit})\b", t)
        if v is not None:
            p = v * k
            break
    r = first(r"R\s*=\s*(" + _NUM + ")", t) or Fraction(831, 100)
    if not (small(n, Fraction(1, 1000), 10**6) and small(temp, 1, 10**5) and small(p, Fraction(1, 1000), 10**7)):
        return None
    return {"n": n, "T": temp, "p": p, "R": r}


PROG_GAS = Program(
    gas_extract,
    lambda q: q["n"] * q["R"] * q["T"] / q["p"],  # litres when p is in kPa and R in J/(mol K)
    {"stp_misuse": lambda q: q["n"] * Fraction(224, 10)},  # molar volume 22.4 L/mol used at any T, p
)


# ---------------------------------------------------------------- 5. Dilution
def dil_extract(task, lang):
    t = norm(task)
    c = conc_values(t)
    v = re.findall(rf"{_NB}({_NUM})\s*(?:мл|ml)\b", t)
    if len(c) != 2 or len(v) != 1 or not c[0] > c[1] > 0 or not small(fr(v[0]), Fraction(1, 100), 10**7):
        return None
    return {"c1": c[0], "c2": c[1], "v1": fr(v[0])}


PROG_DIL = Program(
    dil_extract,
    lambda p: p["v1"] * (p["c1"] / p["c2"] - 1),  # water to add, mL
    {"dilution_total_vs_added": lambda p: p["v1"] * p["c1"] / p["c2"]},  # final volume given as added water
)


# ---------------------------------------------------------------- 6. Moles and particles
def particles_extract(task, lang):
    t = norm(task)
    if not re.search(r"10\s*\^?\s*23", t):
        return None
    mass = first(rf"{_NB}({_NUM})\s*г(?![/\w])", t)
    forms = [f for f in re.findall(r"\(([A-Z(][A-Za-z0-9()]*)\)", t) if formula_comp(f)]
    na = first(r"N_?A\s*=\s*(" + _NUM + r")\s*[·*×x]\s*10", t) or Fraction(602, 100)
    if len(forms) != 1 or not small(mass, Fraction(1, 1000), 10**7):
        return None
    return {"m": mass, "M": molar_mass(formula_comp(forms[0])), "na": na}


PROG_PARTICLES = Program(
    particles_extract,
    lambda p: p["m"] / p["M"] * p["na"],  # multiplier of 1e23
    {"moles_inverted": lambda p: p["M"] / p["m"] * p["na"]},  # n = M/m
)


# ---------------------------------------------------------------- 7. Weak acid pH
def weak_extract(task, lang):
    t = norm(task)
    c = conc_values(t)
    ka = sci(r"K\S{0,2}\s*=", t)
    if len(c) != 1 or not small(c[0], Fraction(1, 10**6), 100) or not small(ka, Fraction(1, 10**20), 1):
        return None
    return {"c": c[0], "ka": ka}


PROG_WEAK = Program(
    weak_extract,
    lambda p: -0.5 * log10(float(p["ka"] * p["c"])),  # [H+] = sqrt(Ka*c)
    {"weak_acid_as_strong": lambda p: -log10(float(p["c"]))},  # full dissociation assumed
)


# ---------------------------------------------------------------- 8. Mass fraction
def mass_fraction_extract(task, lang):
    t = norm(task)
    toks = []
    for m in re.finditer(r"(?<![A-Za-zА-Яа-я])[A-Z(][A-Za-z0-9()]*", t):
        tok = m[0]
        if tok != "M" and formula_comp(tok):
            toks.append(tok)
    elems = [x for x in toks if x in AR]
    forms = [x for x in toks if x not in AR]
    if len(elems) != 1 or len(forms) != 1:
        return None
    comp = formula_comp(forms[0])
    el = elems[0]
    if el not in comp:
        return None
    m = first(rf"{_NB}({_NUM})\s*г\s*/\s*моль", t)
    mass = m if m is not None else molar_mass(comp)
    if not small(mass, 1, 10**6):
        return None
    return {"el": el, "count": comp[el], "occ": occurrences(forms[0], el), "M": mass}


PROG_MASSFRAC = Program(
    mass_fraction_extract,
    lambda p: 100 * p["count"] * Fraction(AR[p["el"]]) / p["M"],
    {"mass_fraction_index": lambda p: 100 * p["occ"] * Fraction(AR[p["el"]]) / p["M"]},  # subscripts ignored
)


# ---------------------------------------------------------------- 9. Limiting reagent
def _reaction_terms(side: str):
    out = []
    for part in side.split("+"):
        m = re.fullmatch(r"\s*(\d{0,2})\s*([A-Z][A-Za-z0-9()]*)\s*", part)
        if not m:
            return None
        out.append((int(m[1] or 1), m[2]))
    return out


def limiting_extract(task, lang):
    t = norm(task)
    m = re.search(r"([^\s+]+(?:\s*\+\s*[^\s+]+)*)\s*(?:→|->|=>|=)\s*([^\s+]+(?:\s*\+\s*[^\s+]+)*)", t[:1500])
    if not m:
        return None
    react, prod = _reaction_terms(m[1]), _reaction_terms(m[2])
    if not react or not prod or len(react) != 2:
        return None
    masses = {f: fr(x) for x, f in re.findall(rf"{_NB}({_NUM})\s*г\s+([A-Z][A-Za-z0-9()]*)", t)}
    if any(s not in masses for _, s in react):
        return None
    target = [f for f in re.findall(r"\(([A-Z(][A-Za-z0-9()]*)\)", t) if any(f == s for _, s in prod)]
    if len(target) != 1:
        return None
    nu_p = dict((s, n) for n, s in prod)[target[0]]
    comps = {s: formula_comp(s) for _, s in react + prod}
    if any(c is None for c in comps.values()) or any(masses[s] <= 0 or masses[s] > 10**7 for _, s in react):
        return None
    ratio = [masses[s] / molar_mass(comps[s]) / nu for nu, s in react]  # moles of reaction extent
    return {"ratio": ratio, "nu_p": nu_p, "Mp": molar_mass(comps[target[0]])}


PROG_LIMIT = Program(
    limiting_extract,
    lambda p: min(p["ratio"]) * p["nu_p"] * p["Mp"],
    {"limiting_reagent": lambda p: max(p["ratio"]) * p["nu_p"] * p["Mp"]},  # reagent in excess used
)


# ---------------------------------------------------------------- 10. Strong acid pH
_ACIDS = {"HCl": 1, "HBr": 1, "HI": 1, "HNO3": 1, "HClO4": 1, "H2SO4": 2}


def strong_extract(task, lang):
    t = norm(task)
    acid = [a for a in _ACIDS if re.search(rf"(?<![A-Za-z]){a}(?![A-Za-z0-9])", t)]
    c = conc_values(t)
    dil = first(rf"(?:в|ү)?\s*{_NB}({_NUM})\s*(?:раз|есе)", t) or Fraction(1)
    if len(acid) != 1 or len(c) != 1 or not small(c[0], Fraction(1, 10**9), 100) or not small(dil, 1, 10**9):
        return None
    return {"c": c[0], "h": _ACIDS[acid[0]], "dil": dil}


def _strong(p, h, dil):
    return -log10(float(p["c"] * h / dil))


PROG_STRONG = Program(
    strong_extract,
    lambda p: _strong(p, p["h"], p["dil"]),
    {
        "ph_diprotic": lambda p: _strong(p, 1, p["dil"]),  # second proton ignored
        "ph_dilution": lambda p: _strong(p, p["h"], 1),  # dilution ignored
    },
)


# ---------------------------------------------------------------- 11. First-order kinetics
def kinetics_extract(task, lang):
    t = norm(task)
    k = first(rf"{_NB}({_NUM})\s*мин-1", t)
    c0 = first(rf"{_NB}({_NUM})\s*моль\s*/\s*л", t)
    tm = first(rf"{_NB}({_NUM})\s*мин(?!-)", t)
    if not (small(k, Fraction(1, 10**6), 100) and small(c0, Fraction(1, 10**6), 10**4) and small(tm, 0, 10**5)):
        return None
    return {"k": k, "c0": c0, "t": tm}


PROG_KINETICS = Program(
    kinetics_extract,
    lambda p: float(p["c0"]) * 2.718281828459045 ** (-float(p["k"] * p["t"])),
    {"first_order_linear": lambda p: p["c0"] * (1 - p["k"] * p["t"])},  # C = C0(1 - kt) instead of exponent
)


PROGRAMS = {
    "законы Фарадея": PROG_FARADAY,
    "закон Гесса": PROG_HESS,
    "константа равновесия": PROG_KC,
    "объём газа при нестандартных условиях": PROG_GAS,
    "разбавление растворов": PROG_DIL,
    "количество вещества и число частиц": PROG_PARTICLES,
    "pH слабой кислоты": PROG_WEAK,
    "массовая доля элемента": PROG_MASSFRAC,
    "расчёт по недостатку": PROG_LIMIT,
    "pH сильной кислоты": PROG_STRONG,
    "кинетика первого порядка": PROG_KINETICS,
}
