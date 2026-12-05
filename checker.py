import itertools
import json
import re
from dataclasses import dataclass, field
from typing import NamedTuple

CODE_RE = re.compile(r"\b(?:([A-Z]{2,4}) )?(\d{1,3}[A-Z]{0,2})\b")
HAS_COURSE_RE = re.compile(r"\b[A-Z]{2,4} \d")
CONSENT_ALT_RE = re.compile(r"[,;]?\s*or consent of (?:the )?instructor", re.I)
CONSENT_RE = re.compile(r"consent of (?:the )?instructor", re.I)
STANDING_RE = re.compile(r"(?:upper[- ]division|senior|junior|graduate|undergraduate) standing", re.I)
COUNT_RE = re.compile(r"\b(?:two|three|four|five|[2-5]) (?:\w+ ){0,2}(?:courses|of)\b", re.I)
SCORE_RE = re.compile(r"\b(?:qualifying )?score of \d+(?: or (?:higher|above|better))?", re.I)
NO_CREDIT_RE = re.compile(r"\b(?:not open|no credit)\b", re.I)
PARTIAL_CREDIT_RE = re.compile(r"same academic field|\bonly\b|\bunits?\b", re.I)
PASS_ONE, PASS_TWO, FULL_TIME = 17, 19, 12
GE_SLOT_UNITS = 4
SEASONS = ("Fall", "Winter", "Spring")
ORDER = {"Winter": 0, "Spring": 1, "Summer": 2, "Fall": 3}
TERM_RE = re.compile(r"(Winter|Spring|Summer|Fall)\b.*?(\d{4})")
MIN_OFFERINGS = 3
EXACT_PICK_POOL_LIMIT = 14


def norm(code):
    m = re.match(r"\s*([A-Za-z]{2,4})[\s-]*0*(\d{1,3})[\s-]*([A-Za-z]{0,3})\s*$", code)
    return f"{m.group(1).upper()} {int(m.group(2)):03d}{m.group(3).upper()}" if m else code.strip().upper()


def quarter(label):
    m = TERM_RE.search(label)
    return (int(m.group(2)), ORDER[m.group(1)]) if m else None


def chronological(plan):
    return sorted(plan.items(), key=lambda item: quarter(item[0]) or (9999, 9))


def codes_in(text):
    codes, subject = set(), None
    for m in CODE_RE.finditer(text or ""):
        subject = m.group(1) or subject
        if subject:
            codes.add(norm(f"{subject} {m.group(2)}"))
    return codes


def no_credit_after(text):
    """Groups of courses; completing every course in any group means this course earns no credit at all."""
    text = re.sub(r"\b([A-Z]{2,4} \d{1,3})([A-Z]{0,2})/([A-Z]{1,2})\b", r"\1\2 or \1\3", text or "")
    groups = set()
    for clause in re.split(r";|\.(?:\s|$)", text):
        if NO_CREDIT_RE.search(clause) and not PARTIAL_CREDIT_RE.search(clause) and (codes := codes_in(clause)):
            groups |= {frozenset(codes)} if re.search(r"\bboth\b", clause, re.I) else {frozenset({c}) for c in codes}
    return groups


def _extract_concurrent(text):
    """Courses the text allows in the same quarter: "ECS 020 (can be concurrent)" or "{ can be concurrent }"."""
    return {norm(c) for c in re.findall(r"\b([A-Z]{2,4} \d{1,3}[A-Z]{0,2}) [({]\s*can be concurrent\s*[)}]", text)}


def _split_prereq_clauses(text):
    """The text's top-level ";" clauses, dropping consent alternatives and recommended-only clauses."""
    text = CONSENT_ALT_RE.sub(" ", text)
    text = re.sub(r"\(([^()]*;[^()]*)\)", lambda m: "((" + ") and (".join(m.group(1).split(";")) + "))", text)
    clauses = []
    for c in re.split(r";(?![^()]*\))", text):
        low = c.lower()
        if "recommend" in low or "not required" in low or "helpful" in low:
            continue
        if c.strip(" ."):
            clauses.append(c)
    return clauses


def _clauses_to_expr_text(clauses):
    """Clauses joined by "and" (or "or" for a clause starting with it), with non-course conditions as UNKNOWN."""
    s = None
    for c in clauses:
        alt = re.match(r"\s*or\b(.*)", c, re.S)
        piece = " UNKNOWN " if not HAS_COURSE_RE.search(c) or COUNT_RE.search(c) else (alt.group(1) if alt else c)
        if s is None:
            s = f"({piece})"
        elif alt:
            s = f"({s}) or ({piece})"
        else:
            s = f"({s}) and ({piece})"
    s = re.sub(r"\b[A-D][+-]? or better\b|\{[^}]*\}|\(can be concurrent\)", " ", s)
    s = CONSENT_RE.sub(" UNKNOWN ", s)
    return STANDING_RE.sub(" UNKNOWN ", s)


def _tokenize_prereqs(expr_text, done):
    """Parens, commas, connectives and UNKNOWN as-is; each course code as "True"/"False" for whether it's done."""
    tokens, subject = [], None
    for m in re.finditer(r"\(|\)|,|\band\b|\bor\b|\bUNKNOWN\b|" + CODE_RE.pattern, expr_text):
        t = m.group(0)
        if t in ("(", ")", ",", "and", "or", "UNKNOWN"):
            tokens.append(t)
        else:
            subject = m.group(1) or subject
            if subject:
                tokens.append(str(norm(f"{subject} {m.group(2)}") in done))
    return tokens


def _prune_empty_parens(tokens):
    """Drop groups holding only connectives and commas, such as "( )" left after removing a grade note."""
    cleaned = []
    for t in tokens:
        if t == ")":
            i = len(cleaned) - 1
            while i >= 0 and cleaned[i] in ("and", "or", ","):
                i -= 1
            if i >= 0 and cleaned[i] == "(":
                del cleaned[i:]
                continue
        cleaned.append(t)
    return cleaned


def _resolve_commas(tokens):
    """Each comma takes the next connective at its depth ("A, B, or C" is an or), else "and"."""
    resolved = []
    for i, t in enumerate(tokens):
        if t != ",":
            resolved.append(t)
            continue
        depth, conn = 0, "and"
        for u in tokens[i + 1:]:
            if u == "(":
                depth += 1
            elif u == ")":
                if depth == 0:
                    break
                depth -= 1
            elif depth == 0 and u in ("and", "or"):
                conn = u
                break
        resolved.append(conn)
    return resolved


def _assemble_bool_expr(tokens):
    """A Python boolean expression: "and" between adjacent operands, stray connectives dropped; "True" if empty."""
    expr, prev = [], None
    for t in tokens:
        operand = t in ("True", "False", "UNKNOWN", "(")
        if operand and prev in ("True", "False", "UNKNOWN", ")"):
            expr.append("and")
        if t in ("and", "or") and prev in (None, "and", "or", "("):
            continue
        if t == ")" and prev in ("and", "or"):
            expr.pop()
        expr.append(t)
        prev = t
    while expr and expr[-1] in ("and", "or"):
        expr.pop()
    return " ".join(expr) or "True"


def _eval_tristate(src):
    """True or False if the result doesn't depend on UNKNOWN, else None (also None if `src` doesn't parse)."""
    try:
        if_unknown_met = bool(eval(src, {"__builtins__": {}, "UNKNOWN": True}))
        if_unknown_unmet = bool(eval(src, {"__builtins__": {}, "UNKNOWN": False}))
    except SyntaxError:
        return None
    return if_unknown_met if if_unknown_met == if_unknown_unmet else None


def prereq_met(text, done, concurrent=()):
    text = re.split(r"recommended:", text, flags=re.I)[0]
    text = re.sub(r"[^;,.()]*\bpreferred\b", " ", text, flags=re.I)
    text = SCORE_RE.sub(" UNKNOWN ", text)
    done = set(done) | (_extract_concurrent(text) & {norm(c) for c in concurrent})
    clauses = _split_prereq_clauses(text)
    if not clauses:
        return True
    tokens = _tokenize_prereqs(_clauses_to_expr_text(clauses), done)
    return _eval_tristate(_assemble_bool_expr(_resolve_commas(_prune_empty_parens(tokens))))


def matches(code, pattern):
    if m := re.fullmatch(r"([A-Z]{2,4}) (\d+)-(\d+)", pattern):
        subj, _, num = code.partition(" ")
        n = re.match(r"\d+", num)
        return subj == m.group(1) and n is not None and int(m.group(2)) <= int(n.group()) <= int(m.group(3))
    return code == norm(pattern)


def any_match(code, patterns):
    return any(matches(code, p) for p in patterns)


def history_courses(history):
    eq = {norm(k): norm(v) for k, v in history.get("equivalents", {}).items()}
    done, current = set(), set()
    for term in history["terms"]:
        target = current if term.get("status") == "in progress" else done
        for c in term["courses"]:
            code = norm(c)
            target.add(eq.get(code, code))
    return done, current


def _track_names(node):
    if isinstance(node, list):
        return [t for n in node for t in _track_names(n)]
    if isinstance(node, dict):
        return [*node.get("by_track", {}), *_track_names(list(node.values()))]
    return []


def _is_pick(node):
    return isinstance(node, dict) and ("pick" in node or "pick_sets" in node)


class Eval(NamedTuple):
    satisfied: bool
    used: list
    missing: str


class Issue(NamedTuple):
    term: str
    code: str | None
    why: str

    def __str__(self):
        return f"{self.term}: {self.code} {self.why}" if self.code else f"{self.term}: {self.why}"


@dataclass
class Result:
    id: str
    name: str
    satisfied: bool
    used: list = field(default_factory=list)
    missing: str = ""


@dataclass
class Report:
    rows: list
    results: list
    total_units: float | None
    problems: list
    warnings: list = field(default_factory=list)
    term_units: dict = field(default_factory=dict)

    def markdown(self):
        out = ["| Term | Course | Units | Checks |", "| --- | --- | --- | --- |", *self.rows, ""] if self.rows else []
        if self.total_units is not None:
            out.append(f"**Projected total units:** {self.total_units:g} of 180 needed.")
        missing = [f"[{r.id}] {r.name}: {r.missing}" for r in self.results if not r.satisfied]
        out.append("**Still missing:** " + ("; ".join(missing) if missing else "nothing; all major requirements covered"))
        return "\n".join(out)


class Checker:
    def __init__(self, dataset, catalog_index=None):
        self.data = dataset
        self.courses = {c["code"]: c for c in (catalog_index or {}).get("courses", [])}
        self.courses.update({c["code"]: c for c in dataset["courses"]})
        self.requirements = dataset["degree_requirements"]["requirements"]
        self.tracks = list(dict.fromkeys(_track_names([r["check"] for r in self.requirements])))
        self.twins, self.no_credit = {}, {}
        for c in dataset["courses"]:
            for twin in codes_in(c.get("cross_listing")) - {c["code"]}:
                self.twins.setdefault(c["code"], set()).add(twin)
                self.twins.setdefault(twin, set()).add(c["code"])
            if blockers := no_credit_after(c.get("credit_limitations")):
                self.no_credit[c["code"]] = blockers

    def credit_blocker(self, code, taken):
        """Why `code` would earn no credit for a student who has `taken` these courses, or None."""
        if twin := sorted(self.twins.get(code, set()) & taken):
            return f"already taken as {twin[0]}"
        if met := sorted(sorted(g) for g in self.no_credit.get(code, ()) if g <= taken):
            return "no credit after " + " and ".join(met[0])
        return None

    @classmethod
    def load(cls, path, catalog_index_path=None):
        with open(path) as f:
            dataset = json.load(f)
        catalog_index = None
        if catalog_index_path:
            with open(catalog_index_path) as f:
                catalog_index = json.load(f)
        return cls(dataset, catalog_index)

    def units_of(self, code):
        m = re.match(r"[\d.]+", self.courses[code]["units"]) if code in self.courses else None
        return float(m.group()) if m else 0.0

    def _eval(self, node, done, used, track):
        if isinstance(node, str):
            code = norm(node)
            return Eval(True, [code], "") if code in done else Eval(False, [], code)
        if "all" in node:
            parts = [self._eval(n, done, used, track) for n in node["all"]]
            return Eval(all(p.satisfied for p in parts), [c for p in parts for c in p.used],
                        ", ".join(p.missing for p in parts if not p.satisfied))
        if "any" in node:
            parts = [self._eval(n, done, used, track) for n in node["any"]]
            if best := next((p for p in parts if p.satisfied), None):
                return best
            if len(parts) > 5:
                return Eval(False, [], f"one of {len(parts)} listed options ({parts[0].missing}, {parts[1].missing}, ...)")
            return Eval(False, [], "one of: " + " | ".join(p.missing for p in parts))
        if "choose" in node:
            parts = [self._eval(n, done, used, track) for n in node["of"]]
            ok = [p for p in parts if p.satisfied][: node["choose"]]
            short = node["choose"] - len(ok)
            return Eval(short <= 0, [c for p in ok for c in p.used],
                        f"{short} more of the listed options" if short > 0 else "")
        if "by_track" in node:
            if track not in node["by_track"]:
                return Eval(False, [], f"track unknown (one of: {', '.join(node['by_track'])})")
            return self._eval(node["by_track"][track], done, used, track)
        if "pick" in node:
            return self._pick([{"n": node["pick"], "from": node["from"], "exclude": node.get("exclude", [])}],
                              node.get("min", []), done, used)
        if "pick_sets" in node:
            return self._pick(node["pick_sets"], node.get("min", []), done, used)
        raise ValueError(f"unknown check node: {node}")

    def _pick(self, sets, mins, done, used):
        pools = [sorted(c for c in done - used if any_match(c, s["from"]) and not any_match(c, s.get("exclude", [])))
                 for s in sets]
        best = None
        for combo in self._assignments(pools, [s["n"] for s in sets]):
            chosen = [c for group in combo for c in group]
            filled = sum(len(g) for g in combo)
            min_short = sum(max(0, m["n"] - sum(any_match(c, m["from"]) for c in chosen)) for m in mins)
            score = (filled - min_short, filled)
            if best is None or score > best[0]:
                best = (score, combo, min_short)
        _, combo, min_short = best
        missing = [f"{s['n'] - len(g)} more {s.get('label', 'elective')}(s)" for s, g in zip(sets, combo)
                   if len(g) < s["n"]]
        chosen = [c for g in combo for c in g]
        for m in mins:
            have = sum(any_match(c, m["from"]) for c in chosen)
            if have < m["n"]:
                missing.append(f"{m['n'] - have} more {m['label']}")
        return Eval(not missing, chosen, "; ".join(missing))

    @staticmethod
    def _assignments(pools, sizes, taken=frozenset()):
        if not pools:
            yield []
            return
        pool = [c for c in pools[0] if c not in taken]
        k = min(sizes[0], len(pool))
        combos = itertools.combinations(pool, k) if len(pool) <= EXACT_PICK_POOL_LIMIT else [tuple(pool[:k])]
        for group in combos:
            for rest in Checker._assignments(pools[1:], sizes[1:], taken | set(group)):
                yield [list(group)] + rest

    def audit(self, done, track=None):
        checks = [(r, self._on_track(r["check"], track)) for r in self.requirements]
        checks = [(r, check) for r, check in checks if check is not None]
        fixed = [(r, check) for r, check in checks if not _is_pick(check)]
        electives = [(r, check) for r, check in checks if _is_pick(check)]
        used, results = set(), {}
        for r, check in fixed + electives:
            outcome = self._eval(check, done, used, track)
            used |= set(outcome.used)
            results[r["id"]] = Result(r["id"], r["name"], *outcome)
        return [results[r["id"]] for r, _ in checks]

    @staticmethod
    def _on_track(check, track):
        if isinstance(check, dict) and track in check.get("by_track", {}):
            return check["by_track"][track]
        return check

    def check_plan(self, history, plan, terms=None, ge_slots=None):
        done, current = history_courses(history)
        done |= current
        taken = done | {norm(c) for t in history["terms"] for c in t["courses"]}
        total = history.get("units_completed")
        if total is not None:
            total += sum(self.units_of(c) for c in current)
        rows, problems, warnings, units_by_term = [], [], [], {}
        if terms is not None:
            problems += [Issue(t, None, "quarter missing from plan") for t in terms if t not in plan]
            problems += [Issue(t, None, "quarter not requested") for t in plan if t not in terms]
        for term, codes in chronological(plan):
            codes = [norm(c) for c in codes]
            season = term.split()[0] if term.split() else ""
            ge = (ge_slots or {}).get(term, 0)
            term_units = float(GE_SLOT_UNITS * ge)
            seen = set()
            for code in codes:
                row, issues, cautions, units = self._check_term_course(term, code, codes, season, done, taken, seen)
                rows.append(row)
                problems += issues
                warnings += cautions
                term_units += units
                seen.add(code)
            rows += [f"| {term} | GE course (student's choice) | {GE_SLOT_UNITS} | |"] * ge
            if term_units > PASS_TWO:
                problems.append(Issue(term, None, "over unit cap"))
            rows.append(f"| **{term} total** | | **{term_units:g}** | {_term_cap_status(term_units)} |")
            units_by_term[term] = term_units
            if total is not None:
                total += term_units
            done |= set(codes)
            taken |= set(codes)
        return Report(rows, self.audit(done, history.get("track")), total, problems, warnings, units_by_term)

    def _check_term_course(self, term, code, codes, season, done, taken, seen):
        """(row, problems, warnings, units) for one planned course; `seen` holds the courses earlier in its term."""
        if code not in self.courses:
            return f"| {term} | {code} | ? | NOT IN CATALOG |", [Issue(term, code, "not in catalog")], [], 0.0
        course = self.courses[code]
        repeatable = bool(course.get("repeat_credit"))
        dup_in_term = code in seen and not repeatable
        problems, warnings = [], []
        met = prereq_met(course.get("prerequisites", ""), done, codes)
        notes = [{True: "prereqs met", False: "PREREQS NOT MET", None: "check prereqs by hand"}[met]]
        if met is False:
            problems.append(Issue(term, code, "prerequisites not met"))
        if (code in taken or code in seen) and not repeatable:
            notes.append("ALREADY TAKEN")
            problems.append(Issue(term, code, "already taken"))
        elif blocker := self.credit_blocker(code, taken):
            notes.append(blocker.upper())
            problems.append(Issue(term, code, blocker))
        offered = course.get("offered") or []
        if season in SEASONS and len(offered) >= MIN_OFFERINGS and not any(q.startswith(season) for q in offered):
            notes.append(f"NOT OFFERED IN {season.upper()} RECENTLY")
            warnings.append(Issue(term, code, f"not offered in {season} recently"))
        units_cell = "0" if dup_in_term else course["units"]
        row = f"| {term} | {code} | {units_cell} | {', '.join(notes)} |"
        return row, problems, warnings, 0.0 if dup_in_term else self.units_of(code)


def _term_cap_status(term_units):
    return ("over the 19-unit Pass Two cap" if term_units > PASS_TWO else
            "needs Pass Two (over 17)" if term_units > PASS_ONE else
            "below full-time (12)" if term_units < FULL_TIME else "ok")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        sys.exit("usage: python3 checker.py <dataset.json> <history.json>")
    chk = Checker.load(sys.argv[1])
    with open(sys.argv[2]) as f:
        hist = json.load(f)
    done, current = history_courses(hist)
    print(Report([], chk.audit(done | current, hist.get("track")), None, []).markdown())
