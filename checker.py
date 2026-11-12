"""Rule-based degree checker for any DegreePath major dataset (data/ucd_*_2026-27.json).

    from checker import Checker
    chk = Checker.load("data/ucd_npb_bs_2026-27.json")
    report = chk.check_plan(history, {"Winter 2027": ["NPB 110A", "STA 100"]})
    print(report.markdown())

A history is a course record in the shape of data/histories/TEMPLATE.json. The checker
verifies prerequisites, unit caps, and which major requirements a plan leaves missing.
It never decides petitions or substitutions; those come in through `equivalents`.
"""
import itertools
import json
import re
from dataclasses import dataclass, field

CODE_RE = re.compile(r"\b(?:([A-Z]{2,4}) )?(\d{1,3}[A-Z]{0,2})\b")
PASS_ONE, PASS_TWO, FULL_TIME = 17, 19, 12


def norm(code):
    m = re.match(r"\s*([A-Za-z]{2,4})[\s-]*0*(\d{1,3})[\s-]*([A-Za-z]{0,3})\s*$", code)
    return f"{m.group(1).upper()} {int(m.group(2)):03d}{m.group(3).upper()}" if m else code.strip().upper()


def prereq_met(text, done, concurrent=()):
    """True/False if a catalog prerequisite string is (not) met by `done`; None if it can't be parsed or
    has conditions that aren't courses (e.g. "Completion of ELWR"), unless the course conditions already fail.
    `concurrent` holds same-term courses, which count where the catalog says "(can be concurrent)"."""
    text = re.split(r"recommended:", text, flags=re.I)[0]
    same_term = {norm(c) for c in re.findall(r"\b([A-Z]{2,4} \d{1,3}[A-Z]{0,2}) \(can be concurrent\)", text)}
    done = set(done) | (same_term & {norm(c) for c in concurrent})
    text = re.sub(r"\(([^()]*;[^()]*)\)", lambda m: "((" + ") and (".join(m.group(1).split(";")) + "))", text)
    clauses = [c for c in re.split(r";(?![^()]*\))", text) if "recommend" not in c.lower()
               and not (re.match(r"\s*or\b", c) and not re.search(r"\b[A-Z]{2,4} \d", c))]
    clauses = [c for c in clauses if c.strip(" .")]
    known = re.compile(r"\b[A-Z]{2,4} \d|consent of (the )?instructor|upper division standing|senior standing", re.I)
    unknown = any(not known.search(c) for c in clauses)
    clauses = [c for c in clauses if known.search(c)]
    if not clauses:
        return None if unknown else True
    s = f"({clauses[0]})"
    for c in clauses[1:]:
        alt = re.match(r"\s*or\b(.*)", c, re.S)
        s = f"({s}) or ({alt.group(1)})" if alt else f"({s}) and ({c})"
    s = re.sub(r"\b[A-D][+-]? or better\b|\{[^}]*\}|\(can be concurrent\)", " ", s)
    s = re.sub(r"consent of (the )?instructor|upper division standing|senior standing", " TRUE ", s, flags=re.I)
    tokens, subject = [], None
    for m in re.finditer(r"\(|\)|,|\band\b|\bor\b|TRUE|" + CODE_RE.pattern, s):
        t = m.group(0)
        if t in ("(", ")", "and", "or", "TRUE"):
            tokens.append({"TRUE": "True"}.get(t, t))
        elif t == ",":
            tokens.append("and")
        else:
            subject = m.group(1) or subject
            if subject:
                tokens.append(str(norm(f"{subject} {m.group(2)}") in done))
    expr, prev = [], None
    for t in tokens:
        operand = t in ("True", "False", "(")
        if operand and prev in ("True", "False", ")"):
            expr.append("and")
        if t in ("and", "or") and prev in (None, "and", "or", "("):
            continue
        if t == ")" and prev in ("and", "or"):
            expr.pop()
        expr.append(t)
        prev = t
    while expr and expr[-1] in ("and", "or"):
        expr.pop()
    try:
        met = bool(eval(" ".join(expr) or "True", {"__builtins__": {}}))
    except SyntaxError:
        return None
    return None if met and unknown else met


def matches(code, pattern):
    """`pattern` is a course code or a range such as "MAT 100-189" (suffix letters allowed)."""
    if m := re.fullmatch(r"([A-Z]{2,4}) (\d+)-(\d+)", pattern):
        subj, num = code.split(" ", 1)
        n = re.match(r"\d+", num)
        return subj == m.group(1) and n is not None and int(m.group(2)) <= int(n.group()) <= int(m.group(3))
    return code == norm(pattern)


def any_match(code, patterns):
    return any(matches(code, p) for p in patterns)


def history_courses(history):
    """(completed, in_progress) course-code sets from a history, with equivalents applied."""
    eq = {norm(k): norm(v) for k, v in history.get("equivalents", {}).items()}
    done, current = set(), set()
    for term in history["terms"]:
        target = current if term.get("status") == "in progress" else done
        for c in term["courses"]:
            code = norm(c["code"] if isinstance(c, dict) else c)
            target.add(eq.get(code, code))
    return done, current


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

    def markdown(self):
        out = ["| Term | Course | Units | Checks |", "| --- | --- | --- | --- |", *self.rows, ""] if self.rows else []
        if self.total_units is not None:
            out.append(f"**Projected total units:** {self.total_units:g} of 180 needed.")
        missing = [f"[{r.id}] {r.name}: {r.missing}" for r in self.results if not r.satisfied]
        out.append("**Still missing:** " + ("; ".join(missing) if missing else "nothing; all major requirements covered"))
        return "\n".join(out)


class Checker:
    def __init__(self, dataset, index=None):
        """`index` (data/ucd_course_index_*.json) adds every other catalog course, e.g. GE courses outside the major."""
        self.data = dataset
        self.courses = {c["code"]: c for c in (index or {}).get("courses", [])}
        self.courses.update({c["code"]: c for c in dataset["courses"]})
        self.requirements = dataset["degree_requirements"]["requirements"]

    @classmethod
    def load(cls, path, index_path=None):
        with open(path) as f:
            dataset = json.load(f)
        index = None
        if index_path:
            with open(index_path) as f:
                index = json.load(f)
        return cls(dataset, index)

    def units_of(self, code):
        m = re.match(r"[\d.]+", self.courses[code]["units"]) if code in self.courses else None
        return float(m.group()) if m else 0.0

    # --- requirement evaluation. Each _eval returns (satisfied, courses used, what is missing).

    def _eval(self, node, done, used, track):
        if isinstance(node, str):
            code = norm(node)
            return (True, [code], "") if code in done else (False, [], code)
        if "all" in node:
            parts = [self._eval(n, done, used, track) for n in node["all"]]
            return (all(p[0] for p in parts), [c for p in parts for c in p[1]],
                    ", ".join(p[2] for p in parts if not p[0]))
        if "any" in node:
            parts = [self._eval(n, done, used, track) for n in node["any"]]
            best = next((p for p in parts if p[0]), None)
            if best:
                return best
            if len(parts) > 5:
                return False, [], f"one of {len(parts)} listed options ({parts[0][2]}, {parts[1][2]}, ...)"
            return False, [], "one of: " + " | ".join(p[2] for p in parts)
        if "choose" in node:
            parts = [self._eval(n, done, used, track) for n in node["of"]]
            ok = [p for p in parts if p[0]][: node["choose"]]
            short = node["choose"] - len(ok)
            return (short <= 0, [c for p in ok for c in p[1]],
                    f"{short} more of the listed options" if short > 0 else "")
        if "by_track" in node:
            if track not in node["by_track"]:
                return False, [], f"track unknown (one of: {', '.join(node['by_track'])})"
            return self._eval(node["by_track"][track], done, used, track)
        if "pick" in node:
            return self._pick([{"n": node["pick"], "from": node["from"], "exclude": node.get("exclude", [])}],
                              node.get("min", []), done, used)
        if "pick_sets" in node:
            return self._pick(node["pick_sets"], node.get("min", []), done, used)
        raise ValueError(f"unknown check node: {node}")

    def _pick(self, sets, mins, done, used):
        """Assign distinct, not-yet-used courses to each set, maximising how many slots and `min` rules are met."""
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
        return not missing, chosen, "; ".join(missing)

    @staticmethod
    def _assignments(pools, sizes, taken=frozenset()):
        if not pools:
            yield []
            return
        pool = [c for c in pools[0] if c not in taken]
        k = min(sizes[0], len(pool))
        combos = itertools.combinations(pool, k) if len(pool) <= 14 else [tuple(pool[:k])]
        for group in combos:
            for rest in Checker._assignments(pools[1:], sizes[1:], taken | set(group)):
                yield [list(group)] + rest

    def audit(self, done, track=None):
        """Evaluate every requirement. Fixed requirements claim courses before elective picks."""
        used, results = set(), {}
        ordered = sorted(self.requirements, key=lambda r: self._is_pick(r["check"], track))
        for r in ordered:
            ok, codes, missing = self._eval(r["check"], done, used, track)
            used |= set(codes)
            results[r["id"]] = Result(r["id"], r["name"], ok, codes, missing)
        return [results[r["id"]] for r in self.requirements]

    @staticmethod
    def _is_pick(node, track):
        if isinstance(node, dict) and "by_track" in node:
            node = node["by_track"].get(track, {})
        return isinstance(node, dict) and ("pick" in node or "pick_sets" in node)

    def check_plan(self, history, plan, unavailable=None):
        """Check a {term: [codes]} plan that starts after everything in `history` (in-progress courses included)."""
        done, current = history_courses(history)
        done |= current
        total = history.get("units_completed")
        if total is not None:
            total += sum(self.units_of(c) for c in current)
        rows, problems = [], []
        for term, codes in plan.items():
            codes = [norm(c) for c in codes]
            term_units = 0.0
            for code in codes:
                if code not in self.courses:
                    rows.append(f"| {term} | {code} | ? | NOT IN CATALOG |")
                    problems.append((term, code, "not in catalog"))
                    continue
                term_units += self.units_of(code)
                met = prereq_met(self.courses[code].get("prerequisites", ""), done, codes)
                notes = [{True: "prereqs met", False: "PREREQS NOT MET", None: "check prereqs by hand"}[met]]
                if met is False:
                    problems.append((term, code, "prerequisites not met"))
                if code in done:
                    notes.append("ALREADY TAKEN")
                    problems.append((term, code, "already taken"))
                if code in (unavailable or {}).get(term, ()):
                    notes.append("NOT OFFERED THIS TERM")
                    problems.append((term, code, "not offered"))
                rows.append(f"| {term} | {code} | {self.courses[code]['units']} | {', '.join(notes)} |")
            cap = ("over the 19-unit Pass Two cap" if term_units > PASS_TWO else
                   "needs Pass Two (over 17)" if term_units > PASS_ONE else
                   "below full-time (12)" if term_units < FULL_TIME else "ok")
            if term_units > PASS_TWO:
                problems.append((term, None, "over unit cap"))
            rows.append(f"| **{term} total** | | **{term_units:g}** | {cap} |")
            if total is not None:
                total += term_units
            done |= set(codes)
        return Report(rows, self.audit(done, history.get("track")), total, problems)


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        sys.exit("usage: python3 checker.py <dataset.json> <history.json>")
    chk = Checker.load(sys.argv[1])
    with open(sys.argv[2]) as f:
        hist = json.load(f)
    done, current = history_courses(hist)
    print(Report([], chk.audit(done | current, hist.get("track")), None, []).markdown())
