#!/usr/bin/env python3
"""
EXAM DATESHEET GENERATION  --  Constraint Satisfaction Problem (CSP)
Department of Computer Science, Terminal Exams, Fall 2026

Solver : Backtracking Search  +  AC-3 (Arc Consistency)  [MAC]
         heuristics: Most Constrained Variable (MRV, degree tie-break),
                     Least Constrained Value (LCV)

CSP MODEL (see lecture "CSPs I", factor graphs with 0/1 factors)
-----------------------------------------------------------------
Variable  : one per exam paper            (e.g. "CS-322 SC R")
Domain    : (day, slot, room)             28-Dec-2026 .. 08-Jan-2027,
                                           2 slots, rooms {201, 217, 235}
Binary constraints between every pair of papers A, B:
  C1 room     : A and B never use the same (day, slot, room)
  C2 colour   : papers of the same colour (semester) are on different days
  C3 pair     : R and S sections of the same course sit the paper in the
                same (day, slot) but in different rooms (as in the sample)
  C4 repeater : a repeater paper (white colour) is never in the same
                (day, slot) as papers of the semesters its students come from

Usage:  python datesheet_generator.py            (writes datesheet.csv/.txt/.xlsx)
        python datesheet_generator.py --seed 7   (different valid datesheet)
"""
import sys
import csv
import random
import time
import datetime as dt
from collections import deque

# ----------------------------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ----------------------------------------------------------------------------
START = dt.date(2026, 12, 28)
END = dt.date(2027, 1, 8)
EXAM_WEEKDAYS = {0, 1, 2, 3, 4}   
SLOTS = ["09:15 - 12:15", "12:30 - 15:30"]   # Morning, Evening
SLOT_NAMES = ["Morning", "Evening"]
ROOMS = [201, 217, 235]

# colour (semester) -> description
GROUPS = {
    "S1R": "BS Sem I Regular",
    "S1S": "BS Sem I Self Support",
    "REP": "Repeaters (white)",
    "S3R": "BS Sem III Regular",
    "S3S": "BS Sem III Self Support",
    "S5R": "BS Sem V Regular",
    "S5S": "BS Sem V Self Support",
    "S7R": "BS Sem VII Regular",
    "S7S": "BS Sem VII/VIII Self Support",
    "MPHIL": "MPhil / PhD",
    "MSDS": "MS-DS",
    "DEF": "Deficiency courses",
}

# Repeater papers: students come from higher semesters, so the paper may not
# share a time slot with those semesters' papers (the CS-322 SC R vs
# CS-224 DBS clash in the old timetable is exactly this case).
ABOVE_1_2 = ["S3R", "S3S", "S5R", "S5S", "S7R", "S7S"]
ABOVE_4 = ["S5R", "S5S", "S7R", "S7S"]

# ----------------------------------------------------------------------------
# 2. EXAM DATA  (from the Fall-2026 timetable course list)
# ----------------------------------------------------------------------------
class Exam:
    def __init__(self, idx, label, groups, pair=None, rep_blocks=()):
        self.idx, self.label = idx, label
        self.groups, self.pair, self.rep_blocks = tuple(groups), pair, tuple(rep_blocks)


def build_exams():
    ex = []

    def add(label, groups, pair=None, rep=()):
        ex.append(Exam(len(ex), label, groups, pair, rep))

    # BS Semester I
    for code, title, key in [("CSC-104", "PSP", "CSC-104"), ("CSC-110", "ICT", "CSC-110"),
                             ("EN-100", "", "EN-100"), ("PK-100", "", "PK-100"),
                             ("MA-101", "", "MA-101"), ("FQ-101", "", "FQ-101")]:
        base = f"{code} {title}".strip()
        add(f"{base} R", ["S1R"], pair=key)
        if code == "FQ-101":   # shared paper with MS-DS / MPhil (FQ-601)
            add("FQ-101 S/FQ-601", ["S1S", "MPHIL", "MSDS"], pair=key)
        else:
            add(f"{base} S", ["S1S"], pair=key)
    # Repeaters (white)
    add("CS-104 PSP Rep", ["REP"], rep=ABOVE_1_2)
    add("CS-121 OOP", ["REP"], rep=ABOVE_1_2)
    add("CS-224 DBS", ["REP"], rep=ABOVE_4)
    # BS Semester III (DS is one combined R+S paper)
    add("CS-211 DS R+S", ["S3R", "S3S"])
    for code, title in [("CS-103", "ICO"), ("CS-212", "HCI"), ("MA-203", "DM"), ("EN-299", "TBW")]:
        add(f"{code} {title} R", ["S3R"], pair=code)
        add(f"{code} {title} S", ["S3S"], pair=code)
    # BS Semester V
    for code, title in [("CS-226", "OS"), ("CS-311", "ADA"), ("CS-322", "SC"),
                        ("CS-414", "AI"), ("CS-324", "WAD"), ("ST-101", "STAT")]:
        add(f"{code} {title} R", ["S5R"], pair=code)
        add(f"{code} {title} S", ["S5S"], pair=code)
    # BS Semester VII Regular (Project-I has no written paper)
    for lab in ["CS-442 MAD", "MS-100 ES", "CS-411 CC", "CS-457 WAF", "GEN-100 AH", "PS-101 PS"]:
        add(lab, ["S7R"])
    # BS Semester VII/VIII Self Support (Project-II has no written paper)
    for lab in ["CS-483 SQA", "CS-449 ICTS", "CS-413 IIS", "CS-535 CD"]:
        add(lab, ["S7S"])
    # MPhil / PhD
    for lab in ["CS-652 AAA", "CS-702 AOS", "CS-675 IRS", "CS-828 CM"]:
        add(lab, ["MPHIL"])
    # MS-DS
    for lab in ["DSC-605 PDS", "DSC-827 SNA", "DSC-772 DM"]:
        add(lab, ["MSDS"])
    # Deficiency
    for lab in ["CS-352 DS", "CS-225 DBS"]:
        add(lab, ["DEF"])
    return ex


# ----------------------------------------------------------------------------
# 3. CSP MODEL
# ----------------------------------------------------------------------------
SAME_COLOR, PAIRED, REPEATER = 1, 2, 4      # bit flags of a binary constraint


def exam_days():
    d, out = START, []
    while d <= END:
        if d.weekday() in EXAM_WEEKDAYS:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


class DatesheetCSP:
    def __init__(self):
        self.exams = build_exams()
        self.days = exam_days()
        self.n = len(self.exams)
        self.values = [(d, s, r) for d in range(len(self.days))
                       for s in range(len(SLOTS)) for r in ROOMS]
        # flags[i][j] : which constraint types besides C1 link i and j
        self.flags = [[0] * self.n for _ in range(self.n)]
        for i in range(self.n):
            for j in range(i + 1, self.n):
                a, b = self.exams[i], self.exams[j]
                f = 0
                if set(a.groups) & set(b.groups):
                    f |= SAME_COLOR
                if a.pair and a.pair == b.pair:
                    f |= PAIRED
                if set(a.rep_blocks) & set(b.groups) or set(b.rep_blocks) & set(a.groups):
                    f |= REPEATER
                self.flags[i][j] = self.flags[j][i] = f
        self.degree = [sum(1 for j in range(self.n) if self.flags[i][j]) for i in range(self.n)]
        # statistics
        self.nodes = self.backtracks = self.prunes = self.revisions = 0

    # ---- the binary factors (all 0/1) ------------------------------------
    @staticmethod
    def compatible(a, b, f):
        da, sa, ra = a
        db, sb, rb = b
        if a == b:                                   # C1 room clash
            return False
        if f & SAME_COLOR and da == db:              # C2 colour clash
            return False
        if f & PAIRED and not (da == db and sa == sb):   # C3 R/S together
            return False
        if f & REPEATER and da == db and sa == sb:   # C4 repeater clash
            return False
        return True

    # ---- AC-3 ---------------------------------------------------------------
    def revise(self, D, xi, xj):
        """Make xi arc consistent w.r.t. xj. Returns True if D[xi] changed."""
        f = self.flags[xi][xj]
        self.revisions += 1
        dj = D[xj]
        if f == 0 and len(dj) > 1:        # only C1: a single value in xj can't support-kill anything
            return False
        removed = False
        for a in list(D[xi]):
            if not any(self.compatible(a, b, f) for b in dj):
                D[xi].discard(a)
                self.prunes += 1
                removed = True
        return removed

    def ac3(self, D, arcs):
        queue = deque(arcs)
        while queue:
            xi, xj = queue.popleft()
            if self.revise(D, xi, xj):
                if not D[xi]:
                    return False
                for xk in range(self.n):
                    if xk != xi and xk != xj:
                        queue.append((xk, xi))
        return True

    def all_arcs(self):
        return [(i, j) for i in range(self.n) for j in range(self.n) if i != j]

    # ---- heuristics --------------------------------------------------------
    def select_variable(self, D, assign):
        """Most Constrained Variable: smallest domain, then highest degree."""
        best, key = None, None
        for v in range(self.n):
            if v in assign:
                continue
            k = (len(D[v]), -self.degree[v])
            if key is None or k < key:
                best, key = v, k
        return best

    def order_values(self, var, D, assign, rng):
        """Least Constrained Value: try values that rule out the fewest
        values in the neighbouring (unassigned) variables first."""
        scored = []
        others = [y for y in range(self.n) if y != var and y not in assign]
        for val in D[var]:
            ruled = 0
            for y in others:
                f = self.flags[var][y]
                if f == 0:
                    ruled += 1 if val in D[y] else 0
                else:
                    ruled += sum(1 for b in D[y] if not self.compatible(val, b, f))
            scored.append((ruled, rng.random(), val))
        scored.sort()
        return [v for _, _, v in scored]

    # ---- backtracking search with AC-3 maintained after every assignment ----
    def backtrack(self, assign, D, rng, limit):
        self.nodes += 1
        if self.nodes > limit:
            return "LIMIT"
        if len(assign) == self.n:
            return dict(assign)
        var = self.select_variable(D, assign)
        for val in self.order_values(var, D, assign, rng):
            D2 = {k: set(v) for k, v in D.items()}
            D2[var] = {val}
            arcs = [(y, var) for y in range(self.n) if y != var and y not in assign]
            if self.ac3(D2, arcs):                     # lookahead = AC-3
                assign[var] = val
                res = self.backtrack(assign, D2, rng, limit)
                if res is not None and res != "LIMIT":
                    return res
                del assign[var]
                if res == "LIMIT":
                    return "LIMIT"
            self.backtracks += 1
        return None

    def solve(self, seed=1, node_limit=3000, max_restarts=200):
        D = {i: set(self.values) for i in range(self.n)}
        if not self.ac3(D, self.all_arcs()):           # AC-3 pre-processing
            return None
        for r in range(max_restarts):
            rng = random.Random(seed + r)
            self.nodes = 0
            res = self.backtrack({}, {k: set(v) for k, v in D.items()}, rng, node_limit)
            if res is not None and res != "LIMIT":
                self.restarts = r
                return res
        return None

    # ---- independent verification of the final datesheet --------------------
    def verify(self, sol):
        errs = []
        ex = self.exams
        for i, (d, s, r) in sol.items():
            if not (START <= self.days[d] <= END): errs.append(f"{ex[i].label}: date out of range")
            if r not in ROOMS: errs.append(f"{ex[i].label}: bad room")
            if s not in (0, 1): errs.append(f"{ex[i].label}: bad slot")
        for i in range(self.n):
            for j in range(i + 1, self.n):
                (da, sa, ra), (db, sb, rb) = sol[i], sol[j]
                A, B = ex[i], ex[j]
                if (da, sa, ra) == (db, sb, rb):
                    errs.append(f"ROOM CLASH {A.label} / {B.label}")
                if set(A.groups) & set(B.groups) and da == db:
                    errs.append(f"COLOUR CLASH {A.label} / {B.label}")
                if A.pair and A.pair == B.pair and (da, sa) != (db, sb):
                    errs.append(f"R/S NOT TOGETHER {A.label} / {B.label}")
                if (set(A.rep_blocks) & set(B.groups) or set(B.rep_blocks) & set(A.groups)) \
                        and (da, sa) == (db, sb):
                    errs.append(f"REPEATER CLASH {A.label} / {B.label}")
        return errs


# ----------------------------------------------------------------------------
# 4. OUTPUT  (format of the previous datesheet: Day | Room | Morning | Evening)
# ----------------------------------------------------------------------------
def fmt_date(d):
    return f"{d.day}/{d.month}/{d:%y}"


def grid(csp, sol):
    """{(day, room): [morning_label, evening_label]}"""
    g = {(d, r): ["", ""] for d in range(len(csp.days)) for r in ROOMS}
    for i, (d, s, r) in sol.items():
        g[(d, r)][s] = csp.exams[i].label
    return g


def write_text(csp, sol, path):
    g = grid(csp, sol)
    lines = ["DEPARTMENT OF COMPUTER SCIENCE",
             "TERMINAL EXAM DATESHEET BS/MPhil/MS/PhD (CS) Fall 2026", ""]
    head = f"{'Day':<20}{'Room':<7}{'Morning ' + SLOTS[0]:<34}{'Evening ' + SLOTS[1]:<34}"
    lines += [head, "-" * len(head)]
    for d, day in enumerate(csp.days):
        for k, r in enumerate(ROOMS):
            dlabel = (f"{day:%A}".upper() if k == 0 else (fmt_date(day) if k == 1 else ""))
            m, e = g[(d, r)]
            lines.append(f"{dlabel:<20}{r:<7}{m:<34}{e:<34}")
        lines.append("-" * len(head))
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    return "\n".join(lines)


def write_csv(csp, sol, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Date", "Day", "Slot", "Time", "Room", "Exam", "Colour(s)"])
        for i, (d, s, r) in sorted(sol.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[1][2])):
            e = csp.exams[i]
            w.writerow([csp.days[d].isoformat(), f"{csp.days[d]:%A}", SLOT_NAMES[s],
                        SLOTS[s], r, e.label, "+".join(e.groups)])


def write_xlsx(csp, sol, path):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
    except ImportError:
        return False
    g = grid(csp, sol)
    wb = Workbook()
    ws = wb.active
    ws.title = "Datesheet"
    ws.merge_cells("A1:D1")
    ws.merge_cells("A2:D2")
    ws["A1"] = "DEPARTMENT OF COMPUTER SCIENCE"
    ws["A2"] = "TERMINAL EXAM DATESHEET BS/MPhil/MS/PhD (CS) Fall 2026"
    for c in ("A1", "A2"):
        ws[c].font = Font(bold=True, size=13)
        ws[c].alignment = Alignment(horizontal="center")
    hdr = ["Day", "Room", f"Morning\n{SLOTS[0]}", f"Evening\n{SLOTS[1]}"]
    for c, h in enumerate(hdr, 1):
        cell = ws.cell(row=4, column=c, value=h)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="000000")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin = Side(style="thin")
    row = 5
    for d, day in enumerate(csp.days):
        start = row
        for r in ROOMS:
            ws.cell(row=row, column=2, value=r)
            ws.cell(row=row, column=3, value=g[(d, r)][0])
            ws.cell(row=row, column=4, value=g[(d, r)][1])
            row += 1
        ws.merge_cells(start_row=start, start_column=1, end_row=row - 1, end_column=1)
        ws.cell(row=start, column=1, value=f"{day:%A}".upper() + "\n" + fmt_date(day))
        for rr in range(start, row):
            for c in range(1, 5):
                cell = ws.cell(row=rr, column=c)
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)
                if d % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="D9D9D9")
    for col, wd in zip("ABCD", (18, 8, 26, 26)):
        ws.column_dimensions[col].width = wd
    wb.save(path)
    return True


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1
    csp = DatesheetCSP()
    print(f"Exam papers (variables) : {csp.n}")
    print(f"Exam days               : {len(csp.days)}  ({csp.days[0]} .. {csp.days[-1]})")
    print(f"Domain size per variable: {len(csp.values)}  (day x slot x room)")
    t0 = time.time()
    sol = csp.solve(seed=seed)
    if sol is None:
        sys.exit("No consistent datesheet found - relax a constraint (e.g. add Saturdays/days).")
    print(f"Solved in {time.time() - t0:.2f}s | restarts: {csp.restarts} | "
          f"nodes (last run): {csp.nodes} | backtracks: {csp.backtracks} | "
          f"AC-3 revisions: {csp.revisions} | values pruned: {csp.prunes}")
    errors = csp.verify(sol)
    print("Independent constraint check:", "PASSED - 0 violations" if not errors else errors)
    print()
    print(write_text(csp, sol, "datesheet.txt"))
    write_csv(csp, sol, "datesheet.csv")
    print("\nSaved: datesheet.txt, datesheet.csv",
          "datesheet.xlsx" if write_xlsx(csp, sol, "datesheet.xlsx") else "(install openpyxl for .xlsx)")
