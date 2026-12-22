# SegmentIt tests.  Chalana: python3 tests/test_all.py
# Engine compile karta hai, tests chalata hai, docs/test_report.md banata hai.
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENG = ROOT / "engine"
sys.path.insert(0, str(ROOT / "web"))
TMP = Path(tempfile.mkdtemp())
SMALL = ("age,income,spending\n22,20,80\n25,22,85\n23,18,78\n45,80,20\n48,85,15\n"
         "50,78,18\n33,50,50\n35,52,48\n31,49,53\n34,51,51\n")
RESULTS = []


def run(kind, csv, k, procs=1, threads=1):
    """Engine chalao. (return code, labels wali file ka text, error) deta hai."""
    out = TMP / "out.csv"
    out.unlink(missing_ok=True)
    cmd = [str(ENG / kind), str(csv), str(k), str(out)]
    if kind == "kmeans":
        cmd = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(procs)] + cmd
    r = subprocess.run(cmd, env=dict(os.environ, OMP_NUM_THREADS=str(threads)),
                       capture_output=True, text=True, timeout=120)
    return r.returncode, out.read_text() if out.exists() else "", r.stderr


def csv_file(name, text):
    path = TMP / name
    path.write_text(text)
    return path


class Base(unittest.TestCase):
    def run(self, result=None):
        before = len(result.failures) + len(result.errors)
        super().run(result)
        ok = len(result.failures) + len(result.errors) == before
        RESULTS.append((type(self).__name__, self._testMethodDoc, ok))


class Unit(Base):
    def labels(self, kind):
        code, out, _ = run(kind, csv_file("small.csv", SMALL), 3)
        self.assertEqual(code, 0)
        return [line.rsplit(",", 1)[1] for line in out.split()[1:]]

    def test_known_groups(self):
        """10 customers with known groups are split 3, 3, 4 by all engines"""
        for kind in ("serial", "omp", "kmeans"):
            self.assertEqual("".join(self.labels(kind)), "0001112222")

    def test_k_one(self):
        """k = 1 puts everyone in one group"""
        out = run("kmeans", csv_file("small.csv", SMALL), 1, 2)[1]
        self.assertTrue(all(line.endswith(",0") for line in out.split()[1:]))

    def test_k_equals_n(self):
        """k = number of rows gives every row its own group"""
        out = run("kmeans", csv_file("small.csv", SMALL), 10, 2)[1]
        self.assertEqual(len({line.rsplit(",", 1)[1] for line in out.split()[1:]}), 10)

    def test_constant_column(self):
        """A column with one repeated value does not break normalization"""
        code, out, _ = run("kmeans", csv_file("c.csv", "a,b\n5,1\n5,2\n5,90\n5,91\n"), 2, 2)
        self.assertEqual((code, out.split()[1:]), (0, ["5,1,0", "5,2,0", "5,90,1", "5,91,1"]))


class Parallel(Base):
    def test_same_as_serial(self):
        """OpenMP and MPI labels match serial on 50,000 rows for all mixes"""
        big = TMP / "big.csv"
        subprocess.run([sys.executable, str(ROOT / "data/make_data.py"), "50000", str(big)],
                       check=True, capture_output=True)
        want = run("serial", big, 5)[1]
        self.assertTrue(want)
        for t in (1, 2, 4, 8):
            self.assertEqual(run("omp", big, 5, threads=t)[1], want, f"{t} threads")
        for p, t in ((1, 1), (2, 1), (3, 1), (4, 1), (8, 1), (1, 4), (2, 2), (4, 2)):
            self.assertEqual(run("kmeans", big, 5, p, t)[1], want, f"{p} x {t}")

    def test_more_processes_than_rows(self):
        """More processes than rows still works"""
        f = csv_file("two.csv", "a\n1\n9\n")
        self.assertEqual(run("kmeans", f, 2, 4)[1], run("serial", f, 2)[1])


class BadInput(Base):
    def bad(self, csv, k):
        for kind in ("serial", "omp", "kmeans"):
            code, _, err = run(kind, csv, k, 2)
            self.assertNotEqual(code, 0, kind)
            self.assertIn("Error:", err, kind)

    def test_missing_file(self):
        """Missing file gives an error"""
        self.bad(TMP / "nahi.csv", 3)

    def test_text(self):
        """Text in a number column gives an error"""
        self.bad(csv_file("t.csv", "a,b\n1,hello\n"), 1)

    def test_columns(self):
        """A row with a missing column gives an error"""
        self.bad(csv_file("m.csv", "a,b\n1,2\n3\n"), 1)

    def test_k(self):
        """k = 0 and k larger than the row count give an error"""
        small = csv_file("small.csv", SMALL)
        self.bad(small, 0)
        self.bad(small, 11)

    def test_empty(self):
        """A file with only a header gives an error"""
        self.bad(csv_file("e.csv", "a,b\n"), 1)


class Website(Base):
    FORM = {"features": ["age", "income", "spending"], "k": 3, "procs": 2, "threads": 1}

    @classmethod
    def setUpClass(cls):
        import app
        app.JOBS = TMP / "jobs"
        cls.web = app.app.test_client()

    def upload(self, text):
        return self.web.post("/upload", data={"file": (io.BytesIO(text.encode()), "a.csv")})

    def test_full_flow(self):
        """Upload, cluster, chart and CSV download work together"""
        url = self.upload(SMALL).headers["Location"]
        page = self.web.post(url, data=self.FORM)
        self.assertEqual(re.findall(r"<strong>(\d+)<", page.text), ["3", "3", "4"])
        self.assertEqual(self.web.get(url + "/scatter.png").data[:4], b"\x89PNG")
        self.assertIn(b"22,20,80,0", self.web.get(url + "/result.csv").data)

    def test_elbow(self):
        """Elbow chart is created"""
        url = self.upload(SMALL).headers["Location"]
        self.assertEqual(self.web.post(url, data={**self.FORM, "action": "elbow"}).status_code, 200)
        self.assertEqual(self.web.get(url + "/elbow.png").data[:4], b"\x89PNG")

    def test_missing_values(self):
        """Rows with missing values are skipped and reported"""
        url = self.upload(SMALL + "40,,60\n").headers["Location"]
        self.assertIn("1 row(s) with missing values", self.web.post(url, data=self.FORM).text)

    def test_bad_form(self):
        """Bad k, no features and bad files show an error message"""
        url = self.upload(SMALL).headers["Location"]
        for change in ({"k": 0}, {"k": "abc"}, {"features": []}, {"procs": 99}):
            r = self.web.post(url, data={**self.FORM, **change})
            self.assertEqual(r.status_code, 400)
            self.assertIn('role="alert"', r.text)
        self.assertEqual(self.upload("").status_code, 400)
        self.assertEqual(self.upload("a,b\nx,y\n").status_code, 400)


def compile_all():
    for cmd in (["g++", "-O2", "serial.cpp", "-o", "serial"],
                ["g++", "-O2", "-fopenmp", "omp.cpp", "-o", "omp"],
                ["mpicxx", "-O2", "-fopenmp", "kmeans.cpp", "-o", "kmeans"]):
        subprocess.run(cmd, cwd=ENG, check=True)


def write_report():
    passed = sum(ok for *_, ok in RESULTS)
    lines = ["# SegmentIt test report", "",
             f"Date: {date.today()}  ", f"Result: {passed} of {len(RESULTS)} tests passed", "",
             "| # | Type | Test | Result |", "|---|---|---|---|"]
    for i, (kind, text, ok) in enumerate(RESULTS, 1):
        lines.append(f"| {i} | {kind} | {text} | {'PASS' if ok else 'FAIL'} |")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/test_report.md").write_text("\n".join(lines) + "\n")
    print(f"\n{passed} of {len(RESULTS)} passed. Report: docs/test_report.md")


if __name__ == "__main__":
    compile_all()
    done = unittest.main(exit=False, verbosity=2)
    write_report()
    sys.exit(not done.result.wasSuccessful())