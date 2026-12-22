# SegmentIt web app.  Chalana: python3 web/app.py
import os
import re
import subprocess
import uuid
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from flask import Flask, abort, redirect, render_template, request, send_file, url_for

WEB = Path(__file__).resolve().parent
ENGINE = WEB.parent / "engine" / "kmeans"
JOBS = WEB / "jobs"                 # har upload ka apna folder
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
          "#D55E00", "#8C6D1F", "#6A51A3", "#7F7F7F", "#222222"]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024   # 200 MB


class UserError(Exception):
    """Aisi ghalti jo user ko dikhani hai."""


def job_folder(job):
    if not re.fullmatch(r"[0-9a-f]{32}", job) or not (JOBS / job).is_dir():
        abort(404)
    return JOBS / job


def load(folder):
    return pd.read_csv(folder / "input.csv")


def numeric_columns(df):
    return [c for c in df.select_dtypes("number").columns if df[c].notna().any()]


def run_engine(data, k, folder, procs=1, threads=1):
    """C++ engine ko mpirun se chalata hai. Labels aur stats wapas deta hai."""
    if not ENGINE.exists():
        raise UserError("Engine is not compiled. Compile engine/kmeans.cpp first.")
    src, dst = folder / "engine_in.csv", folder / "engine_out.csv"
    data.to_csv(src, index=False, header=[f"f{i}" for i in range(data.shape[1])])
    cmd = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(procs),
           str(ENGINE), str(src), str(k), str(dst)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        raise UserError("The engine took longer than 5 minutes and was stopped.")
    if r.returncode != 0:
        m = re.search(r"^Error: .*", r.stderr, re.M)
        raise UserError(m.group(0) if m else "Engine failed: " + r.stderr[-300:])
    stats = dict(re.findall(r"^(Iterations|Error|Time): (\S+)", r.stdout, re.M))
    return pd.read_csv(dst)["cluster"].to_numpy(), stats


def read_form(df):
    """Form ki values check karta hai."""
    features = [c for c in request.form.getlist("features") if c in numeric_columns(df)]
    if not features:
        raise UserError("Choose at least one feature.")
    clean = df.dropna(subset=features)
    try:
        k, procs, threads = (int(request.form[f]) for f in ("k", "procs", "threads"))
    except (KeyError, ValueError):
        raise UserError("k, processes and threads must be whole numbers.")
    if not 1 <= k <= 10:
        raise UserError("k must be between 1 and 10.")
    if k > len(clean):
        raise UserError(f"k is {k} but there are only {len(clean)} usable rows.")
    if not (1 <= procs <= 8 and 1 <= threads <= 8):
        raise UserError("Processes and threads must be between 1 and 8.")
    return features, clean, k, procs, threads


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def page(folder=None, status=200, **extra):
    info = {}
    if folder:
        df = load(folder)
        cols = numeric_columns(df)
        info = {"job": folder.name, "rows": len(df), "columns": cols,
                # ID jaisa column feature nahi hota, is liye shuru mein off
                "chosen": [c for c in cols if not re.search(r"(^|[ _])id$|ID$", str(c))],
                "form": {"k": 3, "procs": 2, "threads": 1}}
    info.update(extra)
    return render_template("index.html", **info), status


@app.get("/")
def home():
    return page()


@app.post("/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return page(error="Choose a CSV file first.", status=400)
    folder = JOBS / uuid.uuid4().hex
    folder.mkdir(parents=True)
    f.save(folder / "input.csv")
    try:
        df = load(folder)
    except Exception:
        return page(error="This file could not be read as a CSV.", status=400)
    if df.empty or not numeric_columns(df):
        return page(error="The CSV needs rows and at least one number column.", status=400)
    return redirect(url_for("job_page", job=folder.name))


@app.get("/job/<job>")
def job_page(job):
    return page(job_folder(job))


@app.post("/job/<job>")
def run_job(job):
    folder = job_folder(job)
    df = load(folder)
    chosen = request.form.getlist("features")
    keep = {"chosen": chosen, "form": request.form}
    try:
        features, clean, k, procs, threads = read_form(df)
        if request.form.get("action") == "elbow":
            make_elbow(clean[features], folder, procs, threads)
            return page(folder, elbow=uuid.uuid4().hex, **keep)
        labels, stats = run_engine(clean[features], k, folder, procs, threads)
    except UserError as e:
        return page(folder, error=str(e), status=400, **keep)

    result = clean.copy()
    result["cluster"] = labels
    result.to_csv(folder / "result.csv", index=False)
    make_scatter(result, features, k, folder)

    cards = []
    for c in range(k):
        group = result[result["cluster"] == c]
        cards.append({"id": c, "color": COLORS[c], "size": len(group),
                      "percent": 100 * len(group) / len(result),
                      "means": [(f, group[f].mean()) for f in features]})
    return page(folder, cards=cards, stats=stats, procs=procs, threads=threads,
                dropped=len(df) - len(clean), version=uuid.uuid4().hex, **keep)


def make_elbow(data, folder, procs, threads):
    # Bari file par sirf 20,000 rows ka sample, taake jaldi ho
    if len(data) > 20000:
        data = data.sample(20000, random_state=1)
    ks = list(range(1, min(10, len(data)) + 1))
    errors = [float(run_engine(data, k, folder, procs, threads)[1]["Error"]) for k in ks]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, errors, marker="o", color=COLORS[0])
    ax.set(xlabel="Number of groups (k)", ylabel="Error", title="Elbow chart", xticks=ks)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    save_plot(fig, folder / "elbow.png")


def make_scatter(result, features, k, folder):
    fx, fy = features[0], features[1] if len(features) > 1 else features[0]
    fx = request.form.get("x") if request.form.get("x") in features else fx
    fy = request.form.get("y") if request.form.get("y") in features else fy
    show = result.sample(min(5000, len(result)), random_state=1)
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in range(k):
        g = show[show["cluster"] == c]
        ax.scatter(g[fx], g[fy], s=14, alpha=0.7, color=COLORS[c], label=f"Group {c}")
    ax.set(xlabel=fx, ylabel=fy, title="Customer groups")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    save_plot(fig, folder / "scatter.png")


@app.get("/job/<job>/<name>")
def job_file(job, name):
    path = job_folder(job) / name
    if name not in ("scatter.png", "elbow.png", "result.csv") or not path.exists():
        abort(404)
    return send_file(path, as_attachment=name.endswith(".csv"),
                     download_name="segmentit_result.csv" if name.endswith(".csv") else name)


@app.errorhandler(413)
def too_big(_):
    return page(error="The file is larger than 200 MB.", status=413)


if __name__ == "__main__":
    app.run(port=5000)