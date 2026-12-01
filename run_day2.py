"""
DAY 2 — train every model, evaluate, and build the paper tables. Works on Windows/Linux/macOS.

    python run_day2.py                       # everything, 3 seeds (recommended)
    python run_day2.py --seeds 0             # 1 seed only (about 3x faster)
    python run_day2.py --part ablation       # only the ablation ladder
    python run_day2.py --quick               # 2 epochs per run: checks the pipeline in minutes

Resumable: finished runs (runs/<name>/best.pt) and finished evaluations are skipped, so if the
computer restarts, just run the same command again.

Outputs:
  results/table.md            ablation + SOTA table (mean ± std over seeds)
  results/results.csv         every number, per run
  results/mcnemar_*.txt       significance tests
  results/fewshot.csv         few-shot table
  runs/<name>/                checkpoints, training history, logs
"""
import argparse
import csv
import os
import subprocess
import sys

os.environ["PYTHONIOENCODING"] = "utf-8"  # child scripts print UTF-8 on Windows too
import time

RUNS, RES = "runs", "results"

ABLATIONS = [  # (run id, table name, extra train args)
    ("A0", "A0 clean-trained", ["--p_deg", "0"]),
    ("A1", "A1 +degraded aug", ["--p_deg", "0.7"]),
    ("A2", "A2 +gate", ["--p_deg", "0.7", "--gate"]),
    ("A3", "A3 +gate sup.", ["--p_deg", "0.7", "--gate", "--gate_sup"]),
    ("A4", "A4 +completion", ["--p_deg", "0.7", "--gate", "--gate_sup", "--complete"]),
    ("A5", "A5 +distillation", ["--p_deg", "0.7", "--gate", "--gate_sup", "--complete", "--distill", "{A0}"]),
    ("A6", "A6 LUX-Hand Lite (full)", ["--p_deg", "0.7", "--gate", "--gate_sup", "--complete", "--distill", "{A0}",
                                       "--film"]),
]
BASELINES = [
    ("LSTM", "BiLSTM", ["--p_deg", "0.7", "--arch", "lstm"]),
    ("TRF", "Transformer", ["--p_deg", "0.7", "--arch", "transformer"]),
    ("STGCN", "ST-GCN", ["--p_deg", "0.7", "--arch", "stgcn"]),
]


def stream(cmd, log_path=None, done_marker=None):
    """Run a python script, show its output live and also save it to a log file."""
    print("\n>>> " + " ".join(cmd), flush=True)
    log = open(log_path, "w") if log_path else None
    p = subprocess.Popen([sys.executable, "-u"] + cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
    for line in p.stdout:
        if "Warning" in line or "warnings.warn" in line:
            continue
        print(line, end="", flush=True)
        if log:
            log.write(line)
    p.wait()
    if log:
        log.close()
    if p.returncode != 0 and done_marker and os.path.exists(done_marker):
        # The script finished its work (output file written) but crashed while Python was exiting.
        # This is a known Windows issue with PyTorch and is harmless.
        print(f"[warn] process exited with code {p.returncode} after finishing; results were saved, continuing.")
        return
    if p.returncode != 0:
        raise SystemExit(f"Command failed (exit {p.returncode}). See the output above"
                         + (f" or {log_path}" if log_path else ""))


def eval_done(path, ckpt):
    """True only if THIS version of the checkpoint (same file timestamp) was already evaluated."""
    if not os.path.exists(path) or not os.path.exists(ckpt):
        return False
    mt = str(int(os.path.getmtime(ckpt)))
    with open(path) as f:
        return any(r.get("ckpt") == ckpt and r.get("ckpt_mtime") == mt for r in csv.DictReader(f))


def already_in_csv(path, column, value):
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return any(r.get(column) == value for r in csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--fs_seeds", default="0")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=64, help="use the value recommended by setup_check.py")
    ap.add_argument("--workers", type=int, default=2, help="DataLoader workers (0 if you get errors)")
    ap.add_argument("--part", default="all", choices=["all", "ablation", "baselines", "fewshot"])
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--kp", default="data/kp")
    ap.add_argument("--quick", action="store_true", help="2 epochs/run, 1 seed, 100 episodes: pipeline test")
    ap.add_argument("--allow_cpu", action="store_true")
    a = ap.parse_args()
    global RUNS, RES
    if a.quick:  # quick tests never touch the real runs/ and results/ folders
        a.epochs, a.seeds, a.fs_seeds = 2, "0", "0"
        RUNS, RES = "runs_quick", "results_quick"
    os.makedirs(RUNS, exist_ok=True); os.makedirs(RES, exist_ok=True)
    common = ["--index", a.index, "--kp", a.kp, "--epochs", str(a.epochs), "--bs", str(a.bs),
              "--workers", str(a.workers)] + (["--allow_cpu"] if a.allow_cpu else [])
    seeds = [int(s) for s in a.seeds.split(",")]
    t0 = time.time()

    def train_and_eval(run_name, table_name, extra, seed, fs=False):
        out = f"{RUNS}/{run_name}"
        ckpt = f"{out}/best.pt"
        if os.path.exists(ckpt):
            print(f"[skip] {run_name} already trained")
        else:
            os.makedirs(out, exist_ok=True)
            stream(["train.py"] + common + ["--out", out, "--seed", str(seed)] + extra, f"{out}/train_log.txt",
                   done_marker=f"{out}/history.json")
        if not fs and not eval_done(f"{RES}/results.csv", ckpt):
            stream(["evaluate.py", "--ckpt", ckpt, "--name", table_name, "--index", a.index, "--kp", a.kp,
                    "--results", f"{RES}/results.csv"])
        return ckpt

    # ---------------- ablation ladder + baselines
    for s in seeds:
        if a.part in ("all", "ablation"):
            for rid, name, extra in ABLATIONS:
                extra = [e.replace("{A0}", f"{RUNS}/A0_s{s}/best.pt") for e in extra]
                train_and_eval(f"{rid}_s{s}", name, extra, s)
        if a.part in ("all", "baselines"):
            for rid, name, extra in BASELINES:
                train_and_eval(f"{rid}_s{s}", name, extra, s)

    if a.part in ("all", "ablation", "baselines") and os.path.exists(f"{RES}/results.csv"):
        stream(["summarize.py", "--results", f"{RES}/results.csv", "--out", f"{RES}/table.md"])
        s0 = seeds[0]
        for other in ("A1", "STGCN"):
            pa, pb = f"{RUNS}/A6_s{s0}/preds.npz", f"{RUNS}/{other}_s{s0}/preds.npz"
            if os.path.exists(pa) and os.path.exists(pb):
                print(f"\n>>> McNemar test: A6 vs {other}")
                res = subprocess.run([sys.executable, "compare.py", "--a", pa, "--b", pb],
                                     capture_output=True, text=True, encoding="utf-8",
                                     errors="replace", check=True).stdout
                print(res)
                open(f"{RES}/mcnemar_A6_vs_{other}.txt", "w", encoding="utf-8").write(res)
        if os.path.exists(f"{RUNS}/A6_s{s0}/best.pt"):
            stream(["gate_analysis.py", "--ckpt", f"{RUNS}/A6_s{s0}/best.pt", "--index", a.index, "--kp", a.kp,
                    "--out", f"{RES}/gate_analysis"])

    # ---------------- few-shot (encoders trained on base classes only)
    if a.part in ("all", "fewshot"):
        if not os.path.exists("data/fewshot/base.txt"):
            raise SystemExit("data/fewshot/base.txt missing — run run_day1.py first")
        fs = ["--classes_file", "data/fewshot/base.txt"]
        episodes = "100" if a.quick else "600"
        for s in [int(x) for x in a.fs_seeds.split(",")]:
            train_and_eval(f"FS_A0_s{s}", "", fs + ["--p_deg", "0"], s, fs=True)
            train_and_eval(f"FS_A1_s{s}", "", fs + ["--p_deg", "0.7"], s, fs=True)
            train_and_eval(f"FS_A6_s{s}", "", fs + ["--p_deg", "0.7", "--gate", "--gate_sup", "--complete",
                                                     "--film", "--distill", f"{RUNS}/FS_A0_s{s}/best.pt"], s, fs=True)
            for m in ("A1", "A6"):
                name = f"FS_{m}_s{s}"
                if already_in_csv(f"{RES}/fewshot.csv", "name", name):
                    print(f"[skip] few-shot {name} already evaluated")
                    continue
                stream(["fewshot.py", "--ckpt", f"{RUNS}/{name}/best.pt", "--name", name,
                        "--novel", "data/fewshot/novel.txt", "--index", a.index, "--kp", a.kp,
                        "--episodes", episodes, "--results", f"{RES}/fewshot.csv"])

    stream(["validate.py", "--index", a.index, "--results", f"{RES}/results.csv", "--fewshot", f"{RES}/fewshot.csv",
            "--gate", f"{RES}/gate_analysis/gate_vs_mediapipe.csv", "--mcnemar", f"{RES}/mcnemar_A6_vs_A1.txt",
            "--out", f"{RES}/validation_report.md"])
    print(f"\nDAY 2 COMPLETE in {(time.time() - t0) / 3600:.2f} h. "
          f"Tables in {RES}/ — VERDICT: {RES}/validation_report.md")


if __name__ == "__main__":
    main()
