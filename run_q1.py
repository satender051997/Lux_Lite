"""
Q1 upgrade runner: the experiments that answer the main reviewer objections.

  1. HWGATE, a state-of-the-art INCLUDE recogniser (official network), trained and evaluated with every
     front end                                                      -> results/hwgate/report.md
  2. IAKE-learn, the learned router, plus its held-out lighting test -> results/route/learned_report.md
  3. Real-lighting test (only if data/index_real.csv exists)        -> results/real/report.md

    python run_q1.py                  (resumable; steps already finished are skipped)
    python run_q1.py --skip_real      (before the real-lighting recordings exist)

Needs the official-split run (run_official.py) to have finished. No new INCLUDE extraction is needed.
"""
import argparse
import os
import subprocess
import sys

os.environ["PYTHONIOENCODING"] = "utf-8"


def run(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    if subprocess.run([sys.executable, "-u"] + cmd).returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}  (fix the error above, then run run_q1.py again)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=150, help="HWGATE epochs")
    ap.add_argument("--bs", type=int, default=32, help="HWGATE batch size")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip_real", action="store_true")
    a = ap.parse_args()
    for need in ("data/kp_iake_safe", "data/kp_gamma_clahe", "data/kp_iake_route", "data/kpval_iake_safe"):
        if not os.path.isdir(need):
            raise SystemExit(f"{need} missing: run run_official.py first.")

    run(["run_hwgate.py", "--epochs", str(a.epochs), "--bs", str(a.bs), "--workers", str(a.workers)])
    run(["learned_route.py"])
    if not a.skip_real and os.path.exists("data/index_real.csv"):
        run(["run_real.py"])
    elif not a.skip_real:
        print("\n[q1] data/index_real.csv not found: real-lighting test skipped. After recording run:\n"
              "     python scripts/make_real_index.py --root real_lighting\n     python run_real.py")
    print("\nQ1 RUN COMPLETE. Upload: results/hwgate/report.md, results/route/learned_report.md"
          + ("" if a.skip_real else ", results/real/report.md (if it was run)"))


if __name__ == "__main__":
    main()
