"""
Run a list of trainings one after another on ONE GPU (the Kaggle/Colab notebooks start one queue per GPU).

  python scripts/run_queue.py --gpu 0 --log runs/logs/queue_gpu0.log \
      configs/pe_cssmnet_w1_rml2016a.yaml:0 configs/cdscnn_rml2016a.yaml:1

Or:  python scripts/run_queue.py --gpu 0 --log runs/logs/laptop_a.log --file queues/laptop_a.txt

Each item is <config>:<seed>. Or give a queue file with --file queues/<name>.txt (one config:seed per line,
lines starting with # are comments). A run that already finished (its results.json exists) is skipped;
an interrupted run continues from its last checkpoint (--resume). Extra arguments for train.py can
be passed after "--" (used only for quick tests, e.g. -- --subset_frac 0.02 --epochs 1).
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--log", required=True, help="one log file for this queue (all runs appended)")
    ap.add_argument("--file", default=None, help="text file with one config.yaml:seed per line (# = comment)")
    ap.add_argument("items", nargs="*", help="config.yaml:seed")
    args = ap.parse_args(argv)
    if args.file:
        with open(os.path.join(ROOT, args.file) if not os.path.isabs(args.file) else args.file, encoding="utf-8") as fh:
            args.items += [l.split("#")[0].strip() for l in fh if l.split("#")[0].strip()]
    if not args.items:
        raise SystemExit("no runs given")
    debug = any(a in ("--subset_frac", "--epochs") for a in extra)
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.log)) or ".", exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONUNBUFFERED="1")
    with open(os.path.join(ROOT, args.log), "a", encoding="utf-8") as log:
        for k, item in enumerate(args.items, 1):
            cfg, seed = item.rsplit(":", 1)
            name = os.path.splitext(os.path.basename(cfg))[0]
            out = os.path.join(ROOT, "runs", name, f"seed{seed}" + ("_debug" if debug else ""))
            if os.path.isfile(os.path.join(out, "results.json")):
                log.write(f"\n##### [{k}/{len(args.items)}] SKIP {name} seed {seed} (already finished)\n")
                log.flush()
                continue
            log.write(f"\n##### [{k}/{len(args.items)}] START {name} seed {seed} on GPU {args.gpu} "
                      f"at {time.strftime('%H:%M')}\n")
            log.flush()
            cmd = [sys.executable, "train.py", "--config", cfg, "--seed", seed, "--resume"] + extra
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
            log.write(f"##### [{k}/{len(args.items)}] END {name} seed {seed} exit code {rc} at {time.strftime('%H:%M')}\n")
            log.flush()
        log.write("\n##### QUEUE FINISHED\n")


if __name__ == "__main__":
    main()
