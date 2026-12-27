"""
Shared training script - the SAME rules for every model (handoff section 8):
  Adam lr 1e-3, weight decay 5e-4; batch 256 on GPU (64 on CPU); max 100 epochs;
  ReduceLROnPlateau x0.5 after 5 epochs without val-loss improvement; early stopping after 15;
  keep the best-validation checkpoint; cross-entropy; float32 (no AMP);
  gradient-norm clipping 1.0 (added 7 Dec 2026, same for every model).

Usage (from the pe_cssmnet folder):
  python train.py --config configs/cdscnn_rml2016a.yaml --seed 0
  python train.py --config configs/cdscnn_rml2016a.yaml --seed 0 --resume
  python train.py --config configs/cdscnn_rml2016a.yaml --seed 0 --subset_frac 0.05 --epochs 2   # CPU debug

Outputs in runs/<config name>/seed<S>/ (debug runs: seed<S>_debug/):
  last.pt (resume point, every epoch), best.pt (lowest val loss), history.csv, tb/ (TensorBoard),
  results.json, acc_per_snr.csv, test_preds.npz (logits, y, snr), config_used.yaml
and one row per finished run in runs/summary.csv.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from data.rml import RMLDataset  # noqa: E402
from distill import WithTeacher, kd_loss, load_teacher, teacher_logits  # noqa: E402
from eval.metrics import summarize  # noqa: E402
from models import build_model, count_params  # noqa: E402

DEFAULTS = {
    "lr": 1e-3,
    "weight_decay": 5e-4,
    "batch_size_gpu": 256,
    "batch_size_cpu": 64,
    "max_epochs": 100,
    "plateau_factor": 0.5,
    "plateau_patience": 5,
    "early_stop_patience": 15,
    "label_smoothing": 0.0,
    "normalize": "rms",          # same input normalization for every model
    "augment": None,             # "random_phase" for the CDSCNN + augmentation baseline; "random_cfo" = drift training
    "cfo_max": 0.005,            # only with augment: random_cfo, drift drawn from [-cfo_max, cfo_max] cycles/sample
    "grad_clip": 1.0,            # clip gradient norm (approved 7 Dec for every model); null = off
    "distill": None,             # knowledge distillation (22 Dec, see distill.py); null = off
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fmt_time(sec):
    sec = int(sec)
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def random_phase(x):
    """Multiply each [I; Q] signal by e^{j*phi}, phi ~ U[0, 2*pi)."""
    phi = torch.rand(x.shape[0], 1, device=x.device) * (2 * math.pi)
    c, s = torch.cos(phi), torch.sin(phi)
    i, q = x[:, 0], x[:, 1]
    return torch.stack([i * c - q * s, i * s + q * c], dim=1)


def random_cfo(x, f_max):
    """Random carrier frequency offset per signal: multiply sample n by e^{j 2 pi f n}, f ~ U[-f_max, f_max]."""
    f = (torch.rand(x.shape[0], 1, device=x.device) * 2 - 1) * f_max
    phi = 2 * math.pi * f * torch.arange(x.shape[-1], device=x.device, dtype=x.dtype)
    c, s = torch.cos(phi), torch.sin(phi)
    i, q = x[:, 0], x[:, 1]
    return torch.stack([i * c - q * s, i * s + q * c], dim=1)


def run_epoch(model, loader, device, criterion, optimizer=None, augment=None, grad_clip=None, distill=None,
              cfo_max=0.005):
    train = optimizer is not None
    model.train(train)
    tot, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for batch in loader:                                    # (x, y, snr) or (x, y, snr, teacher logits)
            x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
            if train and augment == "random_phase":
                x = random_phase(x)
            elif train and augment == "random_cfo":
                x = random_cfo(x, cfo_max)
            out = model(x)
            loss = criterion(out, y)
            if train and distill:
                loss = kd_loss(out, batch[3].to(device, non_blocking=True), loss, distill["alpha"],
                               distill["temperature"])
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            tot += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return tot / n, correct / n


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, ys, ss = [], [], []
    for x, y, s in loader:
        logits.append(model(x.to(device)).float().cpu())
        ys.append(y)
        ss.append(s)
    return torch.cat(logits).numpy(), torch.cat(ys).numpy(), torch.cat(ss).numpy()


def main():
    ap = argparse.ArgumentParser(description="Train one model on one dataset with one seed.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from last.pt if it exists")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--subset_frac", type=float, default=1.0, help="e.g. 0.05 for a quick CPU debug run")
    ap.add_argument("--epochs", type=int, default=None, help="override max epochs (debug)")
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: PyTorch's choice)")
    ap.add_argument("--out", default=None, help="output folder (default runs/<config>/seed<S>)")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    tr = dict(DEFAULTS)
    tr.update(cfg.get("train") or {})
    if args.epochs is not None:
        tr["max_epochs"] = args.epochs
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    bs = args.batch_size or (tr["batch_size_gpu"] if device.type == "cuda" else tr["batch_size_cpu"])
    debug = args.subset_frac < 1.0 or args.epochs is not None
    name = os.path.splitext(os.path.basename(args.config))[0]
    out = args.out or os.path.join(ROOT, "runs", name, f"seed{args.seed}" + ("_debug" if debug else ""))
    os.makedirs(out, exist_ok=True)
    last_p, best_p = os.path.join(out, "last.pt"), os.path.join(out, "best.pt")

    set_seed(args.seed)
    ds_name = cfg["dataset"]
    t0 = time.time()
    data = {sp: RMLDataset(ds_name, sp, args.seed, normalize=tr["normalize"], subset_frac=args.subset_frac)
            for sp in ("train", "val", "test")}
    classes = data["train"].classes
    g = torch.Generator().manual_seed(args.seed)
    pin = device.type == "cuda"
    loaders = {"train": DataLoader(data["train"], batch_size=bs, shuffle=True, generator=g, num_workers=0,
                                   pin_memory=pin, drop_last=False),
               "val": DataLoader(data["val"], batch_size=1024, shuffle=False, num_workers=0, pin_memory=pin),
               "test": DataLoader(data["test"], batch_size=1024, shuffle=False, num_workers=0, pin_memory=pin)}

    mcfg = dict(cfg["model"])
    model = build_model(mcfg.pop("name"), num_classes=len(classes), **mcfg).to(device)
    n_par = count_params(model)
    kd = tr["distill"]
    if kd:
        if tr["augment"]:
            raise SystemExit("distill and augment cannot be used together (teacher scores are computed once)")
        path = os.path.join(ROOT, kd["teacher"].format(seed=args.seed))
        tl = teacher_logits(load_teacher(path, ds_name, args.seed, classes, device), data["train"], device)
        tacc = (tl.argmax(1) == data["train"].y).float().mean().item() * 100
        print(f"Teacher  : {os.path.relpath(path, ROOT)} (accuracy on this training split {tacc:.2f}%), "
              f"alpha {kd['alpha']}, T {kd['temperature']}")
        loaders["train"] = DataLoader(WithTeacher(data["train"], tl), batch_size=bs, shuffle=True, generator=g,
                                      num_workers=0, pin_memory=pin, drop_last=False)
    criterion = nn.CrossEntropyLoss(label_smoothing=tr["label_smoothing"])
    optimizer = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=tr["plateau_factor"],
                                                           patience=tr["plateau_patience"])
    print(f"Run      : {name}  seed {args.seed}" + ("  (DEBUG)" if debug else ""))
    print(f"Device   : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
                                    f" ({torch.get_num_threads()} threads)"))
    print(f"Data     : {ds_name}, {len(classes)} classes | train {len(data['train']):,} | val {len(data['val']):,} "
          f"| test {len(data['test']):,}  (loaded in {time.time() - t0:.1f}s)")
    print(f"Model    : {cfg['model']['name']}, {n_par:,} parameters")
    print(f"Training : batch {bs}, lr {tr['lr']}, wd {tr['weight_decay']}, max {tr['max_epochs']} epochs, "
          f"augment={tr['augment']}")
    print(f"Output   : {out}")
    with open(os.path.join(out, "config_used.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump({"config": cfg, "train": tr, "seed": args.seed, "batch_size": bs,
                        "subset_frac": args.subset_frac, "device": str(device)}, f)

    start, best, best_epoch, wait, history = 0, float("inf"), 0, 0, []
    if args.resume and os.path.isfile(last_p):
        ck = torch.load(last_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start, best, best_epoch, wait, history = ck["epoch"], ck["best"], ck["best_epoch"], ck["wait"], ck["history"]
        # RNG states must be CPU ByteTensors (map_location=cuda moves them to the GPU -> TypeError on resume)
        torch.set_rng_state(ck["rng_cpu"].cpu())
        g.set_state(ck["rng_loader"].cpu())
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        print(f"RESUMED  : {start} epochs done, best val loss {best:.4f} at epoch {best_epoch}")
    elif os.path.isfile(last_p) and not args.resume:
        print("NOTE     : last.pt exists in this folder; starting fresh (use --resume to continue).")

    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(os.path.join(out, "tb"))
    except Exception:
        tb = None

    print("\n Epoch |    LR    | train loss | train acc | val loss | val acc |  time  | note")
    print(" ------+----------+------------+-----------+----------+---------+--------+------------------")
    stop_reason = f"reached {tr['max_epochs']} epochs"
    if wait >= tr["early_stop_patience"]:
        start, stop_reason = tr["max_epochs"], "early stopping (already reached before resume)"
    t_train = time.time()
    for epoch in range(start, tr["max_epochs"]):
        te = time.time()
        lr = optimizer.param_groups[0]["lr"]
        trl, tra = run_epoch(model, loaders["train"], device, criterion, optimizer, tr["augment"],
                             tr["grad_clip"], kd, tr["cfo_max"])
        val, vaa = run_epoch(model, loaders["val"], device, criterion)
        scheduler.step(val)
        et = time.time() - te
        if val < best:
            best, best_epoch, wait = val, epoch + 1, 0
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_loss": val}, best_p)
            note = "best (saved)"
        else:
            wait += 1
            note = f"no improvement {wait}/{tr['early_stop_patience']}"
        history.append({"epoch": epoch + 1, "lr": lr, "train_loss": trl, "train_acc": tra * 100,
                        "val_loss": val, "val_acc": vaa * 100, "time_s": et})
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch + 1, "best": best,
                    "best_epoch": best_epoch, "wait": wait, "history": history,
                    "rng_cpu": torch.get_rng_state(), "rng_loader": g.get_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None}, last_p)
        with open(os.path.join(out, "history.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)
        if tb:
            for k in ("train_loss", "val_loss", "train_acc", "val_acc", "lr"):
                tb.add_scalar(k, history[-1][k], epoch + 1)
        print(f" {epoch + 1:5d} | {lr:.2e} | {trl:10.4f} | {tra * 100:8.2f}% | {val:8.4f} | {vaa * 100:6.2f}% "
              f"| {fmt_time(et):>6} | {note}", flush=True)
        if wait >= tr["early_stop_patience"]:
            stop_reason = f"early stopping (no val-loss improvement for {tr['early_stop_patience']} epochs)"
            break
    if tb:
        tb.close()

    # ---- test with the best checkpoint
    model.load_state_dict(torch.load(best_p, map_location=device, weights_only=False)["model"])
    logits, y, snr = predict(model, loaders["test"], device)
    res = summarize(y, logits.argmax(1), snr, len(classes))
    res.update({"run": name, "seed": args.seed, "dataset": ds_name, "model": cfg["model"]["name"],
                "classes": classes, "params": n_par, "epochs_run": len(history), "best_epoch": best_epoch,
                "best_val_loss": best, "stop_reason": stop_reason, "debug": debug,
                "subset_frac": args.subset_frac, "device": str(device),
                "train_time_s": sum(h["time_s"] for h in history)})
    np.savez_compressed(os.path.join(out, "test_preds.npz"), logits=logits, y=y, snr=snr)
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(out, "acc_per_snr.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["snr_db", "accuracy_pct"])
        for k, v in res["acc_per_snr"].items():
            w.writerow([k, f"{v:.4f}"])
    summary = os.path.join(ROOT, "runs", "summary.csv")
    os.makedirs(os.path.dirname(summary), exist_ok=True)
    new = not os.path.isfile(summary)
    with open(summary, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "seed", "debug", "dataset", "model", "params", "overall_acc", "macro_f1",
                        "avg_acc_snr_ge0", "avg_acc_snr_lt0", "epochs_run", "best_epoch", "train_time", "folder"])
        w.writerow([name, args.seed, debug, ds_name, cfg["model"]["name"], n_par, f"{res['overall_acc']:.2f}",
                    f"{res['macro_f1']:.2f}", f"{res['avg_acc_snr_ge0']:.2f}", f"{res['avg_acc_snr_lt0']:.2f}",
                    len(history), best_epoch, fmt_time(res["train_time_s"]), os.path.relpath(out, ROOT)])

    print(f"\nStopped  : {stop_reason}; best epoch {best_epoch} (val loss {best:.4f}); "
          f"training time {fmt_time(time.time() - t_train)}")
    print(f"TEST     : overall accuracy {res['overall_acc']:.2f}% | macro F1 {res['macro_f1']:.2f}% | "
          f"avg acc SNR>=0 {res['avg_acc_snr_ge0']:.2f}% | SNR<0 {res['avg_acc_snr_lt0']:.2f}%")
    print("Accuracy per SNR: " + "  ".join(f"{k}:{v:.1f}" for k, v in res["acc_per_snr"].items()))
    print(f"Saved    : {out}")


if __name__ == "__main__":
    main()
