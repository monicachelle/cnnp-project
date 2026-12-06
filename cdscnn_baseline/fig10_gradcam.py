"""
Fig. 10 of the CDSCNN paper: Grad-CAM++ heat maps for the 11 modulation types at 18 dB.

Uses the trained model in results/best_model.pt and the SAME test split as main.py
(8:1:1 per modulation/SNR group, seed 0). main.py itself is not changed.

Run (from the CDSCNN_AMC folder, with the same Python you use for main.py):
    python fig10_gradcam.py
Output:
    results/fig10_gradcam_18dB.png
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import main as cd   # reuse the model and data code from main.py, unchanged


def gradcam_pp(model, x, target_layer, cls=None):
    """Grad-CAM++ (Chattopadhyay et al., 2018) for 1-D signals.
    x: (1, 2, L). Returns (heat map of length L in [0, 1], predicted class)."""
    acts, grads = {}, {}
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.eval()
    model.zero_grad(set_to_none=True)
    out = model(x)                                   # class scores (modulus of complex output)
    if cls is None:
        cls = int(out.argmax(1))
    out[0, cls].backward()
    h1.remove(); h2.remove()

    A = acts["a"][0].detach()                        # (2C, T): real and imaginary channels
    g = grads["g"][0].detach()
    g2, g3 = g ** 2, g ** 3
    denom = 2 * g2 + A.sum(dim=1, keepdim=True) * g3
    alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
    w = (alpha * F.relu(g)).sum(dim=1)               # one weight per channel
    cam = F.relu((w[:, None] * A).sum(dim=0))        # (T,)
    cam = F.interpolate(cam[None, None], size=x.shape[-1], mode="linear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-12)
    return cam.cpu().numpy(), cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0, help="must match the seed used by main.py (default 0)")
    args = ap.parse_args()

    out_dir = os.path.join(cd.ROOT, "results")
    ckpt = os.path.join(out_dir, "best_model.pt")
    if not os.path.isfile(ckpt):
        raise SystemExit("results/best_model.pt not found - run  python main.py  first.")
    path = cd.find_dataset("10a")
    if path is None:
        raise SystemExit("RadioML2016.10a not found in data/.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading data (same split as main.py) ...")
    (_, _, te), mods, _ = cd.load_dataset(path, cd.SETTINGS["split"], args.seed)
    Xte, yte, ste = te

    model = cd.CDSCNN(num_classes=len(mods), num_blocks=cd.SETTINGS["num_cdsc_blocks"]).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"])
    target = model.head          # last feature layer before complex average pooling

    fig, axes = plt.subplots(3, 4, figsize=(16, 9.5))
    axes = axes.ravel()
    t = np.arange(Xte.shape[-1])
    for c, mod in enumerate(mods):
        idx = np.where((yte == c) & (ste == args.snr))[0]
        # first correctly classified example of this class (falls back to the first example)
        chosen, cam, pred = idx[0], None, None
        for i in idx[:50]:
            x = torch.from_numpy(Xte[i:i + 1]).to(device)
            cam_i, pred_i = gradcam_pp(model, x, target)
            if pred_i == c:
                chosen, cam, pred = i, cam_i, pred_i
                break
        if cam is None:
            x = torch.from_numpy(Xte[chosen:chosen + 1]).to(device)
            cam, pred = gradcam_pp(model, x, target)
        sig = Xte[chosen]
        ax = axes[c]
        lo, hi = float(sig.min()), float(sig.max())
        pad = 0.1 * (hi - lo + 1e-12)
        ax.imshow(cam[None, :], aspect="auto", cmap="jet", alpha=0.45,
                  extent=[t[0], t[-1], lo - pad, hi + pad], vmin=0, vmax=1)
        ax.plot(t, sig[0], color="black", lw=1.0, label="I")
        ax.plot(t, sig[1], color="white", lw=1.0, label="Q")
        ax.set_xlim(t[0], t[-1]); ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(f"({chr(97 + c)}) {cd.pn(mod)}" + ("" if pred == c else f"  [pred {cd.pn(mods[pred])}]"),
                     fontsize=10)
        ax.set_xlabel("sample"); ax.set_yticks([])
        if c == 0:
            ax.legend(loc="upper right", fontsize=7, facecolor="gray")
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    axes[-1].axis("off")
    fig.colorbar(sm, ax=axes[-1], fraction=0.6, label="contribution to the decision")
    fig.suptitle(f"Grad-CAM++ heat maps, RadioML2016.10a, {args.snr} dB (paper Fig. 10)")
    fig.tight_layout()
    out = os.path.join(out_dir, f"fig10_gradcam_{args.snr}dB.png")
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    main()
