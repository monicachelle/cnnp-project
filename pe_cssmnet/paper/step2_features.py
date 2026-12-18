"""
Step 2 - learned features for F4 (t-SNE) and the phase-equivariance demonstration in F1(c).

Uses the trained seed-0 models on the RadioML2016.10a test set of seed 0 (needs the dataset cache
datasets/cache/rml2016a, as for training). CPU only, about 2-4 minutes.
  * t-SNE: penultimate features = input of the final linear layer (PE-CSSMNet: the 64-unit hidden
    layer of the head; CDSCNN: the 256-channel complex feature, as |.|), all test signals at -4 dB and 18 dB,
    embedded in 2-D with t-SNE (perplexity 30, PCA init, fixed random_state) + silhouette score
    of the true classes in the original feature space.
  * Equivariance demo: the most confidently classified QAM16 test signal at 18 dB, rotated by 0, 60 and 120 degrees ->
    input I/Q, one internal complex feature channel after the PE-CSSM blocks, and the softmax output.
Output: out/features_tsne.npz, out/equivariance_demo.npz
"""
import numpy as np
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

import common as c
from data.rml import RMLDataset, rms_normalize
from step1_efficiency import load_trained

DS, SEED, SNRS = "rml2016a", 0, (-4, 18)


def feature_fn(model_key, model):
    """Return f(x) -> classifier input features (real numpy)."""
    store = {}
    last = model.classifier[-1] if isinstance(model.classifier, torch.nn.Sequential) else model.classifier
    h = last.register_forward_pre_hook(lambda mod, inp: store.__setitem__("f", inp[0]))
    def f(x):
        model(x)
        z = store["f"]
        if z.dim() == 2 and z.shape[1] % 2 == 0 and model_key == "cdscnn":   # [re; im] -> |z|
            k = z.shape[1] // 2
            z = torch.sqrt(z[:, :k] ** 2 + z[:, k:] ** 2)
        return z.reshape(len(z), -1).numpy()
    f.hook = h
    return f


@torch.no_grad()
def main():
    torch.set_flush_denormal(True)
    ds = RMLDataset(DS, "test", SEED, normalize=None)
    raw = ds.X.numpy().astype(np.float32)
    y, snr = ds.y.numpy(), ds.snr.numpy()
    x_all = rms_normalize(raw).astype(np.float32)
    classes = ds.meta["classes"]
    out = {"classes": np.array(classes)}
    for m in ("pe", "cdscnn"):
        model, _, _ = load_trained(m, DS)
        f = feature_fn(m, model)
        for s in SNRS:
            sel = snr == s
            feats = np.concatenate([f(torch.from_numpy(x_all[sel][i:i + 512])) for i in range(0, sel.sum(), 512)])
            z = (feats - feats.mean(0)) / (feats.std(0) + 1e-8)
            emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(z)
            sil = silhouette_score(z, y[sel])
            out[f"{m}_{s}_emb"], out[f"{m}_{s}_y"], out[f"{m}_{s}_sil"] = emb, y[sel], sil
            print(f"  t-SNE {c.MODEL[m]['label']:18s} {s:>3d} dB: {sel.sum()} signals, silhouette {sil:.3f}")
    np.savez(c.OUT + "/features_tsne.npz", **out)

    # ---- phase-equivariance demonstration (PE-CSSMNet) ----
    model, _, _ = load_trained("pe", DS)
    k = classes.index("QAM16")
    cand = np.flatnonzero((y == k) & (snr == 18))
    pr = torch.softmax(model(torch.from_numpy(x_all[cand])), 1).numpy()
    i = int(cand[np.argmax(pr[:, k])])          # the most confidently correct QAM16 example
    x0 = torch.from_numpy(x_all[i:i + 1])
    angles = (0, 60, 120)
    demo = {"angles": np.array(angles), "class": classes[k], "classes": np.array(classes)}
    for a in angles:
        ph = np.deg2rad(a)
        xr = x0.clone()
        xr[:, 0] = x0[:, 0] * np.cos(ph) - x0[:, 1] * np.sin(ph)
        xr[:, 1] = x0[:, 0] * np.sin(ph) + x0[:, 1] * np.cos(ph)
        re, im = model.sequence(xr)                               # (1, T, C)
        ch = int(torch.sqrt(re[0] ** 2 + im[0] ** 2).mean(0).argmax())  # strongest channel (same for all angles)
        demo[f"x_{a}"] = xr[0].numpy()
        demo[f"feat_{a}"] = np.stack([re[0, :, ch].numpy(), im[0, :, ch].numpy()])
        demo[f"stats_{a}"] = model.features(xr)[0].numpy()
        demo[f"prob_{a}"] = torch.softmax(model(xr), 1)[0].numpy()
    demo["channel"] = ch
    demo["max_feature_diff"] = max(np.abs(demo[f"stats_{a}"] - demo["stats_0"]).max() for a in angles)
    np.savez(c.OUT + "/equivariance_demo.npz", **demo)
    print(f"  equivariance demo: {classes[k]} @18 dB, max change of invariant features "
          f"over rotations = {demo['max_feature_diff']:.2e}")


if __name__ == "__main__":
    main()
