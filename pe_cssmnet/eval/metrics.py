"""Classification metrics shared by training and evaluation scripts."""
import numpy as np


def confusion(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def summarize(y_true, y_pred, snr, n_classes):
    """Overall accuracy, macro precision/recall/F1, accuracy per SNR, confusion matrices.
    All accuracies in percent."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    snr = np.asarray(snr)
    cm = confusion(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(np.float64)
    prec = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    snrs = sorted(int(v) for v in np.unique(snr))
    acc_snr = {v: float((y_pred[snr == v] == y_true[snr == v]).mean() * 100) for v in snrs}
    res = {
        "overall_acc": float((y_pred == y_true).mean() * 100),
        "macro_precision": float(prec.mean() * 100),
        "macro_recall": float(rec.mean() * 100),
        "macro_f1": float(f1.mean() * 100),
        "acc_per_snr": acc_snr,
        "avg_acc_snr_ge0": float(np.mean([a for v, a in acc_snr.items() if v >= 0])),
        "avg_acc_snr_lt0": float(np.mean([a for v, a in acc_snr.items() if v < 0])),
        "max_acc": max(acc_snr.values()),
        "confusion_all": cm.tolist(),
    }
    if 4 in acc_snr:
        res["confusion_4dB"] = confusion(y_true[snr == 4], y_pred[snr == 4], n_classes).tolist()
    return res
