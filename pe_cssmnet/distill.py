"""
Knowledge distillation for train.py (22 Dec 2026). Used only when a config has a train.distill section.

  distill:
    teacher: teachers/cdscnn_aug_rml2016a/seed{seed}.pt    # {seed} = the seed of this run
    alpha: 0.5          # weight of the teacher term
    temperature: 2.0

  loss = (1 - alpha) * CE(student, label) + alpha * T^2 * KL( softmax(teacher/T) || softmax(student/T) )

The teacher must have been trained with the SAME seed, because each seed has its own train/val/test split.
Another seed's teacher would have seen some of this run's test signals. load_teacher() refuses that.
Teacher scores are computed once for the training signals (they do not change), so training is not slowed down.
Validation and test never use the teacher.
"""
import os

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from models import build_model


class WithTeacher(Dataset):
    """Wraps a training set: returns (x, y, snr, teacher_logits)."""

    def __init__(self, base, logits):
        assert len(base) == len(logits)
        self.base, self.logits = base, logits

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return (*self.base[i], self.logits[i])


def load_teacher(path, dataset, seed, classes, device):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"teacher file not found: {path}")
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck["seed"] != seed or ck["dataset"] != dataset:
        raise ValueError(f"teacher is for {ck['dataset']} seed {ck['seed']}, this run is {dataset} seed {seed} "
                         "- different split, test signals would leak into training")
    if list(ck["classes"]) != list(classes):
        raise ValueError("teacher and dataset have different class lists")
    mcfg = dict(ck["model_config"])
    with torch.random.fork_rng():                       # building the teacher must not change the student's RNG
        model = build_model(mcfg.pop("name"), num_classes=len(classes), **mcfg)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


@torch.no_grad()
def teacher_logits(model, ds, device, batch=1024):
    out = []
    for a in range(0, len(ds), batch):
        x = torch.stack([ds[i][0] for i in range(a, min(a + batch, len(ds)))])
        out.append(model(x.to(device)).float().cpu())
    return torch.cat(out)


def kd_loss(student, teacher, ce, alpha, temperature):
    t = temperature
    kl = F.kl_div(F.log_softmax(student / t, 1), F.softmax(teacher / t, 1), reduction="batchmean")
    return (1 - alpha) * ce + alpha * t * t * kl
