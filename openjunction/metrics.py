"""Frame- and clip-level evaluation (macro F1 is the primary metric)."""
from collections import defaultdict
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, precision_recall_fscore_support
from . import CLASSES


def clip_level(clip_ids, probs, labels):
    """Average the frame probability vectors of each clip, then take the argmax."""
    acc = defaultdict(list)
    truth = {}
    for c, p, y in zip(clip_ids, probs, labels):
        acc[c].append(np.asarray(p, dtype=float))
        if c in truth and truth[c] != y:
            raise ValueError(f"clip {c} has frames with different labels")
        truth[c] = y
    ids = sorted(acc)
    return ids, [int(np.mean(acc[c], 0).argmax()) for c in ids], [truth[c] for c in ids]


def report(y_true, y_pred):
    labels = list(range(len(CLASSES)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i, c in enumerate(CLASSES)},
        "confusion": cm.tolist(),
        # the costly mistakes: heavy traffic called light, or light called heavy
        "light_heavy_swaps": int(cm[0, 2] + cm[2, 0]),
    }


def evaluate(clip_ids, probs, labels):
    frame_pred = [int(np.argmax(p)) for p in probs]
    _, cp, ct = clip_level(clip_ids, probs, labels)
    return {"frame": report(labels, frame_pred), "clip": report(ct, cp)}
