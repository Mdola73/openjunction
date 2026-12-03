"""Train one configuration and evaluate it on the fixed test clips.

Model selection and early stopping use validation macro F1. Class weights come
from training data only.
"""
import json, os, random, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from .config import RunConfig
from .dataprep.dataset import FrameDataset, make_transform
from .metrics import evaluate
from .models import build


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys, clips = [], [], []
    for x, y, c in loader:
        probs.append(torch.softmax(model(x.to(device)), 1).cpu())
        ys += y.tolist(); clips += list(c)
    return clips, torch.cat(probs).numpy(), ys


def run(cfg: RunConfig, frames_root, splits, out_dir="runs", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.seed)
    train_ids = set(splits["budgets"][str(cfg.fraction)])
    tr = FrameDataset(frames_root, "train", train_ids, make_transform(True, cfg.augment, cfg.image_size))
    va = FrameDataset(frames_root, "val", None, make_transform(False, False, cfg.image_size))
    te = FrameDataset(frames_root, "test", None, make_transform(False, False, cfg.image_size))
    g = torch.Generator().manual_seed(cfg.seed)
    tl = DataLoader(tr, cfg.batch_size, shuffle=True, generator=g, num_workers=2)
    vl = DataLoader(va, cfg.batch_size, num_workers=2)
    sl = DataLoader(te, cfg.batch_size, num_workers=2)

    model = build(cfg.model).to(device)
    lr = cfg.finetune_lr if cfg.model == "mnv2_finetune" else cfg.lr
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=tr.class_weights().to(device))

    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, cfg.name + ".pt")
    best, bad, history = -1.0, 0, []
    for epoch in range(cfg.epochs):
        model.train(); t0 = time.time(); total = 0.0
        for x, y, _ in tl:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward(); opt.step(); total += loss.item() * len(y)
        clips, p, ys = predict(model, vl, device)
        val = evaluate(clips, p, ys)["clip"]["macro_f1"]
        history.append({"epoch": epoch, "train_loss": total / max(1, len(tr)), "val_clip_macro_f1": val, "sec": time.time() - t0})
        print(f"{cfg.name} epoch {epoch}: loss {history[-1]['train_loss']:.3f} val F1 {val:.3f}")
        if val > best:
            best, bad = val, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    clips, p, ys = predict(model, sl, device)
    result = cfg.to_dict() | {"best_val_clip_macro_f1": best, "test": evaluate(clips, p, ys), "history": history,
                              "n_train_frames": len(tr), "n_train_clips": len(train_ids)}
    with open(os.path.join(out_dir, cfg.name + ".json"), "w") as f:
        json.dump(result, f, indent=2)
    return result
