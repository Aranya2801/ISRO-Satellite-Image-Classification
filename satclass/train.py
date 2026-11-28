"""Training entry point.

    python -m satclass.train --config configs/base.yaml
    python -m satclass.train --config configs/base.yaml --model resnet --aug none --name resnet_noaug

Anything in the yaml can be overridden from the command line. Each run writes
to runs/<name>/:
    config.json, history.json, best.pt, metrics.json, logits_{val,test}.pt
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .data import CLASSES, BatchLoader, EuroSATCache
from .metrics import summarize
from .models import build_model, count_params

DEFAULTS = dict(
    name=None,
    data="data/eurosat_rgb.npz",
    out="runs",
    model="resnet-se",
    aug="d4+",              # none | flip | d4 | d4+ | robust
    rgb_indices=False,
    train_frac=1.0,
    epochs=15,
    batch_size=128,
    lr=0.1,
    momentum=0.9,
    weight_decay=5e-4,
    warmup_epochs=1,
    label_smoothing=0.0,
    seed=0,
    threads=2,
)


def get_config(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", type=lambda s: s.lower() in ("1", "true", "yes"))
        else:
            ap.add_argument(f"--{k}", type=type(v) if v is not None else str)
    args = ap.parse_args(argv)
    cfg = dict(DEFAULTS)
    if args.config:
        with open(args.config) as f:
            cfg.update(yaml.safe_load(f) or {})
    cfg.update({k: v for k, v in vars(args).items() if v is not None and k != "config"})
    if not cfg["name"]:
        cfg["name"] = f"{cfg['model']}_{cfg['aug']}_f{cfg['train_frac']}_s{cfg['seed']}"
    return cfg


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * 0.5 * (1 + math.cos(math.pi * t))


@torch.no_grad()
def predict_logits(model, loader):
    model.eval()
    out, ys = [], []
    for xb, yb in loader:
        out.append(model(xb))
        ys.append(yb)
    return torch.cat(out), torch.cat(ys)


def run(cfg):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.set_num_threads(cfg["threads"])
    out = Path(cfg["out"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)

    ds = EuroSATCache(cfg["data"])
    mean, std = ds.channel_stats()
    xtr, ytr = ds.tensors("train", cfg["train_frac"], cfg["seed"])
    xva, yva = ds.tensors("val")
    xte, yte = ds.tensors("test")
    kw = dict(mean=mean, std=std, add_indices=cfg["rgb_indices"])
    train_dl = BatchLoader(xtr, ytr, cfg["batch_size"], shuffle=True, aug=cfg["aug"],
                           seed=cfg["seed"], **kw)
    val_dl = BatchLoader(xva, yva, 256, **kw)
    test_dl = BatchLoader(xte, yte, 256, **kw)

    in_ch = xtr.shape[1] + (3 if cfg["rgb_indices"] and xtr.shape[1] == 3 else 0)
    model = build_model(cfg["model"], in_ch=in_ch, num_classes=len(CLASSES))
    cfg["params"] = count_params(model)
    cfg["mean"] = [round(float(v), 5) for v in mean]     # needed again at inference time
    cfg["std"] = [round(float(v), 5) for v in std]
    cfg["n_train"] = len(ytr)
    with open(out / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"[{cfg['name']}] {cfg['params']/1e6:.2f}M params, {len(ytr)} train imgs")

    # no weight decay on BN / bias
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": cfg["weight_decay"]},
                           {"params": no_decay, "weight_decay": 0.0}],
                          lr=cfg["lr"], momentum=cfg["momentum"], nesterov=True)

    steps_per_epoch = len(train_dl)
    total = cfg["epochs"] * steps_per_epoch
    warm = cfg["warmup_epochs"] * steps_per_epoch
    step, best_acc, history = 0, -1.0, []

    for epoch in range(cfg["epochs"]):
        model.train()
        t0, run_loss, run_correct, seen = time.time(), 0.0, 0, 0
        for xb, yb in train_dl:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, warm, cfg["lr"])
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=cfg["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            run_loss += loss.item() * len(yb)
            run_correct += (logits.argmax(1) == yb).sum().item()
            seen += len(yb)

        vlog, vy = predict_logits(model, val_dl)
        val_acc = (vlog.argmax(1) == vy).float().mean().item()
        val_loss = F.cross_entropy(vlog, vy).item()
        rec = dict(epoch=epoch + 1, train_loss=run_loss / seen, train_acc=run_correct / seen,
                   val_loss=val_loss, val_acc=val_acc, secs=time.time() - t0)
        history.append(rec)
        flag = ""
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), out / "best.pt")
            flag = " *"
        print(f"  ep {epoch+1:3d}  loss {rec['train_loss']:.4f}  train {rec['train_acc']:.4f}  "
              f"val {val_acc:.4f}  ({rec['secs']:.0f}s){flag}", flush=True)

    with open(out / "history.json", "w") as f:
        json.dump(history, f, indent=1)

    model.load_state_dict(torch.load(out / "best.pt"))
    vlog, vy = predict_logits(model, val_dl)
    tlog, ty = predict_logits(model, test_dl)
    torch.save({"logits": vlog, "y": vy}, out / "logits_val.pt")
    torch.save({"logits": tlog, "y": ty}, out / "logits_test.pt")
    m = summarize(ty.numpy(), tlog.argmax(1).numpy(), len(CLASSES))
    m["best_val_acc"] = best_acc
    m["train_minutes"] = sum(h["secs"] for h in history) / 60
    with open(out / "metrics.json", "w") as f:
        json.dump(m, f, indent=1)
    print(f"[{cfg['name']}] test OA {m['oa']:.4f}  macro-F1 {m['macro_f1']:.4f}  kappa {m['kappa']:.4f}")
    return m


def main(argv=None):
    run(get_config(argv))


if __name__ == "__main__":
    main()
