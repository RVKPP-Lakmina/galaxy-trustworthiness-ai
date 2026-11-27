"""Train stage: python -m astrotrust train --backbone resnet34 --seeds 0 1 ... (resumable)."""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from astrotrust.eval.metrics import accuracy, macro_f1
from astrotrust.models.factory import build_model, loss_fn


def add_parser(sub):
    p = sub.add_parser("train", help="train backbone over seeds (resumable)")
    p.add_argument("--backbone", required=True, choices=["resnet34", "efficientnet_b0", "vgg16"])
    p.add_argument("--config", default=None, help="default configs/train_<backbone>.yaml")
    p.add_argument("--seed", "--seeds", dest="seeds", type=int, nargs="+", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="max samples per split (smoke test)")
    p.add_argument("--data-root", default=None, help="dir containing work/ (default: cwd)")
    p.add_argument("--work-dir", default=None)
    p.add_argument("--out", default="results")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--codecarbon", action="store_true")
    p.set_defaults(func=run)
    return p


def load_data(work, limit=None):
    work = Path(work)
    man = pd.read_csv(work / "manifest.csv")
    imgs = np.load(work / "images_224.npy", mmap_mode="r")
    rows = {}
    for s in ("train", "val", "test"):
        ids = np.flatnonzero((man.split == s).to_numpy())
        rows[s] = np.sort(np.random.default_rng(0).permutation(ids)[:limit]) if limit else ids
    return man, imgs, rows


def get_batch(imgs, labels, ids, dev):
    ids = np.sort(ids)
    x = torch.from_numpy(np.ascontiguousarray(imgs[ids])).to(dev, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float().div_(255)
    return x, torch.from_numpy(labels[ids]).long().to(dev)


def augment(x):
    """On-device aug: random flip, rot90, plus random rotation via affine grid."""
    B = x.shape[0]
    dev = x.device
    f = torch.rand(B, device=dev) < 0.5
    x = torch.where(f.view(B, 1, 1, 1), x.flip(3), x)
    x = torch.rot90(x, int(torch.randint(0, 4, (1,)).item()), (2, 3))
    th = (torch.rand(B, device=dev) * 2 - 1) * math.pi
    c, s = th.cos(), th.sin()
    z = torch.zeros_like(c)
    theta = torch.stack([torch.stack([c, -s, z], 1), torch.stack([s, c, z], 1)], 1)
    grid = torch.nn.functional.affine_grid(theta, list(x.shape), align_corners=False)
    return torch.nn.functional.grid_sample(x, grid, padding_mode="reflection", align_corners=False)


@torch.no_grad()
def evaluate(model, imgs, labels, ids, dev, bs, amp):
    model.eval()
    ids = np.sort(ids)
    preds = []
    for i in range(0, len(ids), bs):
        x, _ = get_batch(imgs, labels, ids[i:i + bs], dev)
        with torch.autocast(dev.type, enabled=amp):
            preds.append(model(x.contiguous(memory_format=torch.channels_last)).argmax(1).cpu())
    p = torch.cat(preds).numpy()
    y = labels[ids]
    return accuracy(y, p), macro_f1(y, p)


def train_one(cfg, bb, seed, imgs, labels, rows, out, dev, args):
    ck = Path(out) / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    best_p, last_p, done_p = ck / f"{bb}_s{seed}.pt", ck / f"{bb}_s{seed}.last.pt", ck / f"{bb}_s{seed}.done"
    if done_p.exists():
        print(f"[skip] {bb} seed {seed} already finished")
        return
    epochs, bs = cfg["epochs"], cfg["batch_size"]
    amp = bool(cfg.get("amp", True)) and dev.type == "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = build_model(bb, cfg["dropout"], not args.no_pretrained).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    tr = rows["train"]
    spe = max(1, len(tr) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * spe)
    scaler = torch.amp.GradScaler(enabled=amp)
    crit = loss_fn()
    start, best_f1 = 0, -1.0
    if last_p.exists():
        s = torch.load(last_p, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"])
        start, best_f1 = s["epoch"], s["best_f1"]
        print(f"[resume] {bb} seed {seed} from epoch {start}")
    run = None
    if args.wandb:
        try:
            import wandb
            os.environ.setdefault("WANDB_MODE", "online" if os.environ.get("WANDB_API_KEY") else "offline")
            run = wandb.init(project="astrotrust", name=f"{bb}_s{seed}", config={**cfg, "seed": seed},
                             dir=str(out), reinit=True)
        except Exception as e:
            print("wandb disabled:", e)
    tracker = None
    if args.codecarbon:
        try:
            from codecarbon import EmissionsTracker
            tracker = EmissionsTracker(project_name=f"{bb}_s{seed}", output_dir=str(out), log_level="error")
            tracker.start()
        except Exception as e:
            print("codecarbon disabled:", e)
    for ep in range(start, epochs):
        model.train()
        perm = np.random.default_rng(seed * 1000 + ep).permutation(tr)
        t0, tot = time.time(), 0.0
        for i in range(spe):
            x, y = get_batch(imgs, labels, perm[i * bs:(i + 1) * bs], dev)
            x = augment(x).contiguous(memory_format=torch.channels_last)
            with torch.autocast(dev.type, enabled=amp):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        acc, f1 = evaluate(model, imgs, labels, rows["val"], dev, bs, amp)
        print(f"{bb} s{seed} ep{ep + 1}/{epochs} loss {tot / spe:.4f} val_acc {acc:.4f} "
              f"val_f1 {f1:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if run:
            run.log({"epoch": ep + 1, "loss": tot / spe, "val_acc": acc, "val_f1": f1})
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"state": model.state_dict(), "dropout": cfg["dropout"], "val_f1": f1,
                        "backbone": bb, "seed": seed, "epoch": ep + 1}, best_p)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep + 1, "best_f1": best_f1}, last_p)
    co2 = tracker.stop() if tracker else None
    if run:
        run.finish()
    done_p.write_text(json.dumps({"val_f1": best_f1, "epochs": epochs, "co2_kg": co2}))
    last_p.unlink(missing_ok=True)
    print(f"[done] {bb} seed {seed} best val_f1 {best_f1:.4f}")


def run(args):
    cfg = yaml.safe_load(open(args.config or f"configs/train_{args.backbone}.yaml"))
    bb = cfg.get("backbone", args.backbone)
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    work = args.work_dir or os.path.join(args.data_root or ".", "work")
    man, imgs, rows = load_data(work, args.limit)
    labels = man["label"].to_numpy().astype(np.int64)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    for seed in seeds:
        try:
            train_one(cfg, bb, seed, imgs, labels, rows, args.out, dev, args)
        except torch.cuda.OutOfMemoryError:
            if cfg["batch_size"] <= 16:
                raise
            cfg["batch_size"] //= 2
            torch.cuda.empty_cache()
            print(f"OOM -> retrying with batch_size {cfg['batch_size']}")
            train_one(cfg, bb, seed, imgs, labels, rows, args.out, dev, args)
