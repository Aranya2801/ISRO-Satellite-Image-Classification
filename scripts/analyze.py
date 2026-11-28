"""Everything after training: tables, TTA, calibration, robustness, Grad-CAM, figures.

    python scripts/analyze.py            # reads runs/, writes results/

Expects the run names from scripts/run_experiments.sh.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from satclass.corruptions import CORRUPTIONS, TRAIN_CORRUPTIONS  # noqa: E402
from satclass.data import CLASSES, EuroSATCache, d4_transform  # noqa: E402
from satclass.gradcam import gradcam  # noqa: E402
from satclass.metrics import ece, fit_temperature, mcnemar, nll, summarize  # noqa: E402
from satclass.models import build_model  # noqa: E402

RUNS = Path("runs")
OUT = Path("results")
FIG = OUT / "figures"
MAIN = "main_resnet-se_d4plus"
SHORT = ["AnnCrop", "Forest", "HerbVeg", "Highway", "Indust", "Pasture",
         "PermCrop", "Resid", "River", "SeaLake"]

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
torch.set_num_threads(1 if "--quick" in sys.argv else 2)


def load_run(name):
    d = RUNS / name
    cfg = json.loads((d / "config.json").read_text())
    m = build_model(cfg["model"], 6 if cfg["rgb_indices"] else 3, 10)
    m.load_state_dict(torch.load(d / "best.pt"))
    return m.eval(), cfg


@torch.no_grad()
def logits_of(model, x01, mean, std, bs=500):
    """x01: float NCHW in [0,1] (already corrupted / transformed)."""
    out = []
    for i in range(0, len(x01), bs):
        xb = (x01[i:i + bs] - mean) / std
        out.append(model(xb))
    return torch.cat(out)


def main():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True, parents=True)
    ds = EuroSATCache("data/eurosat_rgb.npz")
    mean, std = ds.channel_stats()
    mean = torch.tensor(mean).view(1, 3, 1, 1)
    std = torch.tensor(std).view(1, 3, 1, 1)
    xte_u8, yte = ds.tensors("test")
    if "--quick" in sys.argv:          # for debugging the script itself
        xte_u8, yte = xte_u8[::10], yte[::10]
    xte = xte_u8.float() / 255
    summary = {}

    # ------------------------------------------------------------ run table
    rows = []
    for d in sorted(RUNS.glob("*/metrics.json")):
        m = json.loads(d.read_text())
        c = json.loads((d.parent / "config.json").read_text())
        rows.append(dict(name=d.parent.name, model=c["model"], aug=c["aug"],
                         rgb_indices=c["rgb_indices"], train_frac=c["train_frac"],
                         n_train=c["n_train"], epochs=c["epochs"], params=c["params"],
                         oa=m["oa"], macro_f1=m["macro_f1"], kappa=m["kappa"],
                         val=m["best_val_acc"], minutes=m["train_minutes"]))
    summary["runs"] = rows

    # ------------------------------------------------------------ main model
    model, _ = load_run(MAIN)
    mm = json.loads((RUNS / MAIN / "metrics.json").read_text())
    summary["main"] = mm

    # test-time augmentation over D4, for every RGB full-data run
    tta, preds = {}, {}
    for r in rows:
        if r["rgb_indices"] or r["train_frac"] < 1:
            continue
        mdl, _ = load_run(r["name"])
        probs = torch.stack([logits_of(mdl, d4_transform(xte, k), mean, std).softmax(1)
                             for k in range(8)])
        single = probs[0].argmax(1)
        ens = probs.mean(0).argmax(1)
        # how often do the 8 views disagree with each other?
        agree = (probs.argmax(2) == probs.argmax(2)[0:1]).all(0).float().mean().item()
        preds[r["name"]] = single.numpy()
        preds[r["name"] + "+tta"] = ens.numpy()
        tta[r["name"]] = dict(
            single_oa=(single == yte).float().mean().item(),
            tta_oa=(ens == yte).float().mean().item(),
            tta_f1=summarize(yte.numpy(), ens.numpy(), 10)["macro_f1"],
            per_view_oa=[(probs[k].argmax(1) == yte).float().mean().item() for k in range(8)],
            all_views_agree=agree,
        )
        print("TTA", r["name"], tta[r["name"]]["single_oa"], "->", tta[r["name"]]["tta_oa"])
    summary["tta"] = tta

    # paired significance tests on the test set
    pairs = [(MAIN, "abl_model_resnet_noSE"), (MAIN, "abl_aug_none"), (MAIN, "abl_aug_d4"),
             (MAIN, "abl_model_simplecnn"), (MAIN, "robust_resnet-se"),
             (MAIN + "+tta", MAIN)]
    sig = []
    for a, b in pairs:
        if a in preds and b in preds:
            bb, cc, p = mcnemar(yte.numpy(), preds[a], preds[b])
            sig.append(dict(a=a, b=b, a_only=bb, b_only=cc, p=p))
            print(f"mcnemar {a} vs {b}: {bb} vs {cc}, p={p:.3g}")
    summary["mcnemar"] = sig

    # ------------------------------------------------------------ calibration
    v = torch.load(RUNS / MAIN / "logits_val.pt")
    t = torch.load(RUNS / MAIN / "logits_test.pt")
    T = fit_temperature(v["logits"], v["y"])
    p_raw = t["logits"].softmax(1).numpy()
    p_cal = (t["logits"] / T).softmax(1).numpy()
    e_raw, bins_raw = ece(p_raw, t["y"].numpy())
    e_cal, bins_cal = ece(p_cal, t["y"].numpy())
    summary["calibration"] = dict(
        temperature=T, ece_before=e_raw, ece_after=e_cal,
        nll_before=nll(t["logits"], t["y"]), nll_after=nll(t["logits"] / T, t["y"]),
        mean_conf_before=float(p_raw.max(1).mean()), mean_conf_after=float(p_cal.max(1).mean()),
    )
    print("calibration", summary["calibration"])

    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for bins, lab, c in ((bins_raw, f"raw (ECE {e_raw*100:.2f}%)", "C3"),
                         (bins_cal, f"T={T:.2f} (ECE {e_cal*100:.2f}%)", "C0")):
        cf, acc, _ = zip(*bins)
        ax.plot(cf, acc, "o-", ms=3, label=lab, color=c)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlim(0.3, 1.01)
    ax.set_ylim(0.3, 1.01)
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title("Reliability (test set)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "reliability.png")
    plt.close(fig)

    # ------------------------------------------------------------ robustness
    rob = {}
    compare = [MAIN, "abl_aug_none", "abl_model_simplecnn", "robust_resnet-se"]
    for name in compare:
        if not (RUNS / name / "best.pt").exists():
            continue
        mdl, _ = load_run(name)
        clean = (logits_of(mdl, xte, mean, std).argmax(1) == yte).float().mean().item()
        rob[name] = {"clean": clean}
        for cname, fn in CORRUPTIONS.items():
            accs = []
            for s in range(1, 6):
                xc = fn(xte, s)
                accs.append((logits_of(mdl, xc, mean, std).argmax(1) == yte).float().mean().item())
            rob[name][cname] = accs
        seen = [np.mean(rob[name][c]) for c in CORRUPTIONS if c in TRAIN_CORRUPTIONS]
        unseen = [np.mean(rob[name][c]) for c in CORRUPTIONS if c not in TRAIN_CORRUPTIONS]
        rob[name]["mean_seen"] = float(np.mean(seen))
        rob[name]["mean_unseen"] = float(np.mean(unseen))
        rob[name]["mean_all"] = float(np.mean(seen + unseen))
        print("robustness", name, {k: round(v[-1] if isinstance(v, list) else v, 3)
                                   for k, v in rob[name].items()})
    summary["robustness"] = rob

    fig, axes = plt.subplots(1, len(CORRUPTIONS), figsize=(12, 2.9), sharey=True)
    labels = {MAIN: "ResNet-SE, D4+", "abl_aug_none": "ResNet-SE, no aug",
              "abl_model_simplecnn": "SimpleCNN, D4+", "robust_resnet-se": "ResNet-SE, robust aug"}
    for ax, cname in zip(axes, CORRUPTIONS):
        for i, name in enumerate(rob):
            ax.plot(range(0, 6), [rob[name]["clean"]] + rob[name][cname], "o-", ms=3,
                    label=labels.get(name, name), color=f"C{i}")
        ax.set_title(cname.replace("_", " ") + ("" if cname in TRAIN_CORRUPTIONS else " (unseen)"))
        ax.set_xlabel("severity")
        ax.set_xticks(range(6))
    axes[0].set_ylabel("test accuracy")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "robustness.png")
    plt.close(fig)

    # ------------------------------------------------------------ confusion matrix
    cm = np.array(mm["confusion"])
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(10), SHORT, rotation=45, ha="right")
    ax.set_yticks(range(10), SHORT)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Test confusion matrix (OA {mm['oa']*100:.2f}%)")
    fig.tight_layout()
    fig.savefig(FIG / "confusion.png")
    plt.close(fig)
    off = [(int(cm[i, j]), CLASSES[i], CLASSES[j]) for i in range(10) for j in range(10) if i != j]
    summary["top_confusions"] = sorted(off, reverse=True)[:6]

    # ------------------------------------------------------------ curves
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
    for name, lab in ((MAIN, "ResNet-SE D4+"), ("abl_aug_none", "ResNet-SE no aug"),
                      ("abl_aug_d4", "ResNet-SE D4")):
        p = RUNS / name / "history.json"
        if not p.exists():
            continue
        h = json.loads(p.read_text())
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], label=lab)
        axes[1].plot(ep, [r["val_acc"] for r in h], label=lab)
    axes[0].set_title("train loss")
    axes[1].set_title("val accuracy")
    axes[1].set_ylim(0.6, 1.0)
    for a in axes:
        a.set_xlabel("epoch")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "curves.png")
    plt.close(fig)

    # ------------------------------------------------------------ label efficiency
    le = sorted([(r["train_frac"], r["n_train"], r["oa"]) for r in rows
                 if r["model"] == "resnet-se" and r["aug"] == "d4+" and not r["rgb_indices"]])
    summary["label_efficiency"] = le
    if len(le) > 1:
        fig, ax = plt.subplots(figsize=(3.6, 2.8))
        ax.semilogx([n for _, n, _ in le], [a * 100 for _, _, a in le], "o-")
        for f, n, a in le:
            ax.annotate(f"{a*100:.1f}", (n, a * 100), textcoords="offset points",
                        xytext=(6, -12), fontsize=7)
        ax.set_xlim(120, 40000)
        ax.set_xlabel("labelled training images (log)")
        ax.set_ylabel("test OA (%)")
        ax.set_title("Label efficiency")
        fig.tight_layout()
        fig.savefig(FIG / "label_efficiency.png")
        plt.close(fig)

    # ------------------------------------------------------------ grad-cam
    rng = np.random.default_rng(3)
    picks = []
    for c in range(10):
        idx = np.flatnonzero(yte.numpy() == c)
        picks.extend(rng.choice(idx, 2, replace=False))
    picks = torch.tensor(picks)
    xs = xte[picks]
    cams = gradcam(model, (xs - mean) / std)
    with torch.no_grad():
        pred = model((xs - mean) / std).argmax(1)
    fig, axes = plt.subplots(4, 10, figsize=(12, 5.2))
    for k in range(20):
        col, row = k // 2, (k % 2) * 2
        img = xs[k].permute(1, 2, 0).numpy()
        axes[row, col].imshow(img)
        axes[row + 1, col].imshow(img)
        axes[row + 1, col].imshow(cams[k], cmap="jet", alpha=0.45)
        ok = pred[k] == yte[picks[k]]
        axes[row, col].set_title(SHORT[col] if row == 0 else "", fontsize=8)
        axes[row + 1, col].set_xlabel(("" if ok else "x ") + SHORT[pred[k]], fontsize=7,
                                      color="k" if ok else "r")
    for a in axes.flat:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("Grad-CAM, main model (rows 2 and 4: heatmap, label = prediction)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "gradcam.png")
    plt.close(fig)

    with open(OUT / "summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print("wrote", OUT / "summary.json")


if __name__ == "__main__":
    main()
