"""ASTRO-TRUST Streamlit app.  Run: streamlit run src/astrotrust/app/streamlit_app.py
UC1: evaluate a triage policy from results/preds/*.npz.  UC2: review a batch of images with a checkpoint."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

from astrotrust.eval.failure import ALL_SCORES, SOFTMAX_THRESHOLD, compute_scores
from astrotrust.eval.triage import apply_tau, aurc, discover, load_preds, risk_coverage, select_tau

CLASSES = [f"class {i}" for i in range(10)]  # Galaxy10 DECaLS label indices


@st.cache_data(show_spinner=False)
def _load(path: str):
    d = load_preds(path)
    return {k: d[k] for k in ("y", "pred", "correct", "scores", "split") if k in d}


def _tau_for(d_ref, score, eps):
    if score == "softmax_thr0.8":
        return SOFTMAX_THRESHOLD
    v = (np.asarray(d_ref["split"]).astype(str) == "val") if "split" in d_ref else np.ones(len(d_ref["y"]), bool)
    return select_tau(d_ref["scores"][score][v], ~d_ref["correct"][v], eps)


def uc1(results_dir: Path):
    st.header("UC1 - Evaluate a triage policy")
    runs = discover(results_dir / "preds")
    if not runs:
        st.warning(f"No prediction files found in `{results_dir / 'preds'}`. Run `python -m astrotrust infer` "
                   "(or copy preds from Colab) and set the results directory in the sidebar.")
        return
    c = st.columns(4)
    bbs = sorted({b for b, _ in runs})
    bb = c[0].selectbox("Backbone", bbs)
    seeds = sorted(s for b, s in runs if b == bb)
    seed = c[1].selectbox("Seed", seeds)
    shifts = runs[(bb, seed)]
    if "sev0" not in shifts:
        st.warning("sev0 predictions are needed to tune tau on validation.")
        return
    ref = _load(str(shifts["sev0"]))
    score = c[2].selectbox("Score", ALL_SCORES, index=0)
    eps = c[3].select_slider("Risk budget eps", [0.01, 0.02, 0.05, 0.10], value=0.02,
                             format_func=lambda v: f"{v:.0%}")
    shift = st.selectbox("Shift (test data)", sorted(shifts))
    d = _load(str(shifts[shift]))
    if score not in d["scores"] or score not in ref["scores"]:
        st.warning(f"Score `{score}` unavailable (predictions lack MC-dropout samples).")
        return
    tau = _tau_for(ref, score, eps)
    sp = np.asarray(d["split"]).astype(str) if "split" in d else None
    m = (sp == "test") if sp is not None and (sp == "test").any() else np.ones(len(d["y"]), bool)
    sc, err = d["scores"][score][m], ~d["correct"][m]
    r = apply_tau(sc, err, tau)
    k = st.columns(4)
    k[0].metric("tau (tuned on sev0 val)", "infeasible" if np.isinf(tau) else f"{tau:.3f}")
    k[1].metric("Workload (deferred)", f"{r['workload']:.1%}")
    k[2].metric("Realised risk", "n/a" if np.isnan(r["realised_risk"]) else f"{r['realised_risk']:.2%}")
    k[3].metric("AURC", f"{aurc(sc, err):.4f}")
    if np.isinf(tau):
        st.info("No threshold meets the risk budget on validation: all items are deferred (workload 100%).")
    import matplotlib.pyplot as plt
    cov, risk = risk_coverage(sc, err)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(cov, risk, label=f"{score} @ {shift}")
    ax.axhline(eps, ls="--", c="grey", label=f"eps={eps:.0%}")
    if not np.isinf(tau):
        ax.scatter([r["coverage"]], [r["realised_risk"]], c="red", zorder=3, label="operating point")
    ax.set_xlabel("Coverage"); ax.set_ylabel("Selective risk"); ax.legend(); ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"{int(m.sum())} test items; accuracy {d['correct'][m].mean():.3f}.")


@st.cache_resource(show_spinner=False)
def _load_model(ckpt_path: str, backbone: str):
    import torch
    from astrotrust.models.factory import build_model
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(backbone, dropout=ck.get("dropout", 0.3), pretrained=False)
    model.load_state_dict(ck["state"])
    return model.eval()


def _infer(model, x, passes=30):
    import torch
    with torch.no_grad():
        f = model.features(x)
        model.eval()
        logits = model.head(f)
        model.head.train()  # dropout on, head only
        mc = torch.stack([torch.softmax(model.head(f), 1) for _ in range(passes)])
        model.head.eval()
    return logits.numpy(), mc.numpy()


def uc2(results_dir: Path, work_dir: Path):
    st.header("UC2 - Review a catalogue batch")
    runs = discover(results_dir / "preds")
    ckpts = sorted((results_dir / "ckpt").glob("*_s*.pt")) if (results_dir / "ckpt").exists() else []
    if not ckpts:
        st.warning(f"No checkpoints found in `{results_dir / 'ckpt'}`. Train a model (or copy a checkpoint) first.")
        return
    ck = st.selectbox("Checkpoint", ckpts, format_func=lambda p: p.name)
    backbone, _, seed = ck.stem.rpartition("_s")
    c = st.columns(2)
    score = c[0].selectbox("Score", ["msp", "neg_energy", "mcd_msp", "neg_mcd_entropy"], key="uc2score")
    eps = c[1].select_slider("Risk budget eps", [0.01, 0.02, 0.05, 0.10], value=0.02,
                             format_func=lambda v: f"{v:.0%}", key="uc2eps")
    ref_path = runs.get((backbone, int(seed)), {}).get("sev0")
    if ref_path is None:
        st.warning("sev0 predictions for this checkpoint are missing, so tau cannot be tuned.")
        return
    tau = _tau_for(_load(str(ref_path)), score, eps)
    st.write(f"tau = **{'infeasible (defer all)' if np.isinf(tau) else f'{tau:.3f}'}** (tuned on sev0 validation)")

    imgs = []
    up = st.file_uploader("Upload images", type=["png", "jpg", "jpeg", "npy"], accept_multiple_files=True)
    from PIL import Image
    for f in up or []:
        a = np.load(f) if f.name.endswith(".npy") else np.asarray(Image.open(f).convert("RGB").resize((224, 224)))
        imgs.append((f.name, a.astype(np.uint8), None))
    npy, man = work_dir / "images_224.npy", work_dir / "manifest.csv"
    if not imgs:
        if npy.exists() and man.exists():
            import pandas as pd
            mf = pd.read_csv(man)
            test = mf[mf.split == "test"]
            n = st.slider("Random test items", 1, 12, 6)
            seed_ui = st.number_input("Sampling seed", 0, 9999, 0)
            pick = np.random.default_rng(int(seed_ui)).choice(len(test), min(n, len(test)), replace=False)
            arr = np.load(npy, mmap_mode="r")
            for i in pick:
                row = test.iloc[i]
                imgs.append((f"idx {int(row.idx)}", np.array(arr[int(row.idx)]), int(row.label)))
        else:
            st.info(f"Upload images, or provide `{npy}` and `{man}` to sample from the test split.")
            return
    import torch
    try:
        model = _load_model(str(ck), backbone)
    except Exception as e:  # factory missing / bad checkpoint
        st.error(f"Could not load model: {e}")
        return
    x = torch.from_numpy(np.stack([a for _, a, _ in imgs])).permute(0, 3, 1, 2).float() / 255.0
    logits, mc = _infer(model, x)
    sc = compute_scores(logits, mc)[score]
    from astrotrust.xai.explain import gradcam, overlay
    cams, _ = gradcam(model, x)
    cols = st.columns(min(3, len(imgs)))
    for i, (name, a, lab) in enumerate(imgs):
        pred = int(logits[i].argmax())
        accept = sc[i] >= tau
        with cols[i % len(cols)]:
            st.image(np.concatenate([a, overlay(a, cams[i])], 1), caption=f"{name}  (left: image, right: Grad-CAM)")
            st.markdown(f"**{'ACCEPT' if accept else 'DEFER'}**  \npred: {CLASSES[pred]}"
                        + (f" (true: {CLASSES[lab]})" if lab is not None else "")
                        + f"  \n{score} = {sc[i]:.3f}")


def main():
    st.set_page_config(page_title="ASTRO-TRUST", layout="wide")
    st.title("ASTRO-TRUST: trust-aware galaxy morphology triage")
    results = Path(st.sidebar.text_input("Results directory", "results"))
    work = Path(st.sidebar.text_input("Work directory", "work"))
    t1, t2 = st.tabs(["UC1: triage policy", "UC2: review batch"])
    with t1:
        uc1(results)
    with t2:
        uc2(results, work)


if __name__ == "__main__" or st.runtime.exists():
    main()
