# ASTRO-TRUST shared contract (all modules code against this)
Paths: cfg paths relative; `--data-root`, `--out` CLI override. `work/` = memmaps+manifest (git-ignored).
Data: work/images_224.npy uint8 (N,224,224,3); work/manifest.csv cols: idx,ra,dec,label,split(train|val|test),source.
Shift: `apply_shift(x_uint8_or_float_batch_NCHW01, severity:int, cfg) -> same shape, float 0-1` (torch, GPU-capable, seeded generator arg).
Real SDSS: work/sdss_xmatch.npz keys images(N,224,224,3 uint8), idx(DECaLS idx), label(DECaLS label), gz2_consensus(bool).
Model: `build_model(backbone:str, dropout:float, pretrained=True)` -> nn.Module, forward(x)->logits(10); attrs .features(x)->(B,D), .head (Dropout+Linear), .target_layer (for Grad-CAM). CE loss. Checkpoint: {out}/ckpt/{backbone}_s{seed}.pt = {state, dropout, val_f1}.
Preds npz: {out}/preds/{backbone}_s{seed}_{shift}.npz, shift in {sev0..sev4, real}; keys: logits(N,10) float32, mc_probs(30,N,10) float16, y(N), idx(N), split(N str).
Scores (higher = more confident/accept): msp, neg_energy (=logsumexp logits), mcd_msp (mean MC probs max), neg_mcd_entropy; baselines: softmax_thr0.8 (fixed), mcd_entropy.
Triage: tau from val split of the SAME shift level? NO -> proposal: tau chosen on validation (severity 0 val) and applied unchanged to test at each level; also report per-level re-tuned as fallback.
XAI csv: results/xai/{backbone}_s{seed}.csv cols: idx,shift,method,pred,correct,msp,del_auc,ins_auc,road,ogsf,sanity_sim (+ baseline rows method=random|centre_gauss).
CLI: python -m astrotrust {prepare,audit,crossmatch,train,infer,triage,xai,stats,report,app}.
