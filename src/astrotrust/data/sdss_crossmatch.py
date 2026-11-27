"""Real-SDSS cross-match: SkyServer ImgCutout for each DECaLS galaxy (ra,dec).

Cutout: 0.396 arcsec/px, same angular field as the DECaLS stamp (256 px * 0.262" = 67.07")
=> ~169 px, resized to 224. Resumable per-object cache in work/sdss_cache/{idx}.npy (+ .gz2.json),
rate-limited, threaded. Objects outside the SDSS footprint return a blank image and are dropped.

GZ2 consensus (best effort): one SkyServer SQL query per galaxy against DR17 `zoo2MainSpecz` (SQL endpoint dr17; ImgCutout via dr16, same imaging, as dr17 cutout service returns 500)
(Willett+2013 debiased vote fractions, matched <=2"). consensus = max of the three
t01 (smooth / features / star-artifact) debiased fractions >= 0.8. If the table is
unreachable or the galaxy has no match, gz2_frac = NaN and gz2_consensus = False.
Fallback (documented): use all matched images and report the % flagged; a pre-built GZ2 image
set (e.g. Galaxy10 SDSS) can be substituted manually.
"""
from __future__ import annotations
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import requests
from .manifest import load_cfg, load_manifest

CUT_URL = "https://skyserver.sdss.org/dr16/SkyServerWS/ImgCutout/getjpeg"
SQL_URL = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"
FOV_ARCSEC = 256 * 0.262
SCALE = 0.396
NPX = int(round(FOV_ARCSEC / SCALE))  # 169


class _Limiter:
    def __init__(self, per_sec):
        self.dt, self.t, self.lock = 1.0 / per_sec, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            self.t = max(self.t + self.dt, now)
            d = self.t - now
        if d > 0:
            time.sleep(d)


def _get(sess, url, params, lim, tries=4):
    for k in range(tries):
        lim.wait()
        try:
            r = sess.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(1.5 * (k + 1))
    return None


def _fetch_one(row, cache, sess, lim, do_gz2):
    from PIL import Image
    idx = int(row.idx)
    f_img, f_gz = cache / f"{idx}.npy", cache / f"{idx}.json"
    if not f_img.exists():
        r = _get(sess, CUT_URL, dict(ra=row.ra, dec=row.dec, scale=SCALE, width=NPX, height=NPX), lim)
        if r is None:
            return idx, "error"
        im = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"))
        if im.std() < 2.0:  # blank = outside footprint
            np.save(f_img, np.zeros((1,), np.uint8))
        else:
            im = np.asarray(Image.fromarray(im).resize((224, 224), Image.BICUBIC))
            np.save(f_img, im)
    if do_gz2 and not f_gz.exists():
        d = 2.0 / 3600
        q = ("select top 1 t01_smooth_or_features_a01_smooth_debiased as s, "
             "t01_smooth_or_features_a02_features_or_disk_debiased as f, "
             "t01_smooth_or_features_a03_star_or_artifact_debiased as a from zoo2MainSpecz "
             f"where ra between {row.ra - d / max(np.cos(np.deg2rad(row.dec)), 0.1)} and "
             f"{row.ra + d / max(np.cos(np.deg2rad(row.dec)), 0.1)} and dec between {row.dec - d} and {row.dec + d}")
        r = _get(sess, SQL_URL, dict(cmd=q, format="csv"), lim)
        if r is not None:
            lines = [l for l in r.text.strip().splitlines() if not l.startswith("#")]
            if len(lines) >= 2 and "," in lines[1] and "rror" not in lines[0]:
                try:
                    v = [float(t) for t in lines[1].split(",")]
                    f_gz.write_text(json.dumps({"frac": max(v)}))
                except ValueError:
                    f_gz.write_text(json.dumps({"frac": None}))
            elif len(lines) == 1 and "rror" not in lines[0]:
                f_gz.write_text(json.dumps({"frac": None}))  # table reachable, no match
    return idx, "ok"


def crossmatch(cfg=None, work=None, limit=None, workers=8, rate=8.0, gz2=True, consensus=0.8, seed=0):
    cfg = cfg or load_cfg()
    w = Path(work or cfg["work_dir"])
    cache = w / "sdss_cache"
    cache.mkdir(parents=True, exist_ok=True)
    df = load_manifest(cfg, w)
    if limit:  # random subset (seeded) so --limit isn't just the first class block
        df = df.sample(n=min(limit, len(df)), random_state=seed).sort_values("idx")
    lim, sess = _Limiter(rate), requests.Session()
    done, t0 = 0, time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_fetch_one, r, cache, sess, lim, gz2) for r in df.itertuples()]
        for fu in futs:
            fu.result()
            done += 1
            if done % 200 == 0 or done == len(futs):
                print(f"[crossmatch] {done}/{len(futs)} {time.time() - t0:.0f}s", flush=True)
    imgs, idxs, labels, fracs = [], [], [], []
    n_blank = n_err = 0
    for r in df.itertuples():
        p = cache / f"{int(r.idx)}.npy"
        if not p.exists():
            n_err += 1
            continue
        im = np.load(p)
        if im.ndim != 3:
            n_blank += 1
            continue
        imgs.append(im), idxs.append(int(r.idx)), labels.append(int(r.label))
        g = cache / f"{int(r.idx)}.json"
        fr = json.loads(g.read_text())["frac"] if g.exists() else None
        fracs.append(np.nan if fr is None else fr)
    fracs = np.array(fracs, dtype=np.float32)
    cons = np.nan_to_num(fracs, nan=0.0) >= consensus
    out = w / "sdss_xmatch.npz"
    np.savez_compressed(out, images=np.stack(imgs) if imgs else np.zeros((0, 224, 224, 3), np.uint8),
                        idx=np.array(idxs, np.int64), label=np.array(labels, np.int64),
                        gz2_consensus=cons, gz2_frac=fracs)
    n = max(len(imgs), 1)
    print(f"[crossmatch] requested={len(df)} matched={len(imgs)} outside_footprint={n_blank} "
          f"failed={n_err}; GZ2 matched={int(np.isfinite(fracs).sum())} "
          f"({100 * np.isfinite(fracs).sum() / n:.1f}%), consensus>={consensus}: {int(cons.sum())} "
          f"({100 * cons.sum() / n:.1f}%) -> {out}")
    return out
