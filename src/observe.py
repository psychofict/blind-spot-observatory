"""Berlin study of agreement with allotment outlines and uncertainty on a 10 m grid.
The 30 m comparison is a spatial aggregation experiment.

Data: one Sentinel-2 L2A scene (26 Jun 2026), ESA WorldCover 2021 for the base-class examples,
OpenStreetMap landuse=allotments for the new category's examples and its check.
"""
import json, sys, numpy as np
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from rasterio import features
from rasterio.transform import Affine
from pyproj import Transformer
from shapely.geometry import Polygon
from diagnostics import base_agreement, cover_inside, held_out

D, OUT = sys.argv[1], sys.argv[2]
meta = json.load(open(f"{D}/meta.json"))
H, W = meta["shape"]; tr = Affine(*meta["transform"])
raw = np.load(f"{D}/s2.npy"); wc = np.load(f"{D}/worldcover.npy")
scl = raw[-1].astype(int); refl = raw[:-1] * 1e-4 - 0.1           # earth-search L2A scale and offset
valid = ~np.isin(scl, [0, 1, 3, 8, 9, 10]) & (raw[0] > 0)         # no data, saturated, shadow, cloud, cirrus

# OpenStreetMap allotments onto the 10 m grid
osm = json.load(open(f"{D}/osm_allotments.json"))
to_utm = Transformer.from_crs("EPSG:4326", meta["crs"], always_xy=True)
polys = []
for el in osm["elements"]:
    rings = [el["geometry"]] if el["type"] == "way" else [m["geometry"] for m in el.get("members", []) if m.get("role") == "outer" and "geometry" in m]
    for g in rings:
        if len(g) >= 4:
            xs, ys = to_utm.transform([p["lon"] for p in g], [p["lat"] for p in g])
            p = Polygon(zip(xs, ys))
            if p.is_valid and p.area > 0: polys.append(p)
allot = features.rasterize([(p, 1) for p in polys], out_shape=(H, W), transform=tr, fill=0, dtype="uint8").astype(bool)

# features: the ten bands, three indices, and local texture at two scales
b = {n: refl[i] for i, n in enumerate(meta["bands"][:-1])}
eps = 1e-6
ndvi = (b["nir"] - b["red"]) / (b["nir"] + b["red"] + eps)
ndwi = (b["green"] - b["nir"]) / (b["green"] + b["nir"] + eps)
ndbi = (b["swir16"] - b["nir"]) / (b["swir16"] + b["nir"] + eps)
base = list(refl) + [ndvi, ndwi, ndbi]
feats = list(base)
for s in (2, 6):                                                  # about 50 m and 130 m neighbourhoods
    for x in (ndvi, b["nir"], b["swir16"], ndbi):
        m = ndi.uniform_filter(x, 2 * s + 1); sq = ndi.uniform_filter(x * x, 2 * s + 1)
        feats += [m, np.sqrt(np.clip(sq - m * m, 0, None))]
X = np.stack(feats, -1).reshape(-1, len(feats)).astype(np.float32)
X[~np.isfinite(X)] = 0

# classes: WorldCover's classes present here, plus allotments from OSM
WC = {10: "trees", 30: "grass", 40: "crops", 50: "built", 80: "water"}
names = list(WC.values()) + ["allotment gardens"]
label = np.full((H, W), -1, int)
for k, (code, _) in enumerate(WC.items()):
    label[(wc == code) & ~allot] = k
label[allot] = len(WC)

# spatial split: 1.6 km blocks in a checkerboard, buffer labelled and scored pixels, but not the unlabelled pool
blk = 160
by, bx = np.mgrid[0:H, 0:W]; train_blk = (((by // blk) + (bx // blk)) % 2 == 0)
erode = ndi.binary_erosion(train_blk, iterations=10) | ndi.binary_erosion(~train_blk, iterations=10)  # 100 m buffer
lab_f, val_f, trb_f, buf_f = label.ravel(), valid.ravel(), train_blk.ravel(), erode.ravel()

def fit_ensemble(rng, k_per_class, self_train, n_models=10):
    """n_models classifiers, each on a bootstrap of k labelled pixels per class; with
    self_train, a second round adds confidence-weighted pseudo-labels (after CW-BASS)."""
    pool = np.flatnonzero(val_f & trb_f & buf_f & (lab_f >= 0))
    picks = np.concatenate([rng.choice(pool[lab_f[pool] == c], k_per_class, replace=False) for c in range(len(names))])
    unl = rng.choice(np.flatnonzero(val_f & trb_f), 20000, replace=False)
    sc = StandardScaler().fit(X[np.concatenate([picks, unl])])
    models = []
    for m in range(n_models):
        bs = rng.choice(picks, len(picks), replace=True)
        while len(np.unique(lab_f[bs])) < len(names): bs = rng.choice(picks, len(picks), replace=True)
        clf = LogisticRegression(C=0.5, max_iter=2000).fit(sc.transform(X[bs]), lab_f[bs])
        if self_train:
            p = clf.predict_proba(sc.transform(X[unl])); conf = p.max(1); pl = p.argmax(1)
            keep = conf > np.quantile(conf, 0.5)                      # dynamic threshold: top half by confidence
            Xs = np.concatenate([X[bs], X[unl][keep]]); ys = np.concatenate([lab_f[bs], pl[keep]])
            ws = np.concatenate([np.ones(len(bs)), conf[keep] * 0.3]) # pseudo-labels weighted by confidence
            clf = LogisticRegression(C=0.5, max_iter=2000).fit(sc.transform(Xs), ys, sample_weight=ws)
        models.append(clf)
    return sc, models, picks

def predict(sc, models, idx):
    Z = sc.transform(X[idx]); P = np.stack([m.predict_proba(Z) for m in models])   # models x pixels x classes
    mean = P.mean(0)
    ent = lambda q: -(q * np.log(q + 1e-12)).sum(-1) / np.log(q.shape[-1])
    total = ent(mean); aleatoric = ent(P).mean(0); epistemic = np.clip(total - aleatoric, 0, None)
    return mean, total, aleatoric, epistemic

def f1(pred, truth):
    tp = (pred & truth).sum(); return 2 * tp / max(pred.sum() + truth.sum(), 1), tp / max((pred | truth).sum(), 1)

test = np.flatnonzero(val_f & ~trb_f & buf_f)
truth_all = lab_f[test]
results = {"scene": meta["item"], "date": meta["datetime"][:10], "pixels": int(H * W), "grid_m": 10,
           "osm_allotment_polygons": len(polys), "allotment_share_of_scene": float(allot.mean()), "runs": []}
for k in (5, 10, 25):
    for st in (False, True):
        for seed in range(10):
            rng = np.random.default_rng(1000 * k + seed)
            sc, models, _ = fit_ensemble(rng, k, st)
            mean, *_ = predict(sc, models, test)
            pred = mean.argmax(1); A = len(names) - 1
            F, IoU = f1(pred == A, truth_all == A)
            acc_base = base_agreement(pred, truth_all, A)
            results["runs"].append({"k": k, "self_train": st, "seed": seed, "allot_f1": float(F), "allot_iou": float(IoU), "base_acc": acc_base})
        r = [x for x in results["runs"] if x["k"] == k and x["self_train"] == st]
        print(f"k={k:2d} self_train={st!s:5}  allotment F1 {np.mean([x['allot_f1'] for x in r]):.3f} ± {np.std([x['allot_f1'] for x in r], ddof=1):.3f}"
              f"  IoU {np.mean([x['allot_iou'] for x in r]):.3f}  base-class acc {np.mean([x['base_acc'] for x in r]):.3f} ± {np.std([x['base_acc'] for x in r], ddof=1):.3f}", flush=True)

# the full map shown in the figures: k=10, self-training, seed 0
rng = np.random.default_rng(10_000)
sc, models, picks = fit_ensemble(rng, 10, True)
allidx = np.arange(H * W)
mean, total, alea, epi = [], [], [], []
for ch in np.array_split(allidx, 40):
    m_, t_, a_, e_ = predict(sc, models, ch); mean.append(m_); total.append(t_); alea.append(a_); epi.append(e_)
mean = np.concatenate(mean); cls = mean.argmax(1).reshape(H, W)
total, alea, epi = [np.concatenate(v).reshape(H, W) for v in (total, alea, epi)]
cls[~valid] = -1

results["osm_as_of"] = osm.get("osm3s", {}).get("timestamp_osm_base")
results["cover_in_allotments"] = cover_inside(wc, allot)
results["excluded_unknown_base_labels"] = int((truth_all < 0).sum())
results["illustrated_run"] = {"k": 10, "self_train": True, "seed": 0,
    **held_out(cls.ravel()[test] == len(WC), truth_all == len(WC),
               total.ravel()[test], wc.ravel()[test])}

# Simulate a coarser classification grid. Ties favour the lowest index.
trees10 = cls == 0
lab10, n10 = ndi.label(trees10)
sizes = ndi.sum(trees10, lab10, range(1, n10 + 1))
small = sizes < 9                                                  # under 900 m2, one Landsat pixel
c30 = cls[: H // 3 * 3, : W // 3 * 3].reshape(H // 3, 3, W // 3, 3).transpose(0, 2, 1, 3).reshape(H // 3, W // 3, 9)
maj30 = np.apply_along_axis(lambda v: np.bincount(v[v >= 0], minlength=len(names)).argmax() if (v >= 0).any() else -1, 2, c30)
trees30 = np.kron(maj30 == 0, np.ones((3, 3), bool))
lost = trees10[: H // 3 * 3, : W // 3 * 3] & ~trees30
results["resolution_gap"] = {
    "tree_patches_10m": int(n10), "tree_patches_under_900m2": int(small.sum()),
    "share_of_patches_under_one_30m_pixel": float(small.mean()),
    "tree_area_ha_10m": float(trees10.sum() * 0.01), "tree_area_ha_lost_at_30m": float(lost.sum() * 0.01),
    "share_of_tree_area_lost_at_30m": float(lost.sum() / max(trees10[: H // 3 * 3, : W // 3 * 3].sum(), 1)),
}
# the same measure on ESA WorldCover itself, independent of these models
t_wc = wc == 10
lab_wc, n_wc = ndi.label(t_wc); sz_wc = ndi.sum(t_wc, lab_wc, range(1, n_wc + 1))
H3, W3 = H // 3 * 3, W // 3 * 3; codes = np.unique(wc)
bl = wc[:H3, :W3].reshape(H3 // 3, 3, W3 // 3, 3).transpose(0, 2, 1, 3).reshape(H3 // 3, W3 // 3, 9)
maj_wc = codes[np.stack([(bl == c).sum(-1) for c in codes], -1).argmax(-1)]
lost_wc = t_wc[:H3, :W3] & ~np.kron(maj_wc == 10, np.ones((3, 3), bool))
results["resolution_gap_worldcover"] = {
    "source": "ESA WorldCover 2021, 10 m, central Berlin window",
    "tree_patches": int(n_wc), "tree_patches_under_900m2": int((sz_wc < 9).sum()),
    "share_patches_under_one_30m_pixel": float((sz_wc < 9).mean()),
    "tree_area_ha": float(t_wc.sum() * 0.01), "tree_area_ha_lost_at_30m_majority": float(lost_wc.sum() * 0.01),
    "share_tree_area_lost": float(lost_wc.sum() / max(t_wc[:H3, :W3].sum(), 1)),
}
results["doubt"] = {"mean_total": float(total[valid].mean()), "mean_within_model_entropy": float(alea[valid].mean()),
                    "mean_disagreement": float(epi[valid].mean()),
                    "share_of_pixels_total_doubt_over_0_5": float((total[valid] > 0.5).mean())}
results["classes"] = names
results["examples_used_for_map"] = {names[c]: int((lab_f[picks] == c).sum()) for c in range(len(names))}
json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)
np.savez_compressed(f"{OUT}/maps.npz", cls=cls.astype(np.int8), total=total.astype(np.float16), alea=alea.astype(np.float16),
                    epi=epi.astype(np.float16), allot=allot, valid=valid, train_blk=train_blk, picks=picks, lost=lost)
print(json.dumps(results["resolution_gap"], indent=1)); print(json.dumps(results["doubt"], indent=1))
