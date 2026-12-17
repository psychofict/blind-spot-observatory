"""Figures for the README. Palette validated with the dataviz validator (all checks pass for the
five hued classes; built land is the neutral ground)."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import Patch
from scipy import ndimage as ndi

D, O, F = sys.argv[1], sys.argv[2], sys.argv[3]
m = np.load(f"{O}/maps.npz"); r = json.load(open(f"{O}/results.json"))
raw = np.load(f"{D}/s2.npy"); wc = np.load(f"{D}/worldcover.npy")
refl = raw[:-1] * 1e-4 - 0.1
cls, total, alea, epi, allot, valid, trb = m["cls"], m["total"].astype(float), m["alea"].astype(float), m["epi"].astype(float), m["allot"], m["valid"], m["train_blk"]
H, W = cls.shape
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#cccccc"})
names = r["classes"]
cols = {"trees": "#008a17", "grass": "#00b894", "crops": "#f2a600", "built": "#d6d6d6", "water": "#257de0", "allotment gardens": "#ec4647"}
cmap = ListedColormap([cols[n] for n in names]); cmap.set_bad("white")
blue = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0f4a96", "#0e3d7e"])
orange = LinearSegmentedColormap.from_list("o", ["#ffffff", "#fde0cf", "#f8a77d", "#f47230", "#b5501b", "#7a3410"])

def rgb(win=None):
    a = np.stack([refl[2], refl[1], refl[0]], -1)
    if win: a = a[win]
    lo, hi = np.percentile(a[np.isfinite(a)], [2, 98]); return np.clip((a - lo) / (hi - lo), 0, 1) ** 0.85

def off(ax, t):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, loc="left", fontsize=12, color=INK, pad=6)
    for s in ax.spines.values(): s.set_visible(False)

def scalebar(ax, px_per_km, x0=0.04, y0=0.05, label="1 km"):
    w = ax.get_xlim()[1] - ax.get_xlim()[0]; h = ax.get_ylim()[0] - ax.get_ylim()[1]
    X = ax.get_xlim()[0] + x0 * w; Y = ax.get_ylim()[0] - y0 * h
    ax.add_patch(plt.Rectangle((X - 0.015 * w, Y - 0.07 * h), px_per_km + 0.03 * w, 0.095 * h, facecolor="white", alpha=0.85, edgecolor="none"))
    ax.plot([X, X + px_per_km], [Y, Y], color=INK, lw=3, solid_capstyle="butt")
    ax.text(X + px_per_km / 2, Y - 0.015 * h, label, ha="center", va="bottom", fontsize=10, color=INK)

clsm = np.ma.masked_where(cls < 0, cls)
# 1: overview
fig, ax = plt.subplots(2, 2, figsize=(13, 10.6), dpi=110)
ax[0, 0].imshow(rgb()); off(ax[0, 0], "Sentinel-2, central Berlin, 26 June 2026")
ax[0, 1].imshow(clsm, cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5, interpolation="nearest")
off(ax[0, 1], "Map taught from 10 examples per category")
ax[0, 1].legend(handles=[Patch(color=cols[n], label=n) for n in names], loc="lower right", fontsize=9, frameon=True, framealpha=0.92, edgecolor="#cccccc")
im = ax[1, 0].imshow(np.ma.masked_where(~valid, epi), cmap=blue, vmin=0, vmax=0.3)
off(ax[1, 0], "Disagreement between models")
fig.colorbar(im, ax=ax[1, 0], fraction=0.035, pad=0.01, label="disagreement between 10 models")
im = ax[1, 1].imshow(np.ma.masked_where(~valid, alea), cmap=orange, vmin=0, vmax=0.8)
off(ax[1, 1], "Uncertainty within each model")
fig.colorbar(im, ax=ax[1, 1], fraction=0.035, pad=0.01, label="spread within each model")
for a in ax.flat: scalebar(a, 100)
fig.tight_layout(); fig.savefig(f"{F}/overview.png", facecolor="white"); plt.close(fig)

# 2: allotments, in a held-out (test) block with many allotment pixels
best, bw = None, 160
for y in range(0, H - bw + 1, bw):
    for x in range(0, W - bw + 1, bw):
        if not trb[y + bw // 2, x + bw // 2]:
            s = allot[y:y + bw, x:x + bw].mean()
            if best is None or s > best[0]: best = (s, y, x)
_, y, x = best; win = (slice(y, y + bw), slice(x, x + bw))
edge = allot[win] & ~ndi.binary_erosion(allot[win], iterations=2)
fig, ax = plt.subplots(1, 3, figsize=(15, 5.6), dpi=110)
ax[0].imshow(rgb(win)); off(ax[0], "Held-out area, true colour")
ax[1].imshow(np.ma.masked_where(cls[win] < 0, cls[win]), cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5, interpolation="nearest")
ax[1].imshow(np.ma.masked_where(~edge, edge), cmap=ListedColormap([INK]), interpolation="nearest")
off(ax[1], "Allotment gardens (red) vs OpenStreetMap (outline)")
im = ax[2].imshow(np.ma.masked_where(~valid[win], total[win]), cmap=blue, vmin=0, vmax=0.9); off(ax[2], "Total uncertainty")
fig.colorbar(im, ax=ax[2], fraction=0.045, pad=0.01, label="normalised entropy")
for a in ax: scalebar(a, 50, label="500 m")
fig.tight_layout(); fig.savefig(f"{F}/allotments.png", facecolor="white"); plt.close(fig)

# 3: resolution gap on ESA WorldCover itself
t = wc == 10; H3, W3 = H // 3 * 3, W // 3 * 3
codes = np.unique(wc); bl = wc[:H3, :W3].reshape(H3 // 3, 3, W3 // 3, 3).transpose(0, 2, 1, 3).reshape(H3 // 3, W3 // 3, 9)
maj = codes[np.stack([(bl == c).sum(-1) for c in codes], -1).argmax(-1)]
t30 = np.kron(maj == 10, np.ones((3, 3), bool)); lost = t[:H3, :W3] & ~t30
cy, cx = H // 2, W // 2; z = (slice(cy - 150, cy + 150), slice(cx - 200, cx + 200))
g = r["resolution_gap_worldcover"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), dpi=110)
ax[0].imshow(np.where(t[z], 1, 0), cmap=ListedColormap(["#f4f4f4", "#008a17"]), interpolation="nearest"); off(ax[0], "Trees in ESA WorldCover at 10 m")
ax[1].imshow(np.where(t30[z], 1, 0), cmap=ListedColormap(["#f4f4f4", "#008a17"]), interpolation="nearest"); off(ax[1], "Simulated 30 m grid")
ax[2].imshow(np.where(lost[z], 2, np.where(t30[z], 1, 0)), cmap=ListedColormap(["#f4f4f4", "#9fd8a8", "#f47230"]), interpolation="nearest")
off(ax[2], "Tree cells reclassified in orange")
for a in ax: scalebar(a, 50, label="500 m")
fig.suptitle(f"{g['share_patches_under_one_30m_pixel']:.0%} of mapped tree patches are smaller than a 30 m cell. "
             f"{g['tree_area_ha_lost_at_30m_majority']:,.0f} ha ({g['share_tree_area_lost']:.0%}) of original tree cells change class",
             x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(); fig.savefig(f"{F}/resolution-gap.png", facecolor="white"); plt.close(fig)

# 4: F1 for allotments against the number of examples
ks = [5, 10, 25]
fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=110)
for st, c, lab, dx in [(False, "#257de0", "Examples only", 0.97), (True, "#f47230", "With confidence-weighted self-training", 1.03)]:
    mu = [np.mean([x["allot_f1"] for x in r["runs"] if x["k"] == k and x["self_train"] == st]) for k in ks]
    sd = [np.std([x["allot_f1"] for x in r["runs"] if x["k"] == k and x["self_train"] == st], ddof=1) for k in ks]
    ax.errorbar([k * dx for k in ks], mu, yerr=sd, color=c, lw=2, marker="o", ms=8, capsize=0, elinewidth=1.2, label=lab,
                markeredgecolor="white", markeredgewidth=2)
    ax.text(27.2, mu[-1], f"{mu[-1]:.2f}", va="center", fontsize=10, color=INK)
ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels([str(k) for k in ks]); ax.minorticks_off()
ax.set_xlabel("examples of each category"); ax.set_ylabel("F1, allotment gardens (held-out areas)")
ax.set_ylim(0, 0.6); ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=10)
ax.set_title("Mean of 10 draws with one sample standard deviation", loc="left", fontsize=10, color=INK2)
fig.tight_layout(); fig.savefig(f"{F}/examples-f1.png", facecolor="white"); plt.close(fig)
print("figures written")
