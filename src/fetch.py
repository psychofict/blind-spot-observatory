"""Download one Sentinel-2 L2A scene window over central Berlin, the ESA WorldCover 2021
map on the same grid, and OpenStreetMap allotment-garden polygons. Everything is open data."""
import json, sys, numpy as np, rasterio, requests
from pathlib import Path
from allotments import boundaries
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds, reproject, Resampling

OUT = sys.argv[1]
Path(OUT).mkdir(parents=True, exist_ok=True)
ITEM = "S2C_33UUU_20260626_0_L2A"
BBOX = (13.25, 52.44, 13.55, 52.58)  # lon/lat: central Berlin
osm = boundaries(BBOX, refresh="--refresh" in sys.argv[2:])
body = {"collections": ["sentinel-2-l2a"], "ids": [ITEM]}
item = requests.post("https://earth-search.aws.element84.com/v1/search", json=body, timeout=60).json()["features"][0]
bands = ["blue", "green", "red", "nir", "rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22", "scl"]
with rasterio.open(item["assets"]["red"]["href"]) as ref:
    crs = ref.crs
    b = transform_bounds("EPSG:4326", crs, *BBOX)
    win = from_bounds(*b, ref.transform).round_offsets().round_lengths()
    tr = ref.window_transform(win)
    H, W = int(win.height), int(win.width)
stack = []
for name in bands:
    href = item["assets"][name]["href"]
    with rasterio.open(href) as src:
        dst = np.zeros((H, W), np.float32)
        reproject(rasterio.band(src, 1), dst, dst_transform=tr, dst_crs=crs,
                  resampling=Resampling.nearest if name == "scl" else Resampling.bilinear)
        stack.append(dst)
    print("read", name, flush=True)
s2 = np.stack(stack)
wc_url = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_N51E012_Map.tif")
with rasterio.open(wc_url) as src:
    wc = np.zeros((H, W), np.uint8)
    reproject(rasterio.band(src, 1), wc, dst_transform=tr, dst_crs=crs, resampling=Resampling.mode)
print("read worldcover", flush=True)
np.save(f"{OUT}/s2.npy", s2); np.save(f"{OUT}/worldcover.npy", wc)
json.dump(osm, open(f"{OUT}/osm_allotments.json", "w"))
json.dump({"item": ITEM, "datetime": item["properties"]["datetime"], "crs": crs.to_string(),
           "transform": list(tr)[:6], "shape": [H, W], "bands": bands, "bbox_lonlat": BBOX},
          open(f"{OUT}/meta.json", "w"), indent=1)
print("done", s2.shape, "osm elements", len(osm["elements"]))
