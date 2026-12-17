"""Download one Sentinel-2 L2A scene window over central Berlin, the ESA WorldCover 2021
map on the same grid, and OpenStreetMap allotment-garden polygons. Everything is open data."""
import json, sys, numpy as np, rasterio, requests
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds, reproject, Resampling

OUT = sys.argv[1]
ITEM = "S2C_33UUU_20260626_0_L2A"
BBOX = (13.25, 52.44, 13.55, 52.58)  # lon/lat: central Berlin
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
q = f"""[out:json][timeout:120];(way["landuse"="allotments"]({BBOX[1]},{BBOX[0]},{BBOX[3]},{BBOX[2]});
relation["landuse"="allotments"]({BBOX[1]},{BBOX[0]},{BBOX[3]},{BBOX[2]}););out geom;"""
osm = None
for ep in ["https://overpass-api.de/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
           "https://overpass.kumi.systems/api/interpreter"]:
    try:
        r = requests.get(ep, params={"data": q}, timeout=180, headers={"User-Agent": "blind-spot-observatory-prototype"})
        r.raise_for_status(); osm = r.json(); print("osm from", ep); break
    except Exception as e:
        print("overpass failed", ep, e)
json.dump(osm, open(f"{OUT}/osm_allotments.json", "w"))
json.dump({"item": ITEM, "datetime": item["properties"]["datetime"], "crs": crs.to_string(),
           "transform": list(tr)[:6], "shape": [H, W], "bands": bands, "bbox_lonlat": BBOX},
          open(f"{OUT}/meta.json", "w"), indent=1)
print("done", s2.shape, "osm elements", len(osm["elements"]) if osm else None)
