#!/usr/bin/env python3
"""imagery_check.py — render extracted geometry over Esri World Imagery.

The third comparator, after the source ink (overlay_check.py) and the parcel
fabric (fabric_compare.py): the ground itself. A registration whose scale fit
"matched 4/4 printed areas" can still smear the whole sheet across a suburb
(nanaimo-SUB01531 vs EPP69629), while a correct two-parcel extraction
(7914-0166 p9 / EPP31088) sits exactly on the visible lot lines. The overlay
settles in seconds what the numeric gates argue about — run it on every
banked snapshot, faces output, and gated plan, and look at the picture.

Accepts any of the repo's projected-CRS artifacts:
  * fabric snapshot          {provider, units, epsg, parcels:[{id, ring, area}]}
  * GeoJSON FeatureCollection with a legacy crs member (fabric_compare --out)
  * gated plan               {coordinate_reference_system: "EPSG:N", polylines}

Imagery is fetched straight from the Esri World Imagery XYZ endpoint (the
same source the QGIS comparator uses) — no QGIS required. Landsat would be
useless here: 30 m pixels cannot resolve a lot line; World Imagery is
sub-meter aerial. Needs pyproj + PIL.

Usage:
    python imagery_check.py SNAPSHOT.json [FACES.geojson GATED.json ...]
    ... [-o out.png] [--pad 0.4] [--width 1280] [--no-context]
"""
import argparse
import io
import json
import math
import sys
import urllib.request

TILE_URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}")
UA = {"User-Agent": "Mozilla/5.0 (plat2json imagery check; "
                    "contact papa.legba404@gmail.com)"}
WEB_MERCATOR_MAX = 20037508.342789244
EQUATOR_M_PER_PX = 156543.03392804097          # zoom 0, 256 px tiles


def load_rings(path):
    """Return (epsg, [(ring, is_context, label), ...]). Ring vertices are
    normalized to (x, y) — gated-plan polylines may carry [x, y, bulge]."""
    d = json.load(open(path))
    raw = []
    if "parcels" in d:                                    # fabric snapshot
        for p in d["parcels"]:
            raw.append((p["ring"], bool(p.get("context")), p.get("id")))
        return int(d["epsg"]), _clean(raw)
    if d.get("type") == "FeatureCollection":              # fabric_compare --out
        name = d.get("crs", {}).get("properties", {}).get("name", "")
        epsg = name.rsplit(":", 1)[-1]
        if not epsg.isdigit():
            sys.exit(f"{path}: FeatureCollection has no EPSG crs member")
        for f in d["features"]:
            geom, props = f["geometry"], f.get("properties", {})
            polys = ([geom["coordinates"]] if geom["type"] == "Polygon"
                     else geom["coordinates"])
            for poly in polys:
                raw.append((poly[0], False,
                            props.get("fabric_lot") or props.get("id")))
        return int(epsg), _clean(raw)
    if "polylines" in d:                                  # gated plan artifact
        epsg = d["coordinate_reference_system"].rsplit(":", 1)[-1]
        for i, poly in enumerate(d["polylines"]):
            raw.append((poly, False, f"ring{i}"))
        return int(epsg), _clean(raw)
    sys.exit(f"{path}: unrecognized artifact (need parcels, features, "
             f"or polylines)")


def _clean(raw):
    """Normalize vertices to (x, y): drop a trailing layer string (plan-JSON
    polyline convention) and any per-vertex bulge component."""
    return [([(float(v[0]), float(v[1])) for v in ring
              if not isinstance(v, str)], ctx, label)
            for ring, ctx, label in raw]


def fetch_tile(z, x, y, cache={}):
    if (z, x, y) not in cache:
        req = urllib.request.Request(TILE_URL.format(z=z, x=x, y=y), headers=UA)
        with urllib.request.urlopen(req, timeout=30) as r:
            cache[(z, x, y)] = r.read()
    return cache[(z, x, y)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("artifact", nargs="+",
                    help="fabric snapshot / faces GeoJSON / gated plan JSON")
    ap.add_argument("-o", "--out", default=None,
                    help="output PNG (default <artifact>.overlay.png); "
                         "only valid with a single artifact")
    ap.add_argument("--pad", type=float, default=0.4,
                    help="extent padding as a fraction of the geometry span")
    ap.add_argument("--width", type=int, default=1280,
                    help="target render width in pixels (zoom is derived; "
                         "capped at imagery zoom 19)")
    ap.add_argument("--no-context", action="store_true",
                    help="skip context parcels (snapshot bbox fill)")
    a = ap.parse_args()
    if a.out and len(a.artifact) > 1:
        ap.error("-o only makes sense with a single artifact")

    from PIL import Image, ImageDraw
    from pyproj import Transformer

    for path in a.artifact:
        epsg, rings = load_rings(path)
        if a.no_context:
            rings = [r for r in rings if not r[1]]
        if not rings:
            print(f"{path}: no rings, skipped")
            continue
        tf = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:3857", always_xy=True)
        merc = [([tf.transform(x, y) for x, y in ring], ctx, label)
                for ring, ctx, label in rings]
        xs = [x for ring, _, _ in merc for x, _ in ring]
        ys = [y for ring, _, _ in merc for _, y in ring]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 10.0)
        pad = span * a.pad
        x0, x1 = min(xs) - pad, max(xs) + pad
        y0, y1 = min(ys) - pad, max(ys) + pad

        z = min(19, int(math.log2(EQUATOR_M_PER_PX * a.width / (x1 - x0))))
        m_per_tile = 2 * WEB_MERCATOR_MAX / (1 << z)
        tx0 = int((x0 + WEB_MERCATOR_MAX) / m_per_tile)
        tx1 = int((x1 + WEB_MERCATOR_MAX) / m_per_tile)
        ty0 = int((WEB_MERCATOR_MAX - y1) / m_per_tile)   # tile y grows south
        ty1 = int((WEB_MERCATOR_MAX - y0) / m_per_tile)
        mosaic = Image.new("RGB", (256 * (tx1 - tx0 + 1), 256 * (ty1 - ty0 + 1)))
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                tile = Image.open(io.BytesIO(fetch_tile(z, tx, ty)))
                mosaic.paste(tile, (256 * (tx - tx0), 256 * (ty - ty0)))

        px_per_m = 256.0 / m_per_tile
        ox = tx0 * m_per_tile - WEB_MERCATOR_MAX          # mosaic origin, merc
        oy = WEB_MERCATOR_MAX - ty0 * m_per_tile

        def to_px(x, y):
            return ((x - ox) * px_per_m, (oy - y) * px_per_m)

        draw = ImageDraw.Draw(mosaic, "RGBA")
        for ring, ctx, _ in merc:                          # context under subject
            if not ctx:
                continue
            draw.polygon([to_px(x, y) for x, y in ring],
                         outline=(255, 220, 0, 200), width=1)
        for ring, ctx, _ in merc:
            if ctx:
                continue
            pts = [to_px(x, y) for x, y in ring]
            draw.polygon(pts, fill=(255, 0, 0, 28))
            draw.line(pts + pts[:1], fill=(255, 40, 40, 255), width=3)

        crop = mosaic.crop((round(to_px(x0, y1)[0]), round(to_px(x0, y1)[1]),
                            round(to_px(x1, y0)[0]), round(to_px(x1, y0)[1])))
        out = a.out or f"{path}.overlay.png"
        crop.save(out)
        n_ctx = sum(1 for _, ctx, _ in rings if ctx)
        print(f"{path}: {len(rings) - n_ctx} subject + {n_ctx} context ring(s) "
              f"@ z{z} -> {out}")


if __name__ == "__main__":
    main()
