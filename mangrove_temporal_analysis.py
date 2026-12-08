"""
Temporal change detection for mangrove regions using Google AlphaEarth embeddings.

Input
-----
- A CSV of AlphaEarth annual embeddings with columns
  ``longitude, latitude, year, A00 ... A63`` (one row per pixel per year).
- A KML file with the mangrove region polygons.

Output (written to ``--out``)
-----------------------------
- ``regional_temporal_analysis.csv``  change metrics for each region
- ``average_vectors_by_year.csv``     mean embedding per region and year
- ``most_dynamic_points.csv``         pixels with the largest change, per region
- ``mangrove_temporal_analysis.png``  summary figure
- ``mangrove_interactive_map.html``   interactive map of regions and hotspots

Example
-------
    python mangrove_temporal_analysis.py data/hiyagon.csv data/hiyagon.kml --out outputs/hiyagon
    python mangrove_temporal_analysis.py data/kin.csv data/kin.kml --top 4 --exclude Region_3
"""

import argparse
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import folium
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import Polygon

KML_NS = {"kml": "http://www.opengis.net/kml/2.2"}
FEATURE_PATTERN = re.compile(r"^A\d{2}$")
MAP_COLORS = ["red", "blue", "green", "purple", "orange", "darkred",
              "cadetblue", "darkgreen", "pink", "gray", "black"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_embeddings(csv_path):
    """Load the embedding CSV and return it with the list of feature columns."""
    df = pd.read_csv(csv_path)
    feature_cols = [c for c in df.columns if FEATURE_PATTERN.match(c)]
    if not feature_cols:
        raise ValueError("No embedding columns (A00, A01, ...) found in the CSV.")
    print(f"Loaded {len(df):,} rows, {len(feature_cols)} embedding dimensions, "
          f"years {df['year'].min()}-{df['year'].max()}")
    return df, feature_cols


def read_kml_regions(kml_path):
    """
    Read polygon placemarks from a KML file.

    Regions are named ``Region_<n>`` after their position in the file, so names
    stay stable even when placemark titles are missing or duplicated.
    Returns a list of dicts with keys: name, title, polygon.
    """
    root = ET.parse(kml_path).getroot()
    regions = []
    for i, placemark in enumerate(root.findall(".//kml:Placemark", KML_NS), start=1):
        coords_elem = placemark.find(".//kml:Polygon//kml:outerBoundaryIs//kml:coordinates", KML_NS)
        if coords_elem is None:
            coords_elem = placemark.find(".//kml:Polygon//kml:coordinates", KML_NS)
        if coords_elem is None or not coords_elem.text:
            continue

        coords = []
        for token in coords_elem.text.split():
            parts = token.split(",")
            if len(parts) >= 2:
                coords.append((float(parts[0]), float(parts[1])))
        if len(coords) < 3:
            continue

        polygon = Polygon(coords)
        if polygon.is_valid and not polygon.is_empty:
            title = placemark.findtext("kml:name", default="", namespaces=KML_NS)
            regions.append({"name": f"Region_{i}", "title": title, "polygon": polygon})

    print(f"Read {len(regions)} polygon regions from {Path(kml_path).name}")
    return regions


def select_regions(regions, top=None, exclude=()):
    """Drop excluded regions, then keep the `top` largest by area (all if None)."""
    kept = [r for r in regions if r["name"] not in set(exclude)]
    kept.sort(key=lambda r: r["polygon"].area, reverse=True)
    return kept[:top] if top else kept


def assign_regions(df, regions):
    """Add a 'region' column with the name of the polygon containing each pixel."""
    df = df.copy()
    df["region"] = None
    lon, lat = df["longitude"].to_numpy(), df["latitude"].to_numpy()
    for r in regions:
        inside = shapely.contains_xy(r["polygon"], lon, lat)
        df.loc[inside & df["region"].isna(), "region"] = r["name"]

    df = df.dropna(subset=["region"])
    if df.empty:
        raise ValueError("No pixels fall inside the selected regions. "
                         "Check that both files use WGS84 longitude/latitude.")
    for r in regions:
        print(f"  {r['name']}: {(df['region'] == r['name']).sum():,} pixel-years")
    return df


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #

def regional_change(df, feature_cols):
    """
    Average the embedding per region and year, then measure how much that
    average moves over time.

    Returns (average vectors DataFrame, per-region metrics DataFrame).
    """
    avg = df.groupby(["region", "year"])[feature_cols].mean().reset_index()
    counts = df.groupby("region").size()

    rows = []
    for region, group in avg.groupby("region"):
        vectors = group.sort_values("year")[feature_cols].to_numpy()
        if len(vectors) < 2:
            continue
        steps = np.linalg.norm(np.diff(vectors, axis=0), axis=1)
        total = np.linalg.norm(vectors[-1] - vectors[0])
        cumulative = steps.sum()
        variance = np.var(vectors, axis=0).mean()
        rows.append({
            "region": region,
            "pixel_years": counts[region],
            "total_change": total,
            "cumulative_change": cumulative,
            "mean_yearly_change": steps.mean(),
            "temporal_variance": variance,
            "change_score": 0.4 * total + 0.3 * cumulative + 0.3 * variance,
        })

    metrics = pd.DataFrame(rows).sort_values("change_score", ascending=False)
    return avg, metrics


def dynamic_points(df, feature_cols, per_region=10):
    """Rank individual pixels by how far their embedding moved from first to last year."""
    df = df.sort_values("year")
    rows = []
    for (region, lon, lat), g in df.groupby(["region", "longitude", "latitude"]):
        if len(g) < 2:
            continue
        v = g[feature_cols].to_numpy()
        rows.append({
            "region": region,
            "longitude": lon,
            "latitude": lat,
            "total_change": np.linalg.norm(v[-1] - v[0]),
            "mean_yearly_change": np.linalg.norm(np.diff(v, axis=0), axis=1).mean(),
            "years_observed": ",".join(map(str, g["year"])),
        })

    points = pd.DataFrame(rows).sort_values("total_change", ascending=False)
    return points.groupby("region").head(per_region).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def plot_summary(df, regions, avg, metrics, points, feature_cols, out_path):
    """Six-panel overview of the temporal analysis."""
    short = lambda name: name.replace("Region_", "R")
    names = [r["name"] for r in regions if r["name"] in set(metrics["region"])]
    most_dynamic = metrics.iloc[0]["region"]

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle("Mangrove temporal analysis: AlphaEarth embedding change over time", fontsize=16)

    # 1. Change score per region
    ax = axes[0, 0]
    colors = ["red" if r == most_dynamic else "tab:blue" for r in metrics["region"]]
    ax.bar([short(r) for r in metrics["region"]], metrics["change_score"], color=colors)
    ax.set(title="Change score by region", xlabel="Region", ylabel="Change score")

    # 2. Cumulative change of the most dynamic region
    ax = axes[0, 1]
    g = avg[avg["region"] == most_dynamic].sort_values("year")
    steps = np.r_[0, np.linalg.norm(np.diff(g[feature_cols].to_numpy(), axis=0), axis=1)]
    ax.plot(g["year"], np.cumsum(steps), marker="o", linewidth=2)
    ax.set(title=f"Cumulative change: {most_dynamic}", xlabel="Year", ylabel="Cumulative change")

    # 3. Year-to-year change per region, and 5. embedding magnitude per region
    for name in names:
        g = avg[avg["region"] == name].sort_values("year")
        v = g[feature_cols].to_numpy()
        axes[0, 2].plot(g["year"].iloc[1:], np.linalg.norm(np.diff(v, axis=0), axis=1),
                        marker="o", label=short(name))
        axes[1, 1].plot(g["year"], np.linalg.norm(v, axis=1), marker="s", label=short(name))
    axes[0, 2].set(title="Year-to-year change", xlabel="Year", ylabel="Change magnitude")
    axes[1, 1].set(title="Mean embedding magnitude", xlabel="Year", ylabel="Vector norm")

    # 4. Map of pixels, region outlines and top hotspots
    ax = axes[1, 0]
    ax.scatter(df["longitude"], df["latitude"], s=1, c="lightblue", alpha=0.3)
    cmap = plt.cm.tab10
    for i, r in enumerate(regions):
        ax.add_patch(MplPolygon(np.asarray(r["polygon"].exterior.coords), fill=False,
                                edgecolor=cmap(i % 10), linewidth=2, label=short(r["name"])))
    top = points[points["region"] == most_dynamic].head(5)
    ax.scatter(top["longitude"], top["latitude"], c="red", s=80, marker="*", edgecolor="black")
    ax.set(title="Regions and hotspots", xlabel="Longitude", ylabel="Latitude")
    ax.autoscale_view()

    # 6. Largest single-pixel change per region
    ax = axes[1, 2]
    best = points.groupby("region")["total_change"].max().reindex(names).dropna()
    ax.bar([short(r) for r in best.index], best.values, color="tab:purple")
    ax.set(title="Largest pixel change per region", xlabel="Region", ylabel="Change magnitude")

    for ax in (axes[0, 2], axes[1, 0], axes[1, 1]):
        ax.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_map(regions, metrics, points, out_path, hotspots_per_region=3):
    """Interactive Folium map with region outlines and the most dynamic pixels."""
    minx, miny, maxx, maxy = shapely.union_all([r["polygon"] for r in regions]).bounds
    m = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=15)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Satellite",
    ).add_to(m)

    scores = metrics.set_index("region")["change_score"]
    for i, r in enumerate(regions):
        score = scores.get(r["name"], float("nan"))
        label = f"{r['name']} {r['title']}".strip()
        folium.Polygon(
            locations=[(lat, lon) for lon, lat in r["polygon"].exterior.coords],
            popup=f"{label}<br>Change score: {score:.4f}",
            tooltip=f"{r['name']} (score {score:.3f})",
            color=MAP_COLORS[i % len(MAP_COLORS)], weight=3, fill=True, fill_opacity=0.1,
        ).add_to(m)

    for _, p in points.groupby("region").head(hotspots_per_region).iterrows():
        folium.CircleMarker(
            location=[p["latitude"], p["longitude"]], radius=8,
            popup=(f"Region: {p['region']}<br>Change: {p['total_change']:.4f}<br>"
                   f"Years: {p['years_observed']}<br>"
                   f"{p['longitude']:.6f}, {p['latitude']:.6f}"),
            color="red", fill=True, fill_color="yellow", fill_opacity=0.8,
        ).add_to(m)

    folium.LayerControl().add_to(m)
    m.save(out_path)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def run(csv_path, kml_path, out_dir="outputs", top=None, exclude=()):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df, feature_cols = load_embeddings(csv_path)
    regions = select_regions(read_kml_regions(kml_path), top=top, exclude=exclude)
    print(f"Analysing {len(regions)} regions:")
    df = assign_regions(df, regions)

    avg, metrics = regional_change(df, feature_cols)
    points = dynamic_points(df, feature_cols)

    titles = {r["name"]: r["title"] for r in regions}
    areas = {r["name"]: r["polygon"].area for r in regions}
    metrics.insert(1, "kml_name", metrics["region"].map(titles))
    metrics.insert(2, "area_deg2", metrics["region"].map(areas))

    metrics.to_csv(out / "regional_temporal_analysis.csv", index=False)
    avg.to_csv(out / "average_vectors_by_year.csv", index=False)
    points.to_csv(out / "most_dynamic_points.csv", index=False)
    plot_summary(df, regions, avg, metrics, points, feature_cols,
                 out / "mangrove_temporal_analysis.png")
    build_map(regions, metrics, points, out / "mangrove_interactive_map.html")

    print("\nRegions ranked by change score:")
    print(metrics[["region", "kml_name", "pixel_years", "total_change", "change_score"]]
          .to_string(index=False, float_format="%.4f"))
    print(f"\nResults written to {out.resolve()}")
    return metrics, avg, points


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", help="AlphaEarth embeddings CSV")
    parser.add_argument("kml", help="KML file with region polygons")
    parser.add_argument("--out", default="outputs", help="output folder (default: outputs)")
    parser.add_argument("--top", type=int, help="only analyse the N largest regions")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="region names to skip, e.g. Region_3 (partial coverage)")
    args = parser.parse_args()
    run(args.csv, args.kml, args.out, args.top, args.exclude)


if __name__ == "__main__":
    main()
