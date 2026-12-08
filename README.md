# Mangrove Change Detection with AlphaEarth Embeddings

This repository tracks how mangrove stands in Okinawa, Japan, have changed since 2017. It uses Google's AlphaEarth satellite embeddings: for every 10 m pixel and every year, AlphaEarth gives a 64-number summary of what the ground looks like. If a pixel's summary shifts a lot between years, something on the ground has changed there: the stand has grown, died back, flooded or been cleared.

The script reads those embeddings together with a KML file of mangrove region outlines. It measures how much each region has changed, finds the pixels that changed the most, and writes a summary figure, an interactive map and CSV tables.

**Live results:** [alexandru-mihai.com/mangrove-analysis](https://alexandru-mihai.com/mangrove-analysis/mangrove_temporal_analysis_viewer.html), with interactive maps for Hiyagon Wetland and the Kin / Kokuba River mangroves.

## How it works

1. **Load the embeddings.** The input is a CSV with one row per pixel per year: `longitude`, `latitude`, `year` and the 64 embedding values `A00` to `A63`.
2. **Load the regions.** Polygons are read from a KML file. The region outlines used here come from the [Mangrove Global Initiative Japan](https://www.manglobal.or.jp/okinawahonto/hiyagon/) map of Okinawan mangrove sites, exported from Google My Maps as KML.
3. **Match pixels to regions.** Each pixel goes to the polygon it falls inside. Pixels outside every polygon are dropped.
4. **Measure regional change.** For each region the script averages the embeddings for each year, then measures how far that average moves:
   - *total change*: the distance between the first and last year
   - *cumulative change*: the sum of the year-to-year distances
   - *temporal variance*: how spread out the yearly averages are

   These are combined into one change score (`0.4 × total + 0.3 × cumulative + 0.3 × variance`) used to rank the regions.
5. **Find hotspots.** Every pixel is scored by how far its own embedding moved from the first year to the last. The highest-scoring pixels in each region are marked on the map.

All distances are ordinary Euclidean distances in the 64-dimensional embedding space.

## Getting started

```bash
git clone https://github.com/alexandru-mihai-94/mangrove-analysis.git
cd mangrove-analysis
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Run the analysis on your own CSV and KML:

```bash
python mangrove_temporal_analysis.py path/to/embeddings.csv path/to/regions.kml --out outputs/hiyagon
```

Two options help with sites that have many polygons or patchy coverage:

```bash
python mangrove_temporal_analysis.py kokuba.csv kokuba.kml --top 4 --exclude Region_3
```

- `--top N` analyses only the N largest regions.
- `--exclude` skips regions by name. Regions are numbered by their order in the KML file (`Region_1`, `Region_2`, ...), so the numbers stay the same from run to run. Use it for a region that the satellite data only partly covers.

You can also call it from Python:

```python
from mangrove_temporal_analysis import run

metrics, yearly_vectors, hotspots = run("embeddings.csv", "regions.kml", out_dir="outputs")
```

### Getting the embeddings

The embeddings come from the Earth Engine dataset `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`. Sample every pixel inside your area of interest for each year and export the result as a CSV with the columns above. Any CSV in that layout will work, wherever it came from.

### What you get

| File | Contents |
| --- | --- |
| `regional_temporal_analysis.csv` | Change metrics and score for each region, ranked |
| `average_vectors_by_year.csv` | The mean embedding for each region and year |
| `most_dynamic_points.csv` | The 10 pixels with the most change in each region |
| `mangrove_temporal_analysis.png` | Six-panel summary figure |
| `mangrove_interactive_map.html` | Map with region outlines and hotspot markers over satellite imagery |

## Repository contents

```
mangrove_temporal_analysis.py          the analysis (command line and Python)
mangrove_temporal_analysis_viewer.html methodology page that embeds the two maps below
hiyagon_interactive_map_11regions.html results for Hiyagon Wetland (11 sub-regions)
kin_mangrove_interactive_map.html      results for the Kin / Kokuba River mangroves
requirements.txt
outputs/                               where results go by default (not tracked)
```

The three HTML files are the published results, served at [alexandru-mihai.com/mangrove-analysis](https://alexandru-mihai.com/mangrove-analysis/mangrove_temporal_analysis_viewer.html). Open the viewer page locally and it loads the two maps next to it.

## A note on interpretation

The embeddings show *that* a place has changed, not *what* changed. A high change score is a reason to take a closer look: compare with imagery, visit the site or fly a drone over it. It does not mean the stand is losing ground. At Hiyagon, for example, most of the change turned out to be the mangrove spreading outwards from a stable core.

## Future work: LiDAR, elevation and predictive models

Satellite embeddings are good at showing where mangroves are and where they are changing. They can't tell how tall the trees are or how much carbon they hold. The next stage of this project combines the satellite record with drone surveys and terrain data to answer those questions, and then to look ahead.

**Drone LiDAR as ground truth.** Since late 2025 I have been flying a DJI Zenmuse L1 over mangrove stands across the Ryukyu Islands. Each flight gives a dense LiDAR point cloud and a centimetre-resolution orthophoto. The LiDAR separates the canopy from the ground underneath it, so we can measure tree height and density directly instead of inferring them from reflectance. The [Hiyagon report](https://alexandru-mihai.com/mangrove-analysis/hiyagon_report.html) shows what this adds. AlphaEarth, Sentinel-2, the orthophoto and the LiDAR all agree that the Hiyagon stand expanded between 2017 and 2025. But the LiDAR shows the stand is young and short, and that satellite-based estimates of its biomass are about three times too high. On Iriomote, stands we surveyed hold roughly 2.2 times less biomass than Global Mangrove Watch predicts ([Iriomote viewer](https://alexandru-mihai.com/mangrove-analysis/web_viewer/viewer.html)).

**Elevation (DEM) as a constraint.** Mangroves grow only in a narrow band of the intertidal zone, so elevation is one of the strongest signals for where they can live. The plan is to put the AlphaEarth embeddings, Sentinel-2, ALOS-2/PALSAR-2 radar, a digital elevation model and the LiDAR-derived canopy height onto one shared 10 m grid. Mapping mangrove only within the plausible elevation range removes false positives such as inland forest, and puts each change hotspot in context: is it at the seaward edge, the landward edge, or in the middle of the stand?

**Predictive models.** With drone measurements at some sites and satellite data everywhere, the next step is to learn the link between them:

- *Canopy height and biomass.* Train models that predict LiDAR-measured canopy height and biomass from embeddings, radar and elevation. These models could then estimate biomass for sites and years that were never flown, back to 2017. The result would be a carbon time series for each stand that has been checked against field-scale measurements, instead of global maps that have not.
- *Expansion and retreat.* Combine the yearly change maps with elevation, distance to channels and tidal exposure to model where mangroves are likely to spread or die back. Running that model with sea-level rise scenarios would show which stands have room to move inland and which are trapped against roads and sea walls.
- *Change attribution.* Use the LiDAR and orthophotos to label what a high embedding change actually means on the ground (new growth, dieback, clearing, sediment movement), so the change score can become a classification.

Some of this work is already visible on the website: a [map of drone flights](https://alexandru-mihai.com/internal_seminar/okinawa-mangroves-3d/interactive/missions.html) across Okinawa and a [3D LiDAR flythrough of Hiyagon](https://alexandru-mihai.com/internal_seminar/okinawa-mangroves-3d/interactive/cloud.html?site=hiyagon). It is also the subject of a manuscript in preparation, *Between land and sea: drone LiDAR mapping of mangrove ecosystems across the Ryukyu Archipelago*, presented as an invited talk at Island Biology 2026.

## Troubleshooting

- **"No pixels fall inside the selected regions."** The CSV and KML coordinates don't overlap. Both should be WGS84 longitude/latitude. Check that you haven't swapped the columns, and that both files cover the same site.
- **Large CSVs.** A whole site over nine years can reach several gigabytes. Converting it to Parquet, or filtering to the area of interest before export, makes loading much faster.

## Author

Alexandru Mihai, Research Data Scientist, Marine Climate Change Unit, Okinawa Institute of Science and Technology (OIST)

[alexandru-mihai.com](https://alexandru-mihai.com) · [GitHub](https://github.com/alexandru-mihai-94) · contact@alexandru-mihai.com

## Citation

```bibtex
@software{mihai2025mangrove,
  author = {Mihai, Alexandru},
  title  = {Mangrove Change Detection with AlphaEarth Embeddings},
  year   = {2025},
  url    = {https://github.com/alexandru-mihai-94/mangrove-analysis}
}
```

## License

MIT. See [LICENSE](LICENSE).

AlphaEarth embeddings are provided by Google through Earth Engine. Their use is subject to the Earth Engine terms of service.
