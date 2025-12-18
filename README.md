# Mangrove Analysis: AlphaEarth Temporal Feature Vector Analysis

Satellite-based mangrove ecosystem monitoring using Google AlphaEarth embeddings for temporal change detection and spatial analysis in Okinawa, Japan.

## 🌿 Project Overview

This project leverages **Google AlphaEarth** satellite embeddings to identify and quantify temporal changes in Okinawan mangrove ecosystems. By processing multi-spectral satellite imagery through AlphaEarth's deep learning feature extractor, we generate high-dimensional feature vectors (65 dimensions) that capture complex environmental patterns across time.

### Key Features

- **Temporal Change Detection**: Track mangrove ecosystem changes from 2017-2023
- **Spatial Analysis**: Analyze multiple mangrove regions using KML-defined boundaries
- **Feature Vector Analysis**: Process 65-dimensional AlphaEarth embeddings
- **Interactive Visualizations**: Generate HTML maps with Folium for exploring results
- **Statistical Reporting**: Comprehensive CSV exports and matplotlib visualizations

## 📊 What It Does

### 1. Regional Analysis (`mangrove_analysis.py`)

Analyzes mangrove data across multiple regions defined in KML files:

- Parses KML polygon boundaries
- Assigns satellite data points to regions
- Calculates spectral statistics (mean, std) for each region and year
- Generates comparison visualizations showing:
  - Data point counts over time
  - Mean spectral values by region
  - Vegetation indices (band differences)
  - Heatmaps of temporal-spatial patterns

**Output:**
- `mangrove_comparison.png`: Multi-panel visualization
- `region_comparison_summary.csv`: Statistical summary

### 2. Temporal Change Analysis (`mangrove_temporal_analysis.py`)

Advanced temporal analysis focusing on feature vector dynamics:

- Identifies top 5 largest mangrove regions by area
- Calculates average feature vectors per region/year
- Computes temporal change metrics:
  - Year-to-year vector changes
  - Total change (first to last year)
  - Cumulative change over time
  - Temporal variance
- Identifies most dynamic individual points
- Creates interactive maps with satellite imagery

**Output:**
- `mangrove_temporal_analysis.png`: 6-panel comprehensive analysis
- `mangrove_interactive_map.html`: Interactive Folium map
- `regional_temporal_analysis.csv`: Region-level statistics
- `average_vectors_by_year.csv`: Feature vectors over time
- `most_dynamic_points.csv`: Hotspots of change

### 3. Feature Analysis (`mangrove_feature_analysis.py`)

Analyzes specific feature dimensions and their temporal evolution across regions.

### 4. Regional Specific Analysis (`hiyagon_temporal_analysis.py`)

Example implementation for Hiyagon Wetland (比屋根湿地) with 11 sub-regions.

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/mangrove-analysis.git
cd mangrove-analysis

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate

# Install dependencies
pip install -r requirements.txt
```

### Data Requirements

You need two types of input files:

1. **CSV Data**: AlphaEarth embeddings with structure:
   ```
   latitude, longitude, year, A00, A01, A02, ..., A64
   ```
   - 65 feature columns (A00-A64) representing AlphaEarth embeddings
   - Geographic coordinates (WGS84)
   - Year column for temporal analysis

2. **KML Files**: Region boundaries exported from Google Earth
   - Must contain Polygon geometries
   - Can include multiple regions as Placemarks

### Usage

#### Basic Regional Analysis

```python
from mangrove_analysis import MangroveAnalyzer

# Initialize analyzer
analyzer = MangroveAnalyzer(
    csv_path="path/to/mangrove_data.csv",
    kml_path="path/to/regions.kml"
)

# Run complete analysis
analyzer.load_csv_data()
analyzer.parse_kml_regions()
analyzer.assign_points_to_regions()
analyzer.analyze_regions_by_year()
summary_df = analyzer.create_comparison_visualizations()
analyzer.generate_summary_report()

# Save results
summary_df.to_csv('results.csv', index=False)
```

#### Temporal Change Analysis

```python
from mangrove_temporal_analysis import MangroveTemporalAnalyzer

# Initialize temporal analyzer
analyzer = MangroveTemporalAnalyzer(
    csv_path="path/to/mangrove_data.csv",
    kml_path="path/to/regions.kml"
)

# Run temporal analysis
analyzer.load_data()
analyzer.parse_kml_and_get_top5()
analyzer.assign_points_to_top5()
analyzer.calculate_average_vectors_by_year()
analyzer.analyze_temporal_changes()
analyzer.find_most_dynamic_points()
analyzer.create_satellite_visualization()
analyzer.generate_comprehensive_report()
analyzer.save_results()
```

## 📁 Project Structure

```
mangrove-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── mangrove_analysis.py           # Regional comparison analysis
├── mangrove_temporal_analysis.py  # Temporal change detection
├── mangrove_feature_analysis.py   # Feature dimension analysis
├── hiyagon_temporal_analysis.py   # Example: Hiyagon wetland analysis
├── examples/                       # Example usage scripts
│   └── example_workflow.py
└── outputs/                        # Generated visualizations and reports
    ├── mangrove_comparison.png
    ├── mangrove_temporal_analysis.png
    ├── mangrove_interactive_map.html
    └── *.csv
```

## 🔬 Methodology

### AlphaEarth Feature Extraction

Google AlphaEarth provides 65-dimensional feature vectors for each satellite image pixel:

1. **Data Source**: Multi-spectral satellite imagery (Sentinel-2, Landsat)
2. **Feature Extraction**: Deep learning model trained on massive satellite datasets
3. **Output**: 65 floating-point values per pixel capturing:
   - Spectral characteristics
   - Textural patterns
   - Seasonal variations
   - Environmental indicators

### Temporal Change Detection

Change detection uses vector distance metrics:

```python
# Year-to-year change
change = ||v_year2 - v_year1||  # Euclidean distance

# Cumulative change
cumulative = Σ ||v_t+1 - v_t||  # Sum of consecutive changes

# Change score (weighted combination)
score = 0.4 * total_change + 0.3 * cumulative_change + 0.3 * temporal_variance
```

### Region Assignment

Points are assigned to regions using geometric containment:

```python
from shapely.geometry import Point, Polygon

point = Point(longitude, latitude)
for region in regions:
    if region.contains(point):
        # Point belongs to this region
```

## 📈 Output Examples

### Regional Comparison Visualization

![Mangrove Comparison](outputs/mangrove_comparison.png)

- **Top-left**: Data point counts by region over time
- **Top-right**: Mean spectral values evolution
- **Bottom-left**: Vegetation index trends
- **Bottom-right**: Heatmap of regional patterns

### Temporal Analysis Dashboard

![Temporal Analysis](outputs/mangrove_temporal_analysis.png)

Six-panel comprehensive analysis:
1. Regional change scores
2. Cumulative change for most dynamic region
3. Year-to-year changes comparison
4. Spatial distribution with KML regions
5. Feature vector magnitudes over time
6. Maximum point changes per region

### Interactive Map

Open `mangrove_interactive_map.html` in a browser to explore:
- KML region boundaries (color-coded)
- Most dynamic points (red markers)
- Satellite imagery basemap
- Popup information with statistics

## 🔧 Configuration

Key parameters in the scripts:

```python
# In mangrove_analysis.py (lines 330-331)
csv_path = "path/to/your/data.csv"
kml_path = "path/to/your/regions.kml"

# Adjust visualization output paths (line 268)
plt.savefig('output/path/mangrove_comparison.png', dpi=300)
```

## 📊 Data Format

### CSV Input Format

```csv
latitude,longitude,year,A00,A01,A02,...,A64
26.2191,127.7267,2017,0.1234,0.5678,...,0.9012
26.2192,127.7268,2017,0.2345,0.6789,...,0.0123
...
```

### KML Input Format

Standard Google Earth KML with Polygon features:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <Placemark>
      <name>Region 1</name>
      <Polygon>
        <outerBoundaryIs>
          <LinearRing>
            <coordinates>
              127.72,26.21,0
              127.73,26.21,0
              127.73,26.22,0
              127.72,26.22,0
              127.72,26.21,0
            </coordinates>
          </LinearRing>
        </outerBoundaryIs>
      </Polygon>
    </Placemark>
  </Document>
</kml>
```

## 🐛 Troubleshooting

### No points assigned to regions

```
WARNING: No points were assigned to any regions!
```

**Solution**: Check coordinate system alignment
- CSV coordinates should be in WGS84 (longitude, latitude)
- KML coordinates should match (longitude, latitude format)
- Verify coordinate ranges overlap

### Import errors

```
ModuleNotFoundError: No module named 'shapely'
```

**Solution**: Install all dependencies
```bash
pip install -r requirements.txt
```

### Memory issues with large datasets

For large CSV files (>1GB):
- Process years separately
- Use `pd.read_csv()` with `chunksize` parameter
- Consider converting to Parquet format

## 📚 Dependencies

- **pandas**: Data manipulation
- **numpy**: Numerical operations
- **matplotlib/seaborn**: Static visualizations
- **shapely**: Geometric operations
- **geopandas**: Geospatial data handling
- **folium**: Interactive maps
- **contextily**: Basemap tiles
- **Pillow**: Image processing

## 🌟 Applications

- **Ecosystem Monitoring**: Track mangrove health over time
- **Conservation Planning**: Identify areas of concern
- **Climate Change Research**: Detect environmental shifts
- **Carbon Capture Assessment**: Monitor blue carbon ecosystems
- **Biodiversity Studies**: Analyze habitat changes

## 📄 License

MIT License - See LICENSE file for details

## 👤 Author

Alexandru Mihai
Senior Research Technician - Computer Vision & Bioinformatics
Okinawa Institute of Science and Technology (OIST)
📧 alexandru-mihai@oist.jp
🔗 [GitHub](https://github.com/alexandru-mihai-94) | [Website](https://alexandru-mihai.site)

## 📖 Citation

If you use this code in your research, please cite:

```bibtex
@software{mihai2025mangrove,
  author = {Mihai, Alexandru},
  title = {Mangrove Analysis: AlphaEarth Temporal Feature Vector Analysis},
  year = {2025},
  url = {https://github.com/alexandru-mihai-94/mangrove-analysis}
}
```

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📝 Changelog

### Version 1.0.0 (2025-01)
- Initial release
- Regional comparison analysis
- Temporal change detection
- Interactive visualization generation
- Comprehensive statistical reporting

---

**Note**: This project uses Google AlphaEarth embeddings. Ensure you have proper access to AlphaEarth API and follow Google Earth Engine's terms of service.
