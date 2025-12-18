import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from shapely.geometry import Polygon, Point
import xml.etree.ElementTree as ET
import folium
from folium import plugins
import requests
from PIL import Image
from io import BytesIO
import contextily as ctx
import geopandas as gpd
from matplotlib.patches import Polygon as MplPolygon
import matplotlib.patches as patches
import warnings
warnings.filterwarnings('ignore')

class MangroveTemporalAnalyzer:
    def __init__(self, csv_path: str, kml_path: str):
        """
        Analyze temporal changes in AI feature vectors within mangrove regions.
        
        Args:
            csv_path: Path to CSV with feature vectors
            kml_path: Path to KML with region definitions
        """
        self.csv_path = csv_path
        self.kml_path = kml_path
        self.df = None
        self.regions = []
        self.region_names = []
        self.region_areas = []
        self.top_5_regions = []
        self.top_5_names = []
        self.feature_cols = []
        
    def load_data(self):
        """Load CSV data and identify feature columns."""
        print("Loading CSV data...")
        self.df = pd.read_csv(self.csv_path)
        self.feature_cols = [col for col in self.df.columns if col.startswith('A')]
        print(f"Loaded {len(self.df)} records with {len(self.feature_cols)} feature dimensions")
        print(f"Years: {sorted(self.df['year'].unique())}")
        return self.df
    
    def parse_kml_and_get_top5(self):
        """Parse KML and identify top 5 largest regions by area."""
        print("Parsing KML and identifying top 5 largest regions...")
        tree = ET.parse(self.kml_path)
        root = tree.getroot()
        ns = {'kml': 'http://www.opengis.net/kml/2.2'}
        
        regions_data = []
        
        for i, placemark in enumerate(root.findall('.//kml:Placemark', ns)):
            polygon_elem = placemark.find('.//kml:Polygon', ns)
            if polygon_elem is not None:
                coords_elem = polygon_elem.find('.//kml:outerBoundaryIs//kml:coordinates', ns)
                if coords_elem is None:
                    coords_elem = polygon_elem.find('.//kml:coordinates', ns)
                
                if coords_elem is not None:
                    coords_text = coords_elem.text.strip()
                    coords = []
                    
                    for line in coords_text.split('\n'):
                        line = line.strip()
                        if line:
                            parts = line.split(',')
                            if len(parts) >= 2:
                                try:
                                    lon, lat = float(parts[0]), float(parts[1])
                                    coords.append((lon, lat))
                                except ValueError:
                                    continue
                    
                    if len(coords) >= 3:
                        if coords[0] != coords[-1]:
                            coords.append(coords[0])
                        
                        try:
                            polygon = Polygon(coords)
                            if polygon.is_valid and not polygon.is_empty:
                                area = polygon.area
                                name = f"Region_{i+1}"
                                regions_data.append((area, polygon, name, coords))
                        except Exception as e:
                            continue
        
        # Sort by area and get top 5, then exclude Region_3 due to partial coverage
        regions_data.sort(key=lambda x: x[0], reverse=True)
        top_5_data = regions_data[:5]
        
        # Filter out Region_3 (which would be the 5th largest)
        filtered_data = [data for data in top_5_data if data[2] != 'Region_3']
        # If we still need more regions after filtering, add the next largest
        if len(filtered_data) < 4:
            remaining_data = [data for data in regions_data[5:] if data[2] != 'Region_3']
            filtered_data.extend(remaining_data[:4-len(filtered_data)])
        
        # Take top 4 regions (excluding Region_3)
        top_4_data = filtered_data[:4]
        
        self.top_5_areas = [data[0] for data in top_4_data]
        self.top_5_regions = [data[1] for data in top_4_data]
        self.top_5_names = [data[2] for data in top_4_data]
        self.top_5_coords = [data[3] for data in top_4_data]
        
        print("Top 4 largest regions (excluding Region_3 due to partial data coverage):")
        for i, (name, area) in enumerate(zip(self.top_5_names, self.top_5_areas)):
            print(f"{i+1}. {name}: Area = {area:.10f}")
        
        return self.top_5_regions, self.top_5_names
    
    def assign_points_to_top5(self):
        """Assign data points to top 4 regions (excluding Region_3)."""
        if self.df is None:
            self.load_data()
        if not self.top_5_regions:
            self.parse_kml_and_get_top5()
        
        print("Assigning points to top 4 regions (excluding Region_3)...")
        
        # Add region assignment columns for 4 regions
        for i in range(len(self.top_5_regions)):
            self.df[f'in_region_{i}'] = False
        
        # Assign points to regions
        for idx, row in self.df.iterrows():
            if idx % 5000 == 0:
                print(f"Processed {idx}/{len(self.df)} points...")
            
            point = Point(row['longitude'], row['latitude'])
            for i, region in enumerate(self.top_5_regions):
                if region.contains(point):
                    self.df.loc[idx, f'in_region_{i}'] = True
        
        # Report assignment results
        print("\\nPoint assignment results (excluding Region_3):")
        for i, name in enumerate(self.top_5_names):
            count = self.df[f'in_region_{i}'].sum()
            print(f"{name}: {count} points")
        
        return self.df
    
    def calculate_average_vectors_by_year(self):
        """Calculate average feature vectors for each region and year."""
        if not any(col.startswith('in_region_') for col in self.df.columns):
            self.assign_points_to_top5()
        
        print("Calculating average vectors by region and year...")
        
        self.avg_vectors = {}
        self.vector_stats = {}
        
        years = sorted(self.df['year'].unique())
        
        for year in years:
            year_data = self.df[self.df['year'] == year]
            self.avg_vectors[year] = {}
            self.vector_stats[year] = {}
            
            for i, region_name in enumerate(self.top_5_names):
                region_data = year_data[year_data[f'in_region_{i}'] == True]
                
                if len(region_data) > 0:
                    # Calculate average vector
                    avg_vector = region_data[self.feature_cols].mean().values
                    std_vector = region_data[self.feature_cols].std().values
                    
                    self.avg_vectors[year][region_name] = avg_vector
                    self.vector_stats[year][region_name] = {
                        'mean': avg_vector,
                        'std': std_vector,
                        'count': len(region_data),
                        'points': region_data[['longitude', 'latitude']].values
                    }
                    
                    print(f"Year {year}, {region_name}: {len(region_data)} points, avg vector norm: {np.linalg.norm(avg_vector):.4f}")
        
        return self.avg_vectors
    
    def analyze_temporal_changes(self):
        """Analyze temporal changes within and between regions."""
        if not hasattr(self, 'avg_vectors'):
            self.calculate_average_vectors_by_year()
        
        print("Analyzing temporal changes...")
        
        self.temporal_analysis = {}
        self.change_scores = {}
        
        years = sorted(self.avg_vectors.keys())
        
        for region_name in self.top_5_names:
            self.temporal_analysis[region_name] = {}
            
            # Get all vectors for this region across years
            region_vectors = []
            valid_years = []
            
            for year in years:
                if region_name in self.avg_vectors[year]:
                    region_vectors.append(self.avg_vectors[year][region_name])
                    valid_years.append(year)
            
            if len(region_vectors) > 1:
                region_vectors = np.array(region_vectors)
                
                # Calculate year-to-year changes
                yearly_changes = []
                for i in range(len(region_vectors) - 1):
                    change = np.linalg.norm(region_vectors[i+1] - region_vectors[i])
                    yearly_changes.append(change)
                
                # Calculate total change (first year to last year)
                total_change = np.linalg.norm(region_vectors[-1] - region_vectors[0])
                
                # Calculate cumulative change (sum of all year-to-year changes)
                cumulative_change = np.sum(yearly_changes)
                
                # Calculate variance across years
                temporal_variance = np.mean(np.var(region_vectors, axis=0))
                
                self.temporal_analysis[region_name] = {
                    'yearly_changes': yearly_changes,
                    'total_change': total_change,
                    'cumulative_change': cumulative_change,
                    'temporal_variance': temporal_variance,
                    'mean_yearly_change': np.mean(yearly_changes),
                    'valid_years': valid_years,
                    'vectors': region_vectors
                }
                
                # Calculate change score (combination of metrics)
                change_score = (total_change * 0.4 + 
                              cumulative_change * 0.3 + 
                              temporal_variance * 0.3)
                self.change_scores[region_name] = change_score
                
                print(f"{region_name}:")
                print(f"  Total change: {total_change:.4f}")
                print(f"  Mean yearly change: {np.mean(yearly_changes):.4f}")
                print(f"  Temporal variance: {temporal_variance:.4f}")
                print(f"  Change score: {change_score:.4f}")
        
        # Identify region with most change
        if self.change_scores:
            self.most_dynamic_region = max(self.change_scores, key=self.change_scores.get)
            print(f"\\nMost dynamic region: {self.most_dynamic_region}")
        
        return self.temporal_analysis
    
    def find_most_dynamic_points(self):
        """Find specific points within regions that show most change over time."""
        if not hasattr(self, 'temporal_analysis'):
            self.analyze_temporal_changes()
        
        print("Finding most dynamic individual points...")
        
        self.point_changes = {}
        years = sorted(self.df['year'].unique())
        
        for i, region_name in enumerate(self.top_5_names):
            region_points = self.df[self.df[f'in_region_{i}'] == True]
            
            if len(region_points) > 0:
                # Get unique coordinate pairs in this region
                unique_coords = region_points[['longitude', 'latitude']].drop_duplicates()
                point_change_scores = []
                
                for _, coord_row in unique_coords.iterrows():
                    lon, lat = coord_row['longitude'], coord_row['latitude']
                    
                    # Get all records for this specific point across years
                    point_records = self.df[
                        (abs(self.df['longitude'] - lon) < 1e-6) & 
                        (abs(self.df['latitude'] - lat) < 1e-6)
                    ]
                    
                    if len(point_records) > 1:
                        # Calculate temporal change for this point
                        point_vectors = point_records[self.feature_cols].values
                        
                        # Calculate change between first and last occurrence
                        if len(point_vectors) >= 2:
                            total_point_change = np.linalg.norm(point_vectors[-1] - point_vectors[0])
                            
                            # Calculate year-to-year changes if multiple years
                            yearly_point_changes = []
                            for j in range(len(point_vectors) - 1):
                                change = np.linalg.norm(point_vectors[j+1] - point_vectors[j])
                                yearly_point_changes.append(change)
                            
                            mean_yearly_change = np.mean(yearly_point_changes) if yearly_point_changes else 0
                            
                            point_change_scores.append({
                                'longitude': lon,
                                'latitude': lat,
                                'total_change': total_point_change,
                                'mean_yearly_change': mean_yearly_change,
                                'num_observations': len(point_records),
                                'years': sorted(point_records['year'].unique())
                            })
                
                if point_change_scores:
                    # Sort by total change
                    point_change_scores.sort(key=lambda x: x['total_change'], reverse=True)
                    self.point_changes[region_name] = point_change_scores
                    
                    print(f"{region_name}: Top 3 most dynamic points:")
                    for j, point in enumerate(point_change_scores[:3]):
                        print(f"  {j+1}. Lon: {point['longitude']:.6f}, Lat: {point['latitude']:.6f}")
                        print(f"     Total change: {point['total_change']:.4f}, Observations: {point['num_observations']}")
        
        return self.point_changes
    
    def create_satellite_visualization(self):
        """Create visualization overlaying results on satellite imagery with KML regions."""
        if not hasattr(self, 'point_changes'):
            self.find_most_dynamic_points()
        
        print("Creating satellite visualization...")
        
        # Calculate bounds for all regions
        all_lons = []
        all_lats = []
        for coords in self.top_5_coords:
            lons, lats = zip(*coords)
            all_lons.extend(lons)
            all_lats.extend(lats)
        
        min_lon, max_lon = min(all_lons), max(all_lons)
        min_lat, max_lat = min(all_lats), max(all_lats)
        
        # Add padding
        lon_padding = (max_lon - min_lon) * 0.1
        lat_padding = (max_lat - min_lat) * 0.1
        
        bounds = [min_lon - lon_padding, min_lat - lat_padding, 
                 max_lon + lon_padding, max_lat + lat_padding]
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Mangrove Temporal Analysis: Feature Vector Changes Over Time', fontsize=16)
        
        # Plot 1: Regional change scores
        ax = axes[0, 0]
        regions = list(self.change_scores.keys())
        scores = list(self.change_scores.values())
        colors = plt.cm.viridis(np.linspace(0, 1, len(regions)))
        
        bars = ax.bar(range(len(regions)), scores, color=colors)
        ax.set_title('Regional Change Scores')
        ax.set_xlabel('Region')
        ax.set_ylabel('Change Score')
        ax.set_xticks(range(len(regions)))
        ax.set_xticklabels([r.replace('Region_', 'R') for r in regions], rotation=45)
        
        # Highlight most dynamic region
        if hasattr(self, 'most_dynamic_region'):
            most_idx = regions.index(self.most_dynamic_region)
            bars[most_idx].set_color('red')
            bars[most_idx].set_alpha(0.8)
        
        # Plot 2: Temporal trends for most dynamic region
        ax = axes[0, 1]
        if hasattr(self, 'most_dynamic_region'):
            region_data = self.temporal_analysis[self.most_dynamic_region]
            years = region_data['valid_years']
            changes = [0] + region_data['yearly_changes']  # Add 0 for first year
            
            ax.plot(years, np.cumsum(changes), marker='o', linewidth=2, markersize=8)
            ax.set_title(f'Cumulative Change: {self.most_dynamic_region}')
            ax.set_xlabel('Year')
            ax.set_ylabel('Cumulative Vector Change')
            ax.grid(True, alpha=0.3)
        
        # Plot 3: Year-to-year changes comparison
        ax = axes[0, 2]
        for region_name in self.top_5_names:
            if region_name in self.temporal_analysis:
                data = self.temporal_analysis[region_name]
                years = data['valid_years'][1:]  # Skip first year
                changes = data['yearly_changes']
                ax.plot(years, changes, marker='o', label=region_name.replace('Region_', 'R'))
        
        ax.set_title('Year-to-Year Vector Changes')
        ax.set_xlabel('Year')
        ax.set_ylabel('Vector Change Magnitude')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Spatial distribution with regions overlay
        ax = axes[1, 0]
        
        # Plot all data points
        scatter = ax.scatter(self.df['longitude'], self.df['latitude'], 
                           c='lightblue', s=1, alpha=0.3, label='All points')
        
        # Overlay KML regions
        colors = plt.cm.Set1(np.linspace(0, 1, 5))
        for i, (coords, name) in enumerate(zip(self.top_5_coords, self.top_5_names)):
            lons, lats = zip(*coords)
            polygon = MplPolygon(list(zip(lons, lats)), fill=False, 
                               edgecolor=colors[i], linewidth=2, 
                               label=name.replace('Region_', 'R'))
            ax.add_patch(polygon)
        
        # Highlight most dynamic points
        if hasattr(self, 'most_dynamic_region') and self.most_dynamic_region in self.point_changes:
            top_points = self.point_changes[self.most_dynamic_region][:5]
            for point in top_points:
                ax.scatter(point['longitude'], point['latitude'], 
                          c='red', s=50, marker='*', edgecolor='black', linewidth=1)
        
        ax.set_title('Spatial Distribution with KML Regions')
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 5: Feature vector magnitudes over time
        ax = axes[1, 1]
        for region_name in self.top_5_names:
            if region_name in self.temporal_analysis:
                data = self.temporal_analysis[region_name]
                years = data['valid_years']
                magnitudes = [np.linalg.norm(vec) for vec in data['vectors']]
                ax.plot(years, magnitudes, marker='s', label=region_name.replace('Region_', 'R'))
        
        ax.set_title('Feature Vector Magnitudes Over Time')
        ax.set_xlabel('Year')
        ax.set_ylabel('Vector Magnitude')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 6: Most dynamic points per region
        ax = axes[1, 2]
        region_max_changes = []
        region_labels = []
        
        for region_name in self.top_5_names:
            if region_name in self.point_changes and self.point_changes[region_name]:
                max_change = self.point_changes[region_name][0]['total_change']
                region_max_changes.append(max_change)
                region_labels.append(region_name.replace('Region_', 'R'))
        
        if region_max_changes:
            colors = plt.cm.plasma(np.linspace(0, 1, len(region_max_changes)))
            bars = ax.bar(range(len(region_labels)), region_max_changes, color=colors)
            ax.set_title('Maximum Point Change per Region')
            ax.set_xlabel('Region')
            ax.set_ylabel('Max Point Change')
            ax.set_xticks(range(len(region_labels)))
            ax.set_xticklabels(region_labels, rotation=45)
        
        plt.tight_layout()
        plt.savefig('/Users/alexandrumihai/Documents/mangroves/mangrove_temporal_analysis.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create interactive map
        self.create_interactive_map()
    
    def create_interactive_map(self):
        """Create an interactive folium map with KML regions and dynamic points."""
        print("Creating interactive map...")
        
        # Calculate center point
        all_lons = []
        all_lats = []
        for coords in self.top_5_coords:
            lons, lats = zip(*coords)
            all_lons.extend(lons)
            all_lats.extend(lats)
        
        center_lat = (min(all_lats) + max(all_lats)) / 2
        center_lon = (min(all_lons) + max(all_lons)) / 2
        
        # Create base map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=15,
            tiles='OpenStreetMap'
        )
        
        # Add satellite imagery
        folium.TileLayer(
            tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
            attr='Esri',
            name='Satellite',
            overlay=False,
            control=True
        ).add_to(m)
        
        # Add KML regions
        colors = ['red', 'blue', 'green', 'purple']  # Only need 4 colors now
        for i, (coords, name) in enumerate(zip(self.top_5_coords, self.top_5_names)):
            # Convert coordinates for folium (lat, lon format)
            folium_coords = [(lat, lon) for lon, lat in coords]
            
            change_score = self.change_scores.get(name, 0)
            
            folium.Polygon(
                locations=folium_coords,
                popup=folium.Popup(f"{name}<br>Change Score: {change_score:.4f}", 
                                  max_width=300),
                tooltip=f"{name} (Score: {change_score:.3f})",
                color=colors[i],
                weight=3,
                fill=True,
                fillOpacity=0.1
            ).add_to(m)
        
        # Add most dynamic points
        if hasattr(self, 'point_changes'):
            for region_name in self.point_changes:
                top_points = self.point_changes[region_name][:3]  # Top 3 per region
                for j, point in enumerate(top_points):
                    folium.CircleMarker(
                        location=[point['latitude'], point['longitude']],
                        radius=8,
                        popup=folium.Popup(
                            f"Most Dynamic Point #{j+1}<br>"
                            f"Region: {region_name}<br>"
                            f"Change: {point['total_change']:.4f}<br>"
                            f"Years: {len(point['years'])}<br>"
                            f"Coords: {point['longitude']:.6f}, {point['latitude']:.6f}",
                            max_width=300
                        ),
                        color='red',
                        fill=True,
                        fillColor='yellow',
                        fillOpacity=0.8
                    ).add_to(m)
        
        # Add layer control
        folium.LayerControl().add_to(m)
        
        # Save map
        m.save('/Users/alexandrumihai/Documents/mangroves/mangrove_interactive_map.html')
        print("Interactive map saved as: mangrove_interactive_map.html")
        
        return m
    
    def generate_comprehensive_report(self):
        """Generate a comprehensive analysis report."""
        print("\\n" + "="*80)
        print("COMPREHENSIVE MANGROVE TEMPORAL ANALYSIS REPORT")
        print("="*80)
        
        print(f"\\nAnalysis Overview:")
        print(f"- Data points: {len(self.df):,}")
        print(f"- Years analyzed: {min(self.df['year'])} - {max(self.df['year'])}")
        print(f"- Feature dimensions: {len(self.feature_cols)}")
        print(f"- Top regions analyzed: {len(self.top_5_names)} (excluding Region_3)")
        
        print(f"\\nRegional Analysis Results:")
        for i, (name, area) in enumerate(zip(self.top_5_names, self.top_5_areas)):
            points = self.df[f'in_region_{i}'].sum()
            change_score = self.change_scores.get(name, 0)
            print(f"\\n{i+1}. {name}:")
            print(f"   Area: {area:.10f}")
            print(f"   Data points: {points}")
            print(f"   Change score: {change_score:.4f}")
            
            if name in self.temporal_analysis:
                analysis = self.temporal_analysis[name]
                print(f"   Total temporal change: {analysis['total_change']:.4f}")
                print(f"   Mean yearly change: {analysis['mean_yearly_change']:.4f}")
                print(f"   Temporal variance: {analysis['temporal_variance']:.4f}")
        
        if hasattr(self, 'most_dynamic_region'):
            print(f"\\n🔥 MOST DYNAMIC REGION: {self.most_dynamic_region}")
            print(f"   This region shows the highest combined score for:")
            print(f"   - Total change over time")
            print(f"   - Cumulative year-to-year changes") 
            print(f"   - Temporal variance in feature vectors")
        
        print(f"\\nMost Dynamic Individual Points:")
        if hasattr(self, 'point_changes'):
            for region_name in self.point_changes:
                if self.point_changes[region_name]:
                    top_point = self.point_changes[region_name][0]
                    print(f"\\n{region_name}:")
                    print(f"   Most dynamic point: {top_point['longitude']:.6f}, {top_point['latitude']:.6f}")
                    print(f"   Total change: {top_point['total_change']:.4f}")
                    print(f"   Observations: {top_point['num_observations']} across {len(top_point['years'])} years")
        
        print("\\n" + "="*80)
    
    def save_results(self):
        """Save analysis results to CSV files."""
        # Save regional analysis
        regional_data = []
        for region_name in self.top_5_names:
            if region_name in self.temporal_analysis:
                analysis = self.temporal_analysis[region_name]
                regional_data.append({
                    'region': region_name,
                    'area': self.top_5_areas[self.top_5_names.index(region_name)],
                    'point_count': self.df[f'in_region_{self.top_5_names.index(region_name)}'].sum(),
                    'total_change': analysis['total_change'],
                    'cumulative_change': analysis['cumulative_change'],
                    'mean_yearly_change': analysis['mean_yearly_change'],
                    'temporal_variance': analysis['temporal_variance'],
                    'change_score': self.change_scores.get(region_name, 0)
                })
        
        regional_df = pd.DataFrame(regional_data)
        regional_df.to_csv('/Users/alexandrumihai/Documents/mangroves/regional_temporal_analysis.csv', index=False)
        
        # Save average vectors
        avg_vectors_data = []
        for year in self.avg_vectors:
            for region_name in self.avg_vectors[year]:
                vector = self.avg_vectors[year][region_name]
                row = {'year': year, 'region': region_name}
                for i, val in enumerate(vector):
                    row[f'A{i:02d}'] = val
                avg_vectors_data.append(row)
        
        vectors_df = pd.DataFrame(avg_vectors_data)
        vectors_df.to_csv('/Users/alexandrumihai/Documents/mangroves/average_vectors_by_year.csv', index=False)
        
        # Save most dynamic points
        if hasattr(self, 'point_changes'):
            dynamic_points_data = []
            for region_name in self.point_changes:
                for point in self.point_changes[region_name][:10]:  # Top 10 per region
                    dynamic_points_data.append({
                        'region': region_name,
                        'longitude': point['longitude'],
                        'latitude': point['latitude'],
                        'total_change': point['total_change'],
                        'mean_yearly_change': point['mean_yearly_change'],
                        'num_observations': point['num_observations'],
                        'years_observed': ','.join(map(str, point['years']))
                    })
            
            if dynamic_points_data:
                dynamic_df = pd.DataFrame(dynamic_points_data)
                dynamic_df.to_csv('/Users/alexandrumihai/Documents/mangroves/most_dynamic_points.csv', index=False)
        
        print("Results saved to CSV files:")
        print("- regional_temporal_analysis.csv")
        print("- average_vectors_by_year.csv")
        print("- most_dynamic_points.csv")

def main():
    csv_path = "/Users/alexandrumihai/Documents/mangroves/ここにある木の名前_all_pixels_all_years.csv"
    kml_path = "/Users/alexandrumihai/Documents/mangroves/国場川（こくばがわ）.kml"
    
    analyzer = MangroveTemporalAnalyzer(csv_path, kml_path)
    
    try:
        # Run complete analysis
        analyzer.load_data()
        analyzer.parse_kml_and_get_top5()
        analyzer.assign_points_to_top5()
        analyzer.calculate_average_vectors_by_year()
        analyzer.analyze_temporal_changes()
        analyzer.find_most_dynamic_points()
        analyzer.create_satellite_visualization()
        analyzer.generate_comprehensive_report()
        analyzer.save_results()
        
        return analyzer
        
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    analyzer = main()