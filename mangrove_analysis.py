import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
import xml.etree.ElementTree as ET
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

class MangroveAnalyzer:
    def __init__(self, csv_path: str, kml_path: str):
        """
        Initialize the MangroveAnalyzer with data paths.
        
        Args:
            csv_path: Path to the CSV file with mangrove pixel data
            kml_path: Path to the KML file with region definitions
        """
        self.csv_path = csv_path
        self.kml_path = kml_path
        self.df = None
        self.regions = []
        self.region_names = []
        
    def load_csv_data(self):
        """Load and preprocess the CSV data."""
        print("Loading CSV data...")
        self.df = pd.read_csv(self.csv_path)
        print(f"Loaded {len(self.df)} records from {self.df['year'].nunique()} years")
        print(f"Year range: {self.df['year'].min()} - {self.df['year'].max()}")
        return self.df
    
    def parse_kml_regions(self):
        """Parse KML file to extract region polygons - only Placemarks with Polygon geometries."""
        print("Parsing KML regions...")
        tree = ET.parse(self.kml_path)
        root = tree.getroot()
        
        # KML namespace
        ns = {'kml': 'http://www.opengis.net/kml/2.2'}
        
        regions = []
        region_names = []
        
        # Find all Placemark elements that contain Polygon geometries
        for placemark in root.findall('.//kml:Placemark', ns):
            # First check if this Placemark has a Polygon
            polygon_elem = placemark.find('.//kml:Polygon', ns)
            
            if polygon_elem is not None:  # Only process Placemarks with Polygons
                name_elem = placemark.find('kml:name', ns)
                name = name_elem.text if name_elem is not None else f"Region_{len(regions)+1}"
                
                # Get the coordinates from the outer boundary
                coords_elem = polygon_elem.find('.//kml:outerBoundaryIs//kml:coordinates', ns)
                if coords_elem is None:
                    # Try alternative path structure
                    coords_elem = polygon_elem.find('.//kml:coordinates', ns)
                
                if coords_elem is not None:
                    coords_text = coords_elem.text.strip()
                    if coords_text:
                        # Parse coordinates
                        coords = []
                        for line in coords_text.split('\n'):
                            line = line.strip()
                            if line and line != '':
                                parts = line.split(',')
                                if len(parts) >= 2:
                                    try:
                                        lon, lat = float(parts[0]), float(parts[1])
                                        coords.append((lon, lat))
                                    except ValueError:
                                        continue
                        
                        if len(coords) >= 3:  # Need at least 3 points for a polygon
                            # Close the polygon if not already closed
                            if coords[0] != coords[-1]:
                                coords.append(coords[0])
                            
                            try:
                                polygon = Polygon(coords)
                                if polygon.is_valid and not polygon.is_empty:
                                    regions.append(polygon)
                                    region_names.append(name)
                                    print(f"Added polygon region: {name} with {len(coords)} points")
                                else:
                                    print(f"Skipped invalid polygon: {name}")
                            except Exception as e:
                                print(f"Error creating polygon for {name}: {e}")
                else:
                    print(f"No coordinates found for polygon in: {name}")
            else:
                # This Placemark doesn't contain a polygon, skip it
                name_elem = placemark.find('kml:name', ns)
                name = name_elem.text if name_elem is not None else "Unknown"
                print(f"Skipped non-polygon Placemark: {name}")
        
        self.regions = regions
        self.region_names = region_names
        print(f"Successfully parsed {len(regions)} polygon regions from KML")
        return regions, region_names
    
    def assign_points_to_regions(self):
        """Assign each CSV data point to regions based on coordinates."""
        if self.df is None:
            self.load_csv_data()
        if not self.regions:
            self.parse_kml_regions()
            
        print("Assigning points to regions...")
        
        # Create a column for each region
        for i, region_name in enumerate(self.region_names):
            self.df[f'in_region_{i}'] = False
        
        # Check each point against each region
        total_points = len(self.df)
        for idx, row in self.df.iterrows():
            if idx % 5000 == 0:
                print(f"Processed {idx}/{total_points} points...")
                
            point = Point(row['longitude'], row['latitude'])
            
            for i, region in enumerate(self.regions):
                if region.contains(point):
                    self.df.loc[idx, f'in_region_{i}'] = True
        
        print("Point assignment complete!")
        return self.df
    
    def analyze_regions_by_year(self):
        """Analyze mangrove data for each region across years."""
        if self.df is None or not any(col.startswith('in_region_') for col in self.df.columns):
            self.assign_points_to_regions()
        
        print("Analyzing regions by year...")
        
        # Debug: Check total points assigned to each region
        for i, region_name in enumerate(self.region_names):
            region_col = f'in_region_{i}'
            total_points = self.df[self.df[region_col] == True].shape[0]
            print(f"Region {i} ({region_name}): {total_points} total points")
        
        # Calculate mean values for each spectral band (A00-A64) for each region and year
        results = {}
        
        for year in sorted(self.df['year'].unique()):
            year_data = self.df[self.df['year'] == year]
            results[year] = {}
            
            for i, region_name in enumerate(self.region_names):
                region_col = f'in_region_{i}'
                region_data = year_data[year_data[region_col] == True]
                
                if len(region_data) > 0:
                    # Calculate statistics for spectral bands
                    spectral_cols = [col for col in self.df.columns if col.startswith('A')]
                    region_stats = {
                        'point_count': len(region_data),
                        'mean_values': region_data[spectral_cols].mean().to_dict(),
                        'std_values': region_data[spectral_cols].std().to_dict()
                    }
                    results[year][region_name] = region_stats
                    print(f"  Year {year}, Region {region_name}: {len(region_data)} points")
                else:
                    results[year][region_name] = {
                        'point_count': 0,
                        'mean_values': {},
                        'std_values': {}
                    }
        
        self.analysis_results = results
        return results
    
    def create_comparison_visualizations(self):
        """Create visualizations comparing regions over years."""
        if not hasattr(self, 'analysis_results'):
            self.analyze_regions_by_year()
        
        print("Creating visualizations...")
        
        # Create a summary dataframe for easier plotting
        summary_data = []
        for year, year_data in self.analysis_results.items():
            for region_name, region_stats in year_data.items():
                if region_stats['point_count'] > 0:
                    # Use first few spectral bands as key indicators
                    key_bands = ['A00', 'A01', 'A02', 'A03', 'A04']
                    mean_spectral = np.mean([region_stats['mean_values'].get(band, 0) 
                                           for band in key_bands if band in region_stats['mean_values']])
                    
                    summary_data.append({
                        'year': year,
                        'region': region_name,
                        'point_count': region_stats['point_count'],
                        'mean_spectral_value': mean_spectral,
                        'vegetation_index': region_stats['mean_values'].get('A03', 0) - region_stats['mean_values'].get('A01', 0)
                    })
        
        summary_df = pd.DataFrame(summary_data)
        
        # Check if we have any data
        if len(summary_df) == 0:
            print("No data found in any regions. Check coordinate alignment.")
            return pd.DataFrame()
        
        print(f"Generated summary data for {len(summary_df)} region-year combinations")
        print(f"Regions with data: {summary_df['region'].nunique()}")
        print(f"Years with data: {sorted(summary_df['year'].unique())}")
        
        # Create visualizations
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Mangrove Region Analysis Over Time', fontsize=16)
        
        # 1. Point count over time by region
        ax1 = axes[0, 0]
        for region in summary_df['region'].unique()[:5]:  # Show top 5 regions
            region_data = summary_df[summary_df['region'] == region]
            ax1.plot(region_data['year'], region_data['point_count'], 
                    marker='o', label=region[:20])  # Truncate long names
        ax1.set_title('Data Point Count by Region')
        ax1.set_xlabel('Year')
        ax1.set_ylabel('Number of Data Points')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # 2. Mean spectral values over time
        ax2 = axes[0, 1]
        for region in summary_df['region'].unique()[:5]:
            region_data = summary_df[summary_df['region'] == region]
            ax2.plot(region_data['year'], region_data['mean_spectral_value'], 
                    marker='s', label=region[:20])
        ax2.set_title('Mean Spectral Values by Region')
        ax2.set_xlabel('Year')
        ax2.set_ylabel('Mean Spectral Value')
        ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        # 3. Vegetation index comparison
        ax3 = axes[1, 0]
        for region in summary_df['region'].unique()[:5]:
            region_data = summary_df[summary_df['region'] == region]
            ax3.plot(region_data['year'], region_data['vegetation_index'], 
                    marker='^', label=region[:20])
        ax3.set_title('Vegetation Index by Region')
        ax3.set_xlabel('Year')
        ax3.set_ylabel('Vegetation Index (A03-A01)')
        ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax3.grid(True, alpha=0.3)
        
        # 4. Region comparison heatmap
        ax4 = axes[1, 1]
        pivot_data = summary_df.pivot_table(values='mean_spectral_value', 
                                          index='region', columns='year', 
                                          aggfunc='mean')
        # Show only top 8 regions to avoid overcrowding
        pivot_data = pivot_data.head(8)
        sns.heatmap(pivot_data, annot=True, fmt='.3f', cmap='RdYlGn', 
                   ax=ax4, cbar_kws={'label': 'Mean Spectral Value'})
        ax4.set_title('Spectral Values Heatmap')
        ax4.set_xlabel('Year')
        ax4.set_ylabel('Region')
        
        plt.tight_layout()
        plt.savefig('/Users/alexandrumihai/Documents/mangroves/mangrove_comparison.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        return summary_df
    
    def generate_summary_report(self):
        """Generate a summary report of the analysis."""
        if not hasattr(self, 'analysis_results'):
            self.analyze_regions_by_year()
            
        print("\n" + "="*60)
        print("MANGROVE REGION ANALYSIS SUMMARY REPORT")
        print("="*60)
        
        print(f"\nData Overview:")
        print(f"- CSV records: {len(self.df):,}")
        print(f"- Years analyzed: {self.df['year'].min()} - {self.df['year'].max()}")
        print(f"- KML regions: {len(self.regions)}")
        
        print(f"\nRegion Details:")
        for i, region_name in enumerate(self.region_names):
            region_col = f'in_region_{i}'
            total_points = self.df[self.df[region_col] == True].shape[0]
            years_with_data = len([year for year in self.analysis_results.keys() 
                                 if self.analysis_results[year][region_name]['point_count'] > 0])
            print(f"- Region {i} ({region_name}): {total_points} total points across {years_with_data} years")
        
        # Find regions with most data
        region_totals = {}
        for i, region_name in enumerate(self.region_names):
            region_col = f'in_region_{i}'
            total_points = self.df[self.df[region_col] == True].shape[0]
            region_totals[region_name] = total_points
        
        top_regions = sorted(region_totals.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"\nTop 5 Regions by Data Points:")
        for i, (region, count) in enumerate(top_regions, 1):
            print(f"{i}. {region}: {count:,} points")
            
        # Debug: Check if any points were assigned to any region
        total_assigned = sum(region_totals.values())
        print(f"\nTotal points assigned to regions: {total_assigned:,}")
        if total_assigned == 0:
            print("WARNING: No points were assigned to any regions!")
            print("This might indicate coordinate system mismatch or polygon issues.")
            
            # Show coordinate ranges
            print(f"CSV coordinate ranges:")
            print(f"  Longitude: {self.df['longitude'].min():.6f} to {self.df['longitude'].max():.6f}")
            print(f"  Latitude: {self.df['latitude'].min():.6f} to {self.df['latitude'].max():.6f}")
            
            # Show region bounds
            print(f"KML region bounds:")
            for i, (region_name, region) in enumerate(zip(self.region_names, self.regions)):
                bounds = region.bounds  # (minx, miny, maxx, maxy)
                print(f"  {region_name}: lon {bounds[0]:.6f}-{bounds[2]:.6f}, lat {bounds[1]:.6f}-{bounds[3]:.6f}")
        
        print("\n" + "="*60)

def main():
    # Initialize the analyzer
    csv_path = "/Users/alexandrumihai/Documents/mangroves/kin_mangrove_all_pixels_all_years.csv"
    kml_path = "/Users/alexandrumihai/Documents/mangroves/マングローブ.kml"
    
    analyzer = MangroveAnalyzer(csv_path, kml_path)
    
    # Run the complete analysis
    try:
        # Load and process data
        analyzer.load_csv_data()
        analyzer.parse_kml_regions()
        analyzer.assign_points_to_regions()
        
        # Analyze and visualize
        analyzer.analyze_regions_by_year()
        summary_df = analyzer.create_comparison_visualizations()
        analyzer.generate_summary_report()
        
        # Save summary data
        summary_df.to_csv('/Users/alexandrumihai/Documents/mangroves/region_comparison_summary.csv', index=False)
        print(f"\nSummary data saved to: region_comparison_summary.csv")
        
        return analyzer, summary_df
        
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == "__main__":
    analyzer, summary = main()