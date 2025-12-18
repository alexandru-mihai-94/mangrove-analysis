import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from shapely.geometry import Polygon, Point
import xml.etree.ElementTree as ET
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, dendrogram
import warnings
warnings.filterwarnings('ignore')

class MangroveFeatureAnalyzer:
    def __init__(self, csv_path: str, kml_path: str):
        """
        Initialize the analyzer for AI-generated feature vectors.
        
        Args:
            csv_path: Path to the CSV file with 64-component feature vectors
            kml_path: Path to the KML file with region definitions
        """
        self.csv_path = csv_path
        self.kml_path = kml_path
        self.df = None
        self.regions = []
        self.region_names = []
        self.region_areas = []
        
    def load_csv_data(self):
        """Load and preprocess the CSV data."""
        print("Loading CSV data with AI feature vectors...")
        self.df = pd.read_csv(self.csv_path)
        print(f"Loaded {len(self.df)} records from {self.df['year'].nunique()} years")
        print(f"Year range: {self.df['year'].min()} - {self.df['year'].max()}")
        
        # Identify feature vector columns (A00-A63)
        self.feature_cols = [col for col in self.df.columns if col.startswith('A')]
        print(f"Found {len(self.feature_cols)} feature vector components")
        return self.df
    
    def parse_kml_regions(self):
        """Parse KML file and calculate polygon areas."""
        print("Parsing KML regions and calculating areas...")
        tree = ET.parse(self.kml_path)
        root = tree.getroot()
        
        # KML namespace
        ns = {'kml': 'http://www.opengis.net/kml/2.2'}
        
        regions = []
        region_names = []
        region_areas = []
        
        for placemark in root.findall('.//kml:Placemark', ns):
            polygon_elem = placemark.find('.//kml:Polygon', ns)
            
            if polygon_elem is not None:
                name_elem = placemark.find('kml:name', ns)
                region_name = f"Region_{len(regions)+1}"
                
                # Get coordinates
                coords_elem = polygon_elem.find('.//kml:outerBoundaryIs//kml:coordinates', ns)
                if coords_elem is None:
                    coords_elem = polygon_elem.find('.//kml:coordinates', ns)
                
                if coords_elem is not None:
                    coords_text = coords_elem.text.strip()
                    if coords_text:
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
                        
                        if len(coords) >= 3:
                            if coords[0] != coords[-1]:
                                coords.append(coords[0])
                            
                            try:
                                polygon = Polygon(coords)
                                if polygon.is_valid and not polygon.is_empty:
                                    area = polygon.area  # Calculate area in coordinate units
                                    regions.append(polygon)
                                    region_names.append(region_name)
                                    region_areas.append(area)
                                    print(f"Added {region_name}: area = {area:.8f}")
                            except Exception as e:
                                print(f"Error creating polygon: {e}")
        
        self.regions = regions
        self.region_names = region_names
        self.region_areas = region_areas
        
        # Sort by area and get top 6 largest regions
        area_sorted = sorted(zip(region_areas, regions, region_names), reverse=True)
        top_6_areas, top_6_regions, top_6_names = zip(*area_sorted[:6])
        
        self.top_6_regions = list(top_6_regions)
        self.top_6_names = list(top_6_names)
        self.top_6_areas = list(top_6_areas)
        
        print(f"\nTop 6 largest regions by area:")
        for i, (name, area) in enumerate(zip(self.top_6_names, self.top_6_areas)):
            print(f"{i+1}. {name}: {area:.8f}")
        
        return self.top_6_regions, self.top_6_names
    
    def assign_points_to_top_regions(self):
        """Assign points only to the top 6 largest regions."""
        if self.df is None:
            self.load_csv_data()
        if not self.top_6_regions:
            self.parse_kml_regions()
            
        print("Assigning points to top 6 largest regions...")
        
        # Create columns for top 6 regions only
        for i, region_name in enumerate(self.top_6_names):
            self.df[f'in_top_region_{i}'] = False
        
        total_points = len(self.df)
        for idx, row in self.df.iterrows():
            if idx % 5000 == 0:
                print(f"Processed {idx}/{total_points} points...")
                
            point = Point(row['longitude'], row['latitude'])
            
            for i, region in enumerate(self.top_6_regions):
                if region.contains(point):
                    self.df.loc[idx, f'in_top_region_{i}'] = True
        
        # Report assignment results
        print("\nPoint assignment results for top 6 regions:")
        for i, region_name in enumerate(self.top_6_names):
            count = self.df[f'in_top_region_{i}'].sum()
            print(f"{region_name}: {count} points")
        
        return self.df
    
    def analyze_feature_vectors(self):
        """Analyze AI feature vector differences within and between regions."""
        if not any(col.startswith('in_top_region_') for col in self.df.columns):
            self.assign_points_to_top_regions()
        
        print("Analyzing feature vector patterns...")
        
        results = {}
        region_feature_data = {}
        
        for year in sorted(self.df['year'].unique()):
            year_data = self.df[self.df['year'] == year]
            results[year] = {}
            
            for i, region_name in enumerate(self.top_6_names):
                region_col = f'in_top_region_{i}'
                region_data = year_data[year_data[region_col] == True]
                
                if len(region_data) > 0:
                    # Extract feature vectors for this region-year
                    features = region_data[self.feature_cols].values
                    
                    # Calculate statistics
                    mean_features = np.mean(features, axis=0)
                    std_features = np.std(features, axis=0)
                    
                    # Calculate feature vector diversity (intra-region variation)
                    if len(features) > 1:
                        pairwise_distances = pdist(features, metric='euclidean')
                        mean_intra_distance = np.mean(pairwise_distances)
                        std_intra_distance = np.std(pairwise_distances)
                    else:
                        mean_intra_distance = 0
                        std_intra_distance = 0
                    
                    results[year][region_name] = {
                        'point_count': len(region_data),
                        'mean_features': mean_features,
                        'std_features': std_features,
                        'feature_diversity': mean_intra_distance,
                        'diversity_std': std_intra_distance,
                        'feature_magnitude': np.linalg.norm(mean_features)
                    }
                    
                    # Store for inter-region analysis
                    key = f"{year}_{region_name}"
                    region_feature_data[key] = mean_features
        
        self.analysis_results = results
        self.region_feature_data = region_feature_data
        return results
    
    def calculate_inter_region_distances(self):
        """Calculate distances between regions based on feature vectors."""
        if not hasattr(self, 'region_feature_data'):
            self.analyze_feature_vectors()
        
        print("Calculating inter-region feature distances...")
        
        # Create a matrix of mean feature vectors by region and year
        region_year_combinations = []
        feature_matrix = []
        
        for key, features in self.region_feature_data.items():
            region_year_combinations.append(key)
            feature_matrix.append(features)
        
        feature_matrix = np.array(feature_matrix)
        
        # Calculate pairwise distances
        distance_matrix = squareform(pdist(feature_matrix, metric='euclidean'))
        
        # Create DataFrame for easier analysis
        distance_df = pd.DataFrame(
            distance_matrix,
            index=region_year_combinations,
            columns=region_year_combinations
        )
        
        self.distance_matrix = distance_df
        return distance_df
    
    def create_feature_visualizations(self):
        """Create comprehensive visualizations for feature vector analysis."""
        if not hasattr(self, 'analysis_results'):
            self.analyze_feature_vectors()
            self.calculate_inter_region_distances()
        
        print("Creating feature vector visualizations...")
        
        # Create figure with multiple subplots
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Feature diversity over time
        ax1 = plt.subplot(3, 3, 1)
        for i, region_name in enumerate(self.top_6_names):
            diversity_data = []
            years = []
            for year in sorted(self.analysis_results.keys()):
                if region_name in self.analysis_results[year]:
                    diversity_data.append(self.analysis_results[year][region_name]['feature_diversity'])
                    years.append(year)
            if diversity_data:
                plt.plot(years, diversity_data, marker='o', label=region_name)
        plt.title('Feature Vector Diversity Over Time')
        plt.xlabel('Year')
        plt.ylabel('Mean Intra-Region Distance')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        # 2. Feature magnitude over time
        ax2 = plt.subplot(3, 3, 2)
        for i, region_name in enumerate(self.top_6_names):
            magnitude_data = []
            years = []
            for year in sorted(self.analysis_results.keys()):
                if region_name in self.analysis_results[year]:
                    magnitude_data.append(self.analysis_results[year][region_name]['feature_magnitude'])
                    years.append(year)
            if magnitude_data:
                plt.plot(years, magnitude_data, marker='s', label=region_name)
        plt.title('Feature Vector Magnitude Over Time')
        plt.xlabel('Year')
        plt.ylabel('Feature Vector Norm')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        # 3. PCA of mean feature vectors
        ax3 = plt.subplot(3, 3, 3)
        if len(self.region_feature_data) > 1:
            features_for_pca = np.array(list(self.region_feature_data.values()))
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(features_for_pca)
            
            colors = plt.cm.Set3(np.linspace(0, 1, len(self.top_6_names)))
            region_color_map = {name: color for name, color in zip(self.top_6_names, colors)}
            
            for i, key in enumerate(self.region_feature_data.keys()):
                year, region = key.split('_', 1)
                plt.scatter(pca_result[i, 0], pca_result[i, 1], 
                           c=[region_color_map[region]], s=60, alpha=0.7, label=region if i < 6 else "")
            
            plt.title(f'PCA of Feature Vectors\n(Explained Variance: {pca.explained_variance_ratio_.sum():.3f})')
            plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})')
            plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})')
            handles, labels = plt.gca().get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            plt.legend(by_label.values(), by_label.keys(), bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 4. Hierarchical clustering of regions
        ax4 = plt.subplot(3, 3, 4)
        if len(self.region_feature_data) > 2:
            features_for_cluster = np.array(list(self.region_feature_data.values()))
            linkage_matrix = linkage(features_for_cluster, method='ward')
            dendrogram(linkage_matrix, labels=list(self.region_feature_data.keys()), 
                      orientation='right', leaf_font_size=8)
            plt.title('Hierarchical Clustering of Region-Year Combinations')
        
        # 5. Inter-region distance heatmap
        ax5 = plt.subplot(3, 3, 5)
        if hasattr(self, 'distance_matrix') and len(self.distance_matrix) > 1:
            # Create a simplified version showing only recent year
            recent_year = str(max(self.df['year']))
            recent_keys = [k for k in self.distance_matrix.index if k.startswith(recent_year)]
            if len(recent_keys) > 1:
                recent_matrix = self.distance_matrix.loc[recent_keys, recent_keys]
                sns.heatmap(recent_matrix, annot=True, fmt='.2f', cmap='viridis', ax=ax5)
                plt.title(f'Inter-Region Distances ({recent_year})')
                plt.xticks(rotation=45)
                plt.yticks(rotation=0)
        
        # 6. Feature component importance (first 20 components)
        ax6 = plt.subplot(3, 3, 6)
        if len(self.region_feature_data) > 0:
            # Calculate mean absolute values across all regions and years
            all_features = np.array(list(self.region_feature_data.values()))
            mean_abs_features = np.mean(np.abs(all_features), axis=0)
            top_20_indices = np.argsort(mean_abs_features)[-20:]
            
            plt.bar(range(20), mean_abs_features[top_20_indices])
            plt.title('Top 20 Most Important Feature Components')
            plt.xlabel('Feature Component (ranked)')
            plt.ylabel('Mean Absolute Value')
            plt.xticks(range(20), [f'A{idx:02d}' for idx in top_20_indices], rotation=45)
        
        # 7. Temporal stability analysis
        ax7 = plt.subplot(3, 3, 7)
        stability_data = []
        region_labels = []
        for region_name in self.top_6_names:
            region_features_over_time = []
            for year in sorted(self.analysis_results.keys()):
                if region_name in self.analysis_results[year]:
                    region_features_over_time.append(self.analysis_results[year][region_name]['mean_features'])
            
            if len(region_features_over_time) > 1:
                # Calculate temporal stability as inverse of temporal variation
                temporal_distances = []
                for i in range(len(region_features_over_time)-1):
                    dist = np.linalg.norm(region_features_over_time[i+1] - region_features_over_time[i])
                    temporal_distances.append(dist)
                stability = 1.0 / (1.0 + np.mean(temporal_distances))  # Higher = more stable
                stability_data.append(stability)
                region_labels.append(region_name)
        
        if stability_data:
            plt.bar(range(len(stability_data)), stability_data)
            plt.title('Temporal Stability of Regions')
            plt.xlabel('Region')
            plt.ylabel('Stability Score')
            plt.xticks(range(len(region_labels)), region_labels, rotation=45)
        
        # 8. Point count comparison
        ax8 = plt.subplot(3, 3, 8)
        point_counts = []
        for i, region_name in enumerate(self.top_6_names):
            count = self.df[f'in_top_region_{i}'].sum()
            point_counts.append(count)
        
        plt.bar(range(len(self.top_6_names)), point_counts, 
               color=plt.cm.Set3(np.linspace(0, 1, len(self.top_6_names))))
        plt.title('Data Points per Region')
        plt.xlabel('Region')
        plt.ylabel('Number of Points')
        plt.xticks(range(len(self.top_6_names)), self.top_6_names, rotation=45)
        
        # 9. Region areas
        ax9 = plt.subplot(3, 3, 9)
        plt.bar(range(len(self.top_6_names)), self.top_6_areas,
               color=plt.cm.Set2(np.linspace(0, 1, len(self.top_6_names))))
        plt.title('Region Areas')
        plt.xlabel('Region')
        plt.ylabel('Area (coordinate units)')
        plt.xticks(range(len(self.top_6_names)), self.top_6_names, rotation=45)
        
        plt.tight_layout()
        plt.savefig('/Users/alexandrumihai/Documents/mangroves/mangrove_feature_analysis.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_feature_report(self):
        """Generate comprehensive report on feature vector analysis."""
        if not hasattr(self, 'analysis_results'):
            self.analyze_feature_vectors()
        
        print("\n" + "="*70)
        print("MANGROVE AI FEATURE VECTOR ANALYSIS REPORT")
        print("="*70)
        
        print(f"\nData Overview:")
        print(f"- Total records: {len(self.df):,}")
        print(f"- Years analyzed: {self.df['year'].min()} - {self.df['year'].max()}")
        print(f"- Feature vector dimensions: {len(self.feature_cols)}")
        print(f"- Regions analyzed: Top 6 largest by area")
        
        print(f"\nTop 6 Regions by Area:")
        for i, (name, area) in enumerate(zip(self.top_6_names, self.top_6_areas)):
            points = self.df[f'in_top_region_{i}'].sum()
            print(f"{i+1}. {name}: Area={area:.8f}, Points={points}")
        
        print(f"\nFeature Vector Analysis Summary:")
        for i, region_name in enumerate(self.top_6_names):
            if self.df[f'in_top_region_{i}'].sum() > 0:
                print(f"\n{region_name}:")
                
                # Calculate overall statistics across years
                diversities = []
                magnitudes = []
                point_counts = []
                
                for year in self.analysis_results.keys():
                    if region_name in self.analysis_results[year]:
                        stats = self.analysis_results[year][region_name]
                        diversities.append(stats['feature_diversity'])
                        magnitudes.append(stats['feature_magnitude'])
                        point_counts.append(stats['point_count'])
                
                if diversities:
                    print(f"  - Mean feature diversity: {np.mean(diversities):.4f} ± {np.std(diversities):.4f}")
                    print(f"  - Mean feature magnitude: {np.mean(magnitudes):.4f} ± {np.std(magnitudes):.4f}")
                    print(f"  - Avg points per year: {np.mean(point_counts):.1f}")
        
        print("\n" + "="*70)

def main():
    # Initialize the analyzer
    csv_path = "/Users/alexandrumihai/Documents/mangroves/kin_mangrove_all_pixels_all_years.csv"
    kml_path = "/Users/alexandrumihai/Documents/mangroves/マングローブ.kml"
    
    analyzer = MangroveFeatureAnalyzer(csv_path, kml_path)
    
    try:
        # Load and process data
        analyzer.load_csv_data()
        analyzer.parse_kml_regions()
        analyzer.assign_points_to_top_regions()
        
        # Analyze feature vectors
        analyzer.analyze_feature_vectors()
        analyzer.calculate_inter_region_distances()
        
        # Create visualizations and report
        analyzer.create_feature_visualizations()
        analyzer.generate_feature_report()
        
        # Save detailed results
        results_summary = []
        for year in analyzer.analysis_results.keys():
            for region_name in analyzer.analysis_results[year].keys():
                stats = analyzer.analysis_results[year][region_name]
                results_summary.append({
                    'year': year,
                    'region': region_name,
                    'point_count': stats['point_count'],
                    'feature_diversity': stats['feature_diversity'],
                    'feature_magnitude': stats['feature_magnitude'],
                    'diversity_std': stats['diversity_std']
                })
        
        results_df = pd.DataFrame(results_summary)
        results_df.to_csv('/Users/alexandrumihai/Documents/mangroves/feature_vector_analysis.csv', index=False)
        print(f"\nDetailed results saved to: feature_vector_analysis.csv")
        
        return analyzer
        
    except Exception as e:
        print(f"Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    analyzer = main()