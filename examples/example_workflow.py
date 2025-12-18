"""
Example workflow demonstrating how to use the mangrove analysis tools.

This script shows:
1. How to run basic regional analysis
2. How to perform temporal change detection
3. How to generate visualizations and reports
"""

import sys
import os

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mangrove_analysis import MangroveAnalyzer
from mangrove_temporal_analysis import MangroveTemporalAnalyzer

def example_regional_analysis():
    """Example: Basic regional comparison analysis."""
    print("="*80)
    print("EXAMPLE 1: Regional Comparison Analysis")
    print("="*80)

    # Configure paths (update these to your data)
    csv_path = "path/to/your/mangrove_data.csv"
    kml_path = "path/to/your/regions.kml"

    # Initialize analyzer
    analyzer = MangroveAnalyzer(csv_path, kml_path)

    # Run analysis pipeline
    print("\n1. Loading data...")
    analyzer.load_csv_data()

    print("\n2. Parsing KML regions...")
    analyzer.parse_kml_regions()

    print("\n3. Assigning points to regions...")
    analyzer.assign_points_to_regions()

    print("\n4. Analyzing regions by year...")
    analyzer.analyze_regions_by_year()

    print("\n5. Creating visualizations...")
    summary_df = analyzer.create_comparison_visualizations()

    print("\n6. Generating report...")
    analyzer.generate_summary_report()

    # Save summary data
    output_path = "outputs/region_comparison_summary.csv"
    summary_df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

    return analyzer, summary_df


def example_temporal_analysis():
    """Example: Temporal change detection analysis."""
    print("\n" + "="*80)
    print("EXAMPLE 2: Temporal Change Detection")
    print("="*80)

    # Configure paths (update these to your data)
    csv_path = "path/to/your/mangrove_data.csv"
    kml_path = "path/to/your/regions.kml"

    # Initialize temporal analyzer
    analyzer = MangroveTemporalAnalyzer(csv_path, kml_path)

    # Run temporal analysis pipeline
    print("\n1. Loading data...")
    analyzer.load_data()

    print("\n2. Identifying top 5 largest regions...")
    analyzer.parse_kml_and_get_top5()

    print("\n3. Assigning points to top regions...")
    analyzer.assign_points_to_top5()

    print("\n4. Calculating average feature vectors by year...")
    analyzer.calculate_average_vectors_by_year()

    print("\n5. Analyzing temporal changes...")
    analyzer.analyze_temporal_changes()

    print("\n6. Finding most dynamic points...")
    analyzer.find_most_dynamic_points()

    print("\n7. Creating satellite visualization...")
    analyzer.create_satellite_visualization()

    print("\n8. Generating comprehensive report...")
    analyzer.generate_comprehensive_report()

    print("\n9. Saving results...")
    analyzer.save_results()

    print("\nAnalysis complete!")
    print("\nGenerated files:")
    print("  - outputs/mangrove_temporal_analysis.png")
    print("  - outputs/mangrove_interactive_map.html")
    print("  - outputs/regional_temporal_analysis.csv")
    print("  - outputs/average_vectors_by_year.csv")
    print("  - outputs/most_dynamic_points.csv")

    return analyzer


def quick_start_guide():
    """Print a quick start guide."""
    print("\n" + "="*80)
    print("QUICK START GUIDE: Mangrove Analysis")
    print("="*80)

    print("\n📁 REQUIRED DATA:")
    print("\n1. CSV File with AlphaEarth embeddings:")
    print("   Format: latitude, longitude, year, A00, A01, ..., A64")
    print("   - 65 feature columns (A00-A64)")
    print("   - Geographic coordinates in WGS84")
    print("   - Year column for temporal analysis")

    print("\n2. KML File with region boundaries:")
    print("   - Export from Google Earth")
    print("   - Must contain Polygon geometries")
    print("   - Can include multiple regions")

    print("\n🚀 RUNNING THE ANALYSIS:")
    print("\n   Option 1 - Regional Comparison:")
    print("   $ python examples/example_workflow.py --regional")

    print("\n   Option 2 - Temporal Analysis:")
    print("   $ python examples/example_workflow.py --temporal")

    print("\n   Option 3 - Both:")
    print("   $ python examples/example_workflow.py --all")

    print("\n📊 OUTPUT FILES:")
    print("   - PNG visualizations in outputs/")
    print("   - Interactive HTML maps in outputs/")
    print("   - CSV reports in outputs/")

    print("\n💡 TIPS:")
    print("   - Update file paths in this script before running")
    print("   - Ensure CSV and KML use same coordinate system (WGS84)")
    print("   - Large datasets may take several minutes to process")
    print("   - Check coordinate ranges if no points are assigned to regions")

    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Mangrove Analysis Example Workflow")
    parser.add_argument("--regional", action="store_true",
                       help="Run regional comparison analysis")
    parser.add_argument("--temporal", action="store_true",
                       help="Run temporal change detection")
    parser.add_argument("--all", action="store_true",
                       help="Run all analyses")
    parser.add_argument("--guide", action="store_true",
                       help="Show quick start guide")

    args = parser.parse_args()

    # Show guide by default if no arguments
    if not any([args.regional, args.temporal, args.all, args.guide]):
        quick_start_guide()
        print("\n⚠️  UPDATE PATHS: Before running, edit this file to set your CSV and KML paths!")
        print("\nThen run with: python examples/example_workflow.py --all\n")
        sys.exit(0)

    if args.guide:
        quick_start_guide()
        sys.exit(0)

    # Run requested analyses
    if args.regional or args.all:
        try:
            analyzer, summary = example_regional_analysis()
            print("\n✅ Regional analysis completed successfully!")
        except Exception as e:
            print(f"\n❌ Regional analysis failed: {str(e)}")
            print("\nMake sure to update the file paths in this script!")

    if args.temporal or args.all:
        try:
            analyzer = example_temporal_analysis()
            print("\n✅ Temporal analysis completed successfully!")
        except Exception as e:
            print(f"\n❌ Temporal analysis failed: {str(e)}")
            print("\nMake sure to update the file paths in this script!")
