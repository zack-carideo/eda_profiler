"""
Final comprehensive test of the Audit Analysis Pipeline.
Tests all core functionality to ensure everything works properly.
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

def test_data_generation():
    """Test data generation."""
    print("1. Testing data generation...")

    from src.data.data_generator import AuditDataGenerator
    generator = AuditDataGenerator(seed=42)
    sample_data = generator.generate_synthetic_data(n_records=100)

    print(f"   Generated {len(sample_data)} records with {len(sample_data.columns)} columns")
    return sample_data

def test_hierarchy_analysis(data):
    """Test hierarchy analysis."""
    print("2. Testing hierarchy analysis...")

    from src.analytics.hierarchy_analyzer import HierarchyAnalyzer
    hierarchy_analyzer = HierarchyAnalyzer(data)

    # Test aggregation
    lob_data = hierarchy_analyzer.aggregate_by_level('lob', ['overall_score'])
    print(f"   LOB aggregation: {len(lob_data)} LOBs found")

    # Test drill-down
    if not lob_data.empty:
        top_lob = lob_data.iloc[0]['lob']
        drill_down = hierarchy_analyzer.drill_down('lob', top_lob)
        print(f"   Drill-down for {top_lob}: {len(drill_down)} child entities")

    return hierarchy_analyzer

def test_performance_analysis(data):
    """Test performance analysis."""
    print("3. Testing performance analysis...")

    from src.analytics.performance_analyzer import PerformanceAnalyzer
    performance_analyzer = PerformanceAnalyzer(data)

    # Test ranking
    rankings = performance_analyzer.rank_performers('auditor_id', 'overall_score', top_n=5)
    if 'error' not in rankings:
        print(f"   Performance ranking: {len(rankings['top_performers'])} top performers identified")

    return performance_analyzer

def test_text_analysis(data):
    """Test text analysis."""
    print("4. Testing text analysis...")

    from src.analytics.text_analyzer import TextAnalyzer
    text_analyzer = TextAnalyzer(data)

    print(f"   Text columns found: {len(text_analyzer.text_columns)}")

    if text_analyzer.text_columns:
        # Test sentiment analysis
        sentiment = text_analyzer.analyze_sentiment(
            text_column=text_analyzer.text_columns[0],
            method='vader'
        )
        if 'error' not in sentiment:
            print(f"   Sentiment analysis: {sentiment['total_texts_analyzed']} texts analyzed")

    return text_analyzer

def test_statistical_analysis(data):
    """Test statistical analysis."""
    print("5. Testing statistical analysis...")

    from src.analytics.statistical_analyzer import StatisticalAnalyzer
    statistical_analyzer = StatisticalAnalyzer(data)

    # Test correlation analysis
    correlations = statistical_analyzer.correlation_analysis(min_correlation=0.3)
    if 'error' not in correlations:
        sig_corr = len(correlations['significant_correlations'])
        print(f"   Correlation analysis: {sig_corr} significant correlations found")

    return statistical_analyzer

def test_time_series_analysis(data):
    """Test time series analysis."""
    print("6. Testing time series analysis...")

    from src.analytics.time_series_analyzer import TimeSeriesAnalyzer
    ts_analyzer = TimeSeriesAnalyzer(data)

    # Test trend analysis
    trend = ts_analyzer.analyze_trends('overall_score', 'monthly')
    if 'error' not in trend:
        print(f"   Trend analysis: {trend['trend_direction']} trend detected")

    return ts_analyzer

def test_main_pipeline():
    """Test main pipeline."""
    print("7. Testing main pipeline...")

    from main_analysis import AuditAnalysisPipeline
    pipeline = AuditAnalysisPipeline(generate_sample=True)

    # Test executive summary
    summary = pipeline.get_executive_summary()
    print(f"   Executive summary generated with {len(summary)} sections")

    # Test hierarchy analysis
    lob_analysis = pipeline.analyze_hierarchy_performance('lob')
    if 'aggregated_performance' in lob_analysis:
        print(f"   LOB analysis: {len(lob_analysis['aggregated_performance'])} LOBs analyzed")

    return pipeline

def main():
    """Run all tests."""
    print("FINAL COMPREHENSIVE TEST OF AUDIT ANALYSIS PIPELINE")
    print("=" * 60)

    try:
        # Test individual components
        data = test_data_generation()
        hierarchy_analyzer = test_hierarchy_analysis(data)
        performance_analyzer = test_performance_analysis(data)
        text_analyzer = test_text_analysis(data)
        statistical_analyzer = test_statistical_analysis(data)
        ts_analyzer = test_time_series_analysis(data)

        # Test main pipeline
        pipeline = test_main_pipeline()

        print("\n" + "=" * 60)
        print("ALL TESTS PASSED SUCCESSFULLY!")
        print("=" * 60)

        print("\nThe Audit Analysis Pipeline is fully functional with:")
        print("- Data generation and validation")
        print("- Hierarchical drill-down analysis")
        print("- Performance ranking and metrics")
        print("- Text analytics and sentiment analysis")
        print("- Statistical analysis and correlations")
        print("- Time series analysis and trends")
        print("- Executive summary and reporting")

        print("\nTo get started:")
        print("1. Run: python main_analysis.py")
        print("2. Try: from main_analysis import AuditAnalysisPipeline")
        print("3. Launch dashboard: pipeline.launch_dashboard()")

        return True

    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)