"""
Comprehensive example demonstrating all features of the Audit Analysis Pipeline.
This script showcases every major capability with practical examples.
"""

import sys
import os
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from main_analysis import AuditAnalysisPipeline
import pandas as pd
import json


def demonstrate_hierarchy_drilldown():
    """Demonstrate hierarchical drill-down capabilities."""
    print("\n" + "="*50)
    print("HIERARCHICAL DRILL-DOWN DEMONSTRATION")
    print("="*50)

    # Initialize pipeline
    pipeline = AuditAnalysisPipeline()

    # Start at LOB level
    print("\n1. LOB-level Performance Overview")
    lob_performance = pipeline.analyze_hierarchy_performance(level='lob', metric='overall_score')

    if 'aggregated_performance' in lob_performance:
        print("   Top 3 LOBs by Performance:")
        for i, lob_data in enumerate(lob_performance['aggregated_performance'][:3], 1):
            lob_name = lob_data.get('lob', 'Unknown')
            score = lob_data.get('overall_score', 0)
            count = lob_data.get('engagement_count', 0)
            print(f"   {i}. {lob_name}: {score:.2f} (n={count})")

        # Drill down into top LOB
        top_lob = lob_performance['aggregated_performance'][0]
        top_lob_name = top_lob.get('lob', 'Unknown')

        print(f"\n2. Drilling down into top LOB: {top_lob_name}")
        drill_down = pipeline.drill_down_analysis(
            parent_level='lob',
            parent_id=top_lob_name,
            target_metric='overall_score'
        )

        if 'child_performance' in drill_down:
            print(f"   Regions/Offices in {top_lob_name}:")
            for i, child in enumerate(drill_down['child_performance'][:5], 1):
                child_id = child.get('entity_id', 'Unknown')
                child_score = child.get('overall_score_mean', 0)
                print(f"   {i}. {child_id}: {child_score:.2f}")

    return pipeline


def demonstrate_time_series_analysis(pipeline):
    """Demonstrate time-series analysis capabilities."""
    print("\n" + "="*50)
    print("TIME SERIES ANALYSIS DEMONSTRATION")
    print("="*50)

    # Analyze temporal trends
    temporal_results = pipeline.analyze_temporal_trends(
        metric='overall_score',
        periods=['monthly', 'quarterly']
    )

    for period in ['monthly', 'quarterly']:
        if period in temporal_results:
            trend_info = temporal_results[period].get('trend_analysis', {})
            print(f"\n{period.title()} Trend Analysis:")
            print(f"   Direction: {trend_info.get('trend_direction', 'Unknown')}")
            print(f"   Total Change: {trend_info.get('total_change_percent', 0):.2f}%")
            print(f"   Statistically Significant: {trend_info.get('is_significant', False)}")

            # Seasonality analysis
            seasonality = temporal_results[period].get('seasonality_analysis', {})
            if 'is_seasonal' in seasonality:
                print(f"   Seasonal Pattern: {seasonality.get('is_seasonal', False)}")
                if seasonality.get('peak_season'):
                    print(f"   Peak Season: {seasonality['peak_season']}")

    # Categorical distribution over time
    if 'feedback_distribution_trends' in temporal_results:
        feedback_trends = temporal_results['feedback_distribution_trends']
        if 'category_trends' in feedback_trends:
            print(f"\nFeedback Type Trends:")
            for category, trend_data in feedback_trends['category_trends'].items():
                direction = trend_data.get('trend_direction', 'stable')
                print(f"   {category}: {direction}")


def demonstrate_performance_analysis(pipeline):
    """Demonstrate performance identification and ranking."""
    print("\n" + "="*50)
    print("PERFORMANCE ANALYSIS DEMONSTRATION")
    print("="*50)

    # Auditor-level performance ranking
    print("\n1. Top Auditor Performance Rankings")
    auditor_rankings = pipeline.performance_analyzer.rank_performers(
        hierarchy_level='auditor_id',
        metric='overall_score',
        ranking_method='mean',
        top_n=5
    )

    if 'top_performers' in auditor_rankings:
        print("   Top 5 Auditors:")
        for i, auditor in enumerate(auditor_rankings['top_performers'], 1):
            auditor_id = auditor.get('auditor_id', 'Unknown')
            score = auditor.get('ranking_score', 0)
            count = auditor.get('engagement_count', 0)
            print(f"   {i}. {auditor_id}: {score:.2f} (n={count})")

    # Consistency analysis
    print("\n2. Performance Consistency Analysis")
    consistency = pipeline.performance_analyzer.analyze_consistency(
        hierarchy_level='auditor_id',
        metric='overall_score'
    )

    if 'most_consistent' in consistency:
        print("   Most Consistent Auditors:")
        for i, auditor in enumerate(consistency['most_consistent'][:3], 1):
            auditor_id = auditor.get('auditor_id', 'Unknown')
            cv = auditor.get('cv', 0)
            print(f"   {i}. {auditor_id}: CV = {cv:.2f}%")

    # Improvement tracking
    print("\n3. Performance Improvement Tracking")
    improvement = pipeline.performance_analyzer.track_improvement(
        hierarchy_level='auditor_id',
        metric='overall_score',
        period='quarterly'
    )

    if 'top_improvers' in improvement:
        print("   Top Improvers:")
        for i, auditor in enumerate(improvement['top_improvers'][:3], 1):
            auditor_id = auditor.get('auditor_id', 'Unknown')
            improvement_pct = auditor.get('total_improvement_percent', 0)
            print(f"   {i}. {auditor_id}: +{improvement_pct:.2f}% improvement")


def demonstrate_text_analytics(pipeline):
    """Demonstrate text analytics capabilities."""
    print("\n" + "="*50)
    print("TEXT ANALYTICS DEMONSTRATION")
    print("="*50)

    text_results = pipeline.analyze_text_insights()

    if 'feedback_comments' in text_results:
        feedback_analysis = text_results['feedback_comments']

        # Sentiment analysis
        if 'sentiment_analysis' in feedback_analysis:
            sentiment = feedback_analysis['sentiment_analysis']
            print("\n1. Sentiment Analysis Results:")

            if 'overall_stats' in sentiment:
                vader_stats = sentiment['overall_stats'].get('vader', {})
                print("   Overall Sentiment Distribution (VADER):")
                for sentiment_type, count in vader_stats.get('sentiment_distribution', {}).items():
                    print(f"   - {sentiment_type.title()}: {count}")

                mean_sentiment = vader_stats.get('mean_compound', 0)
                print(f"   Average Sentiment Score: {mean_sentiment:.3f}")

        # Key phrases
        if 'key_phrases' in feedback_analysis:
            key_phrases = feedback_analysis['key_phrases']
            print("\n2. Top Key Phrases:")
            for i, phrase_data in enumerate(key_phrases['key_phrases'][:5], 1):
                phrase = phrase_data.get('phrase', '')
                score = phrase_data.get('tfidf_score', 0)
                freq = phrase_data.get('frequency', 0)
                print(f"   {i}. '{phrase}' (TF-IDF: {score:.3f}, freq: {freq})")

        # Text clustering
        if 'text_clusters' in feedback_analysis:
            clusters = feedback_analysis['text_clusters']
            print(f"\n3. Text Clustering Results:")
            print(f"   Total clusters identified: {clusters['stats']['n_clusters']}")

            for cluster_name, cluster_data in clusters['clusters'].items():
                size = cluster_data.get('size', 0)
                percentage = cluster_data.get('percentage', 0)
                top_terms = cluster_data.get('top_terms', [])[:3]
                print(f"   {cluster_name}: {size} texts ({percentage:.1f}%) - Terms: {', '.join(top_terms)}")

    # Text similarity demonstration
    if pipeline.text_analyzer.text_columns:
        print("\n4. Text Similarity Analysis")
        # Get a sample text
        sample_text = pipeline.data[pipeline.text_analyzer.text_columns[0]].dropna().iloc[0]
        print(f"   Sample text: '{sample_text[:100]}...'")

        similarity_results = pipeline.text_analyzer.find_similar_texts(
            target_text=sample_text,
            text_column=pipeline.text_analyzer.text_columns[0],
            top_n=3,
            min_similarity=0.1
        )

        if 'top_similar_texts' in similarity_results:
            print("   Most similar texts:")
            for i, result in enumerate(similarity_results['top_similar_texts'], 1):
                score = result.get('similarity_score', 0)
                text_preview = result.get('text', '')[:80]
                print(f"   {i}. Similarity: {score:.3f} - '{text_preview}...'")


def demonstrate_statistical_analysis(pipeline):
    """Demonstrate statistical analysis capabilities."""
    print("\n" + "="*50)
    print("STATISTICAL ANALYSIS DEMONSTRATION")
    print("="*50)

    # Correlation analysis
    print("\n1. Correlation Analysis")
    correlation_results = pipeline.statistical_analyzer.correlation_analysis(
        method='pearson',
        min_correlation=0.3
    )

    if 'significant_correlations' in correlation_results:
        print("   Significant Correlations:")
        for i, corr in enumerate(correlation_results['significant_correlations'][:5], 1):
            var1 = corr.get('variable1', '')
            var2 = corr.get('variable2', '')
            corr_val = corr.get('correlation', 0)
            strength = corr.get('strength', '')
            print(f"   {i}. {var1} <-> {var2}: {corr_val:.3f} ({strength})")

    # Hypothesis testing
    print("\n2. Hypothesis Testing")
    if 'aic_feedback' in pipeline.data.columns and 'overall_score' in pipeline.data.columns:
        # Test if feedback type affects scores
        hypothesis_result = pipeline.statistical_analyzer.hypothesis_testing(
            test_type='anova',
            variable1='overall_score',
            grouping_variable='aic_feedback'
        )

        if 'error' not in hypothesis_result:
            f_stat = hypothesis_result.get('f_statistic', 0)
            p_value = hypothesis_result.get('p_value', 1)
            is_significant = hypothesis_result.get('is_significant', False)

            print(f"   ANOVA: Feedback Type vs Overall Score")
            print(f"   F-statistic: {f_stat:.3f}, p-value: {p_value:.3f}")
            print(f"   Significant difference: {is_significant}")

    # Distribution analysis
    print("\n3. Distribution Analysis")
    if 'overall_score' in pipeline.data.columns:
        distribution = pipeline.statistical_analyzer.distribution_analysis('overall_score')

        if 'descriptive_statistics' in distribution:
            stats = distribution['descriptive_statistics']
            print("   Overall Score Distribution:")
            print(f"   Mean: {stats.get('mean', 0):.2f}, Median: {stats.get('median', 0):.2f}")
            print(f"   Std Dev: {stats.get('std', 0):.2f}, Skewness: {stats.get('skewness', 0):.3f}")

            # Normality test results
            if 'normality_test' in distribution:
                norm_test = distribution['normality_test']
                if 'is_normal' in norm_test:
                    is_normal = norm_test['is_normal']
                    p_val = norm_test.get('p_value', 1)
                    print(f"   Normal distribution: {is_normal} (p = {p_val:.3f})")


def demonstrate_comparative_analysis(pipeline):
    """Demonstrate comparative analysis capabilities."""
    print("\n" + "="*50)
    print("COMPARATIVE ANALYSIS DEMONSTRATION")
    print("="*50)

    # Get top LOBs for comparison
    lob_data = pipeline.hierarchy_analyzer.aggregate_by_level('lob', ['overall_score'])

    if not lob_data.empty and len(lob_data) >= 2:
        # Get top 3 LOBs
        top_lobs = lob_data.nlargest(3, 'overall_score')['lob'].tolist()

        print(f"Comparing top 3 LOBs: {', '.join(top_lobs)}")

        comparison_results = pipeline.comparative_analysis(
            entity_ids=top_lobs,
            level='lob',
            metrics=['overall_score', 'audit_rating']
        )

        if 'performance_comparison' in comparison_results:
            print("\nPerformance Comparison:")
            for i, lob_data in enumerate(comparison_results['performance_comparison'], 1):
                entity_id = lob_data.get('entity_id', 'Unknown')
                overall_mean = lob_data.get('overall_score_mean', 0)
                audit_mean = lob_data.get('audit_rating_mean', 0)
                print(f"   {i}. {entity_id}: Overall={overall_mean:.2f}, Audit={audit_mean:.2f}")

        # Statistical test results
        for key, value in comparison_results.items():
            if 'statistical_test' in key:
                metric = key.split('_')[0]
                test_type = value.get('test', 'unknown')
                is_sig = value.get('is_significant', False)
                p_val = value.get('p_value', 1)
                print(f"\n{metric.title()} Statistical Test ({test_type}): {'Significant' if is_sig else 'Not significant'} (p = {p_val:.3f})")


def create_executive_dashboard_demo(pipeline):
    """Create a demo showcasing executive dashboard features."""
    print("\n" + "="*50)
    print("EXECUTIVE DASHBOARD DEMO")
    print("="*50)

    # Generate executive summary
    exec_summary = pipeline.get_executive_summary()

    print("\nExecutive Summary:")
    print(f"   Total Engagements: {exec_summary['data_overview']['total_engagements']}")
    print(f"   Date Range: {exec_summary['data_overview']['date_range']['start']} to {exec_summary['data_overview']['date_range']['end']}")
    print(f"   Unique LOBs: {exec_summary['data_overview']['unique_lobs']}")
    print(f"   Unique Auditors: {exec_summary['data_overview']['unique_auditors']}")

    if 'performance_overview' in exec_summary:
        perf = exec_summary['performance_overview']
        print(f"   Average Performance Score: {perf['mean_overall_score']:.2f} ± {perf['std_overall_score']:.2f}")

    if 'trend_overview' in exec_summary:
        trend = exec_summary['trend_overview']
        print(f"   Overall Trend: {trend['trend_direction']} ({trend['total_change_percent']:.2f}% change)")

    # Top performers across levels
    if 'top_performers' in exec_summary:
        print("\nTop Performers by Level:")
        for level, performers in exec_summary['top_performers'].items():
            if performers:
                top_performer = performers[0]
                entity_id = top_performer.get(level, 'Unknown')
                score = top_performer.get('ranking_score', 0)
                print(f"   {level.title()}: {entity_id} ({score:.2f})")

    # Text overview
    if 'text_overview' in exec_summary:
        text_info = exec_summary['text_overview']
        print(f"\nText Analysis Overview:")
        print(f"   Average Sentiment: {text_info['mean_sentiment']:.3f}")
        sentiment_dist = text_info['sentiment_distribution']
        for sentiment, count in sentiment_dist.items():
            print(f"   {sentiment.title()}: {count}")


def main():
    """Run comprehensive demonstration of all pipeline features."""
    print("COMPREHENSIVE AUDIT ANALYSIS PIPELINE DEMONSTRATION")
    print("="*60)

    # Initialize pipeline
    pipeline = demonstrate_hierarchy_drilldown()

    # Run all demonstrations
    demonstrate_time_series_analysis(pipeline)
    demonstrate_performance_analysis(pipeline)
    demonstrate_text_analytics(pipeline)
    demonstrate_statistical_analysis(pipeline)
    demonstrate_comparative_analysis(pipeline)
    create_executive_dashboard_demo(pipeline)

    print("\n" + "="*60)
    print("COMPREHENSIVE DEMONSTRATION COMPLETE")
    print("="*60)

    # Generate and save comprehensive report
    print("\nGenerating comprehensive analysis report...")
    report = pipeline.generate_insights_report('comprehensive_analysis_report.json')

    print(f"Report generated with {len(report)} main sections:")
    for section in report.keys():
        print(f"   - {section}")

    print("\nReport saved to: comprehensive_analysis_report.json")

    # Export charts
    print("Exporting visualization charts...")
    pipeline.export_charts('demo_charts')
    print("Charts exported to: demo_charts/")

    print("\nTo launch interactive dashboard, run:")
    print("   pipeline.launch_dashboard()")

    return pipeline


if __name__ == "__main__":
    pipeline = main()