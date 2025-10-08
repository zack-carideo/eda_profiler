"""
Main orchestration script for Hierarchical Engagement Feedback Analysis Pipeline.
Demonstrates all capabilities and provides a comprehensive analysis workflow.
"""

import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path
import warnings
from typing import Dict, List, Optional, Any
import json

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / 'src'))

# Import all analyzer classes
from src.data.data_generator import AuditDataGenerator
from src.analytics.hierarchy_analyzer import HierarchyAnalyzer
from src.analytics.time_series_analyzer import TimeSeriesAnalyzer
from src.analytics.performance_analyzer import PerformanceAnalyzer
from src.analytics.text_analyzer import TextAnalyzer
from src.analytics.statistical_analyzer import StatisticalAnalyzer
from src.visualization.dashboard import AuditDashboard, create_plotly_charts

warnings.filterwarnings('ignore')


class AuditAnalysisPipeline:
    """
    Main pipeline class that orchestrates all analysis components.
    Provides executive-level insights with drill-down capabilities.
    """

    def __init__(self, data_source: str = None, generate_sample: bool = True):
        """
        Initialize the analysis pipeline.

        Args:
            data_source: Path to CSV data file (if None, generates sample data)
            generate_sample: Whether to generate sample data if no source provided
        """
        self.data = None
        self.hierarchy_analyzer = None
        self.time_series_analyzer = None
        self.performance_analyzer = None
        self.text_analyzer = None
        self.statistical_analyzer = None
        self.dashboard = None

        # Load or generate data
        if data_source and os.path.exists(data_source):
            print(f"Loading data from {data_source}...")
            self.data = pd.read_csv(data_source)
            self._validate_and_prepare_data()
        elif generate_sample:
            print("Generating sample audit data...")
            generator = AuditDataGenerator(seed=42)
            self.data = generator.generate_synthetic_data(n_records=3000)
        else:
            raise ValueError("No data source provided and sample generation disabled")

        # Initialize analyzers
        self._initialize_analyzers()
        print("Analysis pipeline initialized successfully")

    def _validate_and_prepare_data(self):
        """Validate and prepare the loaded data."""
        required_columns = ['engagement_start_date', 'engagement_end_date']
        missing_cols = [col for col in required_columns if col not in self.data.columns]

        if missing_cols:
            print(f"Warning: Missing required columns: {missing_cols}")

        # Convert date columns
        date_columns = [col for col in self.data.columns if 'date' in col.lower()]
        for col in date_columns:
            if col in self.data.columns:
                self.data[col] = pd.to_datetime(self.data[col], errors='coerce')

        print(f"Data loaded: {len(self.data)} records, {len(self.data.columns)} columns")

    def _initialize_analyzers(self):
        """Initialize all analyzer components."""
        self.hierarchy_analyzer = HierarchyAnalyzer(self.data)
        self.time_series_analyzer = TimeSeriesAnalyzer(self.data)
        self.performance_analyzer = PerformanceAnalyzer(self.data)
        self.text_analyzer = TextAnalyzer(self.data)
        self.statistical_analyzer = StatisticalAnalyzer(self.data)

    def get_executive_summary(self) -> Dict[str, Any]:
        """
        Generate executive-level summary of all key metrics.

        Returns:
            Dictionary with high-level insights across all analysis dimensions
        """
        print("Generating executive summary...")

        summary = {
            'data_overview': {
                'total_engagements': len(self.data),
                'date_range': {
                    'start': str(self.data['engagement_start_date'].min()),
                    'end': str(self.data['engagement_start_date'].max())
                },
                'unique_lobs': self.data['lob'].nunique() if 'lob' in self.data.columns else 0,
                'unique_auditors': self.data['auditor_id'].nunique() if 'auditor_id' in self.data.columns else 0
            }
        }

        # Hierarchy summary
        hierarchy_summary = self.hierarchy_analyzer.get_hierarchy_summary()
        summary['hierarchy_overview'] = hierarchy_summary.to_dict('records')

        # Performance overview
        if 'overall_score' in self.data.columns:
            summary['performance_overview'] = {
                'mean_overall_score': round(self.data['overall_score'].mean(), 2),
                'std_overall_score': round(self.data['overall_score'].std(), 2),
                'score_range': {
                    'min': round(self.data['overall_score'].min(), 2),
                    'max': round(self.data['overall_score'].max(), 2)
                }
            }

        # Top performers at different levels
        summary['top_performers'] = {}
        for level in ['lob', 'auditor_id', 'manager_id']:
            if level in self.data.columns:
                rankings = self.performance_analyzer.rank_performers(
                    hierarchy_level=level,
                    metric='overall_score',
                    top_n=5
                )
                if 'error' not in rankings:
                    summary['top_performers'][level] = rankings['top_performers'][:3]

        # Text analytics overview
        if self.text_analyzer.text_columns:
            sentiment_results = self.text_analyzer.analyze_sentiment(
                text_column=self.text_analyzer.text_columns[0],
                method='vader'
            )
            if 'error' not in sentiment_results:
                summary['text_overview'] = {
                    'sentiment_distribution': sentiment_results['overall_stats']['vader']['sentiment_distribution'],
                    'mean_sentiment': round(sentiment_results['overall_stats']['vader']['mean_compound'], 3)
                }

        # Time series trends
        if 'overall_score' in self.data.columns:
            trend_analysis = self.time_series_analyzer.analyze_trends(
                metric='overall_score',
                period='monthly'
            )
            if 'error' not in trend_analysis:
                summary['trend_overview'] = {
                    'trend_direction': trend_analysis['trend_direction'],
                    'total_change_percent': trend_analysis['total_change_percent'],
                    'is_significant': trend_analysis['is_significant']
                }

        return summary

    def analyze_hierarchy_performance(
        self,
        level: str = 'lob',
        metric: str = 'overall_score',
        date_range: tuple = None
    ) -> Dict[str, Any]:
        """
        Comprehensive hierarchy-level performance analysis.

        Args:
            level: Hierarchy level to analyze
            metric: Performance metric
            date_range: Optional date range filter

        Returns:
            Dictionary with detailed hierarchy analysis
        """
        print(f"Analyzing {level} performance...")

        results = {}

        # Basic aggregation
        aggregated_data = self.hierarchy_analyzer.aggregate_by_level(
            level=level,
            metrics=[metric],
            date_range=date_range
        )

        if not aggregated_data.empty:
            results['aggregated_performance'] = aggregated_data.to_dict('records')

            # Performance rankings
            rankings = self.performance_analyzer.rank_performers(
                hierarchy_level=self.hierarchy_analyzer.hierarchy_levels[level].id_column,
                metric=metric,
                date_range=date_range,
                top_n=10,
                bottom_n=5
            )

            if 'error' not in rankings:
                results['performance_rankings'] = rankings

            # Consistency analysis
            consistency = self.performance_analyzer.analyze_consistency(
                hierarchy_level=self.hierarchy_analyzer.hierarchy_levels[level].id_column,
                metric=metric,
                date_range=date_range
            )

            if 'error' not in consistency:
                results['consistency_analysis'] = consistency

            # Distribution analysis
            distribution = self.performance_analyzer.create_performance_distribution(
                hierarchy_level=self.hierarchy_analyzer.hierarchy_levels[level].id_column,
                metric=metric,
                date_range=date_range
            )

            if 'error' not in distribution:
                results['performance_distribution'] = distribution

        return results

    def analyze_temporal_trends(
        self,
        metric: str = 'overall_score',
        periods: List[str] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive temporal trend analysis.

        Args:
            metric: Metric to analyze
            periods: List of time periods to analyze

        Returns:
            Dictionary with temporal analysis results
        """
        print(f"Analyzing temporal trends for {metric}...")

        if periods is None:
            periods = ['monthly', 'quarterly']

        results = {}

        for period in periods:
            # Time series aggregation
            ts_data = self.time_series_analyzer.aggregate_by_time_period(
                period=period,
                metrics=[metric]
            )

            if not ts_data.empty:
                # Trend analysis
                trend_analysis = self.time_series_analyzer.analyze_trends(
                    metric=metric,
                    period=period
                )

                # Seasonality detection
                seasonality = self.time_series_analyzer.detect_seasonality(
                    metric=metric,
                    period_type=period.replace('ly', '')  # monthly -> month
                )

                results[period] = {
                    'time_series_data': ts_data.to_dict('records'),
                    'trend_analysis': trend_analysis,
                    'seasonality_analysis': seasonality
                }

        # Categorical distribution over time
        if 'aic_feedback' in self.data.columns:
            feedback_trends = self.time_series_analyzer.analyze_categorical_distribution_over_time(
                categorical_column='aic_feedback',
                period='monthly'
            )
            results['feedback_distribution_trends'] = feedback_trends

        return results

    def analyze_text_insights(self) -> Dict[str, Any]:
        """
        Comprehensive text analytics analysis.

        Returns:
            Dictionary with text analysis results
        """
        print("Analyzing text insights...")

        results = {}

        if not self.text_analyzer.text_columns:
            return {'error': 'No text columns available for analysis'}

        for text_col in self.text_analyzer.text_columns:
            col_results = {}

            # Sentiment analysis
            sentiment_results = self.text_analyzer.analyze_sentiment(
                text_column=text_col,
                method='both'
            )
            if 'error' not in sentiment_results:
                col_results['sentiment_analysis'] = sentiment_results

            # Key phrases extraction
            key_phrases = self.text_analyzer.extract_key_phrases(
                text_column=text_col,
                top_n=20
            )
            if 'error' not in key_phrases:
                col_results['key_phrases'] = key_phrases

            # Text clustering
            clusters = self.text_analyzer.cluster_similar_texts(
                text_column=text_col,
                n_clusters=5
            )
            if 'error' not in clusters:
                col_results['text_clusters'] = clusters

            # Text features
            text_features = self.text_analyzer.calculate_text_features(
                text_column=text_col
            )
            if 'error' not in text_features:
                col_results['text_features'] = text_features

            results[text_col] = col_results

        return results

    def drill_down_analysis(
        self,
        parent_level: str,
        parent_id: str,
        target_metric: str = 'overall_score'
    ) -> Dict[str, Any]:
        """
        Executive drill-down analysis from parent to child levels.

        Args:
            parent_level: Parent hierarchy level
            parent_id: Specific parent entity ID
            target_metric: Metric to focus analysis on

        Returns:
            Dictionary with drill-down analysis results
        """
        print(f"Performing drill-down analysis for {parent_level}: {parent_id}")

        results = {
            'parent_info': {
                'level': parent_level,
                'id': parent_id,
                'metric': target_metric
            }
        }

        # Get entity details
        entity_details = self.hierarchy_analyzer.get_entity_details(
            level=parent_level,
            entity_id=parent_id
        )
        results['entity_details'] = entity_details

        # Drill down to next level
        child_data = self.hierarchy_analyzer.drill_down(
            parent_level=parent_level,
            parent_id=parent_id,
            metrics=[target_metric],
            top_n=10
        )

        if not child_data.empty:
            results['child_performance'] = child_data.to_dict('records')

            # Analyze child-level trends
            next_level = self.hierarchy_analyzer._get_next_level(parent_level)
            if next_level:
                trend_analysis = self.time_series_analyzer.analyze_trends(
                    metric=target_metric,
                    period='monthly',
                    hierarchy_level=self.hierarchy_analyzer.hierarchy_levels[parent_level].id_column,
                    hierarchy_id=parent_id
                )
                results['temporal_trends'] = trend_analysis

        # Text analysis for this entity
        if self.text_analyzer.text_columns:
            text_sentiment = self.text_analyzer.analyze_sentiment(
                text_column=self.text_analyzer.text_columns[0],
                hierarchy_level=self.hierarchy_analyzer.hierarchy_levels[parent_level].id_column,
                hierarchy_id=parent_id
            )
            if 'error' not in text_sentiment:
                results['text_analysis'] = text_sentiment

        return results

    def comparative_analysis(
        self,
        entity_ids: List[str],
        level: str,
        metrics: List[str] = None
    ) -> Dict[str, Any]:
        """
        Compare multiple entities at the same hierarchy level.

        Args:
            entity_ids: List of entity IDs to compare
            level: Hierarchy level
            metrics: Metrics to compare

        Returns:
            Dictionary with comparison results
        """
        print(f"Performing comparative analysis for {len(entity_ids)} entities at {level} level")

        if metrics is None:
            metrics = ['overall_score', 'audit_rating']

        results = {}

        # Basic comparison
        comparison_data = self.hierarchy_analyzer.compare_entities(
            level=level,
            entity_ids=entity_ids,
            metrics=metrics
        )

        if not comparison_data.empty:
            results['performance_comparison'] = comparison_data.to_dict('records')

        # Statistical comparison
        for metric in metrics:
            if metric in self.data.columns:
                # Prepare data for statistical test
                entity_data = []
                for entity_id in entity_ids:
                    level_col = self.hierarchy_analyzer.hierarchy_levels[level].id_column
                    entity_values = self.data[self.data[level_col] == entity_id][metric].dropna()
                    if len(entity_values) > 0:
                        entity_data.append(entity_values)

                if len(entity_data) >= 2:
                    # ANOVA test if more than 2 groups
                    if len(entity_data) > 2:
                        from scipy.stats import f_oneway
                        f_stat, p_value = f_oneway(*entity_data)
                        test_result = {
                            'test': 'anova',
                            'f_statistic': round(f_stat, 4),
                            'p_value': round(p_value, 4),
                            'is_significant': p_value < 0.05
                        }
                    else:
                        # T-test for 2 groups
                        from scipy.stats import ttest_ind
                        t_stat, p_value = ttest_ind(entity_data[0], entity_data[1])
                        test_result = {
                            'test': 't_test',
                            't_statistic': round(t_stat, 4),
                            'p_value': round(p_value, 4),
                            'is_significant': p_value < 0.05
                        }

                    results[f'{metric}_statistical_test'] = test_result

        return results

    def generate_insights_report(self, output_file: str = None) -> Dict[str, Any]:
        """
        Generate comprehensive insights report.

        Args:
            output_file: Optional file to save JSON report

        Returns:
            Dictionary with full analysis report
        """
        print("Generating comprehensive insights report...")

        report = {
            'report_metadata': {
                'generated_at': pd.Timestamp.now().isoformat(),
                'data_summary': {
                    'n_records': len(self.data),
                    'date_range': {
                        'start': str(self.data['engagement_start_date'].min()),
                        'end': str(self.data['engagement_start_date'].max())
                    }
                }
            }
        }

        # Executive summary
        report['executive_summary'] = self.get_executive_summary()

        # LOB-level analysis
        report['lob_analysis'] = self.analyze_hierarchy_performance(level='lob')

        # Temporal trends
        report['temporal_analysis'] = self.analyze_temporal_trends()

        # Text insights
        report['text_insights'] = self.analyze_text_insights()

        # Statistical insights
        correlation_analysis = self.statistical_analyzer.correlation_analysis(min_correlation=0.3)
        report['correlation_analysis'] = correlation_analysis

        # Distribution analysis for key metrics
        if 'overall_score' in self.data.columns:
            distribution = self.statistical_analyzer.distribution_analysis('overall_score')
            report['score_distribution'] = distribution

        # Save to file if requested
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            print(f"Report saved to {output_file}")

        return report

    def launch_dashboard(self, port: int = 8050, debug: bool = True):
        """
        Launch interactive dashboard.

        Args:
            port: Port to run dashboard on
            debug: Run in debug mode
        """
        print("Launching interactive dashboard...")

        if self.dashboard is None:
            self.dashboard = AuditDashboard(
                data=self.data,
                hierarchy_analyzer=self.hierarchy_analyzer,
                time_series_analyzer=self.time_series_analyzer,
                performance_analyzer=self.performance_analyzer,
                text_analyzer=self.text_analyzer
            )

        self.dashboard.run(debug=debug, port=port)

    def export_charts(self, output_dir: str = 'charts'):
        """
        Export static charts to files.

        Args:
            output_dir: Directory to save charts
        """
        print("Exporting charts...")

        os.makedirs(output_dir, exist_ok=True)

        charts = create_plotly_charts(self.data)

        for chart_name, fig in charts.items():
            # Save as HTML
            fig.write_html(f"{output_dir}/{chart_name}.html")
            # Save as PNG (requires kaleido: pip install kaleido)
            try:
                fig.write_image(f"{output_dir}/{chart_name}.png")
            except Exception as e:
                print(f"Could not save PNG for {chart_name}: {e}")

        print(f"Charts exported to {output_dir}/")

    def demonstrate_use_cases(self):
        """Demonstrate the example use cases from the requirements."""
        print("\n" + "="*60)
        print("DEMONSTRATING EXECUTIVE USE CASES")
        print("="*60)

        # Use Case 1: Executive Query
        print("\n1. Executive Query: 'Show me average audit ratings by LOB over the past 2 years'")
        end_date = self.data['engagement_start_date'].max()
        start_date = end_date - pd.DateOffset(years=2)

        lob_analysis = self.analyze_hierarchy_performance(
            level='lob',
            metric='audit_rating',
            date_range=(start_date, end_date)
        )

        if 'aggregated_performance' in lob_analysis:
            print("   Results:")
            for record in lob_analysis['aggregated_performance'][:5]:
                print(f"   - {record.get('lob', 'N/A')}: {record.get('audit_rating', 0):.2f}")

        # Use Case 2: Drill-Down
        print("\n2. Drill-Down: Show auditors for top LOB with rankings")
        if 'aggregated_performance' in lob_analysis and lob_analysis['aggregated_performance']:
            top_lob = lob_analysis['aggregated_performance'][0]
            lob_name = top_lob.get('lob', 'N/A')

            print(f"   Drilling down into LOB: {lob_name}")

            drill_down_result = self.drill_down_analysis(
                parent_level='lob',
                parent_id=lob_name,
                target_metric='audit_rating'
            )

            if 'child_performance' in drill_down_result:
                print("   Top performers in this LOB:")
                for i, record in enumerate(drill_down_result['child_performance'][:5], 1):
                    score = record.get('audit_rating_mean', 0)
                    entity = record.get('entity_id', 'N/A')
                    print(f"   {i}. {entity}: {score:.2f}")

        # Use Case 3: Text Analysis
        print("\n3. Text Analysis: Sentiment analysis of feedback")
        text_results = self.analyze_text_insights()

        if 'feedback_comments' in text_results:
            sentiment = text_results['feedback_comments'].get('sentiment_analysis', {})
            if 'overall_stats' in sentiment:
                vader_stats = sentiment['overall_stats'].get('vader', {})
                print("   Overall sentiment distribution:")
                for sentiment_type, count in vader_stats.get('sentiment_distribution', {}).items():
                    print(f"   - {sentiment_type.title()}: {count}")

        # Use Case 4: Similarity
        print("\n4. Text Similarity: Finding similar feedback comments")
        if self.text_analyzer.text_columns and not self.data[self.text_analyzer.text_columns[0]].empty:
            sample_text = self.data[self.text_analyzer.text_columns[0]].dropna().iloc[0]
            print(f"   Sample text: {sample_text[:100]}...")

            similarity_results = self.text_analyzer.find_similar_texts(
                target_text=sample_text,
                text_column=self.text_analyzer.text_columns[0],
                top_n=3
            )

            if 'top_similar_texts' in similarity_results:
                print("   Similar texts found:")
                for i, result in enumerate(similarity_results['top_similar_texts'], 1):
                    score = result.get('similarity_score', 0)
                    text = result.get('text', '')[:100]
                    print(f"   {i}. Similarity: {score:.3f} - {text}...")

        # Use Case 5: Comparison
        print("\n5. Comparison: Compare sentiment trends between offices")
        if 'office' in self.data.columns:
            offices = self.data['office'].value_counts().head(2).index.tolist()
            print(f"   Comparing offices: {offices}")

            for office in offices:
                office_sentiment = self.text_analyzer.analyze_sentiment(
                    text_column=self.text_analyzer.text_columns[0],
                    hierarchy_level='office',
                    hierarchy_id=office
                )

                if 'overall_stats' in office_sentiment:
                    mean_sentiment = office_sentiment['overall_stats']['vader']['mean_compound']
                    print(f"   {office}: Average sentiment = {mean_sentiment:.3f}")

        print("\n" + "="*60)
        print("DEMONSTRATION COMPLETE")
        print("="*60)


def main():
    """Main execution function demonstrating the complete pipeline."""
    print("="*60)
    print("HIERARCHICAL ENGAGEMENT FEEDBACK ANALYSIS PIPELINE")
    print("="*60)

    try:
        # Initialize pipeline with sample data
        pipeline = AuditAnalysisPipeline(generate_sample=True)

        # Demonstrate key use cases
        pipeline.demonstrate_use_cases()

        # Generate comprehensive report
        report = pipeline.generate_insights_report('audit_insights_report.json')
        print(f"\nGenerated comprehensive report with {len(report)} main sections")

        # Export static charts
        pipeline.export_charts('exported_charts')

        print("\n" + "="*60)
        print("PIPELINE EXECUTION COMPLETE")
        print("="*60)
        print("\nNext steps:")
        print("1. Review the generated report: audit_insights_report.json")
        print("2. Check exported charts in: exported_charts/")
        print("3. Run: pipeline.launch_dashboard() for interactive analysis")
        print("4. Use specific analyzer methods for custom analysis")

        return pipeline

    except Exception as e:
        print(f"Error in pipeline execution: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # Execute the main pipeline
    pipeline = main()

    # Optional: Uncomment to launch dashboard
    if pipeline:
         pipeline.launch_dashboard()