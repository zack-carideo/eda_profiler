"""
Performance identification and ranking system for audit engagement analysis.
Provides top/bottom performer identification, consistency metrics, and improvement tracking.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Union, Tuple, Any
from datetime import datetime, timedelta
import warnings
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

warnings.filterwarnings('ignore')


class PerformanceAnalyzer:
    """Analyze and rank performance across hierarchy levels."""

    def __init__(self, data: pd.DataFrame):
        """
        Initialize with audit data.

        Args:
            data: DataFrame with audit engagement data
        """
        self.data = data.copy()
        self.performance_metrics = self._get_performance_metrics()

    def _get_performance_metrics(self) -> List[str]:
        """Identify performance metrics in the data."""
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        performance_metrics = []

        # Standard performance metrics
        standard_metrics = [
            'audit_rating', 'overall_score', 'efficiency_score', 'quality_score'
        ]

        for metric in standard_metrics:
            if metric in numeric_cols:
                performance_metrics.append(metric)

        return performance_metrics

    def rank_performers(
        self,
        hierarchy_level: str,
        metric: str = 'overall_score',
        ranking_method: str = 'mean',
        date_range: Tuple[str, str] = None,
        min_engagements: int = 3,
        top_n: int = 10,
        bottom_n: int = 10
    ) -> Dict[str, Any]:
        """
        Rank performers at specified hierarchy level.

        Args:
            hierarchy_level: Level to rank (e.g., 'auditor_id', 'manager_id')
            metric: Performance metric to rank by
            ranking_method: Method to calculate ranking ('mean', 'median', 'total', 'consistency')
            date_range: Optional date range filter
            min_engagements: Minimum engagements required for ranking
            top_n: Number of top performers to return
            bottom_n: Number of bottom performers to return

        Returns:
            Dictionary with ranking results
        """
        if hierarchy_level not in self.data.columns:
            return {'error': f'Hierarchy level {hierarchy_level} not found in data'}

        if metric not in self.data.columns:
            return {'error': f'Metric {metric} not found in data'}

        # Apply date range filter if specified
        data = self.data.copy()
        if date_range:
            start_date, end_date = date_range
            if 'engagement_start_date' in data.columns:
                data = data[
                    (data['engagement_start_date'] >= start_date) &
                    (data['engagement_start_date'] <= end_date)
                ]

        if data.empty:
            return {'error': 'No data available for specified criteria'}

        # Calculate rankings
        if ranking_method == 'consistency':
            # Consistency ranking based on coefficient of variation (lower is better)
            grouped = data.groupby(hierarchy_level)[metric].agg(['mean', 'std', 'count']).reset_index()
            grouped = grouped[grouped['count'] >= min_engagements]

            if grouped.empty:
                return {'error': f'No entities meet minimum engagement requirement ({min_engagements})'}

            # Calculate coefficient of variation (CV)
            grouped['cv'] = (grouped['std'] / grouped['mean']) * 100
            grouped['cv'] = grouped['cv'].fillna(0)  # Fill NaN for cases where std=0

            # Sort by CV (ascending - lower CV is better consistency)
            grouped = grouped.sort_values('cv')
            grouped['rank'] = range(1, len(grouped) + 1)
            grouped['ranking_score'] = grouped['cv']

        else:
            # Standard ranking methods
            agg_funcs = {
                'mean': 'mean',
                'median': 'median',
                'total': 'sum',
                'max': 'max',
                'min': 'min'
            }

            if ranking_method not in agg_funcs:
                return {'error': f'Invalid ranking method: {ranking_method}'}

            grouped = data.groupby(hierarchy_level)[metric].agg([
                agg_funcs[ranking_method], 'count', 'std'
            ]).reset_index()
            grouped.columns = [hierarchy_level, 'ranking_score', 'engagement_count', 'std']

            # Filter by minimum engagements
            grouped = grouped[grouped['engagement_count'] >= min_engagements]

            if grouped.empty:
                return {'error': f'No entities meet minimum engagement requirement ({min_engagements})'}

            # Sort by ranking score (descending for most metrics, ascending for consistency)
            ascending = ranking_method == 'consistency'
            grouped = grouped.sort_values('ranking_score', ascending=ascending)
            grouped['rank'] = range(1, len(grouped) + 1)

        # Add percentile rankings
        grouped['percentile_rank'] = grouped['rank'] / len(grouped) * 100

        # Get top and bottom performers
        top_performers = grouped.head(top_n) if top_n else pd.DataFrame()
        bottom_performers = grouped.tail(bottom_n) if bottom_n else pd.DataFrame()

        # Calculate summary statistics
        summary_stats = {
            'total_entities': len(grouped),
            'mean_ranking_score': grouped['ranking_score'].mean(),
            'std_ranking_score': grouped['ranking_score'].std(),
            'min_ranking_score': grouped['ranking_score'].min(),
            'max_ranking_score': grouped['ranking_score'].max(),
            'median_ranking_score': grouped['ranking_score'].median(),
            'ranking_method': ranking_method,
            'metric': metric,
            'hierarchy_level': hierarchy_level
        }

        return {
            'summary_stats': summary_stats,
            'top_performers': top_performers.to_dict('records'),
            'bottom_performers': bottom_performers.to_dict('records'),
            'all_rankings': grouped.to_dict('records'),
            'date_range': date_range,
            'min_engagements': min_engagements
        }

    def analyze_consistency(
        self,
        hierarchy_level: str,
        metric: str = 'overall_score',
        date_range: Tuple[str, str] = None,
        min_engagements: int = 5
    ) -> Dict[str, Any]:
        """
        Analyze performance consistency across entities.

        Args:
            hierarchy_level: Level to analyze consistency for
            metric: Performance metric to analyze
            date_range: Optional date range filter
            min_engagements: Minimum engagements for analysis

        Returns:
            Dictionary with consistency analysis
        """
        # Apply filters
        data = self.data.copy()
        if date_range:
            start_date, end_date = date_range
            if 'engagement_start_date' in data.columns:
                data = data[
                    (data['engagement_start_date'] >= start_date) &
                    (data['engagement_start_date'] <= end_date)
                ]

        if data.empty:
            return {'error': 'No data available'}

        # Calculate consistency metrics
        consistency_stats = data.groupby(hierarchy_level)[metric].agg([
            'mean', 'std', 'count', 'min', 'max', 'median'
        ]).reset_index()

        # Filter by minimum engagements
        consistency_stats = consistency_stats[consistency_stats['count'] >= min_engagements]

        if consistency_stats.empty:
            return {'error': f'No entities meet minimum engagement requirement ({min_engagements})'}

        # Calculate additional consistency metrics
        consistency_stats['range'] = consistency_stats['max'] - consistency_stats['min']
        consistency_stats['cv'] = (consistency_stats['std'] / consistency_stats['mean']) * 100
        consistency_stats['cv'] = consistency_stats['cv'].fillna(0)

        # Calculate inter-quartile range for each entity
        iqr_data = []
        for entity in consistency_stats[hierarchy_level]:
            entity_data = data[data[hierarchy_level] == entity][metric].dropna()
            if len(entity_data) >= 4:  # Need at least 4 observations for quartiles
                q25 = entity_data.quantile(0.25)
                q75 = entity_data.quantile(0.75)
                iqr = q75 - q25
            else:
                iqr = np.nan

            iqr_data.append({hierarchy_level: entity, 'iqr': iqr})

        iqr_df = pd.DataFrame(iqr_data)
        consistency_stats = consistency_stats.merge(iqr_df, on=hierarchy_level, how='left')

        # Rank by consistency (lower CV is better)
        consistency_stats = consistency_stats.sort_values('cv')
        consistency_stats['consistency_rank'] = range(1, len(consistency_stats) + 1)

        # Identify most and least consistent performers
        most_consistent = consistency_stats.head(5).to_dict('records')
        least_consistent = consistency_stats.tail(5).to_dict('records')

        # Overall statistics
        overall_stats = {
            'mean_cv': consistency_stats['cv'].mean(),
            'median_cv': consistency_stats['cv'].median(),
            'std_cv': consistency_stats['cv'].std(),
            'entities_analyzed': len(consistency_stats),
            'metric': metric,
            'hierarchy_level': hierarchy_level
        }

        return {
            'overall_stats': overall_stats,
            'most_consistent': most_consistent,
            'least_consistent': least_consistent,
            'all_consistency_stats': consistency_stats.to_dict('records'),
            'consistency_distribution': {
                'very_consistent': len(consistency_stats[consistency_stats['cv'] < 10]),
                'consistent': len(consistency_stats[(consistency_stats['cv'] >= 10) & (consistency_stats['cv'] < 20)]),
                'moderate': len(consistency_stats[(consistency_stats['cv'] >= 20) & (consistency_stats['cv'] < 30)]),
                'inconsistent': len(consistency_stats[consistency_stats['cv'] >= 30])
            }
        }

    def track_improvement(
        self,
        hierarchy_level: str,
        metric: str = 'overall_score',
        period: str = 'quarterly',
        min_periods: int = 3,
        improvement_threshold: float = 5.0
    ) -> Dict[str, Any]:
        """
        Track performance improvement over time.

        Args:
            hierarchy_level: Level to track improvement for
            metric: Performance metric to track
            period: Time period for tracking ('monthly', 'quarterly', 'yearly')
            min_periods: Minimum periods required for trend analysis
            improvement_threshold: Minimum percentage improvement to be considered significant

        Returns:
            Dictionary with improvement tracking results
        """
        if hierarchy_level not in self.data.columns:
            return {'error': f'Hierarchy level {hierarchy_level} not found'}

        if metric not in self.data.columns:
            return {'error': f'Metric {metric} not found'}

        # Create time periods
        data = self.data.copy()
        if 'engagement_start_date' in data.columns:
            data['engagement_start_date'] = pd.to_datetime(data['engagement_start_date'])

            if period == 'monthly':
                data['time_period'] = data['engagement_start_date'].dt.to_period('M')
            elif period == 'quarterly':
                data['time_period'] = data['engagement_start_date'].dt.to_period('Q')
            elif period == 'yearly':
                data['time_period'] = data['engagement_start_date'].dt.to_period('Y')
            else:
                return {'error': f'Invalid period: {period}'}
        else:
            return {'error': 'engagement_start_date column not found'}

        # Calculate performance by entity and time period
        performance_trends = data.groupby([hierarchy_level, 'time_period'])[metric].mean().reset_index()
        performance_trends['time_period_str'] = performance_trends['time_period'].astype(str)

        improvement_results = []

        # Analyze improvement for each entity
        for entity in performance_trends[hierarchy_level].unique():
            entity_data = performance_trends[
                performance_trends[hierarchy_level] == entity
            ].sort_values('time_period')

            if len(entity_data) < min_periods:
                continue

            # Calculate linear trend
            y = entity_data[metric].values
            x = np.arange(len(y))

            if len(y) >= 2:
                from sklearn.linear_model import LinearRegression
                model = LinearRegression()
                model.fit(x.reshape(-1, 1), y)

                slope = model.coef_[0]
                r_squared = model.score(x.reshape(-1, 1), y)

                # Calculate percentage improvement from first to last period
                first_value = y[0]
                last_value = y[-1]
                total_improvement = ((last_value - first_value) / first_value) * 100 if first_value != 0 else 0

                # Determine improvement category
                if total_improvement >= improvement_threshold:
                    improvement_category = 'significant_improvement'
                elif total_improvement > 0:
                    improvement_category = 'modest_improvement'
                elif total_improvement >= -improvement_threshold:
                    improvement_category = 'stable'
                else:
                    improvement_category = 'declining'

                improvement_results.append({
                    hierarchy_level: entity,
                    'periods_analyzed': len(entity_data),
                    'trend_slope': slope,
                    'r_squared': r_squared,
                    'total_improvement_percent': total_improvement,
                    'improvement_category': improvement_category,
                    'first_period_score': first_value,
                    'last_period_score': last_value,
                    'mean_score': np.mean(y),
                    'score_volatility': np.std(y)
                })

        if not improvement_results:
            return {'error': f'No entities have sufficient data for improvement tracking (min {min_periods} periods)'}

        improvement_df = pd.DataFrame(improvement_results)

        # Categorize entities by improvement
        improvement_summary = improvement_df['improvement_category'].value_counts().to_dict()

        # Top improvers and decliners
        top_improvers = improvement_df.nlargest(10, 'total_improvement_percent').to_dict('records')
        top_decliners = improvement_df.nsmallest(10, 'total_improvement_percent').to_dict('records')

        # Overall statistics
        overall_stats = {
            'entities_analyzed': len(improvement_df),
            'mean_improvement': improvement_df['total_improvement_percent'].mean(),
            'median_improvement': improvement_df['total_improvement_percent'].median(),
            'std_improvement': improvement_df['total_improvement_percent'].std(),
            'period': period,
            'metric': metric,
            'hierarchy_level': hierarchy_level,
            'improvement_threshold': improvement_threshold
        }

        return {
            'overall_stats': overall_stats,
            'improvement_summary': improvement_summary,
            'top_improvers': top_improvers,
            'top_decliners': top_decliners,
            'all_improvement_data': improvement_df.to_dict('records')
        }

    def identify_outliers(
        self,
        hierarchy_level: str,
        metric: str = 'overall_score',
        method: str = 'isolation_forest',
        date_range: Tuple[str, str] = None,
        contamination: float = 0.1
    ) -> Dict[str, Any]:
        """
        Identify outlier performers using statistical methods.

        Args:
            hierarchy_level: Level to analyze outliers for
            metric: Performance metric to analyze
            method: Outlier detection method ('isolation_forest', 'z_score', 'iqr')
            date_range: Optional date range filter
            contamination: Expected proportion of outliers (for isolation forest)

        Returns:
            Dictionary with outlier analysis results
        """
        # Apply filters
        data = self.data.copy()
        if date_range:
            start_date, end_date = date_range
            if 'engagement_start_date' in data.columns:
                data = data[
                    (data['engagement_start_date'] >= start_date) &
                    (data['engagement_start_date'] <= end_date)
                ]

        if data.empty:
            return {'error': 'No data available'}

        # Aggregate by hierarchy level
        entity_stats = data.groupby(hierarchy_level)[metric].agg([
            'mean', 'std', 'count', 'min', 'max'
        ]).reset_index()

        if entity_stats.empty:
            return {'error': 'No aggregated data available'}

        # Apply outlier detection method
        outliers = []
        feature_col = 'mean'  # Use mean performance as the main feature

        if method == 'isolation_forest':
            # Use Isolation Forest for outlier detection
            if len(entity_stats) >= 10:  # Need sufficient data points
                clf = IsolationForest(contamination=contamination, random_state=42)
                outlier_labels = clf.fit_predict(entity_stats[[feature_col]])

                entity_stats['is_outlier'] = outlier_labels == -1
                outliers = entity_stats[entity_stats['is_outlier']].to_dict('records')

        elif method == 'z_score':
            # Z-score method (|z| > 2.5 considered outlier)
            mean_val = entity_stats[feature_col].mean()
            std_val = entity_stats[feature_col].std()

            if std_val > 0:
                entity_stats['z_score'] = (entity_stats[feature_col] - mean_val) / std_val
                entity_stats['is_outlier'] = abs(entity_stats['z_score']) > 2.5
                outliers = entity_stats[entity_stats['is_outlier']].to_dict('records')

        elif method == 'iqr':
            # Interquartile Range method
            Q1 = entity_stats[feature_col].quantile(0.25)
            Q3 = entity_stats[feature_col].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            entity_stats['is_outlier'] = (
                (entity_stats[feature_col] < lower_bound) |
                (entity_stats[feature_col] > upper_bound)
            )
            outliers = entity_stats[entity_stats['is_outlier']].to_dict('records')

        else:
            return {'error': f'Invalid outlier detection method: {method}'}

        # Categorize outliers
        if outliers:
            outlier_df = pd.DataFrame(outliers)
            median_performance = entity_stats[feature_col].median()

            high_outliers = outlier_df[outlier_df[feature_col] > median_performance].to_dict('records')
            low_outliers = outlier_df[outlier_df[feature_col] < median_performance].to_dict('records')
        else:
            high_outliers = []
            low_outliers = []

        # Summary statistics
        summary_stats = {
            'total_entities': len(entity_stats),
            'total_outliers': len(outliers),
            'outlier_percentage': (len(outliers) / len(entity_stats)) * 100 if len(entity_stats) > 0 else 0,
            'high_outliers': len(high_outliers),
            'low_outliers': len(low_outliers),
            'method': method,
            'metric': metric,
            'hierarchy_level': hierarchy_level
        }

        return {
            'summary_stats': summary_stats,
            'high_outliers': high_outliers,
            'low_outliers': low_outliers,
            'all_outliers': outliers,
            'entity_stats': entity_stats.to_dict('records')
        }

    def create_performance_distribution(
        self,
        hierarchy_level: str,
        metric: str = 'overall_score',
        date_range: Tuple[str, str] = None,
        bins: int = 20
    ) -> Dict[str, Any]:
        """
        Create performance distribution analysis.

        Args:
            hierarchy_level: Level to analyze distribution for
            metric: Performance metric to analyze
            date_range: Optional date range filter
            bins: Number of bins for distribution

        Returns:
            Dictionary with distribution analysis
        """
        # Apply filters
        data = self.data.copy()
        if date_range:
            start_date, end_date = date_range
            if 'engagement_start_date' in data.columns:
                data = data[
                    (data['engagement_start_date'] >= start_date) &
                    (data['engagement_start_date'] <= end_date)
                ]

        if data.empty:
            return {'error': 'No data available'}

        # Aggregate by hierarchy level
        entity_performance = data.groupby(hierarchy_level)[metric].mean().reset_index()

        if entity_performance.empty:
            return {'error': 'No aggregated data available'}

        # Calculate distribution statistics
        performance_values = entity_performance[metric].values

        distribution_stats = {
            'count': len(performance_values),
            'mean': np.mean(performance_values),
            'median': np.median(performance_values),
            'std': np.std(performance_values),
            'min': np.min(performance_values),
            'max': np.max(performance_values),
            'q25': np.percentile(performance_values, 25),
            'q75': np.percentile(performance_values, 75),
            'skewness': stats.skew(performance_values),
            'kurtosis': stats.kurtosis(performance_values)
        }

        # Create histogram data
        hist_counts, bin_edges = np.histogram(performance_values, bins=bins)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        histogram_data = []
        for i, (count, center) in enumerate(zip(hist_counts, bin_centers)):
            histogram_data.append({
                'bin_center': center,
                'count': int(count),
                'percentage': (count / len(performance_values)) * 100,
                'bin_start': bin_edges[i],
                'bin_end': bin_edges[i + 1]
            })

        # Performance categories
        performance_categories = {
            'excellent': len(performance_values[performance_values >= np.percentile(performance_values, 90)]),
            'good': len(performance_values[
                (performance_values >= np.percentile(performance_values, 70)) &
                (performance_values < np.percentile(performance_values, 90))
            ]),
            'average': len(performance_values[
                (performance_values >= np.percentile(performance_values, 30)) &
                (performance_values < np.percentile(performance_values, 70))
            ]),
            'below_average': len(performance_values[
                (performance_values >= np.percentile(performance_values, 10)) &
                (performance_values < np.percentile(performance_values, 30))
            ]),
            'poor': len(performance_values[performance_values < np.percentile(performance_values, 10)])
        }

        return {
            'distribution_stats': {k: round(v, 4) if isinstance(v, (int, float)) else v
                                 for k, v in distribution_stats.items()},
            'histogram_data': histogram_data,
            'performance_categories': performance_categories,
            'entity_performance': entity_performance.to_dict('records'),
            'metric': metric,
            'hierarchy_level': hierarchy_level
        }


def main():
    """Example usage of PerformanceAnalyzer."""
    pass


if __name__ == "__main__":
    main()