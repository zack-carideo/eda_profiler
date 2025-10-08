"""
Time-series analysis capabilities for audit engagement data.
Provides trend analysis, seasonality detection, and temporal comparisons.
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
from sklearn.linear_model import LinearRegression

warnings.filterwarnings('ignore')


class TimeSeriesAnalyzer:
    """Analyze temporal trends in audit engagement data."""

    def __init__(self, data: pd.DataFrame, date_column: str = 'engagement_start_date'):
        """
        Initialize with audit data.

        Args:
            data: DataFrame with audit engagement data
            date_column: Primary date column for time-series analysis
        """
        self.data = data.copy()
        self.date_column = date_column

        # Ensure date column is datetime
        if self.date_column in self.data.columns:
            self.data[self.date_column] = pd.to_datetime(self.data[self.date_column])

        # Create time-based features
        self._create_time_features()

    def _create_time_features(self):
        """Create additional time-based features for analysis."""
        if self.date_column not in self.data.columns:
            return

        date_col = self.data[self.date_column]

        # Extract time components
        self.data['year'] = date_col.dt.year
        self.data['quarter'] = date_col.dt.quarter
        self.data['month'] = date_col.dt.month
        self.data['week'] = date_col.dt.isocalendar().week
        self.data['day_of_week'] = date_col.dt.dayofweek
        self.data['day_of_year'] = date_col.dt.dayofyear

        # Create period labels
        self.data['year_quarter'] = self.data['year'].astype(str) + '-Q' + self.data['quarter'].astype(str)
        self.data['year_month'] = date_col.dt.to_period('M').astype(str)
        self.data['year_week'] = date_col.dt.to_period('W').astype(str)

    def aggregate_by_time_period(
        self,
        period: str = 'month',
        metrics: List[str] = None,
        hierarchy_level: str = None,
        hierarchy_id: str = None,
        aggregation_func: str = 'mean'
    ) -> pd.DataFrame:
        """
        Aggregate metrics by time period.

        Args:
            period: Time period ('daily', 'weekly', 'monthly', 'quarterly', 'yearly')
            metrics: List of metrics to aggregate
            hierarchy_level: Optional hierarchy level to filter by
            hierarchy_id: Specific entity ID if hierarchy_level specified
            aggregation_func: Aggregation function ('mean', 'sum', 'count', 'std')

        Returns:
            DataFrame with time-series aggregated data
        """
        # Filter data if hierarchy specified
        data = self.data.copy()
        if hierarchy_level and hierarchy_id:
            if hierarchy_level in data.columns:
                data = data[data[hierarchy_level] == hierarchy_id]
            elif f'{hierarchy_level}_id' in data.columns:
                data = data[data[f'{hierarchy_level}_id'] == hierarchy_id]

        if data.empty:
            return pd.DataFrame()

        # Default metrics
        if metrics is None:
            metrics = self._get_default_metrics()

        # Determine grouping column based on period
        period_mapping = {
            'daily': self.date_column,
            'weekly': 'year_week',
            'monthly': 'year_month',
            'quarterly': 'year_quarter',
            'yearly': 'year'
        }

        if period not in period_mapping:
            raise ValueError(f"Invalid period: {period}. Choose from {list(period_mapping.keys())}")

        group_col = period_mapping[period]

        # For daily grouping, we need to group by date only
        if period == 'daily':
            data['date_only'] = data[self.date_column].dt.date
            group_col = 'date_only'

        # Create aggregation dictionary
        agg_dict = {}
        for metric in metrics:
            if metric in data.columns:
                agg_dict[metric] = aggregation_func

        # Perform aggregation
        try:
            # First do the metric aggregations
            if agg_dict:
                grouped = data.groupby(group_col).agg(agg_dict).reset_index()
            else:
                # If no metrics, just get the groups
                grouped = data.groupby(group_col).size().reset_index(name='temp_count')
                grouped.drop('temp_count', axis=1, inplace=True)

            # Add engagement count separately
            count_data = data.groupby(group_col).size().reset_index(name='engagement_count')
            grouped = grouped.merge(count_data, on=group_col, how='left')

            # Sort by time period
            if period == 'daily':
                grouped = grouped.sort_values('date_only')
                grouped['period'] = pd.to_datetime(grouped['date_only'])
            else:
                grouped = grouped.sort_values(group_col)
                grouped['period'] = grouped[group_col]

            # Add period type
            grouped['period_type'] = period

            return grouped

        except Exception as e:
            print(f"Error during time series aggregation: {e}")
            return pd.DataFrame()

    def analyze_trends(
        self,
        metric: str,
        period: str = 'monthly',
        hierarchy_level: str = None,
        hierarchy_id: str = None,
        min_periods: int = 3
    ) -> Dict[str, Any]:
        """
        Analyze trends in a specific metric over time.

        Args:
            metric: Metric to analyze trends for
            period: Time aggregation period
            hierarchy_level: Optional hierarchy level
            hierarchy_id: Optional entity ID
            min_periods: Minimum periods required for trend analysis

        Returns:
            Dictionary with trend analysis results
        """
        # Get time series data
        ts_data = self.aggregate_by_time_period(
            period=period,
            metrics=[metric],
            hierarchy_level=hierarchy_level,
            hierarchy_id=hierarchy_id
        )

        if ts_data.empty or len(ts_data) < min_periods:
            return {
                'error': f'Insufficient data for trend analysis. Need at least {min_periods} periods.'
            }

        # Prepare data for analysis
        ts_data = ts_data.dropna(subset=[metric])
        if len(ts_data) < min_periods:
            return {
                'error': f'Insufficient non-null data for trend analysis.'
            }

        # Calculate trend statistics
        y = ts_data[metric].values
        x = np.arange(len(y)).reshape(-1, 1)

        # Linear regression for trend
        model = LinearRegression()
        model.fit(x, y)

        trend_slope = model.coef_[0]
        trend_r2 = model.score(x, y)

        # Statistical significance test
        from scipy.stats import pearsonr
        correlation, p_value = pearsonr(x.flatten(), y)

        # Calculate percentage change
        first_value = y[0]
        last_value = y[-1]
        total_change = ((last_value - first_value) / first_value) * 100 if first_value != 0 else 0

        # Trend direction
        if abs(trend_slope) < 0.01:
            trend_direction = 'stable'
        elif trend_slope > 0:
            trend_direction = 'increasing'
        else:
            trend_direction = 'decreasing'

        # Volatility (coefficient of variation)
        volatility = (np.std(y) / np.mean(y)) * 100 if np.mean(y) != 0 else 0

        return {
            'metric': metric,
            'period': period,
            'hierarchy_level': hierarchy_level,
            'hierarchy_id': hierarchy_id,
            'n_periods': len(ts_data),
            'trend_direction': trend_direction,
            'trend_slope': round(trend_slope, 4),
            'trend_r_squared': round(trend_r2, 4),
            'correlation': round(correlation, 4),
            'p_value': round(p_value, 4),
            'is_significant': p_value < 0.05,
            'total_change_percent': round(total_change, 2),
            'volatility_cv': round(volatility, 2),
            'mean_value': round(np.mean(y), 2),
            'std_value': round(np.std(y), 2),
            'min_value': round(np.min(y), 2),
            'max_value': round(np.max(y), 2),
            'time_series_data': ts_data.to_dict('records')
        }

    def compare_time_periods(
        self,
        metric: str,
        period1_start: str,
        period1_end: str,
        period2_start: str,
        period2_end: str,
        hierarchy_level: str = None,
        hierarchy_id: str = None
    ) -> Dict[str, Any]:
        """
        Compare metric between two time periods.

        Args:
            metric: Metric to compare
            period1_start, period1_end: First period date range
            period2_start, period2_end: Second period date range
            hierarchy_level: Optional hierarchy level
            hierarchy_id: Optional entity ID

        Returns:
            Dictionary with comparison results
        """
        # Filter data for each period
        data = self.data.copy()

        # Apply hierarchy filter if specified
        if hierarchy_level and hierarchy_id:
            if hierarchy_level in data.columns:
                data = data[data[hierarchy_level] == hierarchy_id]
            elif f'{hierarchy_level}_id' in data.columns:
                data = data[data[f'{hierarchy_level}_id'] == hierarchy_id]

        period1_data = data[
            (data[self.date_column] >= period1_start) &
            (data[self.date_column] <= period1_end)
        ][metric].dropna()

        period2_data = data[
            (data[self.date_column] >= period2_start) &
            (data[self.date_column] <= period2_end)
        ][metric].dropna()

        if period1_data.empty or period2_data.empty:
            return {'error': 'Insufficient data for comparison'}

        # Calculate statistics for each period
        period1_stats = {
            'mean': period1_data.mean(),
            'std': period1_data.std(),
            'count': len(period1_data),
            'min': period1_data.min(),
            'max': period1_data.max(),
            'median': period1_data.median()
        }

        period2_stats = {
            'mean': period2_data.mean(),
            'std': period2_data.std(),
            'count': len(period2_data),
            'min': period2_data.min(),
            'max': period2_data.max(),
            'median': period2_data.median()
        }

        # Calculate differences
        mean_change = period2_stats['mean'] - period1_stats['mean']
        percent_change = (mean_change / period1_stats['mean']) * 100 if period1_stats['mean'] != 0 else 0

        # Statistical test
        if len(period1_data) >= 3 and len(period2_data) >= 3:
            t_stat, p_value = stats.ttest_ind(period1_data, period2_data)
            is_significant = p_value < 0.05
        else:
            t_stat, p_value, is_significant = None, None, None

        return {
            'metric': metric,
            'period1': {
                'start': period1_start,
                'end': period1_end,
                'stats': {k: round(v, 4) if isinstance(v, (int, float)) else v for k, v in period1_stats.items()}
            },
            'period2': {
                'start': period2_start,
                'end': period2_end,
                'stats': {k: round(v, 4) if isinstance(v, (int, float)) else v for k, v in period2_stats.items()}
            },
            'comparison': {
                'mean_change': round(mean_change, 4),
                'percent_change': round(percent_change, 2),
                't_statistic': round(t_stat, 4) if t_stat is not None else None,
                'p_value': round(p_value, 4) if p_value is not None else None,
                'is_significant': is_significant
            }
        }

    def detect_seasonality(
        self,
        metric: str,
        hierarchy_level: str = None,
        hierarchy_id: str = None,
        period_type: str = 'monthly'
    ) -> Dict[str, Any]:
        """
        Detect seasonal patterns in metric.

        Args:
            metric: Metric to analyze
            hierarchy_level: Optional hierarchy level
            hierarchy_id: Optional entity ID
            period_type: Type of seasonality ('monthly', 'quarterly', 'weekly')

        Returns:
            Dictionary with seasonality analysis
        """
        # Get time series data
        ts_data = self.aggregate_by_time_period(
            period='monthly' if period_type in ['monthly', 'quarterly'] else 'weekly',
            metrics=[metric],
            hierarchy_level=hierarchy_level,
            hierarchy_id=hierarchy_id
        )

        if ts_data.empty or len(ts_data) < 12:  # Need at least a year of data
            return {'error': 'Insufficient data for seasonality analysis. Need at least 12 periods.'}

        # Extract seasonal component based on period type
        if period_type == 'monthly':
            ts_data['season'] = pd.to_datetime(ts_data['period']).dt.month
            season_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                           'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        elif period_type == 'quarterly':
            ts_data['season'] = pd.to_datetime(ts_data['period']).dt.quarter
            season_labels = ['Q1', 'Q2', 'Q3', 'Q4']
        elif period_type == 'weekly':
            ts_data['season'] = pd.to_datetime(ts_data['period']).dt.dayofweek
            season_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        else:
            return {'error': f'Invalid period_type: {period_type}'}

        # Calculate seasonal statistics
        seasonal_stats = ts_data.groupby('season')[metric].agg(['mean', 'std', 'count']).reset_index()

        # Test for significant differences between seasons
        seasons = ts_data['season'].unique()
        if len(seasons) >= 3:
            # ANOVA test
            season_groups = [ts_data[ts_data['season'] == s][metric].values for s in seasons]
            f_stat, p_value = stats.f_oneway(*season_groups)
            is_seasonal = p_value < 0.05
        else:
            f_stat, p_value, is_seasonal = None, None, None

        # Calculate coefficient of variation across seasons
        seasonal_means = seasonal_stats['mean'].values
        seasonal_cv = (np.std(seasonal_means) / np.mean(seasonal_means)) * 100 if np.mean(seasonal_means) != 0 else 0

        # Find peak and trough seasons
        if not seasonal_stats.empty:
            peak_season = seasonal_stats.loc[seasonal_stats['mean'].idxmax(), 'season']
            trough_season = seasonal_stats.loc[seasonal_stats['mean'].idxmin(), 'season']
        else:
            peak_season = trough_season = None

        return {
            'metric': metric,
            'period_type': period_type,
            'hierarchy_level': hierarchy_level,
            'hierarchy_id': hierarchy_id,
            'is_seasonal': is_seasonal,
            'f_statistic': round(f_stat, 4) if f_stat is not None else None,
            'p_value': round(p_value, 4) if p_value is not None else None,
            'seasonal_cv': round(seasonal_cv, 2),
            'peak_season': season_labels[peak_season - 1] if peak_season is not None and peak_season <= len(season_labels) else None,
            'trough_season': season_labels[trough_season - 1] if trough_season is not None and trough_season <= len(season_labels) else None,
            'seasonal_stats': seasonal_stats.to_dict('records')
        }

    def analyze_categorical_distribution_over_time(
        self,
        categorical_column: str,
        period: str = 'monthly',
        hierarchy_level: str = None,
        hierarchy_id: str = None
    ) -> Dict[str, Any]:
        """
        Analyze how categorical variable distributions change over time.

        Args:
            categorical_column: Categorical column to analyze
            period: Time aggregation period
            hierarchy_level: Optional hierarchy level
            hierarchy_id: Optional entity ID

        Returns:
            Dictionary with distribution analysis over time
        """
        # Filter data if hierarchy specified
        data = self.data.copy()
        if hierarchy_level and hierarchy_id:
            if hierarchy_level in data.columns:
                data = data[data[hierarchy_level] == hierarchy_id]
            elif f'{hierarchy_level}_id' in data.columns:
                data = data[data[f'{hierarchy_level}_id'] == hierarchy_id]

        if data.empty:
            return {'error': 'No data available for analysis'}

        if categorical_column not in data.columns:
            return {'error': f'Column {categorical_column} not found in data'}

        # Determine grouping column based on period
        period_mapping = {
            'daily': self.date_column,
            'weekly': 'year_week',
            'monthly': 'year_month',
            'quarterly': 'year_quarter',
            'yearly': 'year'
        }

        if period not in period_mapping:
            raise ValueError(f"Invalid period: {period}. Choose from {list(period_mapping.keys())}")

        group_col = period_mapping[period]

        # For daily grouping
        if period == 'daily':
            data['date_only'] = data[self.date_column].dt.date
            group_col = 'date_only'

        # Calculate distributions over time
        distribution_data = data.groupby([group_col, categorical_column]).size().reset_index(name='count')

        # Calculate percentages within each time period
        total_by_period = distribution_data.groupby(group_col)['count'].transform('sum')
        distribution_data['percentage'] = (distribution_data['count'] / total_by_period) * 100

        # Pivot for easier analysis
        distribution_pivot = distribution_data.pivot(
            index=group_col,
            columns=categorical_column,
            values='percentage'
        ).fillna(0)

        # Calculate trend for each category
        category_trends = {}
        for category in distribution_pivot.columns:
            values = distribution_pivot[category].values
            x = np.arange(len(values)).reshape(-1, 1)

            if len(values) >= 3:
                model = LinearRegression()
                model.fit(x, values)
                slope = model.coef_[0]
                r2 = model.score(x, values)

                # Statistical significance
                from scipy.stats import pearsonr
                correlation, p_value = pearsonr(x.flatten(), values)

                category_trends[category] = {
                    'slope': round(slope, 4),
                    'r_squared': round(r2, 4),
                    'correlation': round(correlation, 4),
                    'p_value': round(p_value, 4),
                    'is_significant': p_value < 0.05,
                    'trend_direction': 'increasing' if slope > 0.1 else 'decreasing' if slope < -0.1 else 'stable'
                }

        return {
            'categorical_column': categorical_column,
            'period': period,
            'hierarchy_level': hierarchy_level,
            'hierarchy_id': hierarchy_id,
            'n_periods': len(distribution_pivot),
            'categories': list(distribution_pivot.columns),
            'distribution_data': distribution_data.to_dict('records'),
            'category_trends': category_trends,
            'summary_stats': {
                'most_volatile_category': max(category_trends.keys(),
                                            key=lambda x: abs(category_trends[x]['slope'])) if category_trends else None,
                'most_increasing_category': max(category_trends.keys(),
                                              key=lambda x: category_trends[x]['slope']) if category_trends else None,
                'most_decreasing_category': min(category_trends.keys(),
                                              key=lambda x: category_trends[x]['slope']) if category_trends else None
            }
        }

    def _get_default_metrics(self) -> List[str]:
        """Get default numeric metrics for time series analysis."""
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        return [col for col in numeric_cols if col in [
            'audit_rating', 'overall_score', 'efficiency_score', 'quality_score'
        ]]


def main():
    """Example usage of TimeSeriesAnalyzer."""
    pass


if __name__ == "__main__":
    main()