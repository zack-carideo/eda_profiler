"""
Hierarchical drill-down analysis framework for audit engagement data.
Provides flexible aggregation and drill-down capabilities across organizational levels.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple, Any
from dataclasses import dataclass
import warnings

warnings.filterwarnings('ignore')


@dataclass
class HierarchyLevel:
    """Represents a level in the organizational hierarchy."""
    name: str
    id_column: str
    display_column: Optional[str] = None
    parent_level: Optional['HierarchyLevel'] = None

    def __post_init__(self):
        if self.display_column is None:
            self.display_column = self.id_column


class HierarchyAnalyzer:
    """Core class for hierarchical drill-down analysis."""

    def __init__(self, data: pd.DataFrame, hierarchy_config: Dict[str, str] = None):
        """
        Initialize with audit data and hierarchy configuration.

        Args:
            data: DataFrame with audit engagement data
            hierarchy_config: Dictionary mapping level names to column names
                             Default: standard audit hierarchy
        """
        self.data = data.copy()
        self.hierarchy_config = hierarchy_config or self._get_default_hierarchy()
        self.hierarchy_levels = self._build_hierarchy_levels()

        # Cache for aggregated data to improve performance
        self._aggregation_cache = {}

        # Validate data and hierarchy
        self._validate_data()

    def _get_default_hierarchy(self) -> Dict[str, str]:
        """Default hierarchy configuration for audit data."""
        return {
            'lob': 'lob',
            'region': 'region',
            'office': 'office',
            'partner': 'partner_id',
            'manager': 'manager_id',
            'auditor': 'auditor_id',
            'engagement': 'engagement_id'
        }

    def _build_hierarchy_levels(self) -> Dict[str, HierarchyLevel]:
        """Build hierarchy level objects."""
        levels = {}
        level_order = list(self.hierarchy_config.keys())

        for i, (level_name, column_name) in enumerate(self.hierarchy_config.items()):
            parent = levels[level_order[i-1]] if i > 0 else None

            # Determine display column (prefer non-ID versions)
            display_col = column_name
            if column_name.endswith('_id') and column_name[:-3] in self.data.columns:
                display_col = column_name[:-3]

            levels[level_name] = HierarchyLevel(
                name=level_name,
                id_column=column_name,
                display_column=display_col,
                parent_level=parent
            )

        return levels

    def _validate_data(self):
        """Validate that required columns exist in data."""
        missing_cols = []
        for level_name, level in self.hierarchy_levels.items():
            if level.id_column not in self.data.columns:
                missing_cols.append(level.id_column)
            if level.display_column not in self.data.columns and level.display_column != level.id_column:
                missing_cols.append(level.display_column)

        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

    def get_hierarchy_summary(self) -> pd.DataFrame:
        """Get summary statistics for each hierarchy level."""
        summary_data = []

        for level_name, level in self.hierarchy_levels.items():
            unique_count = self.data[level.id_column].nunique()
            total_engagements = len(self.data)
            avg_engagements_per_entity = total_engagements / unique_count if unique_count > 0 else 0

            summary_data.append({
                'level': level_name,
                'unique_entities': unique_count,
                'total_engagements': total_engagements,
                'avg_engagements_per_entity': round(avg_engagements_per_entity, 2)
            })

        return pd.DataFrame(summary_data)

    def aggregate_by_level(
        self,
        level: str,
        metrics: List[str] = None,
        date_range: Tuple[str, str] = None,
        filters: Dict[str, Any] = None,
        aggregation_functions: Dict[str, str] = None
    ) -> pd.DataFrame:
        """
        Aggregate data at specified hierarchy level.

        Args:
            level: Hierarchy level to aggregate by
            metrics: List of numeric columns to aggregate
            date_range: Tuple of (start_date, end_date) for filtering
            filters: Dictionary of column: value filters
            aggregation_functions: Dictionary of metric: function mappings

        Returns:
            DataFrame with aggregated metrics by level
        """
        if level not in self.hierarchy_levels:
            raise ValueError(f"Invalid level: {level}. Available levels: {list(self.hierarchy_levels.keys())}")

        # Create cache key
        cache_key = self._create_cache_key(level, metrics, date_range, filters, aggregation_functions)
        if cache_key in self._aggregation_cache:
            return self._aggregation_cache[cache_key].copy()

        # Apply filters
        filtered_data = self._apply_filters(self.data, date_range, filters)

        if filtered_data.empty:
            return pd.DataFrame()

        # Default metrics if not specified
        if metrics is None:
            metrics = self._get_default_metrics()

        # Default aggregation functions
        if aggregation_functions is None:
            aggregation_functions = self._get_default_aggregations()

        # Get level configuration
        level_config = self.hierarchy_levels[level]

        # Prepare groupby columns
        group_cols = [level_config.id_column]
        if level_config.display_column != level_config.id_column:
            group_cols.append(level_config.display_column)

        # Create aggregation dictionary
        agg_dict = {}
        for metric in metrics:
            if metric in filtered_data.columns:
                func = aggregation_functions.get(metric, 'mean')
                agg_dict[metric] = func

        # Add count using size() which doesn't require specifying a column
        # We'll add this after the main aggregation

        # Perform aggregation
        try:
            # First do the metric aggregations
            if agg_dict:
                if len(group_cols) == 1:
                    grouped = filtered_data.groupby(group_cols[0]).agg(agg_dict).reset_index()
                else:
                    grouped = filtered_data.groupby(group_cols).agg(agg_dict).reset_index()
            else:
                # If no metrics to aggregate, just get unique groups
                if len(group_cols) == 1:
                    grouped = filtered_data.groupby(group_cols[0]).size().reset_index(name='temp_count')
                    grouped.drop('temp_count', axis=1, inplace=True)
                else:
                    grouped = filtered_data.groupby(group_cols).size().reset_index(name='temp_count')
                    grouped.drop('temp_count', axis=1, inplace=True)

            # Add engagement count
            if len(group_cols) == 1:
                count_data = filtered_data.groupby(group_cols[0]).size().reset_index(name='engagement_count')
                grouped = grouped.merge(count_data, on=group_cols[0], how='left')
            else:
                count_data = filtered_data.groupby(group_cols).size().reset_index(name='engagement_count')
                grouped = grouped.merge(count_data, on=group_cols, how='left')

            # Flatten column names if needed
            if isinstance(grouped.columns, pd.MultiIndex):
                grouped.columns = [col[0] if col[1] == '' else f"{col[0]}_{col[1]}" for col in grouped.columns]

            # Add level information
            grouped['hierarchy_level'] = level

            # Cache result
            self._aggregation_cache[cache_key] = grouped.copy()

            return grouped

        except Exception as e:
            print(f"Error during aggregation: {e}")
            return pd.DataFrame()

    def drill_down(
        self,
        parent_level: str,
        parent_id: str,
        child_level: str = None,
        metrics: List[str] = None,
        date_range: Tuple[str, str] = None,
        top_n: int = None
    ) -> pd.DataFrame:
        """
        Drill down from parent level to child level for specific entity.

        Args:
            parent_level: Parent hierarchy level
            parent_id: Specific entity ID at parent level
            child_level: Child level to drill down to (next level if None)
            metrics: Metrics to include in drill-down
            date_range: Date range filter
            top_n: Limit to top N performers (by first metric)

        Returns:
            DataFrame with child level aggregations
        """
        # Validate parent level
        if parent_level not in self.hierarchy_levels:
            raise ValueError(f"Invalid parent level: {parent_level}")

        # Determine child level
        if child_level is None:
            child_level = self._get_next_level(parent_level)
            if child_level is None:
                raise ValueError(f"No child level available for {parent_level}")

        if child_level not in self.hierarchy_levels:
            raise ValueError(f"Invalid child level: {child_level}")

        # Filter data for specific parent entity
        parent_col = self.hierarchy_levels[parent_level].id_column
        filtered_data = self.data[self.data[parent_col] == parent_id]

        if filtered_data.empty:
            return pd.DataFrame()

        # Apply additional filters
        filtered_data = self._apply_filters(filtered_data, date_range)

        # Get child level aggregation
        temp_analyzer = HierarchyAnalyzer(filtered_data, self.hierarchy_config)
        result = temp_analyzer.aggregate_by_level(child_level, metrics)

        # Add parent context
        result['parent_level'] = parent_level
        result['parent_id'] = parent_id

        # Apply top_n filtering if specified
        if top_n and not result.empty and metrics:
            sort_metric = metrics[0]
            if sort_metric in result.columns:
                result = result.nlargest(top_n, sort_metric)

        return result

    def get_entity_details(
        self,
        level: str,
        entity_id: str,
        date_range: Tuple[str, str] = None
    ) -> Dict[str, Any]:
        """
        Get detailed information for specific entity.

        Args:
            level: Hierarchy level
            entity_id: Entity identifier
            date_range: Date range filter

        Returns:
            Dictionary with entity details and metrics
        """
        if level not in self.hierarchy_levels:
            raise ValueError(f"Invalid level: {level}")

        level_config = self.hierarchy_levels[level]
        entity_data = self.data[self.data[level_config.id_column] == entity_id]

        if entity_data.empty:
            return {'error': f'No data found for {level} {entity_id}'}

        # Apply date filter
        entity_data = self._apply_filters(entity_data, date_range)

        if entity_data.empty:
            return {'error': f'No data found for {level} {entity_id} in specified date range'}

        # Calculate summary metrics
        numeric_cols = entity_data.select_dtypes(include=[np.number]).columns
        summary_metrics = {}

        for col in numeric_cols:
            if col in ['audit_rating', 'overall_score', 'efficiency_score', 'quality_score']:
                summary_metrics[f'{col}_mean'] = entity_data[col].mean()
                summary_metrics[f'{col}_std'] = entity_data[col].std()
                summary_metrics[f'{col}_min'] = entity_data[col].min()
                summary_metrics[f'{col}_max'] = entity_data[col].max()

        # Get hierarchy context
        hierarchy_context = {}
        for level_name, level_obj in self.hierarchy_levels.items():
            if level_obj.id_column in entity_data.columns:
                unique_vals = entity_data[level_obj.id_column].unique()
                hierarchy_context[level_name] = unique_vals.tolist()

        return {
            'entity_id': entity_id,
            'level': level,
            'total_engagements': len(entity_data),
            'date_range': {
                'start': entity_data['engagement_start_date'].min(),
                'end': entity_data['engagement_end_date'].max()
            },
            'summary_metrics': summary_metrics,
            'hierarchy_context': hierarchy_context,
            'engagement_types': entity_data['engagement_type'].value_counts().to_dict(),
            'feedback_distribution': entity_data['aic_feedback'].value_counts().to_dict()
        }

    def compare_entities(
        self,
        level: str,
        entity_ids: List[str],
        metrics: List[str] = None,
        date_range: Tuple[str, str] = None
    ) -> pd.DataFrame:
        """
        Compare multiple entities at the same hierarchy level.

        Args:
            level: Hierarchy level
            entity_ids: List of entity IDs to compare
            metrics: Metrics to compare
            date_range: Date range filter

        Returns:
            DataFrame with comparison metrics
        """
        if level not in self.hierarchy_levels:
            raise ValueError(f"Invalid level: {level}")

        if metrics is None:
            metrics = self._get_default_metrics()

        level_config = self.hierarchy_levels[level]
        comparison_data = []

        for entity_id in entity_ids:
            entity_data = self.data[self.data[level_config.id_column] == entity_id]
            entity_data = self._apply_filters(entity_data, date_range)

            if not entity_data.empty:
                entity_metrics = {'entity_id': entity_id}

                for metric in metrics:
                    if metric in entity_data.columns:
                        entity_metrics[f'{metric}_mean'] = entity_data[metric].mean()
                        entity_metrics[f'{metric}_count'] = len(entity_data)

                comparison_data.append(entity_metrics)

        return pd.DataFrame(comparison_data)

    def _get_next_level(self, current_level: str) -> Optional[str]:
        """Get the next level in hierarchy."""
        levels = list(self.hierarchy_levels.keys())
        try:
            current_idx = levels.index(current_level)
            return levels[current_idx + 1] if current_idx < len(levels) - 1 else None
        except ValueError:
            return None

    def _get_default_metrics(self) -> List[str]:
        """Get default numeric metrics for aggregation."""
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        return [col for col in numeric_cols if col in [
            'audit_rating', 'overall_score', 'efficiency_score', 'quality_score'
        ]]

    def _get_default_aggregations(self) -> Dict[str, str]:
        """Default aggregation functions for metrics."""
        return {
            'audit_rating': 'mean',
            'overall_score': 'mean',
            'efficiency_score': 'mean',
            'quality_score': 'mean'
        }

    def _apply_filters(
        self,
        data: pd.DataFrame,
        date_range: Tuple[str, str] = None,
        filters: Dict[str, Any] = None
    ) -> pd.DataFrame:
        """Apply date and other filters to data."""
        filtered_data = data.copy()

        # Apply date range filter
        if date_range and len(date_range) == 2:
            start_date, end_date = date_range
            if 'engagement_start_date' in filtered_data.columns:
                filtered_data = filtered_data[
                    (filtered_data['engagement_start_date'] >= start_date) &
                    (filtered_data['engagement_start_date'] <= end_date)
                ]

        # Apply other filters
        if filters:
            for column, value in filters.items():
                if column in filtered_data.columns:
                    if isinstance(value, list):
                        filtered_data = filtered_data[filtered_data[column].isin(value)]
                    else:
                        filtered_data = filtered_data[filtered_data[column] == value]

        return filtered_data

    def _create_cache_key(self, level, metrics, date_range, filters, aggregation_functions) -> str:
        """Create cache key for aggregation results."""
        key_parts = [
            level,
            str(sorted(metrics)) if metrics else 'default',
            str(date_range) if date_range else 'no_date',
            str(sorted(filters.items())) if filters else 'no_filters',
            str(sorted(aggregation_functions.items())) if aggregation_functions else 'default_agg'
        ]
        return '|'.join(key_parts)

    def clear_cache(self):
        """Clear aggregation cache."""
        self._aggregation_cache.clear()


def main():
    """Example usage of HierarchyAnalyzer."""
    # This would be called from main analysis script
    pass


if __name__ == "__main__":
    main()