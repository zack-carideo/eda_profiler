"""
Statistical analysis features for audit engagement data.
Provides correlation analysis, hypothesis testing, and advanced statistical insights.
"""

import pandas as pd
import numpy as np
import warnings
from typing import Dict, List, Optional, Union, Tuple, Any
from scipy import stats
from scipy.stats import (
    ttest_ind, ttest_rel, chi2_contingency, mannwhitneyu,
    kruskal, f_oneway, pearsonr, spearmanr, normaltest,
    levene, bartlett, shapiro
)
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

warnings.filterwarnings('ignore')


class StatisticalAnalyzer:
    """Comprehensive statistical analysis for audit data."""

    def __init__(self, data: pd.DataFrame):
        """
        Initialize with audit data.

        Args:
            data: DataFrame with audit engagement data
        """
        self.data = data.copy()
        self.numeric_columns = self._get_numeric_columns()
        self.categorical_columns = self._get_categorical_columns()

    def _get_numeric_columns(self) -> List[str]:
        """Get numeric columns suitable for statistical analysis."""
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()

        # Exclude date-related and ID columns
        exclude_patterns = ['_id', 'year', 'month', 'day', 'quarter', 'week']
        filtered_cols = []

        for col in numeric_cols:
            if not any(pattern in col.lower() for pattern in exclude_patterns):
                filtered_cols.append(col)

        return filtered_cols

    def _get_categorical_columns(self) -> List[str]:
        """Get categorical columns suitable for statistical analysis."""
        categorical_cols = []

        for col in self.data.columns:
            if self.data[col].dtype == 'object' or self.data[col].dtype.name == 'category':
                # Exclude text columns (those with long strings)
                if self.data[col].astype(str).str.len().mean() < 50:  # Arbitrary threshold
                    categorical_cols.append(col)

        return categorical_cols

    def correlation_analysis(
        self,
        method: str = 'pearson',
        min_correlation: float = 0.3,
        hierarchy_level: str = None,
        hierarchy_id: str = None
    ) -> Dict[str, Any]:
        """
        Perform comprehensive correlation analysis.

        Args:
            method: Correlation method ('pearson', 'spearman', 'kendall')
            min_correlation: Minimum correlation threshold for reporting
            hierarchy_level: Optional hierarchy level filter
            hierarchy_id: Optional specific entity ID

        Returns:
            Dictionary with correlation analysis results
        """
        # Filter data if hierarchy specified
        data = self.data.copy()
        if hierarchy_level and hierarchy_id:
            if hierarchy_level in data.columns:
                data = data[data[hierarchy_level] == hierarchy_id]

        if data.empty:
            return {'error': 'No data available for correlation analysis'}

        # Get numeric data
        numeric_data = data[self.numeric_columns].dropna()

        if numeric_data.empty or len(numeric_data.columns) < 2:
            return {'error': 'Insufficient numeric data for correlation analysis'}

        # Calculate correlation matrix
        if method == 'pearson':
            corr_matrix = numeric_data.corr(method='pearson')
        elif method == 'spearman':
            corr_matrix = numeric_data.corr(method='spearman')
        elif method == 'kendall':
            corr_matrix = numeric_data.corr(method='kendall')
        else:
            return {'error': f'Invalid correlation method: {method}'}

        # Find significant correlations
        significant_correlations = []

        for i, col1 in enumerate(corr_matrix.columns):
            for j, col2 in enumerate(corr_matrix.columns):
                if i < j:  # Avoid duplicates and self-correlation
                    corr_value = corr_matrix.loc[col1, col2]

                    if abs(corr_value) >= min_correlation:
                        # Calculate p-value
                        if method == 'pearson':
                            _, p_value = pearsonr(numeric_data[col1], numeric_data[col2])
                        elif method == 'spearman':
                            _, p_value = spearmanr(numeric_data[col1], numeric_data[col2])
                        else:
                            p_value = None  # Kendall tau p-value calculation is more complex

                        significant_correlations.append({
                            'variable1': col1,
                            'variable2': col2,
                            'correlation': round(corr_value, 4),
                            'abs_correlation': round(abs(corr_value), 4),
                            'p_value': round(p_value, 4) if p_value is not None else None,
                            'is_significant': p_value < 0.05 if p_value is not None else None,
                            'strength': self._interpret_correlation_strength(abs(corr_value))
                        })

        # Sort by absolute correlation value
        significant_correlations.sort(key=lambda x: x['abs_correlation'], reverse=True)

        # Summary statistics
        summary_stats = {
            'total_variables': len(numeric_data.columns),
            'total_pairs': len(numeric_data.columns) * (len(numeric_data.columns) - 1) // 2,
            'significant_correlations': len(significant_correlations),
            'method': method,
            'min_correlation_threshold': min_correlation,
            'strongest_correlation': significant_correlations[0] if significant_correlations else None,
            'mean_abs_correlation': np.mean([abs(corr_matrix.values[i, j])
                                           for i in range(len(corr_matrix))
                                           for j in range(i+1, len(corr_matrix))])
        }

        return {
            'summary_stats': summary_stats,
            'significant_correlations': significant_correlations,
            'correlation_matrix': corr_matrix.round(4).to_dict(),
            'hierarchy_level': hierarchy_level,
            'hierarchy_id': hierarchy_id
        }

    def _interpret_correlation_strength(self, abs_corr: float) -> str:
        """Interpret correlation strength."""
        if abs_corr >= 0.8:
            return 'very_strong'
        elif abs_corr >= 0.6:
            return 'strong'
        elif abs_corr >= 0.4:
            return 'moderate'
        elif abs_corr >= 0.2:
            return 'weak'
        else:
            return 'very_weak'

    def hypothesis_testing(
        self,
        test_type: str,
        variable1: str,
        variable2: str = None,
        grouping_variable: str = None,
        alpha: float = 0.05
    ) -> Dict[str, Any]:
        """
        Perform various hypothesis tests.

        Args:
            test_type: Type of test ('t_test_ind', 't_test_rel', 'anova', 'chi_square', 'mann_whitney')
            variable1: Primary variable for testing
            variable2: Secondary variable (for paired tests)
            grouping_variable: Grouping variable (for group comparisons)
            alpha: Significance level

        Returns:
            Dictionary with test results
        """
        if variable1 not in self.data.columns:
            return {'error': f'Variable {variable1} not found in data'}

        data = self.data.copy()

        if test_type == 't_test_ind':
            # Independent t-test
            if grouping_variable is None:
                return {'error': 'Grouping variable required for independent t-test'}

            groups = data[grouping_variable].unique()
            if len(groups) != 2:
                return {'error': 'Grouping variable must have exactly 2 groups for t-test'}

            group1_data = data[data[grouping_variable] == groups[0]][variable1].dropna()
            group2_data = data[data[grouping_variable] == groups[1]][variable1].dropna()

            if len(group1_data) < 2 or len(group2_data) < 2:
                return {'error': 'Insufficient data in one or both groups'}

            # Perform test
            t_stat, p_value = ttest_ind(group1_data, group2_data)

            # Effect size (Cohen's d)
            pooled_std = np.sqrt(((len(group1_data) - 1) * group1_data.var() +
                                 (len(group2_data) - 1) * group2_data.var()) /
                                (len(group1_data) + len(group2_data) - 2))
            cohens_d = (group1_data.mean() - group2_data.mean()) / pooled_std

            return {
                'test_type': 't_test_ind',
                'variable': variable1,
                'grouping_variable': grouping_variable,
                'groups': groups.tolist(),
                'group1_stats': {
                    'name': groups[0],
                    'n': len(group1_data),
                    'mean': group1_data.mean(),
                    'std': group1_data.std()
                },
                'group2_stats': {
                    'name': groups[1],
                    'n': len(group2_data),
                    'mean': group2_data.mean(),
                    'std': group2_data.std()
                },
                'test_statistic': round(t_stat, 4),
                'p_value': round(p_value, 4),
                'is_significant': p_value < alpha,
                'cohens_d': round(cohens_d, 4),
                'effect_size_interpretation': self._interpret_effect_size(abs(cohens_d)),
                'alpha': alpha
            }

        elif test_type == 'anova':
            # One-way ANOVA
            if grouping_variable is None:
                return {'error': 'Grouping variable required for ANOVA'}

            groups = data[grouping_variable].unique()
            if len(groups) < 3:
                return {'error': 'Need at least 3 groups for ANOVA'}

            group_data = []
            group_stats = []

            for group in groups:
                group_values = data[data[grouping_variable] == group][variable1].dropna()
                if len(group_values) < 2:
                    continue
                group_data.append(group_values)
                group_stats.append({
                    'group': group,
                    'n': len(group_values),
                    'mean': group_values.mean(),
                    'std': group_values.std()
                })

            if len(group_data) < 3:
                return {'error': 'Insufficient data in groups for ANOVA'}

            # Perform ANOVA
            f_stat, p_value = f_oneway(*group_data)

            # Calculate eta-squared (effect size)
            overall_mean = data[variable1].mean()
            ss_between = sum(len(group) * (group.mean() - overall_mean)**2 for group in group_data)
            ss_total = sum((data[variable1] - overall_mean)**2)
            eta_squared = ss_between / ss_total

            return {
                'test_type': 'anova',
                'variable': variable1,
                'grouping_variable': grouping_variable,
                'n_groups': len(group_data),
                'group_stats': group_stats,
                'f_statistic': round(f_stat, 4),
                'p_value': round(p_value, 4),
                'is_significant': p_value < alpha,
                'eta_squared': round(eta_squared, 4),
                'effect_size_interpretation': self._interpret_eta_squared(eta_squared),
                'alpha': alpha
            }

        elif test_type == 'chi_square':
            # Chi-square test of independence
            if variable2 is None:
                return {'error': 'Second variable required for chi-square test'}

            if variable1 not in self.categorical_columns or variable2 not in self.categorical_columns:
                return {'error': 'Both variables must be categorical for chi-square test'}

            # Create contingency table
            contingency_table = pd.crosstab(data[variable1], data[variable2])

            if contingency_table.empty:
                return {'error': 'No data available for contingency table'}

            # Perform chi-square test
            chi2_stat, p_value, dof, expected = chi2_contingency(contingency_table)

            # Calculate Cramér's V (effect size)
            n = contingency_table.sum().sum()
            cramers_v = np.sqrt(chi2_stat / (n * (min(contingency_table.shape) - 1)))

            return {
                'test_type': 'chi_square',
                'variable1': variable1,
                'variable2': variable2,
                'contingency_table': contingency_table.to_dict(),
                'chi2_statistic': round(chi2_stat, 4),
                'p_value': round(p_value, 4),
                'degrees_of_freedom': dof,
                'is_significant': p_value < alpha,
                'cramers_v': round(cramers_v, 4),
                'effect_size_interpretation': self._interpret_cramers_v(cramers_v),
                'alpha': alpha
            }

        elif test_type == 'mann_whitney':
            # Mann-Whitney U test (non-parametric alternative to t-test)
            if grouping_variable is None:
                return {'error': 'Grouping variable required for Mann-Whitney test'}

            groups = data[grouping_variable].unique()
            if len(groups) != 2:
                return {'error': 'Grouping variable must have exactly 2 groups'}

            group1_data = data[data[grouping_variable] == groups[0]][variable1].dropna()
            group2_data = data[data[grouping_variable] == groups[1]][variable1].dropna()

            if len(group1_data) < 2 or len(group2_data) < 2:
                return {'error': 'Insufficient data in one or both groups'}

            # Perform test
            u_stat, p_value = mannwhitneyu(group1_data, group2_data, alternative='two-sided')

            # Effect size (rank-biserial correlation)
            r = 1 - (2 * u_stat) / (len(group1_data) * len(group2_data))

            return {
                'test_type': 'mann_whitney',
                'variable': variable1,
                'grouping_variable': grouping_variable,
                'groups': groups.tolist(),
                'group1_stats': {
                    'name': groups[0],
                    'n': len(group1_data),
                    'median': group1_data.median(),
                    'iqr': group1_data.quantile(0.75) - group1_data.quantile(0.25)
                },
                'group2_stats': {
                    'name': groups[1],
                    'n': len(group2_data),
                    'median': group2_data.median(),
                    'iqr': group2_data.quantile(0.75) - group2_data.quantile(0.25)
                },
                'u_statistic': round(u_stat, 4),
                'p_value': round(p_value, 4),
                'is_significant': p_value < alpha,
                'rank_biserial_r': round(r, 4),
                'effect_size_interpretation': self._interpret_rank_biserial(abs(r)),
                'alpha': alpha
            }

        else:
            return {'error': f'Unsupported test type: {test_type}'}

    def _interpret_effect_size(self, cohens_d: float) -> str:
        """Interpret Cohen's d effect size."""
        if cohens_d >= 0.8:
            return 'large'
        elif cohens_d >= 0.5:
            return 'medium'
        elif cohens_d >= 0.2:
            return 'small'
        else:
            return 'negligible'

    def _interpret_eta_squared(self, eta_squared: float) -> str:
        """Interpret eta-squared effect size."""
        if eta_squared >= 0.14:
            return 'large'
        elif eta_squared >= 0.06:
            return 'medium'
        elif eta_squared >= 0.01:
            return 'small'
        else:
            return 'negligible'

    def _interpret_cramers_v(self, cramers_v: float) -> str:
        """Interpret Cramér's V effect size."""
        if cramers_v >= 0.5:
            return 'large'
        elif cramers_v >= 0.3:
            return 'medium'
        elif cramers_v >= 0.1:
            return 'small'
        else:
            return 'negligible'

    def _interpret_rank_biserial(self, r: float) -> str:
        """Interpret rank-biserial correlation effect size."""
        if r >= 0.7:
            return 'large'
        elif r >= 0.5:
            return 'medium'
        elif r >= 0.3:
            return 'small'
        else:
            return 'negligible'

    def normality_testing(
        self,
        variables: List[str] = None,
        test_method: str = 'shapiro',
        alpha: float = 0.05
    ) -> Dict[str, Any]:
        """
        Test normality of variables.

        Args:
            variables: List of variables to test (default: all numeric)
            test_method: Test method ('shapiro', 'normaltest')
            alpha: Significance level

        Returns:
            Dictionary with normality test results
        """
        if variables is None:
            variables = self.numeric_columns

        # Filter valid variables
        valid_variables = [var for var in variables if var in self.data.columns]

        if not valid_variables:
            return {'error': 'No valid variables for normality testing'}

        results = []

        for variable in valid_variables:
            var_data = self.data[variable].dropna()

            if len(var_data) < 3:
                continue

            if test_method == 'shapiro':
                # Shapiro-Wilk test (good for small samples)
                if len(var_data) > 5000:
                    # Shapiro-Wilk not suitable for large samples
                    stat, p_value = normaltest(var_data)
                    method_used = 'normaltest'
                else:
                    stat, p_value = shapiro(var_data)
                    method_used = 'shapiro'
            elif test_method == 'normaltest':
                # D'Agostino's normality test
                stat, p_value = normaltest(var_data)
                method_used = 'normaltest'
            else:
                continue

            # Calculate descriptive statistics
            skewness = stats.skew(var_data)
            kurtosis = stats.kurtosis(var_data)

            results.append({
                'variable': variable,
                'method': method_used,
                'n_observations': len(var_data),
                'test_statistic': round(stat, 4),
                'p_value': round(p_value, 4),
                'is_normal': p_value >= alpha,
                'skewness': round(skewness, 4),
                'kurtosis': round(kurtosis, 4),
                'mean': round(var_data.mean(), 4),
                'std': round(var_data.std(), 4),
                'median': round(var_data.median(), 4)
            })

        # Summary
        normal_count = sum(1 for r in results if r['is_normal'])
        non_normal_count = len(results) - normal_count

        summary = {
            'total_variables_tested': len(results),
            'normal_variables': normal_count,
            'non_normal_variables': non_normal_count,
            'percentage_normal': round((normal_count / len(results)) * 100, 2) if results else 0,
            'test_method': test_method,
            'alpha': alpha
        }

        return {
            'summary': summary,
            'detailed_results': results
        }

    def distribution_analysis(
        self,
        variable: str,
        hierarchy_level: str = None,
        hierarchy_id: str = None
    ) -> Dict[str, Any]:
        """
        Comprehensive distribution analysis for a variable.

        Args:
            variable: Variable to analyze
            hierarchy_level: Optional hierarchy level filter
            hierarchy_id: Optional specific entity ID

        Returns:
            Dictionary with distribution analysis
        """
        if variable not in self.data.columns:
            return {'error': f'Variable {variable} not found in data'}

        # Filter data if hierarchy specified
        data = self.data.copy()
        if hierarchy_level and hierarchy_id:
            if hierarchy_level in data.columns:
                data = data[data[hierarchy_level] == hierarchy_id]

        var_data = data[variable].dropna()

        if var_data.empty:
            return {'error': 'No data available for distribution analysis'}

        # Basic descriptive statistics
        desc_stats = {
            'count': len(var_data),
            'mean': var_data.mean(),
            'median': var_data.median(),
            'mode': var_data.mode().iloc[0] if not var_data.mode().empty else None,
            'std': var_data.std(),
            'variance': var_data.var(),
            'min': var_data.min(),
            'max': var_data.max(),
            'range': var_data.max() - var_data.min(),
            'q25': var_data.quantile(0.25),
            'q75': var_data.quantile(0.75),
            'iqr': var_data.quantile(0.75) - var_data.quantile(0.25),
            'skewness': stats.skew(var_data),
            'kurtosis': stats.kurtosis(var_data)
        }

        # Round numeric values
        desc_stats = {k: round(v, 4) if isinstance(v, (int, float)) else v
                     for k, v in desc_stats.items()}

        # Normality test
        if len(var_data) >= 3:
            if len(var_data) <= 5000:
                norm_stat, norm_p = shapiro(var_data)
                norm_test = 'shapiro'
            else:
                norm_stat, norm_p = normaltest(var_data)
                norm_test = 'normaltest'

            normality = {
                'test_method': norm_test,
                'test_statistic': round(norm_stat, 4),
                'p_value': round(norm_p, 4),
                'is_normal': norm_p >= 0.05
            }
        else:
            normality = {'error': 'Insufficient data for normality test'}

        # Outlier detection using IQR method
        q1 = var_data.quantile(0.25)
        q3 = var_data.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = var_data[(var_data < lower_bound) | (var_data > upper_bound)]
        outlier_info = {
            'n_outliers': len(outliers),
            'outlier_percentage': round((len(outliers) / len(var_data)) * 100, 2),
            'lower_bound': round(lower_bound, 4),
            'upper_bound': round(upper_bound, 4),
            'outlier_values': outliers.tolist() if len(outliers) <= 20 else outliers.head(20).tolist()
        }

        return {
            'variable': variable,
            'hierarchy_level': hierarchy_level,
            'hierarchy_id': hierarchy_id,
            'descriptive_statistics': desc_stats,
            'normality_test': normality,
            'outlier_analysis': outlier_info
        }

    def pca_analysis(
        self,
        variables: List[str] = None,
        n_components: int = None,
        hierarchy_level: str = None
    ) -> Dict[str, Any]:
        """
        Perform Principal Component Analysis.

        Args:
            variables: List of variables for PCA (default: all numeric)
            n_components: Number of components to extract
            hierarchy_level: Optional hierarchy level for coloring

        Returns:
            Dictionary with PCA results
        """
        if variables is None:
            variables = self.numeric_columns

        # Filter valid variables
        valid_variables = [var for var in variables if var in self.data.columns]

        if len(valid_variables) < 2:
            return {'error': 'Need at least 2 variables for PCA'}

        # Prepare data
        pca_data = self.data[valid_variables].dropna()

        if pca_data.empty:
            return {'error': 'No data available for PCA after removing missing values'}

        # Standardize the data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(pca_data)

        # Determine number of components
        if n_components is None:
            n_components = min(len(valid_variables), len(pca_data))

        # Perform PCA
        pca = PCA(n_components=n_components)
        pca_result = pca.fit_transform(scaled_data)

        # Create results DataFrame
        pca_df = pd.DataFrame(
            pca_result,
            columns=[f'PC{i+1}' for i in range(n_components)],
            index=pca_data.index
        )

        # Component loadings
        loadings = pd.DataFrame(
            pca.components_.T,
            columns=[f'PC{i+1}' for i in range(n_components)],
            index=valid_variables
        )

        # Explained variance
        explained_variance = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance)

        # Summary statistics
        summary = {
            'n_components': n_components,
            'n_variables': len(valid_variables),
            'n_observations': len(pca_data),
            'explained_variance_ratio': explained_variance.round(4).tolist(),
            'cumulative_variance_ratio': cumulative_variance.round(4).tolist(),
            'total_variance_explained': round(cumulative_variance[-1], 4)
        }

        # Component interpretation (variables with highest absolute loadings)
        component_interpretation = {}
        for i in range(n_components):
            pc_name = f'PC{i+1}'
            pc_loadings = loadings[pc_name].abs().sort_values(ascending=False)
            top_variables = pc_loadings.head(3)

            component_interpretation[pc_name] = {
                'explained_variance': round(explained_variance[i], 4),
                'top_contributing_variables': [
                    {
                        'variable': var,
                        'loading': round(loadings.loc[var, pc_name], 4),
                        'abs_loading': round(abs(loadings.loc[var, pc_name]), 4)
                    }
                    for var in top_variables.index
                ]
            }

        return {
            'summary': summary,
            'component_scores': pca_df.to_dict('records'),
            'loadings': loadings.round(4).to_dict(),
            'component_interpretation': component_interpretation,
            'variables_used': valid_variables
        }

    def cluster_analysis(
        self,
        variables: List[str] = None,
        n_clusters: int = 3,
        hierarchy_level: str = None
    ) -> Dict[str, Any]:
        """
        Perform K-means clustering analysis.

        Args:
            variables: List of variables for clustering
            n_clusters: Number of clusters
            hierarchy_level: Optional hierarchy level for analysis

        Returns:
            Dictionary with clustering results
        """
        if variables is None:
            variables = self.numeric_columns

        # Filter valid variables
        valid_variables = [var for var in variables if var in self.data.columns]

        if len(valid_variables) < 2:
            return {'error': 'Need at least 2 variables for clustering'}

        # Prepare data
        cluster_data = self.data[valid_variables].dropna()

        if cluster_data.empty:
            return {'error': 'No data available for clustering'}

        if len(cluster_data) < n_clusters:
            return {'error': f'Not enough observations for {n_clusters} clusters'}

        # Standardize the data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(cluster_data)

        # Perform K-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(scaled_data)

        # Add cluster labels to original data
        cluster_data_with_labels = cluster_data.copy()
        cluster_data_with_labels['cluster'] = cluster_labels

        # Cluster statistics
        cluster_stats = []
        for cluster_id in range(n_clusters):
            cluster_mask = cluster_labels == cluster_id
            cluster_subset = cluster_data[cluster_mask]

            stats_dict = {
                'cluster_id': cluster_id,
                'size': len(cluster_subset),
                'percentage': round((len(cluster_subset) / len(cluster_data)) * 100, 2)
            }

            # Calculate mean values for each variable
            for var in valid_variables:
                stats_dict[f'{var}_mean'] = round(cluster_subset[var].mean(), 4)
                stats_dict[f'{var}_std'] = round(cluster_subset[var].std(), 4)

            cluster_stats.append(stats_dict)

        # Calculate inertia (within-cluster sum of squares)
        inertia = kmeans.inertia_

        # Summary
        summary = {
            'n_clusters': n_clusters,
            'n_variables': len(valid_variables),
            'n_observations': len(cluster_data),
            'inertia': round(inertia, 4),
            'variables_used': valid_variables
        }

        return {
            'summary': summary,
            'cluster_statistics': cluster_stats,
            'cluster_assignments': list(zip(cluster_data.index.tolist(), cluster_labels.tolist())),
            'cluster_centers': kmeans.cluster_centers_.round(4).tolist()
        }


def main():
    """Example usage of StatisticalAnalyzer."""
    pass


if __name__ == "__main__":
    main()