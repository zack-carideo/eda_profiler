"""
Interactive visualization dashboard for audit engagement feedback analysis.
Provides comprehensive drill-down capabilities and dynamic visualizations.
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
import warnings

warnings.filterwarnings('ignore')


class AuditDashboard:
    """Interactive dashboard for audit engagement analysis."""

    def __init__(self, data: pd.DataFrame, hierarchy_analyzer, time_series_analyzer,
                 performance_analyzer, text_analyzer):
        """
        Initialize dashboard with data and analyzers.

        Args:
            data: Audit engagement data
            hierarchy_analyzer: HierarchyAnalyzer instance
            time_series_analyzer: TimeSeriesAnalyzer instance
            performance_analyzer: PerformanceAnalyzer instance
            text_analyzer: TextAnalyzer instance
        """
        self.data = data
        self.hierarchy_analyzer = hierarchy_analyzer
        self.time_series_analyzer = time_series_analyzer
        self.performance_analyzer = performance_analyzer
        self.text_analyzer = text_analyzer

        # Initialize Dash app
        self.app = dash.Dash(__name__)
        self.setup_layout()
        self.setup_callbacks()

    def setup_layout(self):
        """Setup the dashboard layout."""
        # Get hierarchy levels and metrics
        hierarchy_levels = list(self.hierarchy_analyzer.hierarchy_levels.keys())
        metrics = self.performance_analyzer.performance_metrics

        self.app.layout = html.Div([
            # Header
            html.Div([
                html.H1("Audit Engagement Feedback Analysis Dashboard",
                       className="text-center mb-4"),
                html.Hr()
            ], className="header"),

            # Control Panel
            html.Div([
                html.H3("Control Panel"),
                html.Div([
                    # Hierarchy Selection
                    html.Div([
                        html.Label("Hierarchy Level:"),
                        dcc.Dropdown(
                            id='hierarchy-dropdown',
                            options=[{'label': level.title(), 'value': level}
                                   for level in hierarchy_levels],
                            value=hierarchy_levels[0],
                            clearable=False
                        )
                    ], className="col-md-3"),

                    # Metric Selection
                    html.Div([
                        html.Label("Primary Metric:"),
                        dcc.Dropdown(
                            id='metric-dropdown',
                            options=[{'label': metric.title().replace('_', ' '), 'value': metric}
                                   for metric in metrics],
                            value=metrics[0] if metrics else 'overall_score',
                            clearable=False
                        )
                    ], className="col-md-3"),

                    # Date Range
                    html.Div([
                        html.Label("Date Range:"),
                        dcc.DatePickerRange(
                            id='date-range-picker',
                            start_date=self.data['engagement_start_date'].min(),
                            end_date=self.data['engagement_start_date'].max(),
                            display_format='YYYY-MM-DD'
                        )
                    ], className="col-md-3"),

                    # Time Period
                    html.Div([
                        html.Label("Time Period:"),
                        dcc.Dropdown(
                            id='time-period-dropdown',
                            options=[
                                {'label': 'Monthly', 'value': 'monthly'},
                                {'label': 'Quarterly', 'value': 'quarterly'},
                                {'label': 'Yearly', 'value': 'yearly'}
                            ],
                            value='monthly',
                            clearable=False
                        )
                    ], className="col-md-3")
                ], className="row")
            ], className="control-panel mb-4"),

            # Main Content Tabs
            dcc.Tabs(id="main-tabs", value='overview', children=[
                dcc.Tab(label='Overview', value='overview'),
                dcc.Tab(label='Hierarchy Drill-Down', value='hierarchy'),
                dcc.Tab(label='Time Series Analysis', value='timeseries'),
                dcc.Tab(label='Performance Ranking', value='performance'),
                dcc.Tab(label='Text Analytics', value='text'),
                dcc.Tab(label='Comparison', value='comparison')
            ]),

            # Tab Content
            html.Div(id='tab-content', className="mt-4")
        ])

    def setup_callbacks(self):
        """Setup dashboard callbacks."""

        @self.app.callback(
            Output('tab-content', 'children'),
            [Input('main-tabs', 'value'),
             Input('hierarchy-dropdown', 'value'),
             Input('metric-dropdown', 'value'),
             Input('date-range-picker', 'start_date'),
             Input('date-range-picker', 'end_date'),
             Input('time-period-dropdown', 'value')]
        )
        def update_tab_content(active_tab, hierarchy_level, metric, start_date, end_date, time_period):
            date_range = (start_date, end_date) if start_date and end_date else None

            if active_tab == 'overview':
                return self.create_overview_tab(hierarchy_level, metric, date_range)
            elif active_tab == 'hierarchy':
                return self.create_hierarchy_tab(hierarchy_level, metric, date_range)
            elif active_tab == 'timeseries':
                return self.create_timeseries_tab(hierarchy_level, metric, date_range, time_period)
            elif active_tab == 'performance':
                return self.create_performance_tab(hierarchy_level, metric, date_range)
            elif active_tab == 'text':
                return self.create_text_tab(hierarchy_level, date_range)
            elif active_tab == 'comparison':
                return self.create_comparison_tab(hierarchy_level, metric, date_range)
            else:
                return html.Div("Select a tab to view content")

    def create_overview_tab(self, hierarchy_level, metric, date_range):
        """Create overview tab content."""
        # Get summary statistics
        summary_data = self.hierarchy_analyzer.aggregate_by_level(
            level=hierarchy_level,
            metrics=[metric],
            date_range=date_range
        )

        if summary_data.empty:
            return html.Div("No data available for selected criteria")

        # Create summary cards
        total_entities = len(summary_data)
        avg_metric = summary_data[metric].mean()
        total_engagements = summary_data['engagement_count'].sum()

        summary_cards = html.Div([
            html.Div([
                html.H4(f"{total_entities}", className="text-primary"),
                html.P(f"Total {hierarchy_level.title()}s")
            ], className="col-md-3 text-center"),

            html.Div([
                html.H4(f"{avg_metric:.2f}", className="text-success"),
                html.P(f"Average {metric.title().replace('_', ' ')}")
            ], className="col-md-3 text-center"),

            html.Div([
                html.H4(f"{total_engagements}", className="text-info"),
                html.P("Total Engagements")
            ], className="col-md-3 text-center"),

            html.Div([
                html.H4(f"{total_engagements/total_entities:.1f}", className="text-warning"),
                html.P("Engagements per Entity")
            ], className="col-md-3 text-center")
        ], className="row mb-4")

        # Create distribution chart
        fig_dist = px.histogram(
            summary_data,
            x=metric,
            title=f"{metric.title().replace('_', ' ')} Distribution",
            nbins=20
        )

        # Create top performers chart
        top_performers = summary_data.nlargest(10, metric)
        fig_top = px.bar(
            top_performers,
            x=self.hierarchy_analyzer.hierarchy_levels[hierarchy_level].display_column,
            y=metric,
            title=f"Top 10 Performers by {metric.title().replace('_', ' ')}"
        )
        fig_top.update_xaxes(tickangle=45)

        return html.Div([
            summary_cards,
            html.Div([
                html.Div([
                    dcc.Graph(figure=fig_dist)
                ], className="col-md-6"),
                html.Div([
                    dcc.Graph(figure=fig_top)
                ], className="col-md-6")
            ], className="row")
        ])

    def create_hierarchy_tab(self, hierarchy_level, metric, date_range):
        """Create hierarchy drill-down tab content."""
        # Get aggregated data
        summary_data = self.hierarchy_analyzer.aggregate_by_level(
            level=hierarchy_level,
            metrics=[metric],
            date_range=date_range
        )

        if summary_data.empty:
            return html.Div("No data available for selected criteria")

        # Create interactive table
        table_data = summary_data.round(2).to_dict('records')

        return html.Div([
            html.H4(f"Hierarchy Analysis: {hierarchy_level.title()}"),

            # Summary statistics
            html.Div([
                html.Div([
                    html.P(f"Total Entities: {len(summary_data)}"),
                    html.P(f"Average {metric}: {summary_data[metric].mean():.2f}"),
                    html.P(f"Standard Deviation: {summary_data[metric].std():.2f}")
                ], className="col-md-6"),

                html.Div([
                    html.P(f"Best Performer: {summary_data.loc[summary_data[metric].idxmax(), self.hierarchy_analyzer.hierarchy_levels[hierarchy_level].display_column]}"),
                    html.P(f"Best Score: {summary_data[metric].max():.2f}"),
                    html.P(f"Worst Score: {summary_data[metric].min():.2f}")
                ], className="col-md-6")
            ], className="row mb-4"),

            # Interactive scatter plot
            html.Div([
                dcc.Graph(
                    id='hierarchy-scatter',
                    figure=px.scatter(
                        summary_data,
                        x='engagement_count',
                        y=metric,
                        hover_data=[self.hierarchy_analyzer.hierarchy_levels[hierarchy_level].display_column],
                        title=f"{metric.title()} vs Engagement Count",
                        labels={
                            'engagement_count': 'Number of Engagements',
                            metric: metric.title().replace('_', ' ')
                        }
                    )
                )
            ])
        ])

    def create_timeseries_tab(self, hierarchy_level, metric, date_range, time_period):
        """Create time series analysis tab content."""
        # Get time series data
        ts_data = self.time_series_analyzer.aggregate_by_time_period(
            period=time_period,
            metrics=[metric]
        )

        if ts_data.empty:
            return html.Div("No time series data available")

        # Create time series chart
        fig_ts = px.line(
            ts_data,
            x='period',
            y=metric,
            title=f"{metric.title().replace('_', ' ')} Trend Over Time ({time_period.title()})",
            markers=True
        )

        # Analyze trend
        trend_analysis = self.time_series_analyzer.analyze_trends(
            metric=metric,
            period=time_period
        )

        trend_summary = html.Div([
            html.H5("Trend Analysis"),
            html.P(f"Trend Direction: {trend_analysis.get('trend_direction', 'N/A')}"),
            html.P(f"Total Change: {trend_analysis.get('total_change_percent', 0):.2f}%"),
            html.P(f"Statistical Significance: {'Yes' if trend_analysis.get('is_significant', False) else 'No'}")
        ], className="mb-4")

        # Engagement count over time
        fig_count = px.line(
            ts_data,
            x='period',
            y='engagement_count',
            title=f"Engagement Count Over Time ({time_period.title()})",
            markers=True
        )

        return html.Div([
            trend_summary,
            html.Div([
                html.Div([
                    dcc.Graph(figure=fig_ts)
                ], className="col-md-6"),
                html.Div([
                    dcc.Graph(figure=fig_count)
                ], className="col-md-6")
            ], className="row")
        ])

    def create_performance_tab(self, hierarchy_level, metric, date_range):
        """Create performance ranking tab content."""
        # Get performance rankings
        rankings = self.performance_analyzer.rank_performers(
            hierarchy_level=self.hierarchy_analyzer.hierarchy_levels[hierarchy_level].id_column,
            metric=metric,
            date_range=date_range,
            top_n=10,
            bottom_n=10
        )

        if 'error' in rankings:
            return html.Div(f"Error: {rankings['error']}")

        top_performers = pd.DataFrame(rankings['top_performers'])
        bottom_performers = pd.DataFrame(rankings['bottom_performers'])

        # Create performance charts
        fig_top = px.bar(
            top_performers,
            x=self.hierarchy_analyzer.hierarchy_levels[hierarchy_level].id_column,
            y='ranking_score',
            title="Top 10 Performers",
            color='ranking_score',
            color_continuous_scale='greens'
        )
        fig_top.update_xaxes(tickangle=45)

        fig_bottom = px.bar(
            bottom_performers,
            x=self.hierarchy_analyzer.hierarchy_levels[hierarchy_level].id_column,
            y='ranking_score',
            title="Bottom 10 Performers",
            color='ranking_score',
            color_continuous_scale='reds'
        )
        fig_bottom.update_xaxes(tickangle=45)

        # Consistency analysis
        consistency = self.performance_analyzer.analyze_consistency(
            hierarchy_level=self.hierarchy_analyzer.hierarchy_levels[hierarchy_level].id_column,
            metric=metric,
            date_range=date_range
        )

        consistency_summary = html.Div([
            html.H5("Consistency Analysis"),
            html.P(f"Average CV: {consistency.get('overall_stats', {}).get('mean_cv', 0):.2f}%"),
            html.P(f"Most Consistent Entities: {consistency.get('overall_stats', {}).get('entities_analyzed', 0)}"),
        ], className="mb-4") if 'error' not in consistency else html.Div("No consistency data available")

        return html.Div([
            consistency_summary,
            html.Div([
                html.Div([
                    dcc.Graph(figure=fig_top)
                ], className="col-md-6"),
                html.Div([
                    dcc.Graph(figure=fig_bottom)
                ], className="col-md-6")
            ], className="row")
        ])

    def create_text_tab(self, hierarchy_level, date_range):
        """Create text analytics tab content."""
        text_columns = self.text_analyzer.text_columns

        if not text_columns:
            return html.Div("No text columns available for analysis")

        # Sentiment analysis for feedback comments
        if 'feedback_comments' in text_columns:
            sentiment_results = self.text_analyzer.analyze_sentiment(
                text_column='feedback_comments',
                method='vader',
                hierarchy_level=self.hierarchy_analyzer.hierarchy_levels[hierarchy_level].id_column
            )

            if 'error' not in sentiment_results:
                # Create sentiment distribution chart
                sentiment_dist = sentiment_results['overall_stats']['vader']['sentiment_distribution']
                fig_sentiment = px.pie(
                    values=list(sentiment_dist.values()),
                    names=list(sentiment_dist.keys()),
                    title="Overall Sentiment Distribution"
                )

                # Key phrases
                key_phrases = self.text_analyzer.extract_key_phrases(
                    text_column='feedback_comments',
                    top_n=15
                )

                if 'error' not in key_phrases:
                    phrases_df = pd.DataFrame(key_phrases['key_phrases'])
                    fig_phrases = px.bar(
                        phrases_df.head(10),
                        x='tfidf_score',
                        y='phrase',
                        orientation='h',
                        title="Top Key Phrases (TF-IDF Score)"
                    )
                else:
                    fig_phrases = px.bar(title="No key phrases available")

                return html.Div([
                    html.H4("Text Analytics"),
                    html.Div([
                        html.Div([
                            dcc.Graph(figure=fig_sentiment)
                        ], className="col-md-6"),
                        html.Div([
                            dcc.Graph(figure=fig_phrases)
                        ], className="col-md-6")
                    ], className="row")
                ])

        return html.Div("No suitable text data available for analysis")

    def create_comparison_tab(self, hierarchy_level, metric, date_range):
        """Create comparison tab content."""
        # Get top performers for comparison
        rankings = self.performance_analyzer.rank_performers(
            hierarchy_level=self.hierarchy_analyzer.hierarchy_levels[hierarchy_level].id_column,
            metric=metric,
            date_range=date_range,
            top_n=5
        )

        if 'error' in rankings:
            return html.Div(f"Error: {rankings['error']}")

        top_entities = [entity[self.hierarchy_analyzer.hierarchy_levels[hierarchy_level].id_column]
                       for entity in rankings['top_performers']]

        # Compare entities
        comparison_data = self.hierarchy_analyzer.compare_entities(
            level=hierarchy_level,
            entity_ids=top_entities,
            metrics=[metric],
            date_range=date_range
        )

        if comparison_data.empty:
            return html.Div("No comparison data available")

        # Create comparison chart
        fig_comparison = px.bar(
            comparison_data,
            x='entity_id',
            y=f'{metric}_mean',
            title=f"Top 5 {hierarchy_level.title()} Comparison",
            color=f'{metric}_mean',
            color_continuous_scale='viridis'
        )
        fig_comparison.update_xaxes(tickangle=45)

        return html.Div([
            html.H4("Entity Comparison"),
            dcc.Graph(figure=fig_comparison)
        ])

    def run(self, debug=True, port=8050):
        """Run the dashboard."""
        print(f"Starting Audit Dashboard on http://localhost:{port}")
        self.app.run(debug=debug, port=port)


def create_plotly_charts(data: pd.DataFrame) -> Dict[str, go.Figure]:
    """
    Create standalone Plotly charts for use outside dashboard.

    Args:
        data: Audit engagement data

    Returns:
        Dictionary of chart names to Plotly figures
    """
    charts = {}

    # 1. Performance Distribution
    if 'overall_score' in data.columns:
        fig_dist = px.histogram(
            data,
            x='overall_score',
            title="Overall Score Distribution",
            nbins=30,
            marginal="box"
        )
        charts['performance_distribution'] = fig_dist

    # 2. Engagement Types Distribution
    if 'engagement_type' in data.columns:
        type_counts = data['engagement_type'].value_counts()
        fig_types = px.pie(
            values=type_counts.values,
            names=type_counts.index,
            title="Engagement Types Distribution"
        )
        charts['engagement_types'] = fig_types

    # 3. Time Series
    if 'engagement_start_date' in data.columns and 'overall_score' in data.columns:
        # Monthly aggregation
        data['year_month'] = pd.to_datetime(data['engagement_start_date']).dt.to_period('M')
        monthly_avg = data.groupby('year_month')['overall_score'].mean().reset_index()
        monthly_avg['year_month_str'] = monthly_avg['year_month'].astype(str)

        fig_ts = px.line(
            monthly_avg,
            x='year_month_str',
            y='overall_score',
            title="Average Overall Score Over Time",
            markers=True
        )
        fig_ts.update_xaxes(title="Month", tickangle=45)
        charts['time_series'] = fig_ts

    # 4. LOB Performance Comparison
    if 'lob' in data.columns and 'overall_score' in data.columns:
        lob_avg = data.groupby('lob')['overall_score'].mean().sort_values(ascending=False)
        fig_lob = px.bar(
            x=lob_avg.index,
            y=lob_avg.values,
            title="Average Performance by Line of Business",
            labels={'x': 'Line of Business', 'y': 'Average Overall Score'}
        )
        fig_lob.update_xaxes(tickangle=45)
        charts['lob_performance'] = fig_lob

    # 5. Correlation Matrix
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        corr_matrix = data[numeric_cols].corr()
        fig_corr = px.imshow(
            corr_matrix,
            title="Correlation Matrix of Numeric Variables",
            color_continuous_scale='RdBu',
            aspect='auto'
        )
        charts['correlation_matrix'] = fig_corr

    return charts


def main():
    """Example usage of dashboard components."""
    pass


if __name__ == "__main__":
    main()