"""
Synthetic data generator for audit engagement feedback analysis.
Creates realistic sample data matching the expected schema.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from typing import Dict, List, Optional
import string


class AuditDataGenerator:
    """Generate synthetic audit engagement feedback data."""

    def __init__(self, seed: int = 42):
        """Initialize with random seed for reproducibility."""
        np.random.seed(seed)
        random.seed(seed)

        # Define realistic data distributions
        self.lobs = [
            'Financial Services', 'Healthcare', 'Technology', 'Manufacturing',
            'Retail', 'Energy', 'Real Estate', 'Transportation'
        ]

        self.regions = [
            'North America', 'Europe', 'Asia Pacific', 'Latin America',
            'Middle East & Africa'
        ]

        self.offices = [
            'New York', 'London', 'Tokyo', 'Hong Kong', 'Sydney',
            'Frankfurt', 'Toronto', 'Chicago', 'Los Angeles', 'Singapore',
            'Mumbai', 'São Paulo', 'Dubai', 'Amsterdam', 'Paris'
        ]

        self.engagement_types = [
            'Financial Audit', 'Operational Audit', 'Compliance Audit',
            'IT Audit', 'Risk Assessment', 'Internal Controls Review'
        ]

        self.engagement_statuses = [
            'Completed', 'In Progress', 'Planning', 'On Hold', 'Cancelled'
        ]

        self.aic_feedback_types = [
            'Positive', 'Neutral', 'Negative', 'Mixed', 'Outstanding'
        ]

        self.reviewer_titles = [
            'Senior Manager', 'Partner', 'Director', 'Associate Director',
            'Principal', 'Managing Director', 'Vice President'
        ]

        self.positive_feedback_templates = [
            "Excellent work on identifying key risk areas and providing actionable recommendations.",
            "The audit team demonstrated strong technical expertise and professional judgment throughout the engagement.",
            "Comprehensive testing procedures and thorough documentation supported all audit conclusions.",
            "The team's collaboration with client personnel was outstanding and facilitated efficient completion.",
            "Clear and well-structured audit report with practical recommendations for improvement.",
            "Effective project management and adherence to established timelines and budgets.",
            "Strong analytical skills demonstrated in complex technical areas of the audit.",
            "Proactive identification of emerging risks and control deficiencies.",
            "Exceptional client service and communication throughout the engagement process."
        ]

        self.neutral_feedback_templates = [
            "The audit procedures were adequate and met the required standards for the engagement.",
            "Documentation and testing were completed in accordance with established methodologies.",
            "The team followed standard audit procedures and delivered results within expected timeframes.",
            "Audit findings were appropriately documented and communicated to management.",
            "The engagement was completed satisfactorily with no significant issues identified.",
            "Standard audit approach was applied consistently throughout the engagement.",
            "Adequate coverage of key risk areas and control testing was performed."
        ]

        self.negative_feedback_templates = [
            "Significant delays in completing audit procedures impacted the overall engagement timeline.",
            "Documentation quality needs improvement to better support audit conclusions and findings.",
            "Communication with client could have been more frequent and effective throughout the process.",
            "Some audit procedures lacked depth and may not have provided sufficient audit evidence.",
            "Project management issues led to budget overruns and resource allocation problems.",
            "Technical expertise in certain specialized areas was insufficient for the engagement requirements.",
            "Audit report lacked clarity and contained recommendations that were not well-supported.",
            "Team coordination and planning could have been better organized from the outset."
        ]

    def generate_hierarchy_ids(self, n_records: int) -> Dict[str, List]:
        """Generate hierarchical ID structure."""
        # Create reasonable hierarchy distributions
        n_lobs = len(self.lobs)
        n_regions_per_lob = 2  # Average regions per LOB
        n_offices_per_region = 3  # Average offices per region
        n_partners_per_office = 2  # Average partners per office
        n_managers_per_partner = 4  # Average managers per partner
        n_auditors_per_manager = 6  # Average auditors per manager

        hierarchy_data = []

        for i in range(n_records):
            lob = np.random.choice(self.lobs)
            region = np.random.choice(self.regions)
            office = np.random.choice(self.offices)

            # Generate IDs with some logical structure
            lob_id = f"LOB_{self.lobs.index(lob):02d}"
            region_id = f"REG_{self.regions.index(region):02d}"
            office_id = f"OFF_{self.offices.index(office):02d}"

            partner_id = f"PTR_{random.randint(1000, 9999)}"
            manager_id = f"MGR_{random.randint(10000, 99999)}"
            auditor_id = f"AUD_{random.randint(100000, 999999)}"
            engagement_id = f"ENG_{random.randint(1000000, 9999999)}"

            hierarchy_data.append({
                'lob': lob,
                'lob_id': lob_id,
                'region': region,
                'region_id': region_id,
                'office': office,
                'office_id': office_id,
                'partner_id': partner_id,
                'manager_id': manager_id,
                'auditor_id': auditor_id,
                'engagement_id': engagement_id
            })

        return hierarchy_data

    def generate_dates(self, n_records: int) -> Dict[str, List]:
        """Generate realistic date ranges."""
        start_date = datetime(2020, 1, 1)
        end_date = datetime(2024, 12, 31)

        dates_data = []

        for i in range(n_records):
            # Engagement start date
            engagement_start = start_date + timedelta(
                days=random.randint(0, (end_date - start_date).days)
            )

            # Engagement end date (30-120 days after start)
            engagement_end = engagement_start + timedelta(
                days=random.randint(30, 120)
            )

            # Feedback submission date (0-30 days after engagement end)
            feedback_date = engagement_end + timedelta(
                days=random.randint(0, 30)
            )

            dates_data.append({
                'engagement_start_date': engagement_start,
                'engagement_end_date': engagement_end,
                'feedback_submission_date': feedback_date
            })

        return dates_data

    def generate_feedback_text(self, feedback_type: str) -> str:
        """Generate realistic feedback text based on type."""
        if feedback_type == 'Positive' or feedback_type == 'Outstanding':
            base_text = np.random.choice(self.positive_feedback_templates)
            if feedback_type == 'Outstanding':
                base_text = "Outstanding performance. " + base_text
        elif feedback_type == 'Negative':
            base_text = np.random.choice(self.negative_feedback_templates)
        elif feedback_type == 'Mixed':
            pos_text = np.random.choice(self.positive_feedback_templates[:3])
            neg_text = np.random.choice(self.negative_feedback_templates[:3])
            base_text = f"{pos_text} However, {neg_text.lower()}"
        else:  # Neutral
            base_text = np.random.choice(self.neutral_feedback_templates)

        # Add some variation
        additions = [
            " The team's dedication to quality was evident.",
            " Continuous improvement opportunities were identified.",
            " Client feedback was generally positive.",
            " The engagement met industry standards.",
            " Additional training may be beneficial for future engagements."
        ]

        if random.random() < 0.3:  # 30% chance to add additional text
            base_text += " " + np.random.choice(additions)

        return base_text

    def generate_synthetic_data(self, n_records: int = 5000) -> pd.DataFrame:
        """Generate complete synthetic dataset."""
        print(f"Generating {n_records} synthetic audit engagement records...")

        # Generate hierarchy data
        hierarchy_data = self.generate_hierarchy_ids(n_records)

        # Generate dates
        dates_data = self.generate_dates(n_records)

        # Combine and create DataFrame
        records = []

        for i in range(n_records):
            # Basic hierarchy and dates
            record = {**hierarchy_data[i], **dates_data[i]}

            # Engagement details
            record['engagement_type'] = np.random.choice(self.engagement_types)
            record['engagement_status'] = np.random.choice(
                self.engagement_statuses,
                p=[0.6, 0.2, 0.1, 0.05, 0.05]  # Most engagements are completed
            )

            # Feedback type (influences sentiment and ratings)
            record['aic_feedback'] = np.random.choice(
                self.aic_feedback_types,
                p=[0.4, 0.3, 0.15, 0.1, 0.05]  # Skewed towards positive
            )

            # Reviewer information
            record['reviewer_org_name'] = record['office']
            record['reviewer_officer_title'] = np.random.choice(self.reviewer_titles)

            # Generate ratings based on feedback type
            if record['aic_feedback'] in ['Outstanding', 'Positive']:
                audit_rating = np.random.normal(4.2, 0.5)
                overall_score = np.random.normal(85, 8)
            elif record['aic_feedback'] == 'Negative':
                audit_rating = np.random.normal(2.3, 0.4)
                overall_score = np.random.normal(55, 10)
            elif record['aic_feedback'] == 'Mixed':
                audit_rating = np.random.normal(3.0, 0.3)
                overall_score = np.random.normal(70, 8)
            else:  # Neutral
                audit_rating = np.random.normal(3.5, 0.3)
                overall_score = np.random.normal(75, 6)

            # Ensure ratings are within bounds
            record['audit_rating'] = np.clip(audit_rating, 1.0, 5.0)
            record['overall_score'] = np.clip(overall_score, 0, 100)

            # Additional metrics
            record['efficiency_score'] = np.clip(
                np.random.normal(record['overall_score'], 10), 0, 100
            )
            record['quality_score'] = np.clip(
                np.random.normal(record['overall_score'], 8), 0, 100
            )

            # Generate feedback text
            record['feedback_comments'] = self.generate_feedback_text(record['aic_feedback'])

            # Additional text fields
            observations = [
                "Control environment assessment completed",
                "Risk assessment procedures performed",
                "Substantive testing procedures executed",
                "Management review processes evaluated",
                "Documentation review conducted",
                "Walkthrough procedures completed"
            ]
            record['observations'] = "; ".join(np.random.choice(observations, size=random.randint(2, 4), replace=False))

            recommendations = [
                "Enhance documentation procedures",
                "Implement additional control measures",
                "Improve management oversight",
                "Strengthen review processes",
                "Update training programs",
                "Enhance monitoring activities"
            ]
            record['recommendations'] = "; ".join(np.random.choice(recommendations, size=random.randint(1, 3), replace=False))

            records.append(record)

        df = pd.DataFrame(records)

        # Convert date columns to datetime
        date_columns = ['engagement_start_date', 'engagement_end_date', 'feedback_submission_date']
        for col in date_columns:
            df[col] = pd.to_datetime(df[col])

        print(f"Generated dataset with {len(df)} records and {len(df.columns)} columns")
        print(f"Date range: {df['engagement_start_date'].min()} to {df['feedback_submission_date'].max()}")

        return df

    def save_sample_data(self, n_records: int = 5000, filepath: str = None) -> pd.DataFrame:
        """Generate and save sample data to CSV."""
        df = self.generate_synthetic_data(n_records)

        if filepath is None:
            filepath = "sample_audit_data.csv"

        df.to_csv(filepath, index=False)
        print(f"Sample data saved to: {filepath}")

        return df


def main():
    """Generate sample dataset for testing."""
    generator = AuditDataGenerator(seed=42)
    df = generator.save_sample_data(n_records=5000, filepath="sample_audit_data.csv")

    print("\nDataset Overview:")
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nSample Records:\n{df.head()}")


if __name__ == "__main__":
    main()