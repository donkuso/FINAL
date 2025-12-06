import numpy as np
import pandas as pd



class DescriptiveAnalyzer:
    """
    Creates descriptive statistics for the analytical sample
    Responsibilities:
    -Caluclates summary stats
    -Creates stratified tables by menopausal status
    -Generate frequency distributions
    -Proudce formatted output
    """

    def __init__(self, data: pd.DataFrame):
        """
        Initialize with analytical sample

        Parameters
        ----------
        data : pd.DataFrame
            Prepared analytical sample from DataProcessor.
        """
        self.data = data
        self.menopausal_groups = ['Premenopausal', 'Perimenopausal', 'Postmenopausal']
    
    def overall_summary(self):
        """Calculate overall sample summary statistics."""
        summary = {
            'n': len(self.data),
            'mean_age': self.data['RIDAGEYR'].mean(),
            'sd_age': self.data['RIDAGEYR'].std(),
            'mean_phq9': self.data['PHQ9_SCORE'].mean(),
            'sd_phq9': self.data['PHQ9_SCORE'].std(),
            'n_elevated': self.data['ELEVATED_DISTRESS'].sum(),
            'pct_elevated': self.data['ELEVATED_DISTRESS'].mean() * 100
        }
        return summary

    def stratified_summary(self):
        """Generate summary statistics stratified by menopausal status."""
        results = []
        
        for status in self.menopausal_groups:
            subset = self.data[self.data['MENOPAUSE_STAGE'] == status]
            
            if len(subset) > 0:
                results.append({
                    'Menopausal_Status': status,
                    'N': len(subset),
                    'Mean_Age': subset['RIDAGEYR'].mean(),
                    'SD_Age': subset['RIDAGEYR'].std(),
                    'Mean_PHQ9': subset['PHQ9_SCORE'].mean(),
                    'SD_PHQ9': subset['PHQ9_SCORE'].std(),
                    'N_Elevated': subset['ELEVATED_DISTRESS'].sum(),
                    'Pct_Elevated': subset['ELEVATED_DISTRESS'].mean() * 100
                })
        
        return pd.DataFrame(results)
    
    def severity_distribution(self):
        """Create frequency table of PHQ-9 severity by menopausal status."""
        severity_table = pd.crosstab(
            self.data['MENOPAUSE_STAGE'],
            self.data['PHQ9_SEVERITY'],
            normalize='index'
        ) * 100
        
        return severity_table.round(1)
    
    def print_summary(self) -> None:
        """Print formatted summary statistics."""
        print("\n" + "="*70)
        print("DESCRIPTIVE STATISTICS")
        print("="*70)
        
        # Overall summary
        overall = self.overall_summary()
        print(f"\nOverall Sample (N = {overall['n']:,})")
        print(f"  Age: {overall['mean_age']:.1f} ± {overall['sd_age']:.1f} years")
        print(f"  PHQ-9: {overall['mean_phq9']:.2f} ± {overall['sd_phq9']:.2f}")
        print(f"  Elevated distress: {overall['n_elevated']:.0f} ({overall['pct_elevated']:.1f}%)")
        
        # Stratified by menopausal status
        print("\n" + "-"*70)
        print("BY MENOPAUSAL STATUS")
        print("-"*70)
        
        stratified = self.stratified_summary()
        for _, row in stratified.iterrows():
            print(f"\n{row['Menopausal_Status']} (N = {row['N']:,})")
            print(f"  Age: {row['Mean_Age']:.1f} ± {row['SD_Age']:.1f} years")
            print(f"  PHQ-9: {row['Mean_PHQ9']:.2f} ± {row['SD_PHQ9']:.2f}")
            print(f"  Elevated distress: {row['N_Elevated']:.0f} ({row['Pct_Elevated']:.1f}%)")
        
        # Severity distribution
        print("\n" + "-"*70)
        print("PHQ-9 SEVERITY DISTRIBUTION (% within each group)")
        print("-"*70)
        severity = self.severity_distribution()
        print(severity.to_string())