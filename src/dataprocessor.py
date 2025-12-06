import pandas as pd
import numpy as np


class DataProcessor:
    """
    Processes data
    """
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.data = None

    def load_data(self):
        """loads raw NHANES data"""
        print("Loading raw NHANES data")
        self.data = pd.read_csv(self.filepath)

        #keep only adult women
        self.data = self.data[self.data["RIAGENDR"] == 2].copy()
        #keep only adults
        self.data = self.data[self.data["RIDAGEYR"] >= 18].copy()

        print(f"Loaded {len(self.data):,} adult women")
        return self.data
    
    def clean_variables(self):
        """
        Performs initial cleaning
        Converts numeric columns
        Handles missing values
        Prepares columns for menopause classifcations
        """
        if self.data is None: 
            raise ValueError("Data must be loaded before cleaning")
        
        print("\nCleaning variables...")

        numeric_cols = (
            ["RIDAGEYR", "RHQ031", "RHQ060", "RHQ074", "DMDEDUC2", "RIDRETH3", "INDFMPIR", "BMXBMI"] +
            [f"DPQ{str(i).zfill(3)}" for i in range(10, 100, 10)]
        )

        for col in numeric_cols:
            if col in self.data.columns:
                original_type = self.data[col].dtype
                self.data[col] = pd.to_numeric(self.data[col], errors="coerce")
                
        # Clean RHQ variables (7=Refused, 9=Don't know)
        self.data['RHQ031'] = self.data['RHQ031'].replace({7: np.nan, 9: np.nan})
        self.data['RHQ060'] = self.data['RHQ060'].replace({999: np.nan, 7: np.nan, 9: np.nan})
        self.data['RHQ074'] = self.data['RHQ074'].replace({7: np.nan, 9: np.nan})
        
        # Clean invalid ages at last period
        self.data.loc[self.data['RHQ060'] < 10, 'RHQ060'] = np.nan
        
        # Clean DPQ (PHQ-9) variables
        dpq_vars = ['DPQ010', 'DPQ020', 'DPQ030', 'DPQ040', 'DPQ050',
                    'DPQ060', 'DPQ070', 'DPQ080', 'DPQ090']
        
        for var in dpq_vars:
            if var in self.data.columns:
                # Replace refused/don't know with NaN
                self.data[var] = self.data[var].replace({7: np.nan, 9: np.nan})
                # Convert near-zero to exact zero
                mask = (self.data[var] < 0.5) & (self.data[var] > -0.5)
                self.data.loc[mask, var] = 0
        
        # Clean demographic variables
        self.data['DMDEDUC2'] = self.data['DMDEDUC2'].replace({7: np.nan, 9: np.nan})
        
        print("Cleaned numeric variables")
        return self.data
    
    @staticmethod
    def classify_menopausal_status(row):
        """
        Classifies menopause stage
        Uses:
        - RHQ031: Had a period 
        - RHQ060: Age at last period
        """

        age = row['RIDAGEYR']
        had_period = row['RHQ031']  # Had period in past 12 months
        age_last_period = row['RHQ060']  # Age at last period
        reason_stopped = row.get('RHQ074', np.nan)

        # Missing critical data
        if pd.isna(age) or pd.isna(had_period):
            return "Unknown"
        
        # Had period in past 12 months
        if had_period == 1:
            if age < 45:
                return 'Premenopausal'
            else: # age >= 45
                return "Perimenopausal"
        
        
        # No period in past 12 months
        elif had_period == 2:
            # Check reason if available
            if pd.notna(reason_stopped):
                if reason_stopped == 1:  # Pregnancy
                    return 'Excluded_pregnant'
                elif reason_stopped == 2:  # Natural menopause
                    if pd.notna(age_last_period):
                        years_since = age - age_last_period
                        return 'Perimenopausal' if years_since < 1 else 'Postmenopausal'
                    else:
                        return 'Postmenopausal' if age >= 55 else 'Perimenopausal'
                else:  # Surgical or other
                    return 'Surgical/Other'
            else:
                # No reason given, use age
                if age >= 55:
                    return 'Postmenopausal'
                elif age >= 45:
                    return 'Perimenopausal'
                else:
                    return 'Unknown'
        
        return 'Unknown'
    
    
    def add_menopause_stage(self):
        """
        Adds a column MENOPAUSE_STAGE to the DataFrame.
        """
        print("Classifying menopause stage...")
        self.data["MENOPAUSE_STAGE"] = self.data.apply(
            DataProcessor.classify_menopausal_status, axis=1
        )
        print("Menopause stage classified")
        return self.data
    
    @staticmethod
    def calc_phq9_score(row):
        """
        Computes K6 psychological distress score using NHANES DPQ items
        Score 0-24 (Higher = worse) 
        """
        dpq_vars = ['DPQ010', 'DPQ020', 'DPQ030', 'DPQ040', 'DPQ050',
                    'DPQ060', 'DPQ070', 'DPQ080', 'DPQ090']

        scores = []
        for var in dpq_vars:
            val = row.get(var, np.nan)
            if pd.notna(val):
                scores.append(val)
        
        if len(scores) < 7 :
            return None # missing DPQ values
        
        return sum(scores)
    
    def add_distress_scores(self):
        """"
        """
        self.data["PHQ9_SCORE"] = self.data.apply(
            DataProcessor.calc_phq9_score, axis = 1
        )

        # elevated distress binary flag (returns 1 if in elevated distress, 0 if not)
        self.data["ELEVATED_DISTRESS"] = self.data["PHQ9_SCORE"].apply(
            lambda x: 1 if pd.notna(x) and x >= 10 else (0 if pd.notna(x) else np.nan)
        )

        def categorize_severity(score):
            if pd.isna(score):
                return None
            if score < 5:
                return 'Minimal'
            elif score < 10:
                return 'Mild'
            elif score < 15:
                return 'Moderate'
            elif score < 20:
                return 'Moderately Severe'
            else:
                return 'Severe'
        
        self.data["PHQ9_SEVERITY"] = self.data["PHQ9_SCORE"].apply(categorize_severity)

        n_valid = self.data['PHQ9_SCORE'].notna().sum()
        n_elevated = self.data['ELEVATED_DISTRESS'].sum()
        pct_elevated = (n_elevated / n_valid * 100) if n_valid > 0 else 0
        
        print(f"PHQ-9 scores calculated for {n_valid:,} women")
        print(f"Mean score: {self.data['PHQ9_SCORE'].mean():.2f}")
        print(f"Elevated distress (≥10): {n_elevated:.0f} ({pct_elevated:.1f}%)")

        return self.data
    
    def create_analytical_sample(self):
        """
        Create analytical sample with inclusion criteria:
        - Valid menopausal status (Pre/Peri/Post)
        - Valid PHQ-9 score
        - Age >= 18
        """
        print("\nCreating analytical sample...")
        
        valid_statuses = ['Premenopausal', 'Perimenopausal', 'Postmenopausal']
        
        self.analytical_sample = self.data[
            (self.data['MENOPAUSE_STAGE'].isin(valid_statuses)) &
            (self.data['PHQ9_SCORE'].notna()) &
            (self.data['RIDAGEYR'] >= 18)
        ].copy()
        
        print(f"Analytical sample: {len(self.analytical_sample):,} women")
        print(f"Excluded: {len(self.data) - len(self.analytical_sample):,} women")
        
        return self.analytical_sample

    def process_all(self):
        self.load_data()
        self.clean_variables()
        self.add_menopause_stage()
        self.add_distress_scores()
        self.create_analytical_sample()

        return self.analytical_sample
        
