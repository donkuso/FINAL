from dataprocessor import DataProcessor
from DescriptiveAnalyzer import DescriptiveAnalyzer
from Modeler import Modeler

def main():
    """
    Main execution demonstrating the three-class pipeline.
    """
    print("="*70)
    print("NHANES MENOPAUSAL STATUS & PSYCHOLOGICAL DISTRESS ANALYSIS")
    print("Three-Class Implementation")
    print("="*70)
    
    # CLASS 1: Data Processing
    print("\n[CLASS 1: DataProcessor]")
    print("-"*70)
    processor = DataProcessor('data/merged_nhanes.csv')
    analytical_data = processor.process_all()
    
    # CLASS 2: Descriptive Analysis
    print("\n[CLASS 2: DescriptiveAnalyzer]")
    print("-"*70)
    analyzer = DescriptiveAnalyzer(analytical_data)
    analyzer.print_summary()
    
    # CLASS 3: Statistical Modeling
    print("\n[CLASS 3: Modeler - Logistic Regression]")
    print("-"*70)
    modeler = Modeler.from_clean_dataframe(analytical_data, target='ELEVATED_DISTRESS')
    modeler.prepare()
    modeler.fit(lr=0.01, epochs=1000)
    modeler.print_evaluation()
    
    # Save results
    print("\n" + "="*70)
    print("SAVING RESULTS")
    print("="*70)
    analytical_data.to_csv('nhanes_analytical_sample.csv', index=False)
    
    # Save summary table
    summary_df = analyzer.stratified_summary()
    summary_df.to_csv('summary_by_menopause_status.csv', index=False)
    
    print("✓ Analytical sample saved: nhanes_analytical_sample.csv")
    print("✓ Summary table saved: summary_by_menopause_status.csv")
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()