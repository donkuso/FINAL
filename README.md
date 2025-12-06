# NHANES Menopausal Status and Psychological Distress Analysis


## Research Question
Are perimenopausal women more likely to experience elevated psychological distress than premenopausal or postmenopausal women in the U.S. population?

## Installation
pip install pandas numpy scipy
(scipy used to compute sigmoid function)

## Project Structure
dataprocessor.py - Data loading, cleaning and menopausal classification
DescriptiveAnalyzer.py - Statistical summaries and tables
Modeler.py - Logistic regression from scratch using gradient descent
main.py - Main execution pipeline

## Data source
NHANES (National Health and Nutrition Examination Survey) merged dataset

## Methods
**Sample** 11,341 adult women aged 18+

**Menopausal Status Classification**:
- Premenopausal: Regular periods, age <45 (N=2,348, 20.7%)
- Perimenopausal: Age ≥45 with periods OR recently stopped (<1 year) (N=851, 7.5%)
- Postmenopausal: No periods ≥12 months (N=8,142, 71.8%)

**Psychological Distress Measure**:
- PHQ-9 (Patient Health Questionnaire-9): 9-item depression screening
- Score range: 0-27 (higher = more distress)
- Elevated distress defined as PHQ-9 ≥ 10 (clinically significant threshold)

**Statistical Analysis**:
- Descriptive statistics by menopausal group
- Logistic regression (implemented from scratch using gradient descent)
- Predicts elevated distress from menopausal status + age
- 1,000 epochs, learning rate = 0.01

## Results

### Prevalence of Elevated Distress
| Menopausal Status | N | Mean Age (SD) | Mean PHQ-9 (SD) | Elevated Distress |
|-------------------|---|---------------|-----------------|-------------------|
| Premenopausal | 2,348 | 31.5 ± 8.0 | 4.58 ± 4.88 | 381 (16.2%) |
| Perimenopausal | 851 | 48.4 ± 6.3 | 4.89 ± 5.46 | 157 (18.4%) |
| Postmenopausal | 8,142 | 65.7 ± 10.7 | 5.15 ± 5.34 | 1,544 (19.0%) |

### Logistic Regression Results

Using perimenopausal women as the reference group:

| Predictor | Coefficient | Interpretation |
|-----------|-------------|----------------|
| Intercept | -0.93 | Baseline log-odds |
| Postmenopausal | -0.53 | 41% lower odds vs perimenopause |
| Premenopausal | -0.28 | 24% lower odds vs perimenopause |
| Age (standardized) | 0.05 | Small positive effect |

**Model Performance**: Accuracy = 81.6%

## Key Findings

Perimenopausal women show slightly elevated distress compared to premenopausal women (18.4% vs 16.2%), representing a 2.2 % point difference. 
Perimenopause and postmenopause show similar rates (18.4% vs 19.0%), suggesting distress may persist or slightly increase after the menopausal transition.
The menopausal transition period warrants clinical attention for mental health screening and support, though the absolute differences are modest.

## Limitations
- Cross sectional design: Cannot track individual changes over time
- Self reported data: Subject to recall bias 
- Single time point: Cannot capture fluctuations in distress or menstrual patterns
- Binary outcome: PHQ-9 > 10 threshold may miss nuanced distress levels
- Unmeasured confounders : other life stressors, medical conditions, or medications not accounted for

## Technical Implementation
This project demonstrates object oriented design with three specialized classes that handled logisitic regression and gradient descent optimization (machine learning). The code handles the survey data and accounts for missing values. The code follows a factory design pattern. 


## Reflection
In this project, I learned how to implement machine learning algorithms from scratch, which gave me a much deeper understanding of gradient descent and logistic regression compared to just using sklearn's black-box implementation. I also gained experience working with real-world survey data, including handling missing value codes, creating derived variables, and making appropriate exclusion criteria decisions based on research questions.

The object-oriented design with three classes (DataProcessor, DescriptiveAnalyzer, Modeler) helped organize complex data workflows and made the code maintainable and testable. Using the factory method pattern for Modeler initialization demonstrated practical design patterns in data science contexts.

The findings align with prior research demonstrating elevated pyschological distress during the menopausal transition. The 2.2 percentage point difference between perimenopausal and  premenopausal women (18.4% vs 16.2%) is consistent with the "perimenopausal vulnerability window" documented in longitudinal studies like SWAN and the Harvard Study of Moods and Cycles.
    Source: Cohen, L. S., Soares, C. N., Vitonis, A. F., Otto, M. W., & Harlow, B. L. (2006). Risk for new onset of depression during the menopausal transition: The Harvard study of moods and cycles. Archives of General Psychiatry, 63(4), 385-390.
While the absolute differences are modest, they represent clinically  meaningful risks at the population level. With approximately 1.3 million U.S. women entering perimenopause annually, even a 2%  increased risk translates to ~26,000 additional women experiencing elevated distress each year.


## References and AI Assistance

### Data source
Centers for Disease Control and Prevention (CDC). (2024). National Health and Nutrition Examination Survey Data. U.S. Department of Health and Human Services. https://www.cdc.gov/nchs/nhanes/index.htm

### Research Literature
Cohen, L. S., Soares, C. N., Vitonis, A. F., Otto, M. W., & Harlow, B. L. (2006). Risk for new onset of depression during the menopausal transition: The Harvard study of moods and cycles. Archives of General Psychiatry, 63(4), 385-390.

### Technical References

James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning*. Springer. https://www.statlearning.com/

NumPy Developers. (2024). NumPy documentation. https://numpy.org/doc/stable/

Pandas Development Team. (2024). pandas documentation. https://pandas.pydata.org/docs/

Ruder, S. (2016). An overview of gradient descent optimization algorithms. arXiv preprint arXiv:1609.04747. https://arxiv.org/abs/1609.04747

SciPy Developers. (2024). SciPy documentation. https://docs.scipy.org/doc/scipy/

Shvets, A. (2024). Factory Method. Refactoring Guru. https://refactoring.guru/design-patterns/factory-method

### AI Assistance
This project utilized Claude (Anthropic, 2024) as an educational resource to help debug technical issues (particularly numpy namespace conflicts), understand statistical concepts, and learn proper implementation patterns. The following was asked of Claude:
- How gradient descent updates weights iteratively
- What the importance of using an intercept term and standardizing features
- How to interpret logistic regression coefficents
- What the sigmoid function does mathematically and conceptually

Citation: Anthropic. (2024). Claude 3.5 Sonnet [Large language model]. https://claude.ai