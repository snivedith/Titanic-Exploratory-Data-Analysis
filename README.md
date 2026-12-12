# Titanic Exploratory Data Analysis

**Elevate Labs — AI & ML Internship | Task 2**

## Objective

Perform exploratory data analysis on the Titanic dataset using descriptive statistics and visualizations to identify patterns, relationships, anomalies and factors associated with passenger survival.

## Technologies Used

- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Dataset

The Titanic dataset contains 891 passenger records and 12 columns, including age, gender, passenger class, ticket fare, family information and survival status.

Dataset source: [Titanic Dataset](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv)

## Analysis Performed

- Dataset exploration and missing value analysis
- Descriptive statistics, variance and skewness
- Numerical feature distributions using histograms
- Outlier identification using boxplots
- Pearson correlation analysis
- Multivariate analysis using pairplots
- Survival analysis by gender, passenger class, age, fare and embarkation port
- Family size feature engineering and survival analysis

## Key Findings

| Metric | Result |
|---|---:|
| Total passengers | 891 |
| Overall survival rate | 38.38% |
| Female survival rate | 74.20% |
| Male survival rate | 18.89% |
| First-class survival rate | 62.96% |
| Second-class survival rate | 47.28% |
| Third-class survival rate | 24.24% |

### Additional Observations

- Cabin contains 687 missing values, approximately 77.10% of its records.
- Age contains 177 missing values.
- Fare is strongly right-skewed, with a skewness of 4.787.
- Passenger class has a negative correlation with survival (-0.338).
- Fare has a positive correlation with survival (0.257).
- Passenger class and fare have a negative correlation (-0.549).
- No duplicate records were detected.

## Visualizations

### Missing Values

![Missing Values](outputs/01_missing_values.png)

### Numerical Feature Distributions

![Histograms](outputs/02_histograms.png)

### Outlier Detection

![Boxplots](outputs/03_boxplots.png)

### Correlation Matrix

![Correlation Matrix](outputs/04_correlation_matrix.png)

### Feature Relationships

![Pairplot](outputs/05_pairplot.png)

### Survival Distribution

![Survival Distribution](outputs/06_survival_distribution.png)

### Survival by Gender

![Gender Survival](outputs/07_survival_by_gender.png)

### Survival by Passenger Class

![Class Survival](outputs/08_survival_by_class.png)

### Age and Survival

![Age Survival](outputs/09_age_and_survival.png)

### Fare and Survival

![Fare Survival](outputs/10_fare_and_survival.png)

### Survival by Embarkation Port

![Port Survival](outputs/11_survival_by_port.png)

### Family Size and Survival

![Family Size Survival](outputs/12_family_size_survival.png)

## Generated Reports

- `summary_statistics.csv`
- `correlation_matrix.csv`
- `survival_by_gender.csv`
- `survival_by_class.csv`
- `survival_by_port.csv`
- `survival_by_family_size.csv`
- `key_findings.txt`

## How to Run

```bash
pip install -r requirements.txt
python eda.py
```

All visualizations and analytical reports are automatically saved in the outputs directory.

## Limitations

- Correlation does not imply causation.
- Missing values may influence statistical relationships.
- Small subgroup sizes may produce unreliable survival estimates.
- Original outliers and missing values were retained to preserve the dataset's characteristics.
- The dataset represents a sample of Titanic passengers rather than everyone aboard.

## Conclusion

Exploratory data analysis revealed substantial differences in observed survival rates across gender and passenger class. Statistical analysis and visualizations helped identify missing data, skewed distributions, outliers and meaningful feature relationships.

## Author

Nivedith S

AI & ML Internship — Elevate Labs