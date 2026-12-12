# Data Preparation and Feature Engineering

## Author
Hazem Tarek Farahat

## 1. Overview

This contribution focuses on data quality analysis, exploratory data analysis (EDA), feature engineering, and evaluating the impact of engineered features on hotel booking cancellation prediction.

## 2. Data Quality Analysis

The dataset was inspected for missing values, duplicate records, inconsistent values, and data quality issues.

An additional header-like row was identified and removed locally during data preparation. The shared dataset modification was excluded from this contribution to avoid conflicts with other team members.

## 3. Exploratory Data Analysis

The following visualizations were generated:

- Missing values analysis
- Booking cancellation distribution
- Lead time distribution
- Average Daily Rate (ADR) distribution
- Correlation heatmap

The generated visualizations are available in `outputs/eda/`.

## 4. Feature Engineering

The classification baseline contains 23 features. An additional 13 features were created, resulting in an enhanced dataset containing 36 features.

| Feature | Description |
|---|---|
| HasChildren | Indicates whether children are included |
| HasBabies | Indicates whether babies are included |
| IsFamily | Identifies bookings with children or babies |
| IsSoloTraveler | Identifies individual travelers |
| TotalPreviousBookings | Total number of previous bookings |
| PreviousCancellationRate | Historical cancellation ratio |
| LogLeadTime | Logarithmic transformation of lead time |
| LogPreviousCancellations | Logarithmic transformation of previous cancellations |
| LogPreviousBookings | Logarithmic transformation of previous non-canceled bookings |
| WeekendRatio | Proportion of weekend nights |
| HasAgent | Indicates whether an agent is recorded |
| ArrivalMonthSin | Cyclical month representation |
| ArrivalMonthCos | Cyclical month representation |

## 5. Experimental Methodology

Four classification models were evaluated using the baseline and enhanced feature sets:

- Logistic Regression
- Random Forest
- XGBoost
- CatBoost

The experiments used three-fold stratified group cross-validation, consistent model configurations, and the same validation folds for both feature sets.

Evaluation metrics included accuracy, precision, recall, F1-score, ROC-AUC, and average precision.

F1-score was used as the primary comparison metric.

## 6. Experimental Results

| Model | Baseline F1 | Enhanced F1 |
|---|---:|---:|
| Logistic Regression | 0.6843 | 0.7009 |
| Random Forest | 0.7547 | 0.7534 |
| XGBoost | 0.7553 | 0.7529 |
| CatBoost | 0.7607 | 0.7584 |

Logistic Regression benefited from the additional features, while the tree-based models experienced small decreases in cross-validation performance.

## 7. Feature Ablation Study

The engineered features were divided into six groups:

- Guest information
- Booking history
- Log transformations
- Stay behavior
- Booking channel
- Seasonality

Each group was evaluated separately using Logistic Regression and CatBoost.

Log transformations produced the highest Logistic Regression F1-score of 0.7012, representing an improvement of approximately 1.69 percentage points over the baseline.

CatBoost achieved its highest observed F1-score using the original feature set.

## 8. Recommendations

Based on the cross-validation results:

- Use the baseline features and logarithmic transformations for Logistic Regression.
- Retain the original baseline features for CatBoost, Random Forest, and XGBoost pending further evaluation.
- Validate the selected configurations on the untouched holdout dataset before drawing final conclusions.

## 9. Reproducing the Experiments

Run the following commands from the project root:

```bash
python -m src.data.feature_experiment
python -m src.data.feature_plots
python -m src.data.feature_ablation
```

The experimental results and comparison graphs are saved in `outputs/feature_engineering/`.

The locally cleaned dataset excludes an extra header-like row. Ensure equivalent cleaning is applied when reproducing the experiments.

## 10. Testing

The existing project test suite was executed.

- Passed: 3
- Failed: 1

The LDA classification test failure was previously identified in the original project code and was not modified as part of this contribution.

## 11. Conclusion

Feature engineering improved the observed performance of Logistic Regression, particularly through logarithmic transformations. However, adding more features did not consistently improve the performance of tree-based models.

These findings demonstrate the importance of experimentally evaluating engineered features rather than assuming that additional features always improve model performance.