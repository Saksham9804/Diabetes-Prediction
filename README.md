# Pima Indians Diabetes Prediction using XGBoost

## Project Overview
This project implements a machine learning pipeline to predict diabetes diagnosis in Pima Indian women using the classic Pima Indians Diabetes Dataset. The model uses XGBoost (Extreme Gradient Boosting) classifier to achieve high predictive accuracy with optimized sensitivity for early diabetes detection.

## Dataset
**Source**: Pima Indians Diabetes Database  
**Size**: 768 samples, 9 features  
**Target**: Binary classification (Diabetic: 1, Non-diabetic: 0)

### Features
1. **Pregnancies**: Number of times pregnant
2. **Glucose**: Plasma glucose concentration (2 hours in oral glucose tolerance test)
3. **BloodPressure**: Diastolic blood pressure (mm Hg)
4. **SkinThickness**: Triceps skin fold thickness (mm)
5. **Insulin**: 2-Hour serum insulin (mu U/ml)
6. **BMI**: Body mass index (weight in kg/(height in m)²)
7. **DiabetesPedigreeFunction**: Diabetes pedigree function (genetic influence score)
8. **Age**: Age in years
9. **Outcome**: Class variable (0 or 1)

## Methodology

### Data Preprocessing
- **Missing Value Handling**: Zero values in critical features (Glucose, BloodPressure, SkinThickness, Insulin, BMI) replaced with median values
- **Feature Scaling**: StandardScaler applied to normalize all features
- **Train-Test Split**: 80-20 split with stratification to maintain class balance

### Model Architecture
**XGBoost Classifier** with optimized hyperparameters:
- **n_estimators**: 200 boosting rounds
- **learning_rate**: 0.1 (step size shrinkage)
- **max_depth**: 3 (maximum tree depth to prevent overfitting)
- **eval_metric**: Log loss for binary classification
- **Custom threshold**: 0.3 (lowered from default 0.5 to increase sensitivity)

### Model Training
- Tracks both training and test loss across iterations
- Early stopping capability to prevent overfitting
- Evaluation on separate test set for unbiased performance assessment

## Model Performance

### Key Metrics
The model achieves strong performance with emphasis on sensitivity:
- **High Sensitivity/Recall**: Optimized to detect positive diabetes cases (reduces false negatives)
- **Balanced Specificity**: Maintains good true negative rate
- **Training Loss**: Monitored across 200 iterations
- **Test Loss**: Validated to ensure generalization

### Evaluation Metrics
- **Confusion Matrix**: Visual representation of classification performance
- **Accuracy**: Overall correct predictions
- **Sensitivity (Recall)**: True Positive Rate - crucial for medical diagnosis
- **Specificity**: True Negative Rate - ability to correctly identify non-diabetic cases

### Custom Threshold Optimization
- Default threshold (0.5) adjusted to **0.3** to prioritize sensitivity
- This reduces false negatives (missed diabetes cases) at the expense of slightly more false positives
- Appropriate for medical screening where missing a positive case is more costly

## Feature Importance
The XGBoost model provides interpretable feature importance scores, identifying which factors contribute most to diabetes prediction. Key predictors typically include:
- Glucose levels
- BMI
- Age
- Diabetes Pedigree Function

## Visualizations
The project includes comprehensive visualizations:
1. **Correlation Matrix Heatmap**: Shows relationships between features
2. **Confusion Matrix**: Displays model predictions vs actual outcomes
3. **Loss Curves**: Training vs test loss over iterations
4. **Feature Importance Plot**: Identifies most influential predictors

## Technologies Used
- **Python 3.11**: Core programming language
- **XGBoost**: Gradient boosting framework
- **scikit-learn**: Machine learning utilities (StandardScaler, train_test_split, metrics)
- **pandas**: Data manipulation and analysis
- **matplotlib & seaborn**: Data visualization
- **joblib**: Model serialization

## Project Structure
```
├── pima_diabetes.csv          # Dataset
├── load_data.ipynb           # Exploratory data analysis notebook
├── model_scalar.py           # Model training and evaluation script
├── XGB_model.pkl             # Saved trained XGBoost model
└── Scaler.pkl                # Saved StandardScaler for preprocessing
```

## Model Deployment
Trained model and scaler are serialized using joblib for:
- Easy model persistence
- Quick loading for inference
- Deployment in production environments
- Integration with web applications or APIs

## Key Features
- **Data Quality**: Handles missing values intelligently using median imputation
- **Reproducibility**: Fixed random seed (42) for consistent results
- **Interpretability**: Feature importance analysis for model transparency
- **Medical Focus**: Threshold optimization for high sensitivity in disease detection
- **Performance Monitoring**: Iteration-wise loss tracking for both train and test sets

## Installation & Usage

### Prerequisites
```bash
pip install pandas scikit-learn xgboost matplotlib seaborn joblib
```

### Training the Model
```python
python model_scalar.py
```

### Loading Saved Model
```python
import joblib
model = joblib.load('XGB_model.pkl')
scaler = joblib.load('Scaler.pkl')

# Preprocess new data
X_new_scaled = scaler.transform(X_new)
predictions = model.predict_proba(X_new_scaled)[:, 1]
```

## Clinical Significance
This model assists in:
- **Early Detection**: Identifies at-risk individuals for early intervention
- **Screening Programs**: Automated initial assessment for large populations
- **Resource Allocation**: Prioritizes follow-up testing for high-risk patients
- **Prevention**: Enables lifestyle interventions before diabetes onset

## Limitations
- Model trained on Pima Indian female population (may not generalize to other demographics)
- Based on historical data (medical standards may have evolved)
- Should be used as a screening tool, not definitive diagnosis
- Requires validation on independent datasets

## Future Enhancements
- Hyperparameter tuning using GridSearchCV or RandomizedSearchCV
- Cross-validation for more robust performance estimates
- Feature engineering (polynomial features, interaction terms)
- Ensemble methods combining multiple models
- Deployment as REST API for real-time predictions
- Integration with electronic health record systems

---

*Note: This model is designed for educational and research purposes. Clinical decisions should always involve qualified healthcare professionals.*
