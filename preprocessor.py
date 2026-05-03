import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline

class DataPreprocessor:
    # Will handle data transformation/scaling
    # Reference Geron's transformation pipelines portion of Hands on Machine Learning
    # Reference ISLR's section on Data Scaling
    
    def __init__(self):
        self.cat_cols = ['SEX', 'EDUCATION', 'MARRIAGE'] # Categorical columns
        self.zero_bound_cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6'] # Extremely skewed financial columns (min 0, to high maximums)
        self.neg_bound_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6'] # Columns can be pos/neg, contain high outliers
        
        self.standard_cols = ['LIMIT_BAL', 'AGE', 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6'] # Relatively stable columns
        
        self.pipeline = self._build_pipeline()
    
    def _build_pipeline(self):
        # Define pipeline that will first log-transform the data before executing a standard scale
        # Will solve fat-tail problem
        # Ref: "Elements of Statistical Learning", Neural Networks converge faster for more Normal Distributions
        
        log_pipeline = Pipeline([
            ('log1p', FunctionTransformer(np.log1p, validate=True)), 
            ('scaler', StandardScaler())
            ])
            # Bug fix for log_pipeline, ensure proper bracket/parenthesis amount
        
        # Column transformer
        # We apply different transformations to varied columns split up before
        # One-hot converts the categorical cols to binary
        # Log-pipeline scales our extreme maxs
        # RobustScaler used on negative data with large extremes, Standard is sensitive to outliers
        # StandardScaler used on more "regular" data
        
        transformer = ColumnTransformer(
            transformers=[
                ('cat', OneHotEncoder(drop='first', sparse_output=False), self.cat_cols),
                ('log', log_pipeline, self.zero_bound_cols),
                ('robust', RobustScaler(), self.neg_bound_cols),
                ('standard', StandardScaler(), self.standard_cols)
            ],
            remainder='passthrough'
        )
        
        return transformer
    
    # Last two methods transform the train data and test data separately
    # Geron in "Hands on Machine Learning" recommends the two method approach to prevent data leakage
    def fit_transform(self, X_train):
        if not isinstance(X_train, pd.DataFrame):
            X_train = pd.DataFrame(X_train)
        return self.pipeline.fit_transform(X_train)
    
    def transform(self, X_test):
        # Apply learned parameters on test set
        if not isinstance(X_test, pd.DataFrame):
            X_test = pd.DataFrame(X_test)
        return self.pipeline.transform(X_test)