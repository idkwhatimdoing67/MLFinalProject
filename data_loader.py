# The point of this file will be to contain the Dataloader class
# The class will be responsible for loading the data from UCIMLRepo and seperating the test data

import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split

class DataLoader:
    
    # Intializes dataset from UCIMLRepo
    def __init__(self, uci_id=350):
        self.uci_id = uci_id
    
    # Will take the df and split the train/test into 80/20
    def fetch_and_split(self, test_size=0.2, random_state=42):
        print("Fetching from UCMLRepo") # Print statement for debugging
        dataset = fetch_ucirepo(id=self.uci_id) # Assign dataset as uci data for project (Credit card)
        
        X = dataset.data.features.copy() #Assign features to X
        y = dataset.data.targets.squeeze() #Assign targets to y, ensure 1D
        
        # Fix for logical error, need to ensure consistent column naming
        expected_columns = [
            'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE', 
            'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6', 
            'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6', 
            'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6'
        ]
        
        # Will map new col names onto generic titles if that's how the cols come in
        if len(X.columns) == 23:
            X.columns = expected_columns
        
        # If col names are descriptive, standardize them with proper capitalization
        else:
            X.columns = [str(col).upper() for col in X.columns]
        
        #Train/Test Split, ensure we're only working with 80% to avoid hyper-param fitting to ENTIRE dataset
        # ML book by Geron (2019) suggests importance of stratified split
        # Bug-fix, ensure X_train, X_test...etc not X_train, y_train....etc
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Output print
        print(f"Data Split Complete: {len(X_train)} Train | {len(X_test)} Test")
        return X_train, X_test, y_train, y_test