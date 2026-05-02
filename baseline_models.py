# This file will encapsulate the Logistic Regression Class


import numpy as np

class LogisticRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None
        self.loss_history = []
    
    def _sigmoid(self, z):
        # Map real values into probability between 0 and 1
        # Reference ISLR for equation: P(X) = 1/1+e^-z
        # Reference McKinney python for data analysis for np vectorization design
        
        z = np.clip(z, -250, 250) # Prevent overflow errors by limiting to ABS(250)
        return 1/(1 + np.exp(-z)) # Formula in place
    
    def fit (self, X, y):
        # Remember a y = mx + b structure for conceptual
        # Intialize weights to zero
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Gradiant descent training loop
        for epoch in range(self.epochs):
            # Forward pass: Take the line, calc sigmoid off of it
            linear_model = np.dot(X, self.weights) + self.bias #Fancy version of mx+b
            y_predicted = self._sigmoid(linear_model)
            
            # Calculate gradient using derivatives
            # Reference Bishop (Pattern Recog/Machine Learning) for gradient calculations
            
            # Gradient of mean error for weights (1/n_samples) * The product of transposed X and difference of y_predict & y
            dw = (1/n_samples) * np.dot(X.T, (y_predicted - y))
            
            # Gradient of mean error for bias
            db = (1/n_samples) * np.sum((y_predicted - y))
            
            # Backward pass updates weights/bias
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict_proba(self,X):
        # Returns probability of default
        linear_model = np.dot(X, self.weights) + self.bias # Same linear model as before
        return self._sigmoid(linear_model)
    
    def predict(self, X, threshold=0.5):
        # Convert probability to a classification 0 or 1
        y_predicted = self.predict_proba(X)
        return [1 if i > threshold else 0 for i in y_predicted] # Classifies proba > 0.5 as 1 else is 0
        

        