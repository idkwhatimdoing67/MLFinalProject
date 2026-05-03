from baseline_models import LogisticRegression # Need to compare the baseline first
from data_loader import DataLoader
from preprocessor import DataPreprocessor
from deep_learning_models import NeuralNetwork, Dense, ReLU, Sigmoid, ResidualBlock, RNNCell
import numpy as np

# Designed to act as the driver file for the varied classes built

def calculate_accuracy(y_true, y_pred_proba, threshold=0.5):
    # Helps calculate accuracies of varied models
    y_pred_proba = np.array(y_pred_proba).flatten()
    y_pred = np.array([1 if p > threshold else 0 for p in y_pred_proba])
    y_true_flat = y_true.values.reshape(-1) # Flatten for comparison
    return np.mean(y_pred == y_true_flat)
    
def main():
    print("Start pipeline")
    loader = DataLoader(uci_id=350)
    X_train, X_test, y_train, y_test = loader.fetch_and_split(test_size=0.2) # Train/Test Split for 80/20
    
    print("Preprocessing")
    preprocessor = DataPreprocessor()
    
    # Ensure fit_transform the train, transform the test.  Difference important to prevent leakage
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_test_scaled = preprocessor.transform(X_test)
    
    # Output new feature number from one-hot encode
    input_dim = X_train_scaled.shape[1]
    print(f"Data transformed. New feature count: {input_dim}")
    
    
    # Almost forgot to actually include our baseline
    # Logistic Regression model will be the base to compare the three NN models below
    print("LogReg")
    log_reg = LogisticRegression()
    
    # Below we're going to build out the three deep learning models using the class design from before
    # The idea will be that we can use main to put the pieces we built earlier together rather than having
    # to design all of those from scratch
    
    # MLP
    print("MLP")
    mlp = NeuralNetwork()
    mlp.add(Dense(input_size=input_dim, output_size=16))
    mlp.add(ReLU())
    mlp.add(Dense(input_size=16, output_size=8))
    mlp.add(ReLU())
    mlp.add(Dense(input_size=8, output_size= 1))
    mlp.add(Sigmoid())
    
    
    # Resnet
    print("ResNet")
    resnet = NeuralNetwork()
    resnet.add(Dense(input_size=input_dim, output_size=16))
    resnet.add(ReLU())
    
    # Skip connection, Input 16 -> Output 16
    resnet.add(ResidualBlock(size=16))
    resnet.add(Dense(input_size=16, output_size=1))
    resnet.add(Sigmoid())
    
    
    # RNN
    print("RNN")
    
    # Need to change dimension so RNN can take (samples, time, features)
    X_train_rnn = np.expand_dims(X_train_scaled, axis=1)
    X_test_rnn = np.expand_dims(X_test_scaled, axis=1)
    
    rnn = NeuralNetwork()
    rnn.add(RNNCell(input_size=input_dim, hidden_size=16))
    rnn.add(Dense(input_size=16, output_size=1))
    rnn.add(Sigmoid())
    
    
    # Model training section
    # Adjust these
    epochs = 5000
    learning_rate = 0.00005
    
    print("Train Logistic Regression")
    log_reg.fit(X_train_scaled, y_train.values)
    
    print("Train MLP")
    mlp.fit(X_train_scaled, y_train, epochs=epochs, learning_rate=learning_rate)
    
    print("Train ResNet")
    resnet.fit(X_train_scaled, y_train, epochs=epochs, learning_rate=learning_rate)
    
    print("Train RNN")
    rnn.fit(X_train_rnn, y_train, epochs=epochs, learning_rate=learning_rate)
    
    
    # Evaluation Section
    print("Evaluation:")
    
    # Logistic Regression Eval
    logreg_preds = log_reg.predict_proba(X_test_scaled)
    logreg_acc = calculate_accuracy(y_test, logreg_preds)
    
    # MLP Eval
    mlp_preds = mlp.predict(X_test_scaled)
    mlp_acc = calculate_accuracy(y_test, mlp_preds)
    
    # ResNet Eval
    resnet_preds = resnet.predict(X_test_scaled)
    resnet_acc = calculate_accuracy(y_test, resnet_preds)
    
    # RNN Eval
    rnn_preds = rnn.predict(X_test_rnn)
    rnn_acc = calculate_accuracy(y_test, rnn_preds)
    
    # Print Results Section
    print(f"Logistic Regression Baseline: {logreg_acc * 100:.2f}%")
    print("-" * 35)
    print(f"MLP Custom Accuracy:          {mlp_acc * 100:.2f}%")
    print(f"ResNet Custom Accuracy:       {resnet_acc * 100:.2f}%")
    print(f"RNN Sequence Accuracy:        {rnn_acc * 100:.2f}%")
    
    


if __name__ == "__main__":
    main()