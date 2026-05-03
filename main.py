from data_loader import DataLoader
from preprocessor import DataPreprocessor
from deep_learning_models import NeuralNetwork, Dense, ReLU, Sigmoid, ResidualBlock, RNNCell
import numpy as np

# Designed to act as the driver file for the varied classes built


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
    
    


if __name__ == "__main__":
    main()