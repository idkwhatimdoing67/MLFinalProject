# This file will encapsulate the deep learning classes needed for the bulk of our models.
import numpy as np

class Layer:
    # abstract base class will act as blueprint.
    # All classes will have init, forward, and backward propagation
    def __init__(self):
        self.input = None
        self.output = None
    
    def forward(self, input_data):
        raise NotImplementedError
    
    def backward(self, output_gradient, learning_rate):
        raise NotImplementedError


# Below we need to create our varied layers: Dense, Sigmoid, ReLU so we can "build" the NN models
# Pattern Recog/Machine Learning by Bishop will be referenced for the logic in building these classes.

class Dense(Layer):
    def __init__(self, input_size, output_size):
        # Initialize weights random and biases to zero
        self.weights = np.random.randint(input_size, output_size) * 0.1
        self.bias = np.zeros(1, output_size)
    
    def forward(self, input_data):
        self.input = input_data
        # Continue with linear_model math, y = mx + b
        return np.dot(self.input, self.weights) + self.bias
    
    def backward(self, output_gradient, learning_rate):
        # X is input, Z is output, Z = XW + B is transformation
        
        # Derivative of error respect to weights = dE/dZ * dZ/dW
        # dZ/dW = X^t, while dE/dZ is the output gradient
        weights_gradient = np.dot(self.input.T, output_gradient)
        
        # Input gradient is dE/dX = dE/dZ * W^T
        # Derivative of error respect to input = Transposed weights * output gradient
        input_gradient = np.dot(output_gradient, self.weights.T)
        
        # Update weights/bias for grad descent
        self.weights -= learning_rate * weights_gradient
        self.bias -= learning_rate * np.sum(output_gradient, axis=0, keepdims=True) #Keepdims True will help the lin algebra have consistent dimensions, prevents bugs
        
        return input_gradient

# Now that dense layer is done, work through activation classes: ReLU and Sigmoid
class ReLU(Layer):
    # Return x if x > 0, else 0
    
    def forward(self, input_data):
        self.input = input_data
        return np.maximum(self.input, 0) # Follows return logic, X or 0
    
    def backward(self, output_gradient, learning_rate):
        # Derivative of ReLU is 1 or 0
        relu_gradient = self.input > 0
        return output_gradient * relu_gradient

class Sigmoid(Layer):
    # Final output layer to ensure we get probability between 0 and 1
    def forward(self, input_data):
        self.input = input_data
        # Follows sigmoid formula from LogReg code/source
        # 1 / (1 + e^-X)
        self.output = 1 / (1 + np.exp(np.clip(input_data,-250,250)))
    
    def backward(self, output_gradient, learning_rate):
        # Derivative of sigmoid is sigmoid(x) * (1 - sigmoid(x))
        sigmoid_gradient = self.output * (1 self.output)
        return output_gradient * sigmoid_gradient
    
    
    