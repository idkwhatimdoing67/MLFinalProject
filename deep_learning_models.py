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
        self.weights = np.random.randn(input_size, output_size) * 0.1
        self.bias = np.zeros((1, output_size))
    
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
        return self.output
    
    def backward(self, output_gradient, learning_rate):
        # Derivative of sigmoid is sigmoid(x) * (1 - sigmoid(x))
        sigmoid_gradient = self.output * (1 - self.output)
        return output_gradient * sigmoid_gradient


class ResidualBlock(Layer):
    # Will implement a ResNet "skip" connection
    # Output = Input + F(Input)
    # Conceptually trying to learn what the difference is
    
    def __init__(self, size):
        # Block contains two dense transformations
        self.dense1 = Dense(size, size)
        self.relu = ReLU()
        self.dense2 = Dense(size, size)
    
    def forward(self,input_data):
        self.input = input_data
        
        # F(x) path, goes through dense -> relu -> dense,
        out1 = self.relu.forward(self.dense1.forward(input_data))
        self.out2 = self.dense2.forward(out1)
        
        # Add original input to transformed output: (Input + F(input))
        return self.input + self.out2
    
    def backward(self, output_gradient, learning_rate):
        # Backpropagate through F(x) path
        # Gradient = original error + F'(error)
        # Bishop ML book useful for addressing the vanishing signal problem in implementation
        grad2 = self.dense2.backward(output_gradient, learning_rate)
        grad1 =  self.relu.backward(grad2, learning_rate)
        grad_dense = self.dense1.backward(grad1, learning_rate)
        
        return output_gradient + grad_dense
    

class RNNCell(Layer):
    # Recurrent Neural Network Cell
    def __init__(self, input_size, hidden_size):
        self.hidden_size = hidden_size
        
        # Define two RNN weights
        # Current weights
        self.W_hx = np.random.randn(input_size, hidden_size) * 0.1
        # Weights for memory of prior state
        self.W_hh = np.random.randn(hidden_size, hidden_size) * 0.1
        self.bias_h = np.zeros((1, hidden_size))

    def forward(self, input_sequence):
        # sequence shape: (samples, time_steps, features)
        self.input = input_sequence
        batch_size, time_steps, features = input_sequence.shape
        
        # Intialize the memory for first state to zero (can't remember time = -1)
        self.hidden_states = np.zeros((batch_size, time_steps + 1, self.hidden_size))
        
        # Loop through time (Month 1 to 6)
        for t in range(time_steps):
            x_t = input_sequence[:, t, :] # Working with sequence shape.  samples = all, time_steps = t, features = all
            h_prev = self.hidden_states[:, t, :]
            
            #Reference Bishop's ML book for RNN math
            # h_t = tanh(X * W_hx + h_prev * W_hh + b)
            # Mixes the new month of data with prior month
            self.hidden_states[:, t+1, :] = np.tanh(np.dot(x_t, self.W_hx) + np.dot(h_prev, self.W_hh) + self.bias_h)
                # Ensure the line above has the 3D initialization otherwise will return a 2D structure
            
        return self.hidden_states[:, -1, :] # Output final layer
    
    def backward(self, output_gradient, learning_rate):
        batch_size, time_steps, features = self.input.shape 
        
        # Initialize gradients
        dW_hx = np.zeros_like(self.W_hx)
        dW_hh = np.zeros_like(self.W_hh)
        db_h = np.zeros_like(self.bias_h)
        dx = np.zeros_like(self.input)
        
        # Error passed back from output layer
        dh_next = output_gradient
        
        # Backpropagation through time from month 6 - month 1
        for t in reversed(range(time_steps)):
            # Derivative of tanh
            h_t = self.hidden_states[:, t+1, :]
            dtanh = (1 - h_t ** 2) * dh_next

            # Weight gradient updates over time
            # Bishop's book suggests updating with sums rather than re-calculation
            dW_hx += np.dot(self.input[:, t, :].T, dtanh)
            dW_hh += np.dot(self.hidden_states[:, t, :].T, dtanh)
            db_h += np.sum(dtanh, axis=0, keepdims=True)
            
            # Passes gradient back to input features/hidden state
            dx[:,t,:] = np.dot(dtanh, self.W_hx.T)
            dh_next = np.dot(dtanh, self.W_hh.T)
        
        # Update weights
        self.W_hx -= learning_rate * dW_hx
        self.W_hh -= learning_rate * dW_hh
        self.bias_h -= learning_rate * db_h
        
        return dx
# Final class will be the "manager" it will act as a vehicle to add layers together and then execute the 'created' model
class NeuralNetwork:
    def __init__(self):
        self.layers = [] # Create list of layers to pass through
    
    def add(self, layer):
        # Will allow user to call this to add a layer for the model
        self.layers.append(layer)
    
    def predict(self, input_data):
        # Sends data through layers
        result = input_data
        for layer in self.layers:
            result = layer.forward(result)
        return result
    
    # Adjusted fit method to use for Binary Cross Entropy
    def fit(self, X_train, y_train, epochs, learning_rate):
        n_samples = len(X_train)
        y_train = y_train.values.reshape(-1,1) # Ensure correct shape
        
        for epoch in range(epochs):
            # Forward pass
            output = self.predict(X_train)
            
            # Calculate error Binary Cross Entropy this time
            # Ref Bishop ML book
            error_gradient = (output - y_train)/n_samples
        
            for layer in reversed(self.layers): # move back through list of layers
                # Can cancel sigmoid backward method
                if type(layer).__name__=="Sigmoid":
                    continue
            
                error_gradient = layer.backward(error_gradient, learning_rate)
            
            # Sends a "check in" statement after every 100 epochs
            # Proper BCE checks
            if epoch % 100 == 0:
                epsilon = 1e-9 # Prevent log(0) crashes
                
                # Safely bound the output so we don't take log of exactly 0 or 1
                safe_output = np.clip(output, epsilon, 1 - epsilon)
                bce_loss = -np.mean(y_train * np.log(safe_output) + (1 - y_train) * np.log(1 - safe_output))
                print(f"Epoch {epoch}/{epochs} | Log-Loss: {bce_loss:.4f}")
    
    # Below is the fit code for MSE used in the first experiment
    # If I can't get BCE working I'll revert to using this method.
    '''
    def fit(self, X_train, y_train, epochs, learning_rate):
        n_samples = len(X_train)
        y_train = y_train.values.reshape(-1,1) # Ensure correct shape
        
        for epoch in range(epochs):
            # Forward pass
            output = self.predict(X_train)
            
            # Calculate error (MSE Derivative)
            # 2 * (y - t), ref Bishop ML book
            # Since we need Mean, derivative/n_samples
            error_gradient = 2 * (output - y_train)/n_samples
        
            for layer in reversed(self.layers): # move back through list of layers
                error_gradient = layer.backward(error_gradient, learning_rate) # send error back through layers
            
            # Sends a "check in" statement after every 100 epochs
            if epoch % 100 == 0:
                mse = np.mean((y_train - output)**2)
                print(f"Epoch {epoch}/{epochs} | Error: {mse:.4f}")
    '''  
    

    