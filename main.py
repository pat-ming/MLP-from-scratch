import numpy as np

class LinearLayer:
    def __init__(self, in_dim, out_dim):
        self.weights = np.random.randn(in_dim, out_dim) # shape: in_dim by out_dim
        self.bias = np.zeros((1,out_dim)) # shape 1 by out_dim
        self.vector = None
        self.dW = None
        self.dB = None

    # pretty simple. 
    def forward(self, vector): # vector is of size 1 by in_dim
        self.vector = vector
        return np.dot(vector, self.weights) + self.bias
    
    """# recall that the general notation is z = xW + b, if 
    #   if z_i = x_1w_{1, i} + ... + x_n w_{n, i} + b
    
    #   CALCULATING dW!
    #   dL/dW = dL/dZ * dZ/dW
    #   dW = dZ * x
    #   so if we want to find the gradient of the weight matrix, we have that dW = np.dot(dZ @ x)
    #
    #   x is of size 1 x in_dim, and dZ is 1 x out_dim
    #   how do we dot? take transpose, then x.T is in_dim x 1, dZ is 1 x out_dim
    #   why not dZ.T @ x? then the matrix dimension is out_dim x in_dim,
    #   but W is in_dim x out_dim, so we do the former.

    # CALCULATING dB!
    # if z = xW + b, then dL/dB = dL/dZ * dZ/dB = dZ * 1 = dZ

    # CALCULATING dX! 
    # why do we calculate dX? We need to pass this information to the previous layer
    #
    # z = wX + b
    # dL/dX = dL/dZ * dZ/dX?
    # dX = dZ * w
    # we intend that dX would be 1 x in_dim, dL/dZ is 1 x outdim, and w is in_dim x out_dim, 
    # then dZ * w.T is (1, out) * (out, in) = (1, in)

    # scope: we have to calculate dW, dB, and dActivation = dA"""
    def backward(self, dZ): 
        # calculate dW
        self.dW = np.dot(self.vector.T, dZ)

        # calculate dB
        self.dB = dZ

        # calculate dX (for the next layer)
        dX = np.dot(dZ, self.weights.T)

        return dX
    
    def update(self, lr):
        self.weights -= lr * self.dW
        self.bias -= lr * self.dB
    
    def ReLU(self ,vector):
        return np.maximum(vector, 0)
    
    def sigmoid(self, vector):
        return 1/(1+np.e**(-1*vector))

    def get_details(self):
        print(self.bias)
        print(self.weights)

class ReLU():
    def __init__(self):
        self.memory = None

    def forward(self, vector):
        self.memory = (vector > 0)
        return self.memory * vector
    
    # at this point, self.memory is the dA/dZ, which is 1s or 0s
    def backward(self, dA):
        dZ = self.memory * dA
        return dZ

class MSELoss:
    def __init__(self):
        self.pred = None
        self.act = None

    def forward(self, pred, act):
        self.pred = pred
        self.act = act
        return ((pred-act)**2).mean()

    def backward(self):
        return 2 * (self.pred - self.act)

class MLP:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, input_x):
        for layer in self.layers:
            input_x = layer.forward(input_x)
        return input_x
    
    def backward(self, dA):
        grad = dA

        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        
        return grad
    
    def update(self, lr):
        for layer in self.layers:
            if hasattr(layer, 'update'):
                layer.update(lr)

# Let's try building the super simple identity function f(x) = x

# dataset
X_train = np.arange(1001).reshape(-1, 1).astype(float)
Y_train = np.arange(1001).reshape(-1, 1).astype(float)

# training loop
epochs = 100

# finding optimal learning rate
def trainLoop(learnrate):
    layers = [
        LinearLayer(1, 10),
        ReLU(),
        LinearLayer(10, 1)
    ]

    model = MLP(layers)
    crit = MSELoss()

    for epoch in range(epochs):
        total_loss = 0

        for i in range(len(X_train)):
            # define the data element used
            x = X_train[i:i+1]
            y = Y_train[i:i+1]

            # forward pass
            prediction = model.forward(x)
            loss = crit.forward(prediction, y)
            total_loss += loss

            # backward pass (find gradients)
            dA = crit.backward()
            model.backward(dA)

            model.update(lr = learnrate)

    test_val = np.array([[8008]])
    pred_val = model.forward(test_val)
    difference = test_val-pred_val[0, 0]
    print(f"Testing {test_val[0,0]}, Predicted: {pred_val[0,0]}, difference is {difference}")
    return np.abs(difference)

for i in range(10):
    lr = 1/(10**(i+5))
    print(f"#{i+1}: Training with lr = {lr}")
    trainLoop(lr)
    print("---------------------------------")

# # looks like lr around 1e-07 is the best! But let's get even more precise.

lrs = np.logspace(-6, -9, num=20)

losses = {}

for i in range(len(lrs)):
    print(f"#{i+1}: Training with lr = {lrs[i]}")
    loss = trainLoop(lrs[i])
    print("---------------------------------")
    losses.update({lrs[i]: loss})

# # 1. Find the best learning rate (the key)
best_lr = min(losses, key=losses.get)

# # 2. Get the actual loss value for that lr
min_loss = losses[best_lr]

print(f"--- Search Complete ---")
print(f"Best Learning Rate: {best_lr:.2e}")
print(f"Minimum Difference Achieved: {min_loss[0, 0]:.8f}")

# best value is a learning rate of 4.28e-09.

# so how good is it?    

layers = [
    LinearLayer(1, 10),
    ReLU(),
    LinearLayer(10, 1)
]

model = MLP(layers)
crit = MSELoss()

for epoch in range(epochs):
    total_loss = 0

    for i in range(len(X_train)):
        # define the data element used
        x = X_train[i:i+1]
        y = Y_train[i:i+1]

        # forward pass
        prediction = model.forward(x)
        loss = crit.forward(prediction, y)
        total_loss += loss

        # backward pass (find gradients)
        dA = crit.backward()
        model.backward(dA)

        model.update(lr = 4.28e-09)

    if (epoch + 1) % 20 == 0:
        avg_loss = total_loss / len(X_train)
        print(f"Epoch #{epoch + 1} | Average Loss: {avg_loss.item():.8f}")

    avg_loss = total_loss / len(X_train)
    print(f"Epoch #{epoch + 1} | Average Loss: {avg_loss.item():.8f}")

losses = []

for i in range(1000, 10001): 
    test_value = np.array([[float(i)]])
    prediction = model.forward(test_value).item() # Get the number
    
    error = abs(i - prediction)
    losses.append(error)

    if (i + 1) & 20 == 0:
        print(f"Input: {i} | Predicted: {prediction:.2f} | Error: {error:.2f}")

avg_test_error = sum(losses) / len(losses)
print(f"\nAverage Test Error: {avg_test_error:.4f}")

# on average, the identity function is off by 0.0123 on data not in the training dataset! Good proof of concept.