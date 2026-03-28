# nn.scratch

A neural network built from scratch using only NumPy. No PyTorch, no TensorFlow — just matrix math and backpropagation.

## What it does

Implements a simple MLP (multi-layer perceptron) that learns the identity function `f(x) = x`, achieving ~0.01 average error on unseen data.

## Components

- `LinearLayer` — fully connected layer with forward/backward passes
- `ReLU` — activation function
- `MSELoss` — mean squared error loss
- `MLP` — chains layers together

## Run

```bash
pip install numpy
python main.py
```
