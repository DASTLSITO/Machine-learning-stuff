#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 15:14:35 2025

@author: dastl
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy as sc

from sklearn.datasets import make_circles

n = 500
p = 2

X, Y = make_circles(n_samples = n, factor = 0.5, noise  = 0.05)
Y = Y[:, np.newaxis]

plt.scatter(X[:, 0], X[:, 1])
plt.show()

# Capa de la red
class neural_layer():
    def __init__(self, n_conn, n_neur, act_f):
        self.act_f = act_f
        self.b = np.random.rand(1, n_neur) * 2 -1
        self.W = np.random.rand(n_conn, n_neur) * 2 -1
        
# función de activación

sigm = (lambda x: 1 / (1 + np.e ** (-x)),
        lambda x: x * (1 - x))   

relu = lambda x: np.maximum(0, x)

_x = np.linspace(-5, 5, 100)   
plt.plot(_x, sigm[0](_x))


def create_nn(topology, act_f):
    nn = []
    for l, layer in enumerate(topology[:-1]):
        nn.append(neural_layer(topology[l], topology[l+1], act_f))
    return nn

topology = [p, 4, 8, 1]

neural_net = create_nn(topology, sigm)

l2_cost = (lambda Yp, Yr: np.mean((Yp - Yr) ** 2),
           lambda Yp, Yr: (Yp - Yr))

def forward(neural_net, X):
    out = [(None, X)]
    for l, layer in enumerate(neural_net):
        z = out[-1][1] @ layer.W + layer.b
        activation = layer.act_f[0](z)
        out.append((z, activation))
    return out 

def train(neural_net, X, Y, l2_cost, lr = 0.5, train = True, epochs = 100):
    if train:   
        for i in range(0, epochs):
            out = forward(neural_net, X)
            deltas = []
            # Backward pass
            for l in reversed(range(0, len(neural_net))):
               z = out[l + 1][0]
               a = out[l + 1][1]
               
               if l == len(neural_net) - 1:
                   # Calcular delta de la ultima capa
                   deltas.insert(0, l2_cost[1](a, Y) * neural_net[l].act_f[1](a))
               else:
                   # Calcular delta respecto a capa previa
                   next_W = neural_net[l + 1].W 
                   deltas.insert(0, deltas[0] @ next_W.T * neural_net[l].act_f[1](a))
           
               # Gradient descent
               neural_net[l].b -= np.mean(deltas[0], axis = 0, keepdims = True) * lr
               neural_net[l].W -= out[l][1].T @ deltas[0] * lr
        
    return out[-1][1]


result = train(neural_net, X, Y, l2_cost, 0.025, True, epochs = 4000)
result_boolean = result > 0.5
print()

    
    