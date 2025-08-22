#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 21 18:39:05 2025

@author: dastl
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


# Importar el data set
data_set = pd.read_csv("Social_Network_Ads.csv")
x = data_set.iloc[:, 0:2].values
y = data_set.iloc[:, 2].values


# Dividir el data set en conjunto de entrenamiento y conjunto de testing
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.25, random_state = 0)

# Escalado de variables
sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

# Ajustar modelo clasificador

# Crear modelo de clasificación aquí
from sklearn.neighbors import KNeighborsClassifier
classifier = KNeighborsClassifier(n_neighbors = 5, metric = "minkowski", p = 2)
classifier.fit(x_train, y_train)

y_pred = classifier.predict(x_test)

# Elaborar matriz de confusión
from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
print(accuracy)  # Muestra la precisión del modelo

# Visualización de los resultados en el conjunto de entrenamiento
x_set, y_set = sc.inverse_transform(x_train), y_train  # Inversa para visualizar en la escala original
x1_arange = np.arange(start = x_set[:, 0].min() - 1, stop = x_set[:, 0].max() + 1, step = 1)
x2_arange = np.arange(start = x_set[:, 1].min() - 1, stop = x_set[:, 1].max() + 1, step = 500)
x1, x2 = np.meshgrid(x1_arange, x2_arange)
x1_points = x1.ravel()
x2_points = x2.ravel()
grid_points = np.array([x1_points, x2_points]).T
grid_points_transformated = sc.transform(grid_points)
y_pred = classifier.predict(grid_points_transformated).reshape(x1.shape)
plt.contourf(x1, x2, y_pred, alpha = 0.50, cmap = ListedColormap(('red', 'green')))
plt.xlim(x1.min(), x1.max())
plt.ylim(x2.min(), x2.max())
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(x_set[y_set == j, 0], x_set[y_set == j, 1], 
           color = ['red', 'green'][i], label = j, s=40)
plt.title('Clasificador (Conjunto de Entrenamiento)')
plt.xlabel('Edad')
plt.ylabel('Sueldo')
plt.legend()
plt.show()

# Visualización de los resultados en el conjunto de prueba
x_set, y_set = sc.inverse_transform(x_test), y_test  # Inversa para visualizar en la escala original
x1_arange = np.arange(start = x_set[:, 0].min() - 1, stop = x_set[:, 0].max() + 1, step = 1)
x2_arange = np.arange(start = x_set[:, 1].min() - 1, stop = x_set[:, 1].max() + 1, step = 500)
x1, x2 = np.meshgrid(x1_arange, x2_arange)
x1_points = x1.ravel()
x2_points = x2.ravel()
grid_points = np.array([x1_points, x2_points]).T
grid_points_transformated = sc.transform(grid_points)
y_pred = classifier.predict(grid_points_transformated).reshape(x1.shape)
plt.contourf(x1, x2, y_pred, alpha = 0.50, cmap = ListedColormap(('red', 'green')))
plt.xlim(x1.min(), x1.max())
plt.ylim(x2.min(), x2.max())
for i, j in enumerate(np.unique(y_set)):
    plt.scatter(x_set[y_set == j, 0], x_set[y_set == j, 1], 
           color = ['red', 'green'][i], label = j, s=40)
plt.title('Clasificador (Conjunto de Entrenamiento)')
plt.xlabel('Edad')
plt.ylabel('Sueldo')
plt.legend()
plt.show()


