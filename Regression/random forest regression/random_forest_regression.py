#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Aug 16 14:28:29 2025

@author: dastl
"""

# Regresión con Bosques aleatorios

import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt

# Importar el data set
data_set = pd.read_csv("Position_Salaries.csv")
                #Filas, Columnas
x = data_set.iloc[:, 1:2].values
y = data_set.iloc[:, 2].values


# Dividir el data set en conjunto de entrenamiento y conjunto de testing
#x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 0)

# Escalado de variables
"""sc_x = StandardScaler()
x_train = sc_x.fit_transform(x_train)
x_test = sc_x.transform(x_test)"""

from sklearn.ensemble import RandomForestRegressor

regression = RandomForestRegressor(n_estimators = 1000000, random_state = 0)
regression.fit(x, y)


x_grid = np.arange(np.min(x), np.max(x), 0.1)
x_grid = x_grid.reshape(len(x_grid), 1)

plt.ticklabel_format(useOffset=False, style='plain')

plt.scatter(x, y, color = "red")
plt.plot(x_grid, regression.predict(x_grid), color="blue")
plt.title("Arbol de regresión")
plt.xlabel("Puesto (Importancia)")
plt.ylabel("Sueldo (En dolares)")
plt.show()
