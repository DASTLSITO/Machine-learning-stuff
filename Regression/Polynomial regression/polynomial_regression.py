#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Aug 10 19:57:23 2025

@author: dastl
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import numpy as np

# Importar el data set
data_set = pd.read_csv("Position_Salaries.csv")
                #Filas, Columnas
x = data_set.iloc[:, 1:2].values
y = data_set.iloc[:, 2].values


# Dividir el data set en conjunto de entrenamiento y conjunto de testing
# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 0)

# Escalado de variables
"""sc_x = StandardScaler()
x_train = sc_x.fit_transform(x_train)
x_test = sc_x.transform(x_test)"""

# Ajustar la regresión lineal con el data set
from sklearn.linear_model import LinearRegression
lin_reg = LinearRegression()
lin_reg.fit(x, y)

# Ajustar la regresión con el data set (Polinómica en este caso)
from sklearn.preprocessing import PolynomialFeatures
poly_reg = PolynomialFeatures(degree = 3)
x_poly = poly_reg.fit_transform(x)
lin_reg_2 = LinearRegression()
lin_reg_2.fit(x_poly, y)

# Visualización de los resultados del modelo lineal
plt.scatter(x, y, color = "red")
plt.plot(x, lin_reg.predict(x), color="blue")
plt.title("Sueldo vs Puesto (Conjunto de entrenamiento)")
plt.xlabel("Puesto (Importancia)")
plt.ylabel("Sueldo (En dolares)")
plt.show()


# Visualización de los resultados del modelo polinómico
x_grid = np.arange(np.min(x), np.max(x), 0.1)
x_grid = x_grid.reshape(len(x_grid),1)

plt.ticklabel_format(useOffset=False, style='plain')
plt.scatter(x, y, color = "red")
plt.plot(x_grid, lin_reg_2.predict(poly_reg.fit_transform(x_grid)), color="blue")
plt.title("Sueldo vs Puesto (Conjunto de entrenamiento)")
plt.xlabel("Puesto (Importancia)")
plt.ylabel("Sueldo (En dolares)")
plt.show()

