#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug  8 13:11:36 2025

@author: dastl
"""

# simple linear regression
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Importar el data set
data_set = pd.read_csv("Salary_Data.csv")
                #Filas, Columnas
x = data_set.iloc[:, :-1].values
y = data_set.iloc[:, 1].values

# Dividir el data set en conjunto de entrenamiento y conjunto de testing
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 1/3, random_state = 0)

# Escalado de variables - No necesario en este caso
"""sc_x = StandardScaler()
x_train = sc_x.fit_transform(x_train)
x_test = sc_x.transform(x_test)"""



# Crear modelo de regresión
regression = LinearRegression()
# Aqui lo entreno
regression.fit(x_train, y_train)


# Predecir el conjunto de test
y_pred = regression.predict(x_test)


# Visualizar los resultados
plt.scatter(x_train, y_train, color = "red")
plt.plot(x_train, regression.predict(x_train), color="blue")
plt.title("Sueldo vs Años de experiencia (Conjunto de entrenamiento)")
plt.xlabel("Años de experiencia")
plt.ylabel("Sueldo (En dolares)")
plt.show()


# Visualizar los resultados de test
plt.scatter(x_test, y_test, color = "red")
plt.plot(x_train, regression.predict(x_train), color="blue")
plt.title("Sueldo vs Años de experiencia (Conjunto de test)")
plt.xlabel("Años de experiencia")
plt.ylabel("Sueldo (En dolares)")
plt.show()









































