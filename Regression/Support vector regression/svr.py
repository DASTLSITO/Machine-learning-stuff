#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Aug 13 22:13:03 2025

@author: dastl
"""


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Importar el data set
data_set = pd.read_csv("Position_Salaries.csv")
x = data_set.iloc[:, 1:2].values
y = data_set.iloc[:, 2:3].values


# Dividir el data set en conjunto de entrenamiento y conjunto de testing
# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 0)

# Escalado de variables
sc_x = StandardScaler()
sc_y = StandardScaler()
x = sc_x.fit_transform(x)
y = sc_y.fit_transform(y)


from sklearn.svm import SVR
# rbf = radial base function, es por defecto este
regression = SVR(kernel = "rbf")
regression.fit(x, y)

data = sc_x.transform([[6.5]])
y_pred = regression.predict(data)


plt.ticklabel_format(useOffset=False, style='plain')
plt.scatter(x, y, color = "red")
plt.plot(x, regression.predict(x), color="blue")
plt.title("Modelo de regresión (SVR)")
plt.xlabel("Puesto (Importancia)")
plt.ylabel("Sueldo (En dolares)")
plt.show()








