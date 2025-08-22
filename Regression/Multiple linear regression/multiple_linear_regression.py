#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Aug  8 19:27:32 2025

@author: dastl
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from backwardElimination import UsingPValues

# Importar el data set
data_set = pd.read_csv("50_Startups.csv")
                #Filas, Columnas
x = data_set.iloc[:, :-1].values
y = data_set.iloc[:, 4].values

# Codificar datos categóricos
label_encoder_x = preprocessing.LabelEncoder()
x[:, 3] = label_encoder_x.fit_transform(x[:, 3])
ct = ColumnTransformer([('states_dummy_values', OneHotEncoder(categories='auto'), [3])], remainder='passthrough')
x = np.array(ct.fit_transform(x), dtype = np.float64)

# Eliminación de "trap value dummy"
x = x[:, 1:]

# Dividir el data set en conjunto de entrenamiento y conjunto de testing
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 0)

# Escalado de variables
"""sc_x = StandardScaler()
x_train = sc_x.fit_transform(x_train)
x_test = sc_x.transform(x_test)"""

regression = LinearRegression()
regression.fit(x_train, y_train)

# Predicción de los resultados en el conjunto de testing
y_pred = regression.predict(x_test)



# Construir el modelo óptimo de RLM utilizando la eliminación hacia atras
# import statsmodels.api as sm

SL = 0.05

# statsmodels ocupa que mis datos tengan el termino independiente (aunque luego lo re calcule)
x = np.append(arr = np.ones((50,1)).astype(int), values = x, axis = 1)

x_opt = x[:, [0, 1, 2, 3, 4, 5]]
x_modeled = UsingPValues(x_opt, y, SL)





