#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep 19 20:49:29 2025

@author: dastl
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from sklearn import preprocessing
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# Importar el data set
data_set = pd.read_csv("Churn_Modelling.csv")
x = data_set.iloc[:, 3:13].values
y = data_set.iloc[:, -1].values


# Codificar datos categóricos
label_encoder_x_1 = preprocessing.LabelEncoder()
x[:, 1] = label_encoder_x_1.fit_transform(x[:, 1])

label_encoder_x_2 = preprocessing.LabelEncoder()
x[:, 2] = label_encoder_x_2.fit_transform(x[:, 2])

ct = ColumnTransformer([('paises_dummy_values', OneHotEncoder(categories='auto'), [1])], remainder='passthrough')
x = np.array(ct.fit_transform(x), dtype = np.float64)
x = x[:, 1:]


# Dividir el data set en conjunto de entrenamiento y conjunto de testing
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.25, random_state = 0)

# Escalado de variables
# Usa desviación estandar muestral
# s = sqrt(Σ((xi-x̅)^2)/n-1)
# xi = (xi - x̅) / s
sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

# Ajustar modelo clasificador

# Importar keras
import keras
from keras.models import Sequential
from keras.layers import Dense

# Crear modelo de clasificación aquí

# Capa de entrada y primera capa oculta
classifier = Sequential()
classifier.add(Dense(units  = 6, kernel_initializer = "uniform", 
                     activation = "relu", input_dim = 11))

# Capa oculta
classifier.add(Dense(units  = 6, kernel_initializer = "uniform", activation = "relu"))

# Capa de salida
classifier.add(Dense(units  = 1, kernel_initializer = "uniform", activation = "sigmoid"))

# Compilar la RNA
classifier.compile(optimizer = "adam", loss = "binary_crossentropy", metrics = ["accuracy"])

# Ajustar la RNA al conjunto de entrenamiento
classifier.fit(x_train, y_train, batch_size = 10, epochs = 100);


y_pred = classifier.predict(x_test)
y_pred = (y_pred > 0.5)

# Elaborar matriz de confusión
from sklearn.metrics import confusion_matrix, accuracy_score
cm = confusion_matrix(y_test, y_pred)