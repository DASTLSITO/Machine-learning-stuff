#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug  7 18:52:21 2025

@author: dastl
"""

# Plantilla de pre procesado

# Cómo importar librerias
import pandas as pd
from sklearn.model_selection import train_test_split

# Importar el data set
data_set = pd.read_csv("Data.csv")
                #Filas, Columnas
x = data_set.iloc[:, :-1].values
y = data_set.iloc[:, 4].values


# Dividir el data set en conjunto de entrenamiento y conjunto de testing
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 0)

# Escalado de variables
"""sc_x = StandardScaler()
x_train = sc_x.fit_transform(x_train)
x_test = sc_x.transform(x_test)"""
