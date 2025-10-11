#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug  7 22:46:40 2025

@author: dastl
"""

# Cómo importar librerias - Datos categoricos
import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer



# Importar el data set
data_set = pd.read_csv("Data.csv")
                #Filas, Columnas
x = data_set.iloc[:, :-1].values
y = data_set.iloc[:, 3].values



# Codificar datos categóricos
label_encoder_x = preprocessing.LabelEncoder()
# Calcula y aplica dichos valores, esto es para tranformar strings a numeros (Francia = 0, España = 1, etc)
x[:, 0] = label_encoder_x.fit_transform(x[:, 0])

# Transformamos esos numeros de 0, 1, 2, etc. A variables dummy
ct = ColumnTransformer([('paises_dummy_values', OneHotEncoder(categories='auto'), [0])], remainder='passthrough')
x = np.array(ct.fit_transform(x), dtype = np.float64)

# Purchased pasa de Yes o No a 1 o 0
label_encoder_y = preprocessing.LabelEncoder()
y = label_encoder_y.fit_transform(y)