#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug  7 22:47:09 2025

@author: dastl
"""

# Cómo importar librerias - Datos faltantes
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer



# Importar el data set
data_set = pd.read_csv("Data.csv")
                #Filas, Columnas
x = data_set.iloc[:, :-1].values
y = data_set.iloc[:, 3].values



# Tratamiento de los NAN's
imputer = SimpleImputer(missing_values = np.nan, strategy = "mean")
# Calcula los valores según la estrategia 
imputer = imputer.fit(x[:, 1:3])
# Aplica dichos valores calculados según el "missing_values" dicho
x[:, 1:3] = imputer.transform(x[:, 1:3])