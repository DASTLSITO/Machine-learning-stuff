#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Sep  7 15:45:58 2025

@author: dastl
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Preprocesamiento de los datos
dataset = pd.read_csv('Market_Basket_Optimisation.csv', header = None)  # Cargar el dataset sin encabezado
transactions = list()
 
#for i in range(0,len(dataset)):
    #transactions.append(dataset.iloc[i,:].dropna().tolist()) # Convertir los datos en transacciones de items
transactions = [dataset.iloc[i,:].dropna().tolist() for i in range(0, len(dataset))]
# Entrenamiento del modelo Apriori sobre el dataset
from apyori import apriori  # Importar la librería apriori
rules = apriori(transactions = transactions, min_support = 0.003, min_confidence = 0.2, min_lift = 3, min_length = 2, max_length = 2)  # Generar las reglas de asociación
 
# Visualización de los resultados

## Mostrar los primeros resultados provenientes directamente de la función apriori
results = list(rules)  # Convertir el resultado en lista
results[0]

# Organizar los resultados de manera más legible en un DataFrame de Pandas
def inspect(results):
    lhs         = [tuple(result[2][0][0])[0] for result in results]  # Elemento de la izquierda de la regla
    rhs         = [tuple(result[2][0][1])[0] for result in results]  # Elemento de la derecha de la regla
    supports    = [result[1] for result in results]  # Soporte de la regla
    confidences = [result[2][0][2] for result in results]  # Confianza de la regla
    lifts       = [result[2][0][3] for result in results]  # Lift de la regla
    return list(zip(lhs, rhs, supports, confidences, lifts))  # Combinar todo en una lista

# Convertir los resultados en un DataFrame para facilitar la visualización
resultsinDataFrame = pd.DataFrame(inspect(results), columns = ['Left Hand Side', 'Right Hand Side', 'Support', 'Confidence', 'Lift'])

# Mostrar los resultados sin ordenar
resultsinDataFrame

# Mostrar los resultados ordenados por el valor de Lift en orden descendente
resultsinDataFrame.nlargest(n = 10, columns = 'Lift')  # Top 10 reglas con mayor Lift