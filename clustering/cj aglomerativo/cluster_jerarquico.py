#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Sep  6 12:56:27 2025

@author: dastl
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

dataset = pd.read_csv("Mall_Customers.csv")
x = dataset.iloc[:, 3:5].values

# Utilizar el dendograma para el número óptimo de clusters
import scipy.cluster.hierarchy as sch

dendogram = sch.dendrogram(sch.linkage(x, method = "ward"))
plt.title("Dendograma")
plt.xlabel("Clientes")
plt.ylabel("Distancia Euclídea")
plt.show()

# Ajustar el clustering jerárquico

from sklearn.cluster import AgglomerativeClustering

hc = AgglomerativeClustering(n_clusters = 5, metric = "euclidean", linkage = "ward")
y_hc = hc.fit_predict(x)


# Visualización de los clusters
plt.scatter(x[y_hc == 0, 0], x[y_hc == 0, 1], s = 40, c = "red", label = "Promedios")
plt.scatter(x[y_hc == 1, 0], x[y_hc == 1, 1], s = 40, c = "green", label = "Objetivo")
plt.scatter(x[y_hc == 2, 0], x[y_hc == 2, 1], s = 40, c = "blue", label = "Cautos")
plt.scatter(x[y_hc == 3, 0], x[y_hc == 3, 1], s = 40, c = "purple", label = "Convervadores")
plt.scatter(x[y_hc == 4, 0], x[y_hc == 4, 1], s = 40, c = "cyan", label = "Descuidados")
plt.title("Cluster de clientes")
plt.xlabel("Ingresos anuales (En miles de $)")
plt.ylabel("Puntiación de gastos (1-100)")
#plt.legend()
plt.show















