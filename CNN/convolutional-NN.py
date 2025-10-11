# Importación de las bibliotecas necesarias
import tensorflow as tf
from tensorflow import keras
#from tensorflow.keras.preprocessing.image import ImageDataGenerator　si
tf.__version__  # Verificar la versión de TensorFlow

# Parte 1 - Preprocesamiento de los Datos

# Preprocesamiento del conjunto de entrenamiento
train_datagen = keras.preprocessing.image.ImageDataGenerator(rescale = 1./255,
                                   shear_range = 0.2,
                                   zoom_range = 0.2,
                                   horizontal_flip = True)
training_set = train_datagen.flow_from_directory('dataset/training_set',
                                                 target_size = (64, 64),
                                                 batch_size = 32,
                                                 class_mode = 'binary')

# Preprocesamiento del conjunto de prueba
test_datagen = keras.preprocessing.image.ImageDataGenerator(rescale = 1./255)
test_set = test_datagen.flow_from_directory('dataset/test_set',
                                            target_size = (64, 64),
                                            batch_size = 32,
                                            class_mode = 'binary')

# Parte 2 - Construcción de la CNN

# Inicializando la Red Neuronal Convolucional (CNN)
cnn = tf.keras.models.Sequential()

# Paso 1 - Capa de Convolución
cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation='relu', input_shape=[64, 64, 3]))

# Paso 2 - Max Pooling
cnn.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))

# Añadir una segunda capa convolucional
cnn.add(tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation='relu'))
cnn.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))

# Paso 3 - Aplanamiento (Flatten)
cnn.add(tf.keras.layers.Flatten())

# Paso 4 - Conexión Completa
cnn.add(tf.keras.layers.Dense(units=128, activation='relu'))

# Paso 5 - Capa de Salida
cnn.add(tf.keras.layers.Dense(units=1, activation='sigmoid'))

# Parte 3 - Entrenamiento de la CNN

# Compilando la CNN
cnn.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy'])

# Entrenando la CNN con el conjunto de entrenamiento y validándola con el conjunto de prueba
cnn.fit(x = training_set, validation_data = test_set, epochs = 25)

# Parte 4 - Hacer una predicción para una imagen individual

import numpy as np
import tensorflow.keras.utils as load_img, img_to_array

# Cargar una imagen para predecir (por ejemplo, una imagen de un gato o perro)
test_image = load_img('dataset/test_image/Hadelin_Dog.jpg', target_size = (64, 64))

# Convertir la imagen a un arreglo NumPy
test_image = img_to_array(test_image)

# Ampliar las dimensiones para que se ajuste al formato de entrada de la CNN
test_image = np.expand_dims(test_image, axis = 0)

# Realizar la predicción
result = cnn.predict(test_image)

# Ver los índices de las clases (gato o perro)
training_set.class_indices

# Asignar la predicción: 1 = perro, 0 = gato
if result[0][0] == 1:
    prediction = 'dog'
else:
    prediction = 'cat'

print(prediction)
