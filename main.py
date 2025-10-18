import cv2
import numpy as np
import glob
import matplotlib.pyplot as plt

##Obtenemos la imagen
imagenLunar = cv2.imread(
    r'C:\Users\Victo\Desktop\UDEMY\PYTHON\Deep_Learning_y_Computer_Vision_en_TensorFlow\datasetLunares\dysplasticNevi\train\dysplasticNevi5.jpg')


def getFeatures(img):
    # Convertir a escala de grises
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Aplicar Otsu
    tresbol, _ = cv2.threshold(imgGray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Crear máscara binaria
    mask = np.uint8(1 * (imgGray < tresbol))

    # Evitar división por cero
    area = np.sum(mask)
    if area == 0:
        return [0, 0, 0]

    # Calcular promedio de color dentro de la máscara
    B = (1 / 255) * np.sum(img[:, :, 0] * mask) / area
    G = (1 / 255) * np.sum(img[:, :, 1] * mask) / area
    R = (1 / 255) * np.sum(img[:, :, 2] * mask) / area

    return [B, G, R]



# Generacion del dataset de caracteristicas

##Seran las imagenes de entrenamiento
paths = [
    r'C:\Users\Victo\Desktop\UDEMY\PYTHON\Deep_Learning_y_Computer_Vision_en_TensorFlow\Clasificador_Lunares_Piel\imgTrain\dysplasticNevi\train',
    r'C:\Users\Victo\Desktop\UDEMY\PYTHON\Deep_Learning_y_Computer_Vision_en_TensorFlow\Clasificador_Lunares_Piel\imgTrain\spitzNevus\train']

# Etiquetas
labels = []
# Caracteristicas
features = []

for label, path in enumerate(paths):
    # Leer todas las imágenes JPG en la ruta especificada
    for filename in glob.glob(path + '/*.jpg'):
        print("Procesando:", filename)
        # Leer la imagen
        img = cv2.imread(filename)
        # Extraer y almacenar las características
        features.append(getFeatures(img))
        # Almacenar la etiqueta correspondiente
        labels.append(label)

features = np.array(features)
labels = np.array(labels)
labels = 2 * labels - 1

# Visualizar del dataset en el espacio de caracteristicas
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

for i, features_row in enumerate(features):
    # Dependiendo de la etiqueta, usar un color y marcador diferente
    if labels[i] == -1:
        ax.scatter(features_row[0], features_row[1], features_row[2], c='k', marker='*')
    else:
        ax.scatter(features_row[0], features_row[1], features_row[2], c='r', marker='*')

ax.set_xlabel('B')
ax.set_ylabel('G')
ax.set_zlabel('R')

plt.show()