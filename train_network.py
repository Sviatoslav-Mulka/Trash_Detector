import matplotlib.pyplot as plt
import numpy as np
import os
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential

# --- НАЛАШТУВАННЯ ---
data_dir = 'dataset'

# Розмір фото (стандарт)
img_height = 180
img_width = 180

# Налаштування навчання
batch_size = 32
epochs_count = 15 

print("Завантаження даних (сканування папок)...")

# --- 1. ЗАВАНТАЖЕННЯ ДАНИХ ---
# Автоматично знаходить папки і робить з них класи
train_ds = tf.keras.utils.image_dataset_from_directory(
  data_dir,
  validation_split=0.2,
  subset="training",
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size)

val_ds = tf.keras.utils.image_dataset_from_directory(
  data_dir,
  validation_split=0.2,
  subset="validation",
  seed=123,
  image_size=(img_height, img_width),
  batch_size=batch_size)

# Перевірка класів
class_names = train_ds.class_names
print(f"Знайдені класи: {class_names}")


# --- 2. ОПТИМІЗАЦІЯ ---
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- 3. АРХІТЕКТУРА НЕЙРОМЕРЕЖІ ---
num_classes = len(class_names) 

model = Sequential([
  # Нормалізація
  layers.Rescaling(1./255, input_shape=(img_height, img_width, 3)),
  
  # Згорткові шари (виділення ознак)
  layers.Conv2D(16, 3, padding='same', activation='relu'),
  layers.MaxPooling2D(),
  
  layers.Conv2D(32, 3, padding='same', activation='relu'),
  layers.MaxPooling2D(),
  
  layers.Conv2D(64, 3, padding='same', activation='relu'),
  layers.MaxPooling2D(),
  
  # Класифікатор
  layers.Flatten(),
  layers.Dense(128, activation='relu'),
  
  # Вихідний шар: кількість нейронів дорівнює кількості папок (4)
  layers.Dense(num_classes)
])

model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

model.summary()

# --- 4. НАВЧАННЯ ---
print("Починаємо навчання нової моделі...")
history = model.fit(
  train_ds,
  validation_data=val_ds,
  epochs=epochs_count
)

# --- 5. ЗБЕРЕЖЕННЯ ---
model.save('trash_classifier.keras')
print("Нову модель збережено у файл 'trash_classifier.keras'. Готово!")