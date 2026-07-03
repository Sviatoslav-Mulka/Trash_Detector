import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import numpy as np
from tensorflow import keras
import matplotlib.pyplot as plt
import random

# --- НАЛАШТУВАННЯ ---
model_path = 'trash_classifier.keras'
test_folder_root = 'test'

# ОНОВЛЕНИЙ СПИСОК КЛАСІВ (Без пластику)
# Важливо: порядок має бути строго алфавітний!
class_names = ['cardboard', 'glass', 'metal', 'paper']

def get_categories():
    """Сканує папку test і знаходить всі підпапки"""
    if not os.path.exists(test_folder_root):
        print(f"Помилка: Папка '{test_folder_root}' не знайдена!")
        return []
    
    categories = [d for d in os.listdir(test_folder_root) 
                  if os.path.isdir(os.path.join(test_folder_root, d))]
    return sorted(categories)

def get_random_image_from_category(category_name):
    """Бере випадкове фото з папки"""
    target_folder = os.path.join(test_folder_root, category_name)
    
    try:
        files = os.listdir(target_folder)
    except FileNotFoundError:
        print(f"Помилка: Папку '{target_folder}' не знайдено.")
        return None

    images = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not images:
        print(f"У папці '{category_name}' немає картинок!")
        return None
        
    random_image = random.choice(images)
    return os.path.join(target_folder, random_image)

def predict_image():
    # 1. Завантаження моделі
    print("Завантаження ШІ...")
    try:
        model = keras.models.load_model(model_path)
    except OSError:
        print(f"Помилка: Файл '{model_path}' не знайдено.")
        return

    # 2. Меню вибору
    categories = get_categories()
    if not categories:
        print("У папці test порожньо!")
        return

    print("\n" + "="*30)
    print(" ОБЕРІТЬ КАТЕГОРІЮ ДЛЯ ТЕСТУ:")
    print("="*30)
    
    for i, cat in enumerate(categories):
        print(f"{i + 1}. {cat}")
    
    print("="*30)
    
    while True:
        try:
            choice = input("Введіть номер (і натисніть Enter): ")
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(categories):
                selected_category = categories[choice_idx]
                break
            else:
                print("Невірний номер.")
        except ValueError:
            print("Введіть число.")

    # 3. Тестування
    print(f"\nВи обрали: {selected_category.upper()}")
    image_path = get_random_image_from_category(selected_category)
    
    if not image_path:
        return

    print(f"Тестую файл: {image_path}")

    try:
        img = keras.utils.load_img(image_path, target_size=(180, 180))
    except Exception as e:
        print(f"Помилка: {e}")
        return

    img_array = keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)

    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])

    predicted_class = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)

    # 4. Результат
    is_correct = (predicted_class == selected_category)
    status = "ВГАДАЛА!" if is_correct else "ПОМИЛКА!"
    
    print("\n" + "-"*40)
    print(f"ШІ каже: {predicted_class.upper()} ({confidence:.2f}%)")
    print(f"Реальність: {selected_category.upper()}")
    print(f"Вердикт: {status}")
    print("-" * 40)

    # 5. Збереження картинки
    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    title_color = 'green' if is_correct else 'red'
    plt.title(f"AI: {predicted_class} ({confidence:.1f}%)", color=title_color, fontsize=14)
    plt.axis("off")
    
    output_file = "result_prediction.png"
    plt.savefig(output_file)
    print(f"\n📸 Результат збережено у файл: {output_file}")

if __name__ == "__main__":
    predict_image()