#Trash Detector — AI Waste Classifier

> **[Ukrainian](#ukrainian) | [English](#english)**

---

<a name="ukrainian"></a>
## 🇺🇦 Українська

### Опис проекту

**Trash Detector** — це проект машинного навчання, який використовує згорткову нейронну мережу (CNN) для автоматичної класифікації побутових відходів за категоріями. Модель навчена розпізнавати 4 типи матеріалів за фотографією.

### 📦 Категорії відходів

| Категорія | Опис |
|-----------|------|
| `cardboard` | Картон та картонна упаковка |
| `glass` | Скло (пляшки, банки) |
| `metal` | Метал (бляшанки, фольга) |
| `paper` | Папір та паперові вироби |

### 🏗️ Архітектура моделі

Модель побудована на базі **Sequential CNN** з використанням TensorFlow/Keras:

- **Вхід:** зображення `180 × 180 px`, 3 канали (RGB)
- **Нормалізація:** Rescaling (значення пікселів → `[0, 1]`)
- **Згорткові шари:**
  - Conv2D(16) → MaxPooling2D
  - Conv2D(32) → MaxPooling2D
  - Conv2D(64) → MaxPooling2D
- **Класифікатор:** Flatten → Dense(128, ReLU) → Dense(4)
- **Оптимізатор:** Adam
- **Функція втрат:** SparseCategoricalCrossentropy

### 📁 Структура проекту

```
trash_detector/
│
├── train_network.py        # Скрипт навчання нейромережі
├── predict.py              # Скрипт тестування (передбачення)
├── trash_classifier.keras  # Збережена навчена модель
├── result_prediction.png   # Приклад результату передбачення
│
├── dataset/                # Датасет для навчання (не включено в репозиторій)
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   └── paper/
│
└── test/                   # Тестові зображення
    ├── cardboard/
    ├── glass/
    ├── metal/
    └── paper/
```

> ⚠️ Папка `dataset/` **не включена** в репозиторій через великий розмір.

### ⚙️ Налаштування та запуск

#### 1. Клонування репозиторію
```bash
git clone https://github.com/<your-username>/trash_detector.git
cd trash_detector
```

#### 2. Створення віртуального середовища
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

#### 3. Встановлення залежностей
```bash
pip install tensorflow matplotlib numpy
```

#### 4. Навчання моделі (опціонально)
> Потрібен датасет у папці `dataset/`
```bash
python train_network.py
```

#### 5. Тестування моделі
> Потрібні тестові зображення у папці `test/<категорія>/`
```bash
python predict.py
```

### 🧪 Параметри навчання

| Параметр | Значення |
|----------|----------|
| Розмір зображення | 180 × 180 |
| Batch size | 32 |
| Кількість епох | 15 |
| Розбивка train/val | 80% / 20% |
| Seed | 123 |

### 📊 Результат

Після запуску `predict.py` скрипт:
1. Завантажує навчену модель
2. Пропонує обрати категорію для тесту
3. Бере **випадкове зображення** з відповідної папки `test/`
4. Виводить передбачення ШІ з відсотком впевненості
5. Зберігає результат у файл `result_prediction.png`

---

<a name="english"></a>
## 🇬🇧 English

### Project Description

**Trash Detector** is a machine learning project that uses a Convolutional Neural Network (CNN) to automatically classify household waste by category. The model is trained to recognize 4 types of materials from a photograph.

### 📦 Waste Categories

| Category | Description |
|----------|-------------|
| `cardboard` | Cardboard boxes and packaging |
| `glass` | Glass (bottles, jars) |
| `metal` | Metal (cans, foil) |
| `paper` | Paper and paper products |

### 🏗️ Model Architecture

The model is built on a **Sequential CNN** using TensorFlow/Keras:

- **Input:** `180 × 180 px` images, 3 channels (RGB)
- **Normalization:** Rescaling (pixel values → `[0, 1]`)
- **Convolutional layers:**
  - Conv2D(16) → MaxPooling2D
  - Conv2D(32) → MaxPooling2D
  - Conv2D(64) → MaxPooling2D
- **Classifier:** Flatten → Dense(128, ReLU) → Dense(4)
- **Optimizer:** Adam
- **Loss function:** SparseCategoricalCrossentropy

### 📁 Project Structure

```
trash_detector/
│
├── train_network.py        # Neural network training script
├── predict.py              # Prediction / testing script
├── trash_classifier.keras  # Saved trained model weights
├── result_prediction.png   # Example prediction result
│
├── dataset/                # Training dataset (NOT included in repo)
│   ├── cardboard/
│   ├── glass/
│   ├── metal/
│   └── paper/
│
└── test/                   # Test images
    ├── cardboard/
    ├── glass/
    ├── metal/
    └── paper/
```

> ⚠️ The `dataset/` folder is **not included** in the repository due to its large size.

### ⚙️ Setup & Usage

#### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/trash_detector.git
cd trash_detector
```

#### 2. Create a virtual environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

#### 3. Install dependencies
```bash
pip install tensorflow matplotlib numpy
```

#### 4. Train the model (optional)
> Requires a dataset in the `dataset/` folder
```bash
python train_network.py
```

#### 5. Run predictions
> Requires test images in `test/<category>/` folders
```bash
python predict.py
```

### 🧪 Training Parameters

| Parameter | Value |
|-----------|-------|
| Image size | 180 × 180 |
| Batch size | 32 |
| Epochs | 15 |
| Train / Val split | 80% / 20% |
| Random seed | 123 |

### 📊 How Prediction Works

After running `predict.py`, the script:
1. Loads the trained model from `trash_classifier.keras`
2. Asks you to choose a category to test
3. Picks a **random image** from the corresponding `test/` subfolder
4. Displays the AI prediction with a confidence percentage
5. Saves the result as `result_prediction.png`

### 🔗 Dataset

The training dataset is based on the [Garbage Classification](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification) dataset available on Kaggle.

### 🛠️ Tech Stack

- **Python** 3.10+
- **TensorFlow / Keras** — model building & training
- **NumPy** — numerical operations
- **Matplotlib** — result visualization
