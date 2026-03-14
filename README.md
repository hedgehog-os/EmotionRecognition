# Emotion Recognition

Приложение для распознавания эмоций в реальном времени с веб-камеры. Проект включает:

- desktop GUI на `PyQt5` для live-инференса;
- обученную модель `best_model.pth`;
- ноутбук `train.ipynb` с пайплайном обучения, валидации и финальной оценки на `FER2013`.

## Возможности

- выбор доступной камеры;
- переключение разрешения видео;
- загрузка `.pth` / `.pt` чекпоинта через интерфейс;
- распознавание эмоции в реальном времени;
- отображение confidence и FPS;
- опциональное детектирование лица через Haar Cascade;
- сглаживание предсказаний по нескольким кадрам;
- панель со статусом модели и историей предсказаний.

## Поддерживаемые эмоции

Модель работает с 7 классами:

- `angry`
- `disgust`
- `fear`
- `happy`
- `neutral`
- `sad`
- `surprise`

## Стек

- Python
- PyTorch
- torchvision
- timm
- OpenCV
- PyQt5
- NumPy
- scikit-learn
- matplotlib
- seaborn

## Структура проекта

```text
EmotionRecognition/
├── app.py                         # GUI-приложение для real-time inference
├── train.ipynb                    # обучение, валидация и тестовые метрики
├── best_model.pth                 # лучший чекпоинт по val accuracy
├── best_model_f1.pth              # лучший чекпоинт по val macro-F1
├── train/                         # train split FER2013 (ImageFolder)
├── test/                          # test split FER2013 (ImageFolder)
└── README.md
```

## Установка

Создай и активируй виртуальное окружение:

```bash
python -m venv .venv
source .venv/bin/activate
```

Установи зависимости:

```bash
pip install torch torchvision timm opencv-python PyQt5 numpy scikit-learn matplotlib seaborn notebook
```

Если нужен GPU-режим для PyTorch, лучше установить `torch` и `torchvision` по инструкции для своей CUDA-версии с официального сайта PyTorch.

## Запуск приложения

Запуск GUI:

```bash
python app.py
```

После запуска:

1. выбери камеру;
2. при необходимости измени разрешение;
3. нажми `Load model (.pth)` и выбери `best_model.pth`;
4. нажми `Start Recognition`.

Во время работы приложение:

- получает кадры с камеры;
- при включенной опции выделяет лицо;
- приводит изображение к размеру входа модели и переводит его в grayscale-представление, совместимое с обучением на `FER2013`;
- сглаживает предсказания по logits на нескольких кадрах;
- не делает предсказание, если лицо не найдено;
- предсказывает эмоцию;
- показывает результат, confidence и FPS.

## Обучение модели

Для обучения и анализа результатов используется ноутбук:

```bash
jupyter notebook train.ipynb
```

В ноутбуке есть:

- загрузка датасета через `torchvision.datasets.ImageFolder`;
- стратифицированный `train/val` split внутри папки `train`;
- аугментации и препроцессинг под `FER2013` без агрессивного crop/erasing;
- обучение модели на PyTorch с мягкими весами классов;
- backbone `tf_efficientnetv2_b1` и вход `160x160`;
- разные learning rate для backbone и classification head;
- `CosineAnnealingLR` scheduler;
- сохранение лучших моделей по `val accuracy` и `val macro-F1`;
- early stopping по `val accuracy`;
- финальная оценка только на `test`;
- `classification_report`;
- confusion matrix;
- ROC-кривые.

Ожидаемая структура датасета:

```text
train/
├── angry/
├── disgust/
├── fear/
├── happy/
├── neutral/
├── sad/
└── surprise/

test/
├── angry/
├── disgust/
├── fear/
├── happy/
├── neutral/
├── sad/
└── surprise/
```

Важно:

- `val` не хранится отдельной папкой, а создается в ноутбуке из `train` через стратифицированный split;
- `best_model.pth` сохраняется как лучший чекпоинт по `val accuracy`;
- `best_model_f1.pth` сохраняется как лучший чекпоинт по `val macro-F1`;
- оба чекпоинта содержат `model_state_dict`, `backbone`, `img_size`, `classes` и метаданные выбранной метрики;
- пути к данным и основные гиперпараметры задаются внутри `train.ipynb`.

## Как устроен inference

Приложение в `app.py`:

- автоматически пытается использовать `cuda`, если она доступна;
- загружает архитектуру через `timm`;
- умеет читать `backbone`, `img_size` и `classes` из чекпоинта, если эти поля сохранены;
- использует расширенный квадратный face crop с дополнительным padding;
- применяет сглаживание logits по нескольким кадрам;
- запускает распознавание в отдельном `QThread`, чтобы интерфейс не зависал.

Если лицо не найдено, приложение не делает предсказание и показывает состояние `No face`.

## Ограничения

- качество распознавания зависит от освещения, положения лица и качества камеры;
- качество на веб-камере ограничено доменным сдвигом между реальными кадрами и `FER2013`;
- для GUI по умолчанию лучше использовать `best_model.pth`, если приоритетом является accuracy;
- `best_model_f1.pth` может лучше вести себя по редким классам, но не обязан давать лучшую общую accuracy;
- часть параметров обучения документирована только в ноутбуке.

## Автор

**Егор Мухомедзянов**  
BSUIR  
Machine Learning / Computer Vision
