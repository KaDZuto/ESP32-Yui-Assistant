#!/usr/bin/env python3
"""
Обучение Wake Word модели для "Юи" с использованием TensorFlow

Требования:
    pip install tensorflow soundfile numpy

Использование:
    python train_model.py --dataset_dir ./dataset --output_model wake_word_model.tflite --frame_length 1024
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from pathlib import Path

def create_ds_cnn_model(input_shape, num_classes):
    """Создание DS-CNN модели для wake word detection"""
    inputs = tf.keras.Input(shape=input_shape)
    
    # Первый conv блок
    x = tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu')(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.DepthwiseConv2D((3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    
    # Второй conv блок
    x = tf.keras.layers.SeparableConv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D((2, 2))(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    
    # Третий conv блок (опционально, можно добавить для сложных задач)
    x = tf.keras.layers.SeparableConv2D(128, (3, 3), padding='same', activation='relu')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    
    # Полносвязный слой
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model

def load_dataset(dataset_dir, frame_length):
    """Загрузка подготовленного датасета"""
    dataset_dir = Path(dataset_dir)
    
    X_train = np.load(dataset_dir / "X_train.npy")
    y_train = np.load(dataset_dir / "y_train.npy")
    X_val = np.load(dataset_dir / "X_val.npy")
    y_val = np.load(dataset_dir / "y_val.npy")
    X_test = np.load(dataset_dir / "X_test.npy")
    y_test = np.load(dataset_dir / "y_test.npy")
    
    print(f"Датасет загружен:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val:   {len(X_val)} samples")
    print(f"  Test:  {len(X_test)} samples")
    print(f"  Input shape: {X_train.shape}")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def train_model(dataset_dir, output_model, frame_length, epochs=50, batch_size=32):
    """Обучение модели"""
    # Загружаем датасет
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_dataset(dataset_dir, frame_length)
    
    # Создаем модель
    input_shape = (frame_length, 1)
    num_classes = 2
    model = create_ds_cnn_model(input_shape, num_classes)
    
    # Компилируем
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        ),
        tf.keras.callbacks.ModelCheckpoint(
            'best_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        )
    ]
    
    # Обучаем
    print("\nНачало обучения...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Оцениваем на тесте
    print("\nОценка на тестовых данных:")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Accuracy: {test_acc:.4f}")
    
    # Конвертируем в TFLite
    print("\nКонвертация в TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    
    # Сохраняем
    output_path = Path(output_model)
    output_path.write_bytes(tflite_model)
    print(f"  TFLite модель сохранена: {output_path} ({len(tflite_model)} bytes)")
    
    return model, history

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение wake word модели")
    parser.add_argument("--dataset_dir", required=True, help="Папка с подготовленным датасетом")
    parser.add_argument("--output_model", default="wake_word_model.tflite", help="Имя выходного TFLite файла")
    parser.add_argument("--frame_length", type=int, default=1024, help="Длина фрейма (должна совпадать с prepare_dataset)")
    parser.add_argument("--epochs", type=int, default=50, help="Количество эпох обучения")
    parser.add_argument("--batch_size", type=int, default=32, help="Размер батча")
    
    args = parser.parse_args()
    
    train_model(
        dataset_dir=args.dataset_dir,
        output_model=args.output_model,
        frame_length=args.frame_length,
        epochs=args.epochs,
        batch_size=args.batch_size
    )
