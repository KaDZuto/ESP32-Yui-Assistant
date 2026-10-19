#!/usr/bin/env python3
"""
Подготовка датасета для обучения Wake Word модели "Юи"

Требования:
    pip install tensorflow soundfile numpy

Использование:
    python prepare_dataset.py --wake_word_dir path/to/wake_word_samples --background_dir path/to/background_noise --output_dir ./dataset
"""

import os
import argparse
import numpy as np
import soundfile as sf
import tensorflow as tf
from pathlib import Path

def load_audio(file_path, target_sr=16000, frame_length=1024):
    """Загрузка и предобработка аудио файла"""
    audio, sr = sf.read(file_path)
    
    # Конвертируем в моно если стерео
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)
    
    # Ресемплируем если нужно
    if sr != target_sr:
        audio = tf.image.resize(tf.expand_dims(audio, -1), [len(audio), 1]).numpy().squeeze()
    
    # Нормализуем
    audio = audio.astype(np.float32)
    if np.max(np.abs(audio)) > 0:
        audio = audio / np.max(np.abs(audio))
    
    # Разбиваем на фреймы
    frames = []
    for i in range(0, len(audio) - frame_length, frame_length // 2):  # 50% overlap
        frame = audio[i:i + frame_length]
        if len(frame) == frame_length:
            frames.append(frame)
    
    return np.array(frames, dtype=np.float32)

def prepare_dataset(wake_word_dir, background_dir, output_dir, frame_length=1024):
    """Подготовка датасета"""
    wake_word_dir = Path(wake_word_dir)
    background_dir = Path(background_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    X_list = []
    y_list = []
    
    # 1. Загружаем примеры wake word (метка 1)
    print(f"Загрузка wake word samples из: {wake_word_dir}")
    wake_files = list(wake_word_dir.glob("*.wav")) + list(wake_word_dir.glob("*.mp3"))
    for wav_file in wake_files:
        try:
            frames = load_audio(str(wav_file), frame_length=frame_length)
            X_list.append(frames)
            y_list.append(np.ones(len(frames), dtype=np.int32))
            print(f"  ✓ {wav_file.name}: {len(frames)} фреймов")
        except Exception as e:
            print(f"  ✗ {wav_file.name}: ошибка - {e}")
    
    # 2. Загружаем фоновый шум (метка 0)
    print(f"\nЗагрузка background noise из: {background_dir}")
    bg_files = list(background_dir.glob("*.wav")) + list(background_dir.glob("*.mp3"))
    for wav_file in bg_files:
        try:
            frames = load_audio(str(wav_file), frame_length=frame_length)
            X_list.append(frames)
            y_list.append(np.zeros(len(frames), dtype=np.int32))
            print(f"  ✓ {wav_file.name}: {len(frames)} фреймов")
        except Exception as e:
            print(f"  ✗ {wav_file.name}: ошибка - {e}")
    
    if len(X_list) == 0:
        print("Ошибка: нет загруженных данных!")
        return
    
    # Объединяем все данные
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    
    # Добавляем размерность канала для CNN
    X = X[..., np.newaxis]  # shape: (num_samples, frame_length, 1)
    
    # Перемешиваем
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    # Разделяем на train/val/test
    n_samples = len(X)
    train_end = int(n_samples * 0.7)
    val_end = int(n_samples * 0.85)
    
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]
    
    print(f"\nДатасет готов:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val:   {len(X_val)} samples")
    print(f"  Test:  {len(X_test)} samples")
    print(f"  Wake word ratio: {y.mean():.2%}")
    
    # Сохраняем
    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_test.npy", y_test)
    
    print(f"\nФайлы сохранены в: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Подготовка датасета для wake word detection")
    parser.add_argument("--wake_word_dir", required=True, help="Папка с примерами wake word (файлы .wav)")
    parser.add_argument("--background_dir", required=True, help="Папка с фоновым шумом (файлы .wav)")
    parser.add_argument("--output_dir", default="./dataset", help="Папка для сохранения датасета")
    parser.add_argument("--frame_length", type=int, default=1024, help="Длина фрейма в сэмплах (1024 при 16kHz = 64ms)")
    
    args = parser.parse_args()
    
    prepare_dataset(
        wake_word_dir=args.wake_word_dir,
        background_dir=args.background_dir,
        output_dir=args.output_dir,
        frame_length=args.frame_length
    )
