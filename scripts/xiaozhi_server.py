#!/usr/bin/env python3
"""
Простой локальный сервер-мост Xiaozhi / Yui Assistant для ESP32 по WebSocket.

Принимает аудиопоток от ESP32, отправляет в STT (Faster-Whisper или Whisper API),
передает распознанный текст в LLM (OpenRouter / Ollama),
синтезирует ответ через TTS (Edge-TTS / Piper) и передает аудио обратно на ESP32.

Установка зависимостей:
    pip install websockets asyncio edge-tts openai
"""

import asyncio
import json
import logging
import os
from websockets.server import serve

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Настройки сервера
WS_HOST = "0.0.0.0"
WS_PORT = 8080

async def handle_client(websocket):
    client_addr = websocket.remote_address
    logging.info(f"Новое подключение от: {client_addr}")

    # Буфер для входящего аудио от ESP32
    audio_buffer = bytearray()
    is_listening = False

    try:
        async for message in websocket:
            if isinstance(message, str):
                # Текстовые управляющие кадры (JSON Xiaozhi protocol)
                try:
                    data = json.loads(message)
                    msg_type = data.get("type", "")
                    logging.info(f"Получено сообщение: {msg_type}")

                    if msg_type == "hello":
                        # Отвечаем приветствием с подтверждением конфигурации
                        response = {
                            "type": "hello",
                            "transport": "websocket",
                            "audio_params": {
                                "format": "pcm",
                                "sample_rate": 16000,
                                "channels": 1
                            }
                        }
                        await websocket.send(json.dumps(response))

                    elif msg_type == "wake_word":
                        logging.info("ESP32 обнаружил Wake Word!")
                        # Даем команду устройству слушать
                        await websocket.send(json.dumps({
                            "type": "listen",
                            "state": "start"
                        }))
                        is_listening = True
                        audio_buffer.clear()

                    elif msg_type == "listen":
                        state = data.get("state")
                        if state == "stop":
                            is_listening = False
                            logging.info(f"Запись окончена. Собрано {len(audio_buffer)} байт аудио.")
                            # TODO: Обработка STT -> LLM -> TTS
                            # Здесь генерируется или передается поток аудио обратно на ESP32

                except json.JSONDecodeError:
                    logging.warning(f"Ошибка парсинга JSON: {message}")

            elif isinstance(message, bytes):
                # Бинарные аудиоданные (PCM 16-bit 16kHz)
                if is_listening:
                    audio_buffer.extend(message)

    except Exception as e:
        logging.error(f"Ошибка соединения с {client_addr}: {e}")
    finally:
        logging.info(f"Клиент отключен: {client_addr}")

async def main():
    logging.info(f"Запуск Xiaozhi WebSocket сервера на {WS_HOST}:{WS_PORT}...")
    async with serve(handle_client, WS_HOST, WS_PORT):
        await asyncio.Future()  # run forever

if __name__ == "__main__":
    asyncio.run(main())
