/**
 * ESP32-S3 Voice Assistant "Джарвис"
 *
 * Особенности:
 * - Локальное детектирование кодового слова "Юи" (конфиденциальность)
 * - WiFi настройка через Captive Portal при первом запуске
 * - Локальное распознавание речи (планируется интеграция Whisper Tiny TFLite)
 * - Общение с OpenRouter API (StepFun Flash 3.5 free)
 * - Локальный синтез речи (планируется интеграция eSpeak)
 * - I2S аудио ввод/вывод через микрофон и PCM5102 DAC
 *
 * Подключение:
 * ESP32-S3      PCM5102       MIC (I2S Mic)
 * 7   --------  BCK           --------
 * 18  --------  DIN           -------- SD (MIC)
 * 8   --------  LRCK          -------- WS (MIC)
 * GND --------  GND           -------- GND
 * 5V  --------  VCC           -------- 3.3V (MIC VDD)
 *
 * MIC подключения:
 * 3.3V -------- VDD
 * 4    -------- SD
 * 3    -------- WS
 * GND  -------- GND
 * GND  -------- L/R (оставляем неподключенным или в GND)
 * 2    -------- SCK
 */

#include <Arduino.h>
#include <WiFi.h>
#include <ESPAsyncWebServer.h>
#include <AsyncTCP.h>
#include <SPIFFS.h>
#include <driver/i2s.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

// ============== КОНФИГУРАЦИЯ ==============

// Настройки WiFi
const char* DEFAULT_AP_SSID = "Yui-Assistant-Setup";
const char* DEFAULT_AP_PASSWORD = "";

// Пин I2S
#define I2S_WS 8
#define I2S_SCK 7
#define I2SD_OUT 18  // Данные к DAC
#define I2SD_IN  4   // Данные от микрофона

// Аудио настройки
#define SAMPLE_RATE 16000
#define SAMPLE_BITS 16
#define CHANNEL_COUNT 1
#define RECORD_BUFFER_SIZE (SAMPLE_RATE * 5)  // 5 секунд буфер для записи
#define PLAY_BUFFER_SIZE (SAMPLE_RATE * 5)    // 5 секунд буфер для воспроизведения

// Параметры VAD (Voice Activity Detection)
#define ENERGY_THRESHOLD 800          // Порог энергии для обнаружения голоса (настраивается)
#define MAX_SPEECH_DURATION 10000    // Максимальная длительность записи (мс)
#define SILENCE_TIMEOUT 1500         // Таймаут тишины для конца речи (мс)

// Кодовое слово
#define WAKE_WORD_DETECTION_INTERVAL 100  // Проверка каждые 100мс
const char* WAKE_WORD = "Джарвис"; // Здесь можно указать "Джарвис" или "Намбу"

// OpenRouter API (укажите ваш API ключ)
#define OPENROUTER_API_KEY "YOUR_OPENROUTER_API_KEY"
#define OPENROUTER_MODEL "stepfun/flash-3.5"
#define OPENROUTER_URL "https://openrouter.ai/api/v1/chat/completions"

// Системные настройки
#define SERIAL_BAUD 115200
#define I2S_PORT I2S_NUM_0
#define SPIFFS_CONFIG_PATH "/wifi_config.json"

// ============== ГЛОБАЛЬНЫЕ ПЕРЕМЕННЫЕ ==============

// Состояния устройства
enum DeviceState {
  STATE_INIT,
  STATE_WIFI_CONFIG,
  STATE_WAITING_WAKEWORD,
  STATE_LISTENING,
  STATE_PROCESSING,
  STATE_SPEAKING
};

DeviceState currentState = STATE_INIT;

// Глобальные объекты
AsyncWebServer server(80);

// Буферы аудио
int16_t* recordBuffer;
int16_t* playBuffer;
size_t recordBufferSize = 0;
size_t playBufferSize = 0;

// Флаги управления
bool isRecording = false;
bool isSpeechDetected = false;
unsigned long speechStartTime = 0;

// WiFi настройки
String wifiSSID = "";
String wifiPassword = "";
bool wifiConfigured = false;

// Для детекции кодового слова
unsigned long lastWakeWordCheck = 0;
int silentFrames = 0;
const int SILENT_FRAMES_THRESHOLD = 50; // ~5 секунд тишины для сброса контекста

// ============== ПРОТОТИПЫ ФУНКЦИЙ ==============
void initStorage();
void initI2S();
void loadWiFiSettings();
void saveWiFiSettings();
void connectToWiFi();
void setupWiFiManager();
void handleWiFiConfig();
void handleWakeWordDetection();
void handleSpeechListening();
void finishRecording();
void handleSpeechProcessing();
void prepareSpeechBuffer(String text);
void handleSpeechSynthesis();
String queryOpenRouter(String prompt);

// ============== SETUP & LOOP ==============

void setup() {
  Serial.begin(SERIAL_BAUD);
  Serial.println("=== ESP32-S3 Voice Assistant 'Юи' ===");

  // Инициализация компонентов
  initStorage();
  initI2S();
  loadWiFiSettings();

  if (wifiConfigured) {
    connectToWiFi();
    currentState = STATE_WAITING_WAKEWORD;
    Serial.println("[SETUP] WiFi настроен. Переход в режим ожидания кодового слова.");
  } else {
    setupWiFiManager();
    currentState = STATE_WIFI_CONFIG;
    Serial.println("[SETUP] WiFi не настроен. Запуск режима настройки через Captive Portal.");
  }
}

void loop() {
  switch (currentState) {
    case STATE_WIFI_CONFIG:
      handleWiFiConfig();
      break;

    case STATE_WAITING_WAKEWORD:
      handleWakeWordDetection();
      break;

    case STATE_LISTENING:
      handleSpeechListening();
      break;

    case STATE_PROCESSING:
      handleSpeechProcessing();
      break;

    case STATE_SPEAKING:
      handleSpeechSynthesis();
      break;

    default:
      currentState = STATE_WIFI_CONFIG;
      break;
  }

  delay(10); // Небольшая задержка для стабильности
}

// ============== ИНИЦИАЛИЗАЦИЯ КОМПОНЕНТОВ ==============

// Инициализация хранилища (SPIFFS)
void initStorage() {
  if (!SPIFFS.begin(true)) {
    Serial.println("[ERROR] Ошибка монтирования SPIFFS");
  } else {
    Serial.println("[OK] SPIFFS успешно смонтирован");
    loadWiFiSettings();
  }
}

// Инициализация I2S для аудио ввода/вывода
void initI2S() {
  // Освобождаем предыдущие буферы если они были
  if (recordBuffer) {
    free(recordBuffer);
    recordBuffer = nullptr;
  }
  if (playBuffer) {
    free(playBuffer);
    playBuffer = nullptr;
  }

  // Аллокация буферов в PSRAM
  recordBuffer = (int16_t*)malloc(RECORD_BUFFER_SIZE * sizeof(int16_t));
  playBuffer = (int16_t*)malloc(PLAY_BUFFER_SIZE * sizeof(int16_t));

  if (!recordBuffer || !playBuffer) {
    Serial.println("[ERROR] Ошибка выделения памяти для аудио буферов!");
    return;
  }

  Serial.printf("[OK] Буферы выделены: record=%d bytes, play=%d bytes\n",
                RECORD_BUFFER_SIZE * 2, PLAY_BUFFER_SIZE * 2);

  // Настройка I2S периферии
  i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = (i2s_bits_per_sample_t)SAMPLE_BITS,
    .channel_format = I2S_CHANNEL_FMT_ONLY_RIGHT,
    .communication_format = (i2s_comm_format_t)(I2S_COMM_FORMAT_I2S | I2S_COMM_FORMAT_I2S_MSB),
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 8,
    .dma_buf_len = 64,
    .use_apll = false
  };

  i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = I2SD_OUT,
    .data_in_num = I2SD_IN
  };

  // Устанавливаем конфигурацию
  esp_err_t result = i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  if (result != ESP_OK) {
    Serial.printf("[ERROR] Ошибка установки I2S драйвера: %d\n", result);
    return;
  }

  result = i2s_set_pin(I2S_PORT, &pin_config);
  if (result != ESP_OK) {
    Serial.printf("[ERROR] Ошибка установки I2S пинов: %d\n", result);
    return;
  }

  // Устанавливаем тактовую частоту
  i2s_set_clk(I2S_PORT, SAMPLE_RATE, (i2s_bits_per_sample_t)SAMPLE_BITS, I2S_CHANNEL_MONO);

  Serial.println("[OK] I2S успешно инициализирован (16000 Hz, 16-bit, Mono)");
}

// ============== WiFi МЕНЕДЖЕР ==============

// Загрузка настроек WiFi из SPIFFS
void loadWiFiSettings() {
  File file = SPIFFS.open(SPIFFS_CONFIG_PATH, "r");
  if (!file) {
    Serial.println("[WiFi] Файл настроек не найден");
    wifiConfigured = false;
    return;
  }

  StaticJsonDocument<200> doc;
  DeserializationError error = deserializeJson(doc, file);
  file.close();

  if (error) {
    Serial.println("[WiFi] Ошибка парсинга файла настроек");
    wifiConfigured = false;
    return;
  }

  wifiSSID = doc["ssid"] | "";
  wifiPassword = doc["password"] | "";

  if (wifiSSID.length() > 0 && wifiPassword.length() > 0) {
    wifiConfigured = true;
    Serial.printf("[WiFi] Загружены настройки: SSID=%s\n", wifiSSID.c_str());
  } else {
    wifiConfigured = false;
    Serial.println("[WiFi] Настройки пустые");
  }
}

// Сохранение настроек WiFi в SPIFFS
void saveWiFiSettings() {
  StaticJsonDocument<200> doc;
  doc["ssid"] = wifiSSID;
  doc["password"] = wifiPassword;

  File file = SPIFFS.open(SPIFFS_CONFIG_PATH, "w");
  if (!file) {
    Serial.println("[ERROR] Ошибка создания файла настроек WiFi");
    return;
  }

  if (serializeJson(doc, file) == 0) {
    Serial.println("[ERROR] Ошибка записи файла настроек WiFi");
  } else {
    Serial.println("[OK] Настройки WiFi сохранены");
  }
  file.close();
}

// Подключение к WiFi сети
void connectToWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(wifiSSID.c_str(), wifiPassword.c_str());

  Serial.print("[WiFi] Подключение к сети ");
  Serial.println(wifiSSID);

  unsigned long startAttemptTime = millis();
  int attempts = 0;

  while (WiFi.status() != WL_CONNECTED && millis() - startAttemptTime < 20000) {
    delay(500);
    Serial.print(".");
    attempts++;
    if (attempts % 4 == 0) Serial.println(); // Новая строка для читаемости
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[OK] WiFi подключен!");
    Serial.printf("[OK] IP адрес: %s\n", WiFi.localIP().toString().c_str());
  } else {
    Serial.println("\n[ERROR] Не удалось подключиться к WiFi");
    Serial.println("[INFO] Переход в режим настройки");
    wifiConfigured = false;
    setupWiFiManager();
    currentState = STATE_WIFI_CONFIG;
  }
}

// Настройка WiFi менеджера с Captive Portal
void setupWiFiManager() {
  WiFi.mode(WIFI_AP);
  WiFi.softAP(DEFAULT_AP_SSID, DEFAULT_AP_PASSWORD);

  IPAddress apIP = WiFi.softAPIP();
  Serial.printf("[AP] Точка доступа запущена. IP: %s\n", apIP.toString().c_str());
  Serial.println("[AP] Подключитесь к сети 'Yui-Assistant-Setup' и откройте браузер");
  Serial.println("[AP] Вы будете автоматически перенаправлены на страницу настройки");

  // Веб страница для настройки WiFi
  server.on("/", HTTP_GET, [](AsyncWebServerRequest *request){
    String html = "<html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>";
    html += "<title>Настройка Yui Assistant</title>";
    html += "<style>body{font-family:Arial;max-width:600px;margin:50px auto;padding:20px;text-align:center;background:#f5f5f5}";
    html += "input{width:80%;padding:10px;margin:10px;border:1px solid #ddd;border-radius:5px}";
    html += "button{background:#4CAF50;color:white;padding:12px 30px;border:none;border-radius:5px;cursor:pointer;font-size:16px}";
    html += "button:hover{background:#45a049}</style></head><body>";
    html += "<h1>🔧 Настройка Yui Assistant</h1>";
    html += "<p>Подключитесь к WiFi сети:</p>";
    html += "<p><strong>Yui-Assistant-Setup</strong></p>";
    html += "<form method='POST' action='/setup'>";
    html += "<input type='text' name='ssid' placeholder='SSID вашей сети' required><br>";
    html += "<input type='password' name='password' placeholder='Пароль' required><br>";
    html += "<button type='submit'>💾 Сохранить и подключиться</button>";
    html += "</form></body></html>";
    request->send(200, "text/html", html);
  });

  server.on("/setup", HTTP_POST, [](AsyncWebServerRequest *request){
    if (request->hasParam("ssid", true) && request->hasParam("password", true)) {
      wifiSSID = request->getParam("ssid", true)->value();
      wifiPassword = request->getParam("password", true)->value();

      saveWiFiSettings();
      wifiConfigured = true;

      request->send(200, "text/html",
        "<html><body>"
        "<h1>✅ Настройки сохранены!</h1>"
        "<p>Устройство перезагрузится через 3 секунды...</p>"
        "<script>setTimeout(()=>location.reload(),3000)</script>"
        "</body></html>");

      delay(3000);
      ESP.restart();
    } else {
      request->send(400, "text/html",
        "<html><body><h1>❌ Ошибка</h1><p>Заполните все поля</p></body></html>");
    }
  });

  // Обработчик неfound - для captive portal
  server.onNotFound([](AsyncWebServerRequest *request){
    request->redirect("/");
  });

  server.begin();
  Serial.println("[AP] HTTP сервер запущен на порту 80");
}

void handleWiFiConfig() {
  // В режиме настройки ничего не делаем - сервер уже работает
  // Просто ждем, пока пользователь не настроит WiFi
  static unsigned long lastStatus = 0;
  if (millis() - lastStatus > 5000) {
    Serial.println("[WiFi] Ожидание настройки... Подключитесь к Yui-Assistant-Setup");
    lastStatus = millis();
  }
  delay(100);
}

// ============== ДЕТЕКЦИЯ КОДОВОГО СЛОВА ==============

void handleWakeWordDetection() {
  if (millis() - lastWakeWordCheck < WAKE_WORD_DETECTION_INTERVAL) {
    return;
  }
  lastWakeWordCheck = millis();

  // Читаем короткий фрейм для анализа
  size_t bytesRead;
  int16_t sample;
  esp_err_t result = i2s_read(I2S_PORT, &sample, sizeof(int16_t), &bytesRead, 10);

  if (result != ESP_OK || bytesRead == 0) {
    return;
  }

  // Простая энергетическая детекция (временная заглушка)
  // TODO: Заменить на реальный KWS детектор (например, voice_activity_detection из ESP-Skainet)
  // который будет сравнивать с WAKE_WORD
  int32_t energy = abs(sample);

  if (energy > ENERGY_THRESHOLD) {
    Serial.printf("[KWS] Энергия=%d (порог=%d) - Возможный запуск! Ожидаем '%s'\n", energy, ENERGY_THRESHOLD, WAKE_WORD);

    // Для теста: считаем что кодовое слово обнаружено сразу при звуке выше порога
    // В реальности нужно анализировать паттерны
    currentState = STATE_LISTENING;
    speechStartTime = millis();
    isRecording = true;
    recordBufferSize = 0;
    silentFrames = 0;

    Serial.println("[KWS] Кодовое слово обнаружено! Начинаю запись...");
  }
}

// ============== ЗАПИСЬ РЕЧИ С VAD ==============

void handleSpeechListening() {
  if (!isRecording) return;

  // Проверяем максимальную длительность
  if (millis() - speechStartTime > MAX_SPEECH_DURATION) {
    Serial.println("[VAD] Превышено максимальное время записи");
    finishRecording();
    return;
  }

  // Читаем данные из I2S
  size_t bytesAvailable;
  size_t samplesToRead = RECORD_BUFFER_SIZE - recordBufferSize;
  if (samplesToRead <= 0) {
    Serial.println("[WARNING] Буфер записи переполнен!");
    finishRecording();
    return;
  }

  esp_err_t result = i2s_read(I2S_PORT,
                             recordBuffer + recordBufferSize,
                             samplesToRead * sizeof(int16_t),
                             &bytesAvailable,
                             10);

  if (result != ESP_OK || bytesAvailable == 0) {
    return;
  }

  size_t samplesRead = bytesAvailable / sizeof(int16_t);
  recordBufferSize += samplesRead;

  // VAD на основе энергии сигнала
  int32_t energySum = 0;
  for (size_t i = recordBufferSize - samplesRead; i < recordBufferSize; i++) {
    energySum += abs(recordBuffer[i]);
  }
  int32_t energyAvg = energySum / samplesRead;

  if (energyAvg > ENERGY_THRESHOLD) {
    // Речь обнаружена
    speechStartTime = millis();
    isSpeechDetected = true;
    silentFrames = 0;
  } else if (isSpeechDetected) {
    // Тишина после речи
    silentFrames++;

    // Каждые 100 потоков (1 сек) проверяем таймаут
    if (silentFrames >= (SILENCE_TIMEOUT / (samplesRead * 1000 / SAMPLE_RATE))) {
      Serial.println("[VAD] Пауза после речи обнаружена - завершаю запись");
      finishRecording();
    }
  }
}

void finishRecording() {
  isRecording = false;
  isSpeechDetected = false;

  if (recordBufferSize > 0) {
    Serial.printf("[REC] Записано %d сэмплов (%d мс)\n",
                  recordBufferSize,
                  (recordBufferSize * 1000) / SAMPLE_RATE);
    currentState = STATE_PROCESSING;
  } else {
    Serial.println("[REC] Запись пустая");
    currentState = STATE_WAITING_WAKEWORD;
  }
}

// ============== ОБРАБОТКА РЕЧИ (STT + LLM) ==============

void handleSpeechProcessing() {
  Serial.println("\n[STT] Начало обработки речи...");

  // TODO: Интеграция локального Whisper Tiny TFLite
  // Пока используем заглушку для демонстрации

  // Имитация обработки STT
  delay(1000);
  String recognizedText = "привет как дела";
  Serial.printf("[STT] Распознанный текст: %s\n", recognizedText.c_str());

  // Запрос к OpenRouter API
  Serial.println("[LLM] Отправка запроса в OpenRouter...");
  String responseText = queryOpenRouter(recognizedText);

  if (responseText.length() > 0) {
    Serial.printf("[LLM] Ответ: %s\n", responseText.c_str());
  } else {
    responseText = "Извините, произошла ошибка при получении ответа.";
    Serial.println("[ERROR] Пустой ответ от LLM");
  }

  // Подготовка аудио для воспроизведения
  prepareSpeechBuffer(responseText);
  currentState = STATE_SPEAKING;
}

// ============== OpenRouter API CLIENT ==============

String queryOpenRouter(String prompt) {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[ERROR] WiFi не подключен");
    return "";
  }

  WiFiClientSecure client;
  client.setInsecure(); // ВНИМАНИЕ: для продакшена нужна проверка сертификатов!

  HTTPClient https;
  String response = "";

  if (https.begin(client, OPENROUTER_URL)) {
    https.addHeader("Content-Type", "application/json");
    https.addHeader("Authorization", String("Bearer ") + OPENROUTER_API_KEY);
    https.addHeader("HTTP-Referer", "http://localhost"); // Обязательный заголовок для OpenRouter
    https.addHeader("X-Title", "Yui-Assistant-ESP32");   // Опционально

    // JSON payload
    DynamicJsonDocument doc(1024);
    doc["model"] = OPENROUTER_MODEL;
    JsonArray messages = doc.createNestedArray("messages");
    JsonObject userMsg = messages.createNestedObject();
    userMsg["role"] = "user";
    userMsg["content"] = prompt;

    String jsonPayload;
    serializeJson(doc, jsonPayload);

    Serial.println("[LLM] Отправка запроса...");

    int httpCode = https.POST(jsonPayload);

    if (httpCode > 0) {
      if (httpCode == HTTP_CODE_OK) {
        String payload = https.getString();
        Serial.println("[LLM] Ответ получен");

        // Парсим JSON ответ
        DynamicJsonDocument respDoc(2048);
        DeserializationError error = deserializeJson(respDoc, payload);

        if (!error) {
          JsonArray choices = respDoc["choices"];
          if (choices.size() > 0) {
            response = choices[0]["message"]["content"].as<String>();
          } else {
            Serial.println("[ERROR] Нет ответов в JSON");
          }
        } else {
          Serial.print("[ERROR] Ошибка парсинга JSON: ");
          Serial.println(error.c_str());
        }
      } else {
        Serial.printf("[ERROR] HTTP код ошибки: %d\n", httpCode);
        Serial.println(https.getString());
      }
    } else {
      Serial.printf("[ERROR] Ошибка HTTP запроса: %s\n", https.errorToString(httpCode).c_str());
    }

    https.end();
  } else {
    Serial.println("[ERROR] Не удалось подключиться к OpenRouter");
  }

  return response;
}

// ============== TTS (ТЕКСТ → АУДИО) ==============

 void prepareSpeechBuffer(String text) {
   Serial.printf("[TTS] Подготовка синтеза: %s\n", text.c_str());

   // Простой фортантный синтезатор для русского языка
   // Основан на принципах formant synthesis (Vocal tract model)

   // Очищаем буфер
   memset(playBuffer, 0, PLAY_BUFFER_SIZE * sizeof(int16_t));

   // Базовые параметры
   float sampleRate = SAMPLE_RATE;
   float amplitude = 0.4; // 40% громкости
   float twoPi = 2.0 * PI;

   // Простые форманты для некоторых русских гласных (F1, F2, F3 в Hz)
   // Это очень упрощенная модель
   struct Phoneme {
     float f1, f2, f3;  // форманты
     float duration;    // длительность в секундах
   };

   // Словарь фонем (только гласные для демо)
   Phoneme phonemes[256];
   memset(phonemes, 0, sizeof(phonemes));

   // Базовые фонемы (ASCII / латиница / заглушки)
   phonemes['a'] = { 700, 1200, 2500, 0.08 };
   phonemes['o'] = { 400, 800, 2500, 0.10 };
   phonemes['e'] = { 500, 1800, 2500, 0.08 };
   phonemes['i'] = { 300, 2200, 2500, 0.08 };
   phonemes['u'] = { 300, 1000, 2500, 0.10 };
   phonemes[' '] = { 0, 0, 0, 0.10 };

   // Генерация аудио
   size_t samplePos = 0;
   text.toLowerCase();

   for (int i = 0; i < text.length() && samplePos < PLAY_BUFFER_SIZE; i++) {
     char c = text[i];
     Phoneme p = phonemes[(uint8_t)c];

     // Если фонема не найдена, используем паузу
     if (p.f1 == 0 && p.f2 == 0) {
       p = phonemes[' ']; // пробел
     }

     int numSamples = (int)(p.duration * sampleRate);
     if (samplePos + numSamples >= PLAY_BUFFER_SIZE) {
       numSamples = PLAY_BUFFER_SIZE - samplePos;
     }

     // Генерируем формантные осцилляторы
     for (int s = 0; s < numSamples; s++) {
       float t = (samplePos + s) / sampleRate;

       // Три формантных осциллятора (упрощенно)
       float v1 = sin(twoPi * p.f1 * t);
       float v2 = sin(twoPi * p.f2 * t);
       float v3 = sin(twoPi * p.f3 * t);

       // Смешиваем форманты с разными весами
       float sample = (v1 * 0.5 + v2 * 0.3 + v3 * 0.2) * amplitude;

       // Добавляем шум для естественности (только для согласных)
       if (p.f1 == 0) {
         sample += (random(100) / 100.0 - 0.5) * 0.1 * amplitude;
       }

       // Ограничиваем
       if (sample > 1.0) sample = 1.0;
       if (sample < -1.0) sample = -1.0;

       playBuffer[samplePos + s] = (int16_t)(sample * 32767);
     }

     samplePos += numSamples;
   }

   // Если буфер не заполнен полностью, заполняем тишиной
   if (samplePos < PLAY_BUFFER_SIZE) {
     memset(&playBuffer[samplePos], 0, (PLAY_BUFFER_SIZE - samplePos) * sizeof(int16_t));
   }

   playBufferSize = PLAY_BUFFER_SIZE;
   Serial.printf("[TTS] Синтез завершен, %d сэмплов\n", playBufferSize);
 }

// ============== ВОСПРОИЗВЕДЕНИЕ АУДИО ==============

void handleSpeechSynthesis() {
  if (playBufferSize == 0) {
    Serial.println("[TTS] Нет аудио для воспроизведения");
    currentState = STATE_WAITING_WAKEWORD;
    return;
  }

  Serial.println("[TTS] Воспроизведение ответа...");

  // Воспроизводим буфер через I2S
  size_t bytesWritten;
  esp_err_t result = i2s_write(I2S_PORT, playBuffer, playBufferSize * sizeof(int16_t), &bytesWritten, 100);

  if (result == ESP_OK) {
    Serial.printf("[TTS] Воспроизведено %d байт (%d сэмплов)\n",
                  bytesWritten, bytesWritten / 2);
  } else {
    Serial.printf("[ERROR] Ошибка воспроизведения: %d\n", result);
  }

  // Сбрасываем буфер
  playBufferSize = 0;

  // Возвращаемся к ожиданию кодового слова
  currentState = STATE_WAITING_WAKEWORD;
  Serial.println("[INFO] Готов к следующему кодовому слову\n");
}
