
#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <ESP_I2S.h>

// ==========================================
// 1. CONFIGURACION WIFI
// ==========================================

const char* WIFI_SSID = "EDITH_LOCAL";
const char* WIFI_PASSWORD = "EDITH2026Local!";

const char* SERVER_URL =
  "http://10.42.0.1:8080/transcribe";

// ==========================================
// 2. PANTALLA OLED SSD1306
// ==========================================

#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64

#define OLED_SDA 1
#define OLED_SCL 2

Adafruit_SSD1306 display(
  SCREEN_WIDTH,
  SCREEN_HEIGHT,
  &Wire,
  -1
);

bool oledLista = false;

// ==========================================
// 3. MICROFONO INMP441
// ==========================================

#define I2S_SCK 14
#define I2S_WS  19
#define I2S_SD  20

I2SClass mic;

// ==========================================
// 4. CONFIGURACION DEL AUDIO
// ==========================================

#define SAMPLE_RATE 16000
#define RECORD_SECONDS 5
#define BUFFER_LEN 256

const size_t TOTAL_SAMPLES =
  SAMPLE_RATE * RECORD_SECONDS;

const size_t WAV_SIZE =
  44 + TOTAL_SAMPLES * 2;

uint8_t* wavBuffer = nullptr;

int32_t samples[BUFFER_LEN];

// ==========================================
// 5. DETECTAR PANTALLA OLED
// ==========================================

void iniciarPantalla() {

  Serial.println("Buscando pantalla I2C...");

  Wire.begin(OLED_SDA, OLED_SCL);
  Wire.setClock(100000);
  Wire.setTimeOut(50);

  uint8_t direccionOLED = 0;

  for (uint8_t direccion = 1;
       direccion < 127;
       direccion++) {

    Wire.beginTransmission(direccion);

    if (Wire.endTransmission() == 0) {

      Serial.printf(
        "Dispositivo I2C: 0x%02X\n",
        direccion
      );

      if (direccion == 0x3C ||
          direccion == 0x3D) {

        direccionOLED = direccion;
      }
    }
  }

  if (direccionOLED == 0) {

    Serial.println(
      "ERROR: No se encontro pantalla OLED"
    );

    return;
  }

  if (!display.begin(
        SSD1306_SWITCHCAPVCC,
        direccionOLED,
        true,
        false
      )) {

    Serial.println(
      "ERROR: No se pudo iniciar SSD1306"
    );

    return;
  }

  oledLista = true;

  display.clearDisplay();
  display.setTextSize(2);
  display.setTextColor(SSD1306_WHITE);

  display.setCursor(25, 15);
  display.println("EDITH");

  display.setTextSize(1);
  display.setCursor(10, 45);
  display.println("OLED INICIADA");

  display.display();

  Serial.println("Pantalla inicializada");

  delay(1500);
}

// ==========================================
// 6. MOSTRAR ESTADO EN PANTALLA
// ==========================================

void mostrarEstado(const String& mensaje) {

  Serial.println(mensaje);

  if (!oledLista) {
    return;
  }

  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  display.setTextWrap(true);

  display.setCursor(0, 0);

  display.println("EDITH");
  display.println("----------------");
  display.println(mensaje);

  display.display();
}

// ==========================================
// 7. MOSTRAR TEXTO TRANSCRITO
// ==========================================

void mostrarTexto(String texto) {

  Serial.println("TEXTO RECONOCIDO:");
  Serial.println(texto);

  if (!oledLista) {
    return;
  }

  // Adaptar acentos para la OLED

  texto.replace("á", "a");
  texto.replace("é", "e");
  texto.replace("í", "i");
  texto.replace("ó", "o");
  texto.replace("ú", "u");
  texto.replace("ñ", "n");
  texto.replace("ü", "u");

  texto.replace("Á", "A");
  texto.replace("É", "E");
  texto.replace("Í", "I");
  texto.replace("Ó", "O");
  texto.replace("Ú", "U");
  texto.replace("Ñ", "N");

  texto.replace("¿", "");
  texto.replace("¡", "");
  texto.replace("\n", " ");
  texto.replace("\r", " ");

  texto.trim();

  if (texto.length() == 0) {
    texto = "No se reconocio voz";
  }

  size_t pos = 0;

  while (pos < texto.length()) {

    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setTextWrap(false);

    for (int fila = 0;
         fila < 5 && pos < texto.length();
         fila++) {

      while (pos < texto.length() &&
             texto[pos] == ' ') {

        pos++;
      }

      if (pos >= texto.length()) {
        break;
      }

      size_t fin = pos + 20;

      if (fin > texto.length()) {
        fin = texto.length();
      }

      if (fin < texto.length()) {

        size_t espacio = fin;

        while (espacio > pos &&
               texto[espacio] != ' ') {

          espacio--;
        }

        if (espacio > pos) {
          fin = espacio;
        }
      }

      display.setCursor(0, fila * 12);

      display.print(
        texto.substring(pos, fin)
      );

      pos = fin;
    }

    display.display();

    // Mostrar cada pagina durante 5 s
    delay(5000);
  }
}

// ==========================================
// 8. CONECTAR AL HOTSPOT
// ==========================================

bool conectarWiFi() {

  mostrarEstado("Conectando WiFi...");

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long inicio = millis();

  while (WiFi.status() != WL_CONNECTED &&
         millis() - inicio < 20000) {

    delay(500);
    Serial.print(".");
  }

  Serial.println();

  if (WiFi.status() != WL_CONNECTED) {

    mostrarEstado("ERROR WIFI");
    return false;
  }

  Serial.println("WIFI CONECTADO");

  Serial.print("IP ESP32: ");
  Serial.println(WiFi.localIP());

  Serial.print("IP RASPBERRY: ");
  Serial.println(WiFi.gatewayIP());

  mostrarEstado("WiFi conectado");

  return true;
}

// ==========================================
// 9. FUNCIONES PARA CREAR WAV
// ==========================================

void escribir16(size_t posicion, uint16_t valor) {

  wavBuffer[posicion] = valor & 0xFF;

  wavBuffer[posicion + 1] =
    (valor >> 8) & 0xFF;
}

void escribir32(size_t posicion, uint32_t valor) {

  escribir16(
    posicion,
    valor & 0xFFFF
  );

  escribir16(
    posicion + 2,
    (valor >> 16) & 0xFFFF
  );
}

// ==========================================
// 10. PREPARAR CABECERA WAV
// ==========================================

void prepararWAV() {

  memcpy(wavBuffer, "RIFF", 4);

  escribir32(4, WAV_SIZE - 8);

  memcpy(wavBuffer + 8, "WAVEfmt ", 8);

  escribir32(16, 16);
  escribir16(20, 1);
  escribir16(22, 1);

  escribir32(24, SAMPLE_RATE);
  escribir32(28, SAMPLE_RATE * 2);

  escribir16(32, 2);
  escribir16(34, 16);

  memcpy(wavBuffer + 36, "data", 4);

  escribir32(40, TOTAL_SAMPLES * 2);
}

// ==========================================
// 11. INICIAR MICROFONO INMP441
// ==========================================

bool iniciarMicrofono() {

  mic.setPins(
    I2S_SCK,
    I2S_WS,
    -1,
    I2S_SD
  );

  return mic.begin(
    I2S_MODE_STD,
    SAMPLE_RATE,
    I2S_DATA_BIT_WIDTH_32BIT,
    I2S_SLOT_MODE_MONO,
    I2S_STD_SLOT_LEFT
  );
}

// ==========================================
// 12. GRABAR CINCO SEGUNDOS
// ==========================================

bool grabarAudio() {

  if (!iniciarMicrofono()) {

    Serial.println(
      "ERROR: No se pudo iniciar I2S"
    );

    return false;
  }

  // Descartar muestras iniciales

  for (int j = 0; j < 8; j++) {

    size_t recibidos = mic.readBytes(
      (char*)samples,
      sizeof(samples)
    );

    if (recibidos != sizeof(samples)) {

      mic.end();
      return false;
    }
  }

  mostrarEstado("Habla ahora: 5 s");

  size_t grabadas = 0;
  int32_t maxNivel = 0;

  while (grabadas < TOTAL_SAMPLES) {

    size_t faltan =
      TOTAL_SAMPLES - grabadas;

    size_t cantidad =
      faltan > BUFFER_LEN
      ? BUFFER_LEN
      : faltan;

    size_t bytesRead = mic.readBytes(
      (char*)samples,
      cantidad * sizeof(int32_t)
    );

    if (bytesRead == 0 ||
        bytesRead % sizeof(int32_t) != 0) {

      mic.end();
      return false;
    }

    size_t recibidas =
      bytesRead / sizeof(int32_t);

    for (size_t i = 0;
         i < recibidas;
         i++) {

      // Convertir I2S de 32 a PCM de 16 bits

      int32_t valor = samples[i] >> 14;

      if (valor > 32767) {
        valor = 32767;
      }

      if (valor < -32768) {
        valor = -32768;
      }

      int32_t nivel =
        valor < 0 ? -valor : valor;

      if (nivel > maxNivel) {
        maxNivel = nivel;
      }

      escribir16(
        44 + (grabadas + i) * 2,
        (uint16_t)(int16_t)valor
      );
    }

    grabadas += recibidas;
  }

  mic.end();

  Serial.println("GRABACION COMPLETADA");

  Serial.print("Muestras: ");
  Serial.println(grabadas);

  Serial.print("Nivel maximo: ");
  Serial.println(maxNivel);

  return true;
}

// ==========================================
// 13. ENVIAR AUDIO A WHISPER
// ==========================================

void enviarAudio() {

  if (WiFi.status() != WL_CONNECTED) {

    if (!conectarWiFi()) {
      return;
    }
  }

  if (!grabarAudio()) {

    mostrarEstado("Error microfono");
    return;
  }

  mostrarEstado("Transcribiendo...");

  WiFiClient cliente;
  HTTPClient http;

  http.setConnectTimeout(5000);
  http.setTimeout(180000);

  if (!http.begin(cliente, SERVER_URL)) {

    mostrarEstado("Error servidor");
    return;
  }

  http.addHeader(
    "Content-Type",
    "audio/wav"
  );

  Serial.println(
    "Enviando audio a Whisper..."
  );

  int codigo = http.POST(
    wavBuffer,
    WAV_SIZE
  );

  String respuesta;

  if (codigo > 0) {

    respuesta = http.getString();

  } else {

    respuesta =
      HTTPClient::errorToString(codigo);
  }

  http.end();

  Serial.print("Codigo HTTP: ");
  Serial.println(codigo);

  Serial.print("Respuesta Whisper: ");
  Serial.println(respuesta);

  if (codigo == 200) {

    mostrarTexto(respuesta);

  } else {

    mostrarEstado("Error HTTP");
    Serial.println("Revisa Raspberry");
  }

  mostrarEstado("Listo. Envia r");
}

// ==========================================
// 14. SETUP
// ==========================================

void setup() {

  Serial.begin(115200);
  delay(1500);

  Serial.println("INICIANDO EDITH");

  // Inicializar pantalla y buscar I2C

  iniciarPantalla();

  // Reservar memoria para el archivo WAV

  wavBuffer =
    (uint8_t*)ps_malloc(WAV_SIZE);

  if (wavBuffer == nullptr) {

    wavBuffer =
      (uint8_t*)malloc(WAV_SIZE);
  }

  if (wavBuffer == nullptr) {

    mostrarEstado("Error memoria");

    while (true) {
      delay(1000);
    }
  }

  prepararWAV();

  // Conectar a la Raspberry

  conectarWiFi();

  mostrarEstado("Listo. Envia r");

  Serial.println();
  Serial.println("======================");
  Serial.println("EDITH PREPARADO");
  Serial.println("Envia r para grabar");
  Serial.println("======================");
}

// ==========================================
// 15. LOOP
// ==========================================

void loop() {

  if (Serial.available() > 0) {

    char comando = Serial.read();

    if (comando == 'r' ||
        comando == 'R') {

      enviarAudio();
    }
  }

  delay(10);
}
