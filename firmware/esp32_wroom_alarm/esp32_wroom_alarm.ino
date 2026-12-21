#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <cstring>

const char *WIFI_SSID = "IT Hoc Bach Khoa";
const char *WIFI_PASSWORD = "20052005";
const char *MQTT_HOST = "192.168.100.84";
const uint16_t MQTT_PORT = 1883;
const char *MQTT_USERNAME = "";          // để trống nếu Mosquitto cho phép anonymous
const char *MQTT_PASSWORD = "";
const char *MQTT_PREFIX = "zerotouch";
const char *ROOM_ID = "room1";

// ESP32-S3 pin map
const uint8_t BUZZER_PIN = 4;  // điều khiển transistor, không nối còi trực tiếp vào GPIO
const uint8_t BUTTON_PIN = 5;
const uint8_t HELP_BUTTON_PIN = 6;
const uint8_t RED_LED_PIN = 7;
const uint8_t GREEN_LED_PIN = 8;

// Chọn một chế độ rồi Upload lại để thử từng phần.
#define MODE_LEDS 1
#define MODE_BUTTONS 2
#define MODE_BUZZER 3
#define MODE_FULL 4
#define RUN_MODE MODE_FULL

// Tạm thời chỉ nối LED. Bật từng phần sau khi đã nối mạch tương ứng.
#define ENABLE_BUZZER 0
#define ENABLE_BUTTONS 0

const uint32_t DEBOUNCE_MS = 50;
const uint32_t BEEP_ON_MS = 300;
const uint32_t BEEP_OFF_MS = 200;
const uint32_t MAX_BUZZER_MS = 30000;  // tự im sau 30 giây, đèn đỏ vẫn báo sự cố đang mở
const uint32_t WIFI_RETRY_MS = 10000;
const uint32_t MQTT_RETRY_MS = 3000;

WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);

String eventTopic;
String ackTopic;
String helpTopic;
String deviceStatusTopic;
String clientId;

bool episodeActive = false;
bool alarmSilenced = false;
bool buzzerOn = false;
uint32_t episodeStartedAt = 0;
uint32_t buzzerPhaseAt = 0;

bool buttonRaw = HIGH;
bool buttonStable = HIGH;
uint32_t buttonChangedAt = 0;
bool helpButtonRaw = HIGH;
bool helpButtonStable = HIGH;
uint32_t helpButtonChangedAt = 0;
bool helpRequestPending = false;
bool wifiWasConnected = false;
uint32_t lastWifiAttemptAt = 0;
uint32_t lastMqttAttemptAt = 0;
uint32_t lastGreenBlinkAt = 0;
bool greenBlinkOn = false;

void setBuzzer(bool on) {
  buzzerOn = on;
#if ENABLE_BUZZER || RUN_MODE == MODE_BUZZER
  digitalWrite(BUZZER_PIN, on ? HIGH : LOW);
#endif
  buzzerPhaseAt = millis();
}

void clearEpisode() {
  episodeActive = false;
  alarmSilenced = false;
  setBuzzer(false);
  digitalWrite(RED_LED_PIN, LOW);
  Serial.println("Alarm cleared by MQTT event.");
}

void startEpisode(const char *eventName) {
  if (episodeActive) return;  // fall_confirmed và lying_detected có thể cùng thuộc một lần ngã
  episodeActive = true;
  alarmSilenced = false;
  episodeStartedAt = millis();
  setBuzzer(true);
  Serial.printf("Alarm started: %s\n", eventName);
}

void publishDismissAck() {
  if (!mqttClient.connected()) {
    Serial.println("Muted locally; MQTT ACK not sent (broker disconnected).");
    return;
  }
  StaticJsonDocument<192> ack;
  ack["action"] = "dismissed_by_user";
  ack["room_id"] = ROOM_ID;
  ack["device"] = "esp32_wroom_alarm";
  char payload[192];
  const size_t len = serializeJson(ack, payload, sizeof(payload));
  if (mqttClient.publish(ackTopic.c_str(), (const uint8_t *)payload, len, false)) {
    Serial.println("Dismiss ACK published.");
  } else {
    Serial.println("Could not publish dismiss ACK.");
  }
}

void publishHelpRequest() {
  StaticJsonDocument<320> request;
  request["event"] = "help_requested";
  request["source"] = "esp32_help_button";
  request["room_id"] = ROOM_ID;
  request["device"] = "esp32_wroom_alarm";
  request["message"] = String("Người nhà bấm nút gọi trợ giúp tại ") + ROOM_ID + ".";
  request["timestamp_ms"] = millis();
  request["alarm_active"] = episodeActive;

  char payload[320];
  const size_t len = serializeJson(request, payload, sizeof(payload));
  if (!mqttClient.connected() ||
      !mqttClient.publish(helpTopic.c_str(), (const uint8_t *)payload, len, false)) {
    helpRequestPending = true;
    Serial.println("Help request queued; waiting for MQTT connection.");
    return;
  }
  helpRequestPending = false;
  Serial.println("Help request published to Discord subscriber.");
}

void onMqttMessage(char *topic, byte *payload, unsigned int length) {
  StaticJsonDocument<1024> message;
  const DeserializationError error = deserializeJson(message, payload, length);
  if (error) {
    Serial.printf("Invalid MQTT JSON on %s: %s\n", topic, error.c_str());
    return;
  }

  const char *eventName = message["event"] | "";
  Serial.printf("MQTT event %s: %s\n", eventName, topic);

  if (!strcmp(eventName, "recovered") || !strcmp(eventName, "lying_cleared")) {
    clearEpisode();
  } else if (!strcmp(eventName, "fall_confirmed") ||
             !strcmp(eventName, "lying_detected") ||
             !strcmp(eventName, "lying_reminder")) {
    startEpisode(eventName);
  }
  // imminent và impact chỉ là trạng thái trung gian, không bật còi.
}

void connectWifi() {
  const bool connected = (WiFi.status() == WL_CONNECTED);
  if (connected) {
    if (!wifiWasConnected) {
      wifiWasConnected = true;
      Serial.print("Wi-Fi connected. IP: ");
      Serial.println(WiFi.localIP());
    }
    return;
  }
  if (wifiWasConnected) {
    wifiWasConnected = false;
    Serial.println("Wi-Fi disconnected.");
  }
  const uint32_t now = millis();
  if (now - lastWifiAttemptAt < WIFI_RETRY_MS) return;
  lastWifiAttemptAt = now;
  Serial.printf("Connecting Wi-Fi: %s\n", WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
}

void connectMqtt() {
  if (WiFi.status() != WL_CONNECTED || mqttClient.connected()) return;
  const uint32_t now = millis();
  if (now - lastMqttAttemptAt < MQTT_RETRY_MS) return;
  lastMqttAttemptAt = now;

  Serial.printf("Connecting MQTT %s:%u ...\n", MQTT_HOST, MQTT_PORT);
  bool connected;
  if (strlen(MQTT_USERNAME) > 0) {
    connected = mqttClient.connect(clientId.c_str(), MQTT_USERNAME, MQTT_PASSWORD,
                                   deviceStatusTopic.c_str(), 1, true, "offline");
  } else {
    connected = mqttClient.connect(clientId.c_str(), deviceStatusTopic.c_str(), 1, true, "offline");
  }

  if (!connected) {
    Serial.printf("MQTT connect failed, state=%d\n", mqttClient.state());
    return;
  }

  mqttClient.publish(deviceStatusTopic.c_str(), "online", true);
  if (mqttClient.subscribe(eventTopic.c_str(), 1)) {
    Serial.printf("Subscribed: %s\n", eventTopic.c_str());
  } else {
    Serial.printf("Subscribe failed: %s\n", eventTopic.c_str());
  }
}

void handleButton() {
  const uint32_t now = millis();
  const bool reading = digitalRead(BUTTON_PIN);
  if (reading != buttonRaw) {
    buttonRaw = reading;
    buttonChangedAt = now;
  }

  if (now - buttonChangedAt >= DEBOUNCE_MS && buttonStable != buttonRaw) {
    const bool previous = buttonStable;
    buttonStable = buttonRaw;
    if (previous == HIGH && buttonStable == LOW && episodeActive && !alarmSilenced) {
      alarmSilenced = true;
      setBuzzer(false);  // tắt ngay tại ESP32, không chờ phản hồi mạng
      Serial.println("Alarm muted locally until recovered/cleared event.");
      publishDismissAck();
    }
  }
}

void handleHelpButton() {
  const uint32_t now = millis();
  const bool reading = digitalRead(HELP_BUTTON_PIN);
  if (reading != helpButtonRaw) {
    helpButtonRaw = reading;
    helpButtonChangedAt = now;
  }

  if (now - helpButtonChangedAt >= DEBOUNCE_MS && helpButtonStable != helpButtonRaw) {
    const bool previous = helpButtonStable;
    helpButtonStable = helpButtonRaw;
    if (previous == HIGH && helpButtonStable == LOW) {
      Serial.println("Help button pressed.");
      publishHelpRequest();
    }
  }
}

void updateIndicatorsAndBuzzer() {
  const uint32_t now = millis();

  if (episodeActive && !alarmSilenced && now - episodeStartedAt >= MAX_BUZZER_MS) {
    alarmSilenced = true;
    setBuzzer(false);
    Serial.println("Maximum buzzer time reached; red LED remains on.");
  }

  if (episodeActive && !alarmSilenced) {
    digitalWrite(RED_LED_PIN, (now / 250) % 2 ? HIGH : LOW);
    const uint32_t phaseLength = buzzerOn ? BEEP_ON_MS : BEEP_OFF_MS;
    if (now - buzzerPhaseAt >= phaseLength) setBuzzer(!buzzerOn);
  } else if (episodeActive) {
    digitalWrite(RED_LED_PIN, HIGH);  // sự cố vẫn mở nhưng còi đã được tạm dừng
    setBuzzer(false);
  } else {
    digitalWrite(RED_LED_PIN, LOW);
    setBuzzer(false);
  }

  if (mqttClient.connected()) {
    digitalWrite(GREEN_LED_PIN, HIGH);
  } else {
    if (now - lastGreenBlinkAt >= 500) {
      lastGreenBlinkAt = now;
      greenBlinkOn = !greenBlinkOn;
      digitalWrite(GREEN_LED_PIN, greenBlinkOn ? HIGH : LOW);
    }
  }
}

void setup() {
  Serial.begin(115200);
#if ENABLE_BUZZER || RUN_MODE == MODE_BUZZER
  pinMode(BUZZER_PIN, OUTPUT);
#endif
  pinMode(RED_LED_PIN, OUTPUT);
  pinMode(GREEN_LED_PIN, OUTPUT);
#if ENABLE_BUTTONS || RUN_MODE == MODE_BUTTONS || RUN_MODE == MODE_BUZZER
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(HELP_BUTTON_PIN, INPUT_PULLUP);
#endif
  setBuzzer(false);
  digitalWrite(RED_LED_PIN, LOW);
  digitalWrite(GREEN_LED_PIN, LOW);

#if RUN_MODE != MODE_FULL
  Serial.println("ESP32-S3 module demo ready.");
  return;
#endif

  eventTopic = String(MQTT_PREFIX) + "/" + ROOM_ID + "/fall";
  ackTopic = String(MQTT_PREFIX) + "/" + ROOM_ID + "/ack";
  helpTopic = String(MQTT_PREFIX) + "/" + ROOM_ID + "/help";
  deviceStatusTopic = String(MQTT_PREFIX) + "/" + ROOM_ID + "/device/status";
  clientId = "zt-alarm-" + String((uint32_t)(ESP.getEfuseMac() & 0xFFFFFF), HEX);

  mqttClient.setServer(MQTT_HOST, MQTT_PORT);
  mqttClient.setCallback(onMqttMessage);
  mqttClient.setBufferSize(2048);  // sự kiện có thể chứa cả đường dẫn snapshot
  mqttClient.setKeepAlive(30);

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  lastWifiAttemptAt = millis();
  Serial.println("ZeroTouch ESP32 alarm ready.");
  Serial.printf("Event topic: %s\n", eventTopic.c_str());
  Serial.printf("ACK topic: %s\n", ackTopic.c_str());
  Serial.printf("Help topic: %s\n", helpTopic.c_str());
}

void loop() {
#if RUN_MODE == MODE_LEDS
  digitalWrite(RED_LED_PIN, HIGH);
  digitalWrite(GREEN_LED_PIN, LOW);
  delay(1000);
  digitalWrite(RED_LED_PIN, LOW);
  digitalWrite(GREEN_LED_PIN, HIGH);
  delay(1000);
#elif RUN_MODE == MODE_BUTTONS
  digitalWrite(RED_LED_PIN, digitalRead(BUTTON_PIN) == LOW ? HIGH : LOW);
  digitalWrite(GREEN_LED_PIN, digitalRead(HELP_BUTTON_PIN) == LOW ? HIGH : LOW);
  delay(10);
#elif RUN_MODE == MODE_BUZZER
  // Bấm nút tắt còi để thử còi qua transistor.
  digitalWrite(BUZZER_PIN, digitalRead(BUTTON_PIN) == LOW ? HIGH : LOW);
  delay(10);
#elif RUN_MODE == MODE_FULL
  connectWifi();
  connectMqtt();
  if (mqttClient.connected()) mqttClient.loop();
#if ENABLE_BUTTONS
  handleButton();
  handleHelpButton();
#endif
  if (helpRequestPending && mqttClient.connected()) publishHelpRequest();
  updateIndicatorsAndBuzzer();
  delay(2);
#endif
}
