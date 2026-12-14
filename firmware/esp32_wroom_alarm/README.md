# ESP32-WROOM alarm and help button

The sketch listens for fall events on `zerotouch/<room>/fall` and publishes a separate help event to `zerotouch/<room>/help` when the help button is pressed. The Discord subscriber listens to both topics.

## Wiring

Use a two-wire, active 5 V piezo buzzer and an NPN transistor (2N2222 or S8050) as a low-side switch. Check the transistor's pinout; it varies by part/package.

| Part | Connection |
| --- | --- |
| Buzzer positive | ESP32 board 5V/VIN |
| Buzzer negative | NPN collector (C) |
| NPN emitter (E) | GND |
| GPIO25 | 1 kΩ resistor to NPN base (B) |
| 10 kΩ resistor | NPN base (B) to GND |
| Red LED anode | GPIO27 through 330 Ω; LED cathode to GND |
| Green LED anode | GPIO14 through 330 Ω; LED cathode to GND |
| Mute button | GPIO26 to GND |
| Help button | GPIO33 to GND |

Both buttons use the ESP32 internal pull-up, so no external button resistors are required. On a four-leg tactile switch, wire across the two contacts that are not already connected together. All components share ESP32 GND. Power the ESP32 by USB; do not connect a separate 5 V supply to VIN at the same time.

## Arduino IDE

1. Install the ESP32 board package by Espressif Systems in Boards Manager.
2. Install `PubSubClient` and `ArduinoJson` in Library Manager.
3. Open `esp32_wroom_alarm.ino`, edit Wi-Fi SSID/password, the computer's LAN IP for `MQTT_HOST`, and `ROOM_ID`.
4. Select **ESP32 Dev Module**, select the ESP32 COM port, then Upload.
5. Open Serial Monitor at 115200 baud. Wait for `Subscribed: zerotouch/room1/fall`.

Do not use `localhost` as `MQTT_HOST`; on the ESP32 that refers to the ESP32 itself. The computer and ESP32 must be able to reach the Mosquitto broker on TCP port 1883.

## Behavior

- `fall_confirmed`, `lying_detected`, or `lying_reminder`: start the buzzer and flash the red LED.
- Mute button (GPIO26): stop the buzzer locally until `recovered` or `lying_cleared`; red LED stays on meanwhile.
- Help button (GPIO33): publish `help_requested` on `zerotouch/room1/help`, even when there is no fall alert. A request pressed while MQTT is disconnected is queued in RAM and published after reconnection.
- Buzzer stops automatically after 30 seconds; red LED stays on until the clear event.
- Green LED is on while MQTT is connected and blinks otherwise.

Run the broker and the Discord subscriber for help requests to reach Discord:

```powershell
docker compose up -d broker
python tools\discord_subscriber.py --host localhost
```

`ROOM_ID` and `MQTT_PREFIX` in the sketch must match the subscriber and the ZeroTouch configuration. The Python server does not currently consume the mute ACK on `/ack`.
