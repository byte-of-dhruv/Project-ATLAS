# ESP32 IoT Wiring Reference — Conveyor Belt Monitoring Node

Companion reference for `esp32_wiring_diagram.png`. Use this table while
physically wiring the prototype — it has exact ESP32 GPIO pin numbers,
notes on why each pin was chosen, and a bill of materials.

## Pin Assignment Table

| Sensor / Component | Signal | ESP32 Pin | Wire Color (convention) | Notes |
|---|---|---|---|---|
| **DS18B20** (Temperature) | VCC | 3V3 | Red | |
| | GND | GND | Black | |
| | DATA | GPIO4 | Blue | Needs a 4.7kΩ pull-up resistor between DATA and 3V3 (standard for 1-Wire protocol) |
| **SW-420** (Vibration) | VCC | 3V3 | Red | |
| | GND | GND | Black | |
| | DO (digital out) | GPIO34 | Blue | GPIO34 is input-only — fine here since we only read, never drive this pin |
| **Rotary Encoder** (Speed) | VCC | 5V (VIN) | Red | Some encoder modules need 5V logic — check your specific module's datasheet |
| | GND | GND | Black | |
| | OUT (pulse signal) | GPIO35 | Blue | Input-only pin, appropriate for a read-only pulse signal |
| **HX711 + Load Cell** (Weight/Tension) | VCC | 3V3 | Red | |
| | GND | GND | Black | |
| | DT (data) | GPIO16 | Blue | |
| | SCK (clock) | GPIO17 | Green | HX711 needs a clocked read — this is not a standard bus, it's a bit-banged protocol specific to HX711 |
| | Load cell wires | E+/E-/A+/A- | — | Connect directly to the HX711 module's screw terminals, not to the ESP32 |
| **Buzzer/Alarm** | Signal | GPIO25 | Blue | Drive through a small NPN transistor (e.g. 2N2222) if buzzer draws more current than a GPIO can safely source (~12mA) |
| | GND | GND | Black | |
| **Status LED** (optional) | Signal | GPIO2 | Amber | GPIO2 is the ESP32's onboard LED pin on most DevKit boards — useful for a simple "system alive" indicator |
| **Power Supply** | 5V OUT | VIN | Red | 12V DC input → buck converter → 5V rail powers ESP32 VIN and the Encoder/HX711 5V requirements |
| | GND | GND | Black | Common ground across all components — this is critical, don't skip it |

## Why These Specific Pins?

- **GPIO34 and GPIO35** are input-only pins on the ESP32 — perfect for the
  vibration sensor's digital output and the encoder's pulse signal, since
  we never need to drive them, only read them.
- **GPIO4** is a standard, safe general-purpose pin with no special boot
  behavior — appropriate for the 1-Wire DS18B20 protocol.
- **GPIO16/17** avoid the ESP32's "strapping pins" (like GPIO0, GPIO2,
  GPIO12, GPIO15) that affect boot mode — using strapping pins for
  sensors can cause the board to fail to boot if a sensor happens to
  pull the pin the wrong way at power-on.
- Avoid GPIO6–11 entirely — these are reserved for the ESP32's internal
  flash memory and using them for anything else will crash the board.

## Bill of Materials (Prototype Node)

| Item | Approx. Qty | Notes |
|---|---|---|
| ESP32 DevKit V1 (30-pin) | 1 | Any ESP32 dev board with Wi-Fi works |
| SW-420 vibration sensor module | 1 | |
| DS18B20 waterproof temperature probe | 1 | Waterproof version recommended for mine dust/moisture |
| Rotary encoder (or IR/hall-effect speed sensor) | 1 | Choice depends on belt pulley access |
| HX711 load cell amplifier module | 1 | |
| Load cell (rated for expected tension range) | 1 | Size according to belt tension spec |
| Active piezo buzzer | 1 | |
| 4.7kΩ resistor | 1 | For DS18B20 pull-up |
| NPN transistor (2N2222 or similar) | 1 | Optional, for buzzer current if needed |
| 12V DC power supply | 1 | Matches typical industrial control panel supply |
| Buck converter module (12V → 5V) | 1 | Look for one rated for at least 1A |
| Enclosure (IP65 rated) | 1 | Mining environments are dusty — do not skip this |
| Jumper wires / terminal blocks | as needed | |

## Firmware Notes (for whoever writes the ESP32 code)

- Use the `OneWire` + `DallasTemperature` libraries for the DS18B20.
- Use the `HX711` library (e.g. by bogde) for the load cell amplifier.
- Debounce the vibration sensor's digital output in software (simple
  threshold + minimum time between triggers) to avoid false positives
  from a single mechanical bounce.
- Publish readings over MQTT (or plain HTTP POST) to the backend API's
  ingestion endpoint — see `backend/app.py`'s `/predict/sensors` route,
  which expects exactly the 7 raw fields documented there.
- Send readings every few seconds; the backend reconstructs the
  rolling-window trend features automatically, but needs a steady
  stream (not one-off bursts) to build those trends accurately.

## From Simulation to Real Hardware

This wiring diagram is the "Phase 2 — Pilot" step described in the
System Report (Section 7): once this physical node is assembled and
flashed, its MQTT/HTTP output can replace the `/simulate/stream`
WebSocket in `backend/app.py` as the live data source — the ML models
and dashboard require no changes, only the origin of the readings
changes from simulated to real.
