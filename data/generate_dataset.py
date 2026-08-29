"""
Smart Belt Conveyor Project — Synthetic Sensor Dataset Generator
==================================================================
Simulates an iron ore conveyor belt operating over many "life cycles."
Each cycle starts in HEALTHY condition and gradually degrades toward
a JOINT RUPTURE / BELT FAILURE event, then resets (simulating a repair).

Why synthetic data?
Real proprietary mine sensor data is not publicly available. This
generator creates PHYSICALLY REALISTIC degradation patterns based on
known failure physics:
  - Vibration rises as bearings/joints wear (mechanical looseness)
  - Temperature rises due to friction from misalignment/overload
  - Misalignment drifts progressively (belt tracking failure)
  - Tension drops as splice/joint weakens
  - Acoustic noise increases with wear
  - Random overload & start-stop "shock events" accelerate degradation

Output: conveyor_sensor_data.csv
Columns: timestamp, cycle_id, time_in_cycle_s, vibration_mm_s,
         temperature_C, belt_speed_m_s, load_kg, misalignment_deg,
         tension_pct, acoustic_dB, health_status, days_to_failure
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ----------------------------
# CONFIGURATION (tweak these)
# ----------------------------
np.random.seed(42)              # reproducibility
N_CYCLES = 40                   # number of belt life-cycles to simulate
SAMPLES_PER_CYCLE = 500         # sensor readings per cycle (e.g. every ~10 min over ~3.5 days)
SAMPLE_INTERVAL_MIN = 10        # minutes between readings

# Baseline "healthy" sensor values (from datasheet-typical ranges)
BASELINE = {
    "vibration_mm_s": 1.5,      # healthy vibration ~1-2 mm/s
    "temperature_C": 28.0,      # ambient-ish
    "belt_speed_m_s": 1.25,     # typical conveyor speed
    "load_kg": 40.0,            # nominal load
    "misalignment_deg": 0.0,
    "tension_pct": 95.0,        # % of rated tension
    "acoustic_dB": 55.0,
}

FAILURE_THRESHOLD = {
    "vibration_mm_s": 7.0,
    "temperature_C": 65.0,
    "misalignment_deg": 8.0,
    "tension_pct": 55.0,        # tension DROPS toward failure
    "acoustic_dB": 90.0,
}


def simulate_cycle(cycle_id: int, start_time: datetime) -> pd.DataFrame:
    """Simulate one belt life-cycle from healthy -> rupture."""
    n = SAMPLES_PER_CYCLE
    t = np.linspace(0, 1, n)  # normalized progress through life 0->1 (1 = failure point)

    # Degradation curve: slow at first, accelerates near failure (exponential-ish)
    # This models real wear physics -- damage accelerates once it starts.
    degradation = t ** 2.2

    # Random per-cycle variation so no two belts fail identically
    severity = np.random.uniform(0.85, 1.15)
    noise_level = np.random.uniform(0.8, 1.2)

    # --- Vibration: rises with degradation + random spikes (shock loads) ---
    vibration = (BASELINE["vibration_mm_s"]
                 + degradation * (FAILURE_THRESHOLD["vibration_mm_s"] - BASELINE["vibration_mm_s"]) * severity
                 + np.random.normal(0, 0.25 * noise_level, n))
    shock_events = np.random.choice([0, 1], size=n, p=[0.97, 0.03])
    vibration += shock_events * np.random.uniform(1, 3, n)

    # --- Temperature: rises with friction from misalignment + load ---
    temperature = (BASELINE["temperature_C"]
                   + degradation * (FAILURE_THRESHOLD["temperature_C"] - BASELINE["temperature_C"]) * severity
                   + np.random.normal(0, 1.0 * noise_level, n))

    # --- Belt speed: mostly stable, dips slightly under high friction/near failure ---
    belt_speed = BASELINE["belt_speed_m_s"] - degradation * 0.15 + np.random.normal(0, 0.03, n)

    # --- Load: fluctuates around nominal with occasional overload events ---
    load = BASELINE["load_kg"] + np.random.normal(0, 4, n)
    overload_events = np.random.choice([0, 1], size=n, p=[0.95, 0.05])
    load += overload_events * np.random.uniform(15, 30, n)

    # --- Misalignment: progressively drifts (belt tracking failure) ---
    misalignment = (degradation * FAILURE_THRESHOLD["misalignment_deg"] * severity
                     + np.random.normal(0, 0.3, n))
    misalignment = np.clip(misalignment, 0, None)

    # --- Tension: DECREASES as joint/splice weakens ---
    tension = (BASELINE["tension_pct"]
               - degradation * (BASELINE["tension_pct"] - FAILURE_THRESHOLD["tension_pct"]) * severity
               + np.random.normal(0, 1.5, n))

    # --- Acoustic level: rises with wear ---
    acoustic = (BASELINE["acoustic_dB"]
                + degradation * (FAILURE_THRESHOLD["acoustic_dB"] - BASELINE["acoustic_dB"]) * severity
                + np.random.normal(0, 1.5, n))

    # --- Labels ---
    days_to_failure = (1 - t) * (SAMPLES_PER_CYCLE * SAMPLE_INTERVAL_MIN / (60 * 24))
    health_status = np.select(
        [t < 0.6, t < 0.85],
        ["Normal", "Warning"],
        default="Critical"
    )

    timestamps = [start_time + timedelta(minutes=SAMPLE_INTERVAL_MIN * i) for i in range(n)]

    df = pd.DataFrame({
        "timestamp": timestamps,
        "cycle_id": cycle_id,
        "time_in_cycle_s": (t * SAMPLES_PER_CYCLE * SAMPLE_INTERVAL_MIN * 60).astype(int),
        "vibration_mm_s": np.round(vibration, 2),
        "temperature_C": np.round(temperature, 2),
        "belt_speed_m_s": np.round(belt_speed, 3),
        "load_kg": np.round(load, 2),
        "misalignment_deg": np.round(misalignment, 2),
        "tension_pct": np.round(tension, 2),
        "acoustic_dB": np.round(acoustic, 2),
        "health_status": health_status,
        "days_to_failure": np.round(days_to_failure, 2),
    })
    return df


def main():
    print(f"Simulating {N_CYCLES} belt life-cycles, {SAMPLES_PER_CYCLE} readings each...")
    all_cycles = []
    current_time = datetime(2026, 1, 1, 0, 0, 0)

    for cycle_id in range(1, N_CYCLES + 1):
        df_cycle = simulate_cycle(cycle_id, current_time)
        all_cycles.append(df_cycle)
        # next cycle starts right after this one "fails and gets repaired"
        current_time = df_cycle["timestamp"].iloc[-1] + timedelta(minutes=SAMPLE_INTERVAL_MIN)

    full_df = pd.concat(all_cycles, ignore_index=True)

    out_path = "conveyor_sensor_data.csv"
    full_df.to_csv(out_path, index=False)

    print(f"\nDone. Saved {len(full_df):,} rows to {out_path}")
    print("\nClass balance (health_status):")
    print(full_df["health_status"].value_counts())
    print("\nSample rows:")
    print(full_df.head(3).to_string(index=False))
    print("...")
    print(full_df.tail(3).to_string(index=False))


if __name__ == "__main__":
    main()
