import React, { useState, useEffect, useRef, useCallback } from "react";

// ============================================================
// SIMULATION ENGINE
// Mimics the same degradation physics as generate_dataset.py
// so the live demo behaves consistently with the trained models.
// ============================================================
const BASELINE = {
  vibration: 1.5, temperature: 28, speed: 1.25, load: 40,
  misalignment: 0, tension: 95, acoustic: 55,
};
const FAILURE = {
  vibration: 7.0, temperature: 65, misalignment: 8, tension: 55, acoustic: 90,
};
const CYCLE_LENGTH = 240; // ticks per simulated belt life-cycle

function useConveyorSimulation(running, speedMultiplier) {
  const [tick, setTick] = useState(0);
  const [history, setHistory] = useState([]);
  const [readings, setReadings] = useState(null);
  const [cycleCount, setCycleCount] = useState(1);
  const tickRef = useRef(0);

  useEffect(() => {
    if (!running) return;
    const interval = setInterval(() => {
      tickRef.current += 1;
      const t = (tickRef.current % CYCLE_LENGTH) / CYCLE_LENGTH;
      if (tickRef.current % CYCLE_LENGTH === 0) {
        setCycleCount((c) => c + 1);
      }
      const degradation = Math.pow(t, 2.2);
      const noise = () => (Math.random() - 0.5) * 2;

      const vibration = BASELINE.vibration + degradation * (FAILURE.vibration - BASELINE.vibration) + noise() * 0.3;
      const temperature = BASELINE.temperature + degradation * (FAILURE.temperature - BASELINE.temperature) + noise() * 0.8;
      const speed = BASELINE.speed - degradation * 0.15 + noise() * 0.02;
      const load = BASELINE.load + noise() * 5 + (Math.random() < 0.04 ? Math.random() * 25 : 0);
      const misalignment = Math.max(0, degradation * FAILURE.misalignment + noise() * 0.3);
      const tension = BASELINE.tension - degradation * (BASELINE.tension - FAILURE.tension) + noise() * 1.2;
      const acoustic = BASELINE.acoustic + degradation * (FAILURE.acoustic - BASELINE.acoustic) + noise() * 1.2;

      let status = "NORMAL";
      if (t >= 0.85) status = "CRITICAL";
      else if (t >= 0.6) status = "WARNING";

      const daysToFailure = (1 - t) * (CYCLE_LENGTH * 2) / (60 * 24) * 10;

      const point = {
        tick: tickRef.current, t, status,
        vibration, temperature, speed, load, misalignment, tension, acoustic,
        daysToFailure: Math.max(0, daysToFailure),
        time: new Date().toLocaleTimeString(),
      };

      setReadings(point);
      setHistory((h) => [...h.slice(-59), point]);
      setTick(tickRef.current);
    }, 1000 / speedMultiplier);

    return () => clearInterval(interval);
  }, [running, speedMultiplier]);

  return { readings, history, cycleCount, progress: (tickRef.current % CYCLE_LENGTH) / CYCLE_LENGTH };
}

// ============================================================
// LIVE API MODE
// Connects to the FastAPI backend's WebSocket (/simulate/stream) which
// runs the SAME degradation physics server-side but returns REAL
// predictions from your trained RandomForest/XGBoost model instead of
// the browser guessing status from raw thresholds. Swap /simulate/stream
// for your own IoT ingestion endpoint once real sensors are wired up --
// the message shape (see app.py) is all this hook expects.
// ============================================================
function useLiveAPI(enabled, apiBaseUrl) {
  const [readings, setReadings] = useState(null);
  const [history, setHistory] = useState([]);
  const [connectionStatus, setConnectionStatus] = useState("disconnected");
  const wsRef = useRef(null);

  useEffect(() => {
    if (!enabled) {
      if (wsRef.current) wsRef.current.close();
      setConnectionStatus("disconnected");
      return;
    }

    const wsUrl = apiBaseUrl.replace(/^http/, "ws") + "/simulate/stream";
    setConnectionStatus("connecting");
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => setConnectionStatus("connected");
    ws.onerror = () => setConnectionStatus("error");
    ws.onclose = () => setConnectionStatus("disconnected");

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      const t = (data.tick % 240) / 240;
      const point = {
        tick: data.tick,
        t,
        status: (data.health_status || "Normal").toUpperCase(),
        vibration: data.raw.vibration_mm_s,
        temperature: data.raw.temperature_C,
        speed: data.raw.belt_speed_m_s,
        load: data.raw.load_kg,
        misalignment: data.raw.misalignment_deg,
        tension: data.raw.tension_pct,
        acoustic: data.raw.acoustic_dB,
        daysToFailure: data.days_to_failure ?? 0,
        confidence: data.confidence,
        time: new Date().toLocaleTimeString(),
      };
      setReadings(point);
      setHistory((h) => [...h.slice(-59), point]);
    };

    return () => ws.close();
  }, [enabled, apiBaseUrl]);

  return { readings, history, connectionStatus };
}

// ============================================================
// UI PRIMITIVES
// ============================================================
const statusColors = {
  NORMAL: { text: "#4F9D69", bg: "rgba(79,157,105,0.12)", glow: "rgba(79,157,105,0.35)" },
  WARNING: { text: "#E8A93B", bg: "rgba(232,169,59,0.12)", glow: "rgba(232,169,59,0.35)" },
  CRITICAL: { text: "#D64545", bg: "rgba(214,69,69,0.14)", glow: "rgba(214,69,69,0.45)" },
};

function StatusPill({ status }) {
  const c = statusColors[status] || statusColors.NORMAL;
  return (
    <span
      style={{
        display: "inline-flex", alignItems: "center", gap: 6,
        padding: "4px 12px", borderRadius: 999,
        background: c.bg, color: c.text,
        fontFamily: "'IBM Plex Mono', monospace", fontSize: 12, fontWeight: 600,
        letterSpacing: "0.06em", border: `1px solid ${c.text}44`,
      }}
    >
      <span
        style={{
          width: 6, height: 6, borderRadius: "50%", background: c.text,
          boxShadow: `0 0 8px ${c.glow}`,
          animation: status === "CRITICAL" ? "pulse 0.9s infinite" : "none",
        }}
      />
      {status}
    </span>
  );
}

function Gauge({ label, value, unit, min, max, warnAt, critAt, invert = false, decimals = 1 }) {
  const pct = Math.max(0, Math.min(1, (value - min) / (max - min)));
  const angle = -120 + pct * 240;

  let color = "#4F9D69";
  const isBad = invert ? value < critAt : value >= critAt;
  const isWarn = invert ? value < warnAt : value >= warnAt;
  if (isBad) color = "#D64545";
  else if (isWarn) color = "#E8A93B";

  return (
    <div style={{
      background: "#22262B", border: "1px solid #33383F", borderRadius: 10,
      padding: "16px 14px", display: "flex", flexDirection: "column", alignItems: "center", gap: 6,
    }}>
      <svg width="88" height="60" viewBox="0 0 88 60">
        <path d="M 8 52 A 36 36 0 1 1 80 52" fill="none" stroke="#33383F" strokeWidth="6" strokeLinecap="round" />
        <path
          d="M 8 52 A 36 36 0 1 1 80 52"
          fill="none" stroke={color} strokeWidth="6" strokeLinecap="round"
          strokeDasharray={`${pct * 188} 188`}
          style={{ transition: "stroke-dasharray 0.4s ease, stroke 0.4s ease" }}
        />
        <line
          x1="44" y1="52"
          x2={44 + 26 * Math.cos((angle * Math.PI) / 180)}
          y2={52 + 26 * Math.sin((angle * Math.PI) / 180)}
          stroke="#EDEBE6" strokeWidth="2" strokeLinecap="round"
          style={{ transition: "all 0.4s ease" }}
        />
        <circle cx="44" cy="52" r="3" fill="#EDEBE6" />
      </svg>
      <div style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 20, fontWeight: 600, color: "#EDEBE6" }}>
        {value.toFixed(decimals)}<span style={{ fontSize: 12, color: "#8A9099", marginLeft: 3 }}>{unit}</span>
      </div>
      <div style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 11, color: "#8A9099", letterSpacing: "0.04em", textTransform: "uppercase" }}>
        {label}
      </div>
    </div>
  );
}

function Sparkline({ data, dataKey, color, height = 44 }) {
  if (!data || data.length < 2) return <div style={{ height }} />;
  const values = data.map((d) => d[dataKey]);
  const min = Math.min(...values), max = Math.max(...values);
  const range = max - min || 1;
  const w = 200;
  const points = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * w;
      const y = height - ((v - min) / range) * height;
      return `${x},${y}`;
    })
    .join(" ");
  return (
    <svg width="100%" height={height} viewBox={`0 0 ${w} ${height}`} preserveAspectRatio="none">
      <polyline points={points} fill="none" stroke={color} strokeWidth="1.6" />
    </svg>
  );
}

// ============================================================
// CONVEYOR BELT VISUAL (signature element)
// ============================================================
function ConveyorVisual({ progress, status }) {
  const c = statusColors[status] || statusColors.NORMAL;
  const damageX = 78; // % position of the "joint" being watched
  const nChunks = 6;

  return (
    <div style={{
      background: "linear-gradient(180deg, #22262B 0%, #1D2024 100%)",
      border: "1px solid #33383F", borderRadius: 12, padding: "22px 24px 18px",
      position: "relative", overflow: "hidden",
    }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginBottom: 14 }}>
        <div>
          <div style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 13, color: "#8A9099", letterSpacing: "0.06em", textTransform: "uppercase" }}>
            Belt CV-01 · Crusher to Stockyard
          </div>
          <div style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 22, fontWeight: 700, color: "#EDEBE6", marginTop: 2 }}>
            Live Digital Twin
          </div>
        </div>
        <StatusPill status={status} />
      </div>

      <svg width="100%" height="120" viewBox="0 0 600 120" style={{ display: "block" }}>
        {/* Pulleys */}
        <circle cx="30" cy="70" r="16" fill="#2C3138" stroke="#454B54" strokeWidth="2" />
        <circle cx="570" cy="70" r="16" fill="#2C3138" stroke="#454B54" strokeWidth="2" />

        {/* Belt path */}
        <path d="M 30 54 L 570 54" stroke="#3A4048" strokeWidth="30" strokeLinecap="round" />
        <path d="M 30 86 L 570 86" stroke="#2C3138" strokeWidth="18" strokeLinecap="round" />

        {/* Watched joint marker */}
        <line
          x1={30 + (damageX / 100) * 540} y1="30"
          x2={30 + (damageX / 100) * 540} y2="100"
          stroke={c.text} strokeWidth="2" strokeDasharray="3,3" opacity="0.8"
        />
        <text
          x={30 + (damageX / 100) * 540} y="22" textAnchor="middle"
          fill={c.text} fontSize="10" fontFamily="'IBM Plex Mono', monospace"
        >
          JOINT-04
        </text>
        {status === "CRITICAL" && (
          <circle
            cx={30 + (damageX / 100) * 540} cy="54" r="15"
            fill="none" stroke="#D64545" strokeWidth="2"
            style={{ animation: "ringPulse 1.1s ease-out infinite" }}
          />
        )}

        {/* Moving ore chunks */}
        {Array.from({ length: nChunks }).map((_, i) => {
          const offset = ((progress * 540 + i * (540 / nChunks)) % 540);
          return (
            <rect
              key={i}
              x={30 + offset - 8} y="42" width="16" height="16" rx="3"
              fill="#C1652F"
              opacity={0.9}
            />
          );
        })}

        {/* Rollers under belt */}
        {Array.from({ length: 9 }).map((_, i) => (
          <circle key={i} cx={70 + i * 58} cy="86" r="6" fill="#454B54" />
        ))}
      </svg>

      <div style={{ display: "flex", gap: 20, marginTop: 8, fontFamily: "'IBM Plex Mono', monospace", fontSize: 11, color: "#8A9099" }}>
        <span>LENGTH: 480m</span>
        <span>INCLINE: 6°</span>
        <span>DUTY: Iron Ore, 0-150mm</span>
      </div>
    </div>
  );
}

// ============================================================
// ALERT FEED
// ============================================================
function AlertFeed({ alerts }) {
  return (
    <div style={{
      background: "#22262B", border: "1px solid #33383F", borderRadius: 10,
      padding: "16px 16px", height: "100%", display: "flex", flexDirection: "column",
    }}>
      <div style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 13, color: "#8A9099", letterSpacing: "0.06em", textTransform: "uppercase", marginBottom: 10 }}>
        Alert Log
      </div>
      <div style={{ overflowY: "auto", flex: 1, display: "flex", flexDirection: "column", gap: 8 }}>
        {alerts.length === 0 && (
          <div style={{ color: "#565C64", fontFamily: "'IBM Plex Mono', monospace", fontSize: 12, marginTop: 20, textAlign: "center" }}>
            No alerts. Belt operating normally.
          </div>
        )}
        {alerts.map((a, i) => {
          const c = statusColors[a.status];
          return (
            <div
              key={i}
              style={{
                borderLeft: `3px solid ${c.text}`, background: c.bg,
                padding: "8px 10px", borderRadius: 4,
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", fontFamily: "'IBM Plex Mono', monospace", fontSize: 10, color: c.text, fontWeight: 600 }}>
                <span>{a.status}</span>
                <span>{a.time}</span>
              </div>
              <div style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 12.5, color: "#D8D6D0", marginTop: 2 }}>
                {a.message}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

// ============================================================
// CV INSPECTION PANEL
// ============================================================
function CVPanel({ status, tick }) {
  const findings = {
    NORMAL: { label: "No defects detected", conf: 96 + (tick % 3), classes: [] },
    WARNING: { label: "Minor surface wear detected", conf: 78 + (tick % 8), classes: ["Small Tear — Joint-04"] },
    CRITICAL: { label: "Joint rupture risk — damage confirmed", conf: 91 + (tick % 6), classes: ["Belt Joint — Joint-04", "Large Tear"] },
  }[status];

  const c = statusColors[status];

  return (
    <div style={{ background: "#22262B", border: "1px solid #33383F", borderRadius: 10, padding: 16 }}>
      <div style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 13, color: "#8A9099", letterSpacing: "0.06em", textTransform: "uppercase", marginBottom: 10 }}>
        CV Inspection · ResNet18 Classifier
      </div>
      <div style={{
        background: "#1A1D21", borderRadius: 8, height: 90, position: "relative",
        display: "flex", alignItems: "center", justifyContent: "center",
        border: `1px solid ${c.text}33`, overflow: "hidden",
      }}>
        {/* fake camera feed texture */}
        <svg width="100%" height="100%" style={{ position: "absolute", opacity: 0.5 }}>
          {Array.from({ length: 8 }).map((_, i) => (
            <line key={i} x1="0" y1={i * 12} x2="100%" y2={i * 12} stroke="#33383F" strokeWidth="1" />
          ))}
        </svg>
        {status === "CRITICAL" && (
          <div style={{
            position: "absolute", top: "30%", left: "55%", width: 46, height: 30,
            border: "2px solid #D64545", borderRadius: 3,
          }}>
            <span style={{ position: "absolute", top: -16, left: 0, fontSize: 9, color: "#D64545", fontFamily: "'IBM Plex Mono', monospace" }}>
              JOINT
            </span>
          </div>
        )}
        <span style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 10, color: "#565C64" }}>
          CAM-04 · 480×270 · LIVE
        </span>
      </div>
      <div style={{ marginTop: 10 }}>
        <div style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 13, color: c.text, fontWeight: 600 }}>
          {findings.label}
        </div>
        <div style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 11, color: "#8A9099", marginTop: 3 }}>
          confidence: {findings.conf}%
        </div>
        {findings.classes.map((cl, i) => (
          <div key={i} style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 10, color: "#8A9099", marginTop: 2 }}>
            → {cl}
          </div>
        ))}
      </div>
    </div>
  );
}

// ============================================================
// MAIN DASHBOARD
// ============================================================
export default function ConveyorDashboard() {
  const [running, setRunning] = useState(true);
  const [speed, setSpeed] = useState(4);
  const [liveMode, setLiveMode] = useState(false);
  const [apiUrl, setApiUrl] = useState("http://localhost:8000");

  const offlineSim = useConveyorSimulation(running && !liveMode, speed);
  const liveApi = useLiveAPI(liveMode, apiUrl);

  const readings = liveMode ? liveApi.readings : offlineSim.readings;
  const history = liveMode ? liveApi.history : offlineSim.history;
  const cycleCount = liveMode ? "—" : offlineSim.cycleCount;
  const progress = liveMode ? (readings?.t ?? 0) : offlineSim.progress;

  const [alerts, setAlerts] = useState([]);
  const lastStatusRef = useRef("NORMAL");

  useEffect(() => {
    if (!readings) return;
    if (readings.status !== lastStatusRef.current) {
      const messages = {
        NORMAL: "Belt returned to normal operating range.",
        WARNING: "Elevated vibration & misalignment trend detected on Joint-04.",
        CRITICAL: "Joint-04 rupture risk critical — schedule immediate inspection.",
      };
      setAlerts((a) => [
        { status: readings.status, message: messages[readings.status], time: readings.time },
        ...a.slice(0, 19),
      ]);
      lastStatusRef.current = readings.status;
    }
  }, [readings]);

  if (!readings) {
    return (
      <div style={{ background: "#1A1D21", height: "100vh", display: "flex", alignItems: "center", justifyContent: "center", color: "#8A9099", fontFamily: "'IBM Plex Mono', monospace", flexDirection: "column", gap: 8 }}>
        <div>{liveMode ? `Connecting to ${apiUrl} ...` : "Initializing sensors..."}</div>
        {liveMode && (
          <div style={{ fontSize: 11, color: "#565C64", maxWidth: 360, textAlign: "center" }}>
            Make sure the backend is running: <code>python3 app.py</code> in the backend/ folder.
            Switch back to OFFLINE DEMO to run without a backend.
          </div>
        )}
      </div>
    );
  }

  const status = readings.status;
  const c = statusColors[status];

  return (
    <div style={{
      background: "#1A1D21", minHeight: "100vh", color: "#EDEBE6",
      fontFamily: "'Space Grotesk', sans-serif", padding: "20px 20px 40px",
    }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
        * { box-sizing: border-box; }
        @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.3; } }
        @keyframes ringPulse {
          0% { r: 12; opacity: 0.9; }
          100% { r: 28; opacity: 0; }
        }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-thumb { background: #454B54; border-radius: 3px; }
        button:focus-visible, input:focus-visible { outline: 2px solid #C1652F; outline-offset: 2px; }
      `}</style>

      {/* Header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 18, flexWrap: "wrap", gap: 12 }}>
        <div>
          <div style={{ fontSize: 11, color: "#8A9099", letterSpacing: "0.1em", textTransform: "uppercase" }}>
            Iron Ore Beneficiation · Line 2
          </div>
          <h1 style={{ margin: "2px 0 0", fontSize: 24, fontWeight: 700 }}>
            Conveyor Health Monitor
          </h1>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <div style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 11, color: "#8A9099" }}>
            CYCLE #{cycleCount}
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 6, background: "#25292E", border: "1px solid #33383F", borderRadius: 6, padding: "4px 4px" }}>
            <button
              onClick={() => setLiveMode(false)}
              style={{
                background: !liveMode ? "#C1652F" : "transparent", color: !liveMode ? "#1A1D21" : "#8A9099",
                border: "none", borderRadius: 4, padding: "6px 12px",
                fontFamily: "'IBM Plex Mono', monospace", fontSize: 11, fontWeight: 600, cursor: "pointer",
              }}
            >
              OFFLINE DEMO
            </button>
            <button
              onClick={() => setLiveMode(true)}
              style={{
                background: liveMode ? "#C1652F" : "transparent", color: liveMode ? "#1A1D21" : "#8A9099",
                border: "none", borderRadius: 4, padding: "6px 12px",
                fontFamily: "'IBM Plex Mono', monospace", fontSize: 11, fontWeight: 600, cursor: "pointer",
              }}
            >
              LIVE API
            </button>
          </div>

          {liveMode && (
            <>
              <input
                value={apiUrl}
                onChange={(e) => setApiUrl(e.target.value)}
                placeholder="http://localhost:8000"
                style={{
                  background: "#25292E", color: "#EDEBE6", border: "1px solid #33383F",
                  borderRadius: 6, padding: "7px 10px", fontFamily: "'IBM Plex Mono', monospace",
                  fontSize: 11, width: 160,
                }}
              />
              <span style={{
                fontFamily: "'IBM Plex Mono', monospace", fontSize: 10,
                color: liveApi.connectionStatus === "connected" ? "#4F9D69"
                     : liveApi.connectionStatus === "error" ? "#D64545" : "#E8A93B",
              }}>
                ● {liveApi.connectionStatus.toUpperCase()}
              </span>
            </>
          )}

          {!liveMode && (
            <>
              <button
                onClick={() => setRunning((r) => !r)}
                style={{
                  background: running ? "#25292E" : "#C1652F", color: running ? "#EDEBE6" : "#1A1D21",
                  border: "1px solid #33383F", borderRadius: 6, padding: "8px 16px",
                  fontFamily: "'IBM Plex Mono', monospace", fontSize: 12, fontWeight: 600, cursor: "pointer",
                }}
              >
                {running ? "⏸ PAUSE" : "▶ RESUME"}
              </button>
              <select
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
                style={{
                  background: "#25292E", color: "#EDEBE6", border: "1px solid #33383F",
                  borderRadius: 6, padding: "8px 10px", fontFamily: "'IBM Plex Mono', monospace", fontSize: 12,
                }}
              >
                <option value={1}>1×</option>
                <option value={4}>4×</option>
                <option value={12}>12×</option>
                <option value={30}>30×</option>
              </select>
            </>
          )}
        </div>
      </div>

      {/* Predictive maintenance banner */}
      <div style={{
        background: c.bg, border: `1px solid ${c.text}55`, borderRadius: 10,
        padding: "12px 18px", marginBottom: 16, display: "flex", justifyContent: "space-between",
        alignItems: "center", flexWrap: "wrap", gap: 10,
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <StatusPill status={status} />
          <span style={{ fontSize: 13, color: "#D8D6D0" }}>
            {status === "NORMAL" && "All systems within normal operating parameters."}
            {status === "WARNING" && "Early degradation pattern detected — trending toward Joint-04 fault."}
            {status === "CRITICAL" && "Predictive model flags imminent joint rupture risk."}
          </span>
        </div>
        <div style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 13, color: c.text, fontWeight: 600 }}>
          EST. TIME TO FAILURE: {readings.daysToFailure < 1 ? `${Math.round(readings.daysToFailure * 24)}h` : `${readings.daysToFailure.toFixed(1)}d`}
        </div>
      </div>

      {/* Main grid */}
      <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr", gap: 16, marginBottom: 16 }}>
        <ConveyorVisual progress={progress} status={status} />
        <AlertFeed alerts={alerts} />
      </div>

      {/* Gauges */}
      <div style={{
        display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(120px, 1fr))",
        gap: 12, marginBottom: 16,
      }}>
        <Gauge label="Vibration" value={readings.vibration} unit="mm/s" min={0} max={9} warnAt={4} critAt={6.5} />
        <Gauge label="Temperature" value={readings.temperature} unit="°C" min={20} max={75} warnAt={45} critAt={58} />
        <Gauge label="Misalignment" value={readings.misalignment} unit="°" min={0} max={10} warnAt={3.5} critAt={6.5} />
        <Gauge label="Tension" value={readings.tension} unit="%" min={40} max={100} warnAt={80} critAt={65} invert />
        <Gauge label="Acoustic" value={readings.acoustic} unit="dB" min={45} max={95} warnAt={68} critAt={82} />
        <Gauge label="Belt Speed" value={readings.speed} unit="m/s" min={0.8} max={1.4} warnAt={1.0} critAt={0.9} invert decimals={2} />
      </div>

      {/* Bottom row: trend charts + CV panel */}
      <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr", gap: 16 }}>
        <div style={{ background: "#22262B", border: "1px solid #33383F", borderRadius: 10, padding: 16 }}>
          <div style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 13, color: "#8A9099", letterSpacing: "0.06em", textTransform: "uppercase", marginBottom: 12 }}>
            Sensor Trends (last 60 readings)
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
            {[
              ["vibration", "Vibration", "#C1652F"],
              ["temperature", "Temperature", "#E8A93B"],
              ["misalignment", "Misalignment", "#D64545"],
              ["tension", "Tension", "#4F9D69"],
            ].map(([key, label, color]) => (
              <div key={key}>
                <div style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 11, color: "#8A9099", marginBottom: 4 }}>
                  {label}
                </div>
                <Sparkline data={history} dataKey={key} color={color} />
              </div>
            ))}
          </div>
        </div>
        <CVPanel status={status} tick={readings.tick} />
      </div>

      <div style={{ marginTop: 16, fontFamily: "'IBM Plex Mono', monospace", fontSize: 10, color: "#565C64", textAlign: "center" }}>
        {liveMode
          ? `Connected to backend API (${apiUrl}) · Predictions from trained RF/XGBoost model`
          : "Simulated telemetry (offline demo) · Digital twin demo · Sensor model: RF/XGBoost · Vision model: ResNet18 transfer learning"}
      </div>
    </div>
  );
}
