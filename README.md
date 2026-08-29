# Smart Belt Conveyor Project — How Everything Fits Together

This README explains the **whole system**, like you're 5 years old, then
gives you exact commands to run. Read it top to bottom once — after that,
it's a reference you jump around in.

---

## 1. The Big Picture (a restaurant analogy)

Think of the whole system like a restaurant:

| Restaurant | Our Project |
|---|---|
| Customers ordering food | **Sensors** on the conveyor belt (vibration, temperature, etc.) |
| Waiter carrying the order | **ESP32** microcontroller |
| Kitchen counter where orders arrive | **Backend API** (`backend/app.py`) |
| The chef deciding what to cook | **ML Models** (trained on `data/`, saved in `ml/models/`) |
| Screen showing order status | **Dashboard** (`frontend/`) |
| The building the restaurant is in | **The Cloud** (a server anyone can reach) |
| The recipe notebook that saves every version of every recipe | **Git** |

Data flows one direction, decisions flow back:
```
Sensors → ESP32 → Backend API → ML Model → Prediction → Dashboard
```

---

## 2. What's in This Folder

```
smart-conveyor-project/
├── data/              <- generates the training dataset
├── ml/                <- trains the sensor health model (+ saved models)
│   └── cv/             <- trains the computer-vision damage model
├── backend/            <- the API that serves predictions (the "kitchen")
├── frontend/           <- the live dashboard (the "screen")
├── docs/                <- report, architecture diagrams, wiring guide
├── requirements.txt      <- Python packages needed
└── README.md            <- you are here
```

Nothing here is fake or theoretical — every script in this folder has
already been run and tested. You're not starting from zero; you're
picking up a working prototype.

---

## 3. Running It On Your Own Computer (Step by Step)

### Step 0: Things you need installed first
- **Python 3.10+** — check with `python3 --version`
- **Node.js 18+** — check with `node --version`
- **git** — check with `git --version`

If any of those give an error instead of a version number, install that
tool first (search "install Python" / "install Node.js" / "install git"
for your operating system) before continuing.

### Step 1: Install the Python "ingredients"
```bash
cd smart-conveyor-project
pip install -r requirements.txt
```
This downloads all the Python libraries the ML models and backend need
(like how a chef needs ingredients before cooking).

### Step 2: (Optional) Regenerate the dataset and retrain models
The trained models are already saved in `ml/models/`, so you can skip
this — but if you want to see the training happen:
```bash
cd data
python3 generate_dataset.py
cd ../ml
python3 train_model.py
```

### Step 3: Start the Backend (the "kitchen")
```bash
cd backend
python3 app.py
```
Leave this terminal window open and running. You should see:
```
[startup] Sensor models loaded. Classes: ['Critical', 'Normal', 'Warning']
```
That means the kitchen is open. Test it's alive by opening this in a
browser: **http://localhost:8000/docs** — you'll see an interactive API
page where you can literally click buttons to test predictions.

### Step 4: Start the Frontend (the "screen"), in a NEW terminal window
```bash
cd frontend
npm install
npm run dev
```
Open the URL it prints (usually **http://localhost:5173**). You'll see
the live dashboard. Click **"LIVE API"** in the top-right toggle, and it
will connect to the backend you started in Step 3 — now the screen and
the kitchen are talking to each other.

**That's the whole system running locally on your laptop.** Everything
past this point is about (a) saving your work with git, and (b) putting
it on the internet so it's not just on your laptop.

---

## 4. Git: Saving Your Work (like a video game "save" button)

Git is a tool that remembers every version of your project, so you can
never truly lose work, and multiple teammates can work on it without
overwriting each other.

### The 4 commands you'll use 95% of the time
```bash
git status          # "what did I change?"
git add .            # "get everything ready to save"
git commit -m "message describing what you did"   # "save a checkpoint"
git push             # "upload my checkpoints to the shared copy online"
```

### Setting it up for the first time (already done for you in this delivery)
```bash
cd smart-conveyor-project
git init
git add .
git commit -m "Initial commit: full smart conveyor system"
```

### Putting it on GitHub so your team can share it
1. Go to **github.com**, log in (or make a free account)
2. Click the **+** icon top-right → **New repository**
3. Name it something like `smart-belt-conveyor` — do NOT check "Add a
   README" (you already have one)
4. Click **Create repository**. GitHub will show you commands like this
   — copy YOUR repo's URL (it'll look different, with your username):
```bash
git remote add origin https://github.com/YOUR-USERNAME/smart-belt-conveyor.git
git branch -M main
git push -u origin main
```
5. Refresh the GitHub page — your whole project is now online. Share
   that URL with your team; they run `git clone <that URL>` to get a
   full working copy on their own computer.

### How your team works together after this
Each person does this cycle:
```bash
git pull                 # get everyone else's latest changes first
# ... make your changes ...
git add .
git commit -m "what I changed"
git push                 # share your changes with the team
```

---

## 5. Connecting Frontend ↔ Backend ↔ Cloud (deploying for real)

Right now, both frontend and backend run on YOUR laptop only. Nobody
else on the internet can see them. "Deploying" means renting a small
slice of a real server (the cloud) so the dashboard has a public URL
anyone can open — like moving from cooking in your garage to renting a
real restaurant space.

### The simplest free path (good for a hackathon/prototype)

**Backend → Render.com (free tier)**
1. Push your code to GitHub (Section 4 above)
2. Go to **render.com** → sign up → **New Web Service**
3. Connect your GitHub repo, choose the `backend/` folder as the root
4. Build command: `pip install -r ../requirements.txt`
5. Start command: `python3 app.py`
6. Click Deploy. Render gives you a public URL like
   `https://smart-conveyor-api.onrender.com`

**Frontend → Vercel.com (free tier)**
1. Go to **vercel.com** → sign up → **New Project**
2. Import the same GitHub repo, set the root directory to `frontend/`
3. Vercel auto-detects it's a Vite app — click Deploy
4. You get a public URL like `https://smart-conveyor.vercel.app`

**Connect them**
Open your deployed dashboard URL, click **LIVE API**, and type in your
Render backend URL (from step above) instead of `localhost:8000`. Now
your dashboard — hosted on Vercel — is talking to your model — hosted
on Render — and anyone in the world with the link can watch it live.

### Why two separate cloud services?
The frontend (dashboard) and backend (API + AI models) have different
needs — the frontend is just static files that load fast from anywhere,
while the backend needs to keep running Python and hold your trained
models in memory. Splitting them is standard practice, not extra
complexity — most real production apps work exactly this way.

---

## 6. "Integrating AI" — what that actually means here

You might hear "integrate AI" and picture something mysterious. In this
project, it's concretely three things, all already wired up:

1. **Sensor AI** (`ml/train_model.py` → `ml/models/*.joblib`): the
   backend loads these files at startup and calls `.predict()` on
   incoming sensor readings. That's it — "AI integration" is just
   "load the saved model file, call predict, return the result."
2. **Vision AI** (`ml/cv/train_cv_model.py` → `cv_belt_damage_model.pt`):
   same idea, but the input is an image instead of numbers.
3. **The API is the glue**: `backend/app.py`'s `/predict/sensors` and
   `/predict/vision` routes are the only two places "AI" actually
   happens. Everything else (dashboard, wiring, cloud hosting) is just
   plumbing to get data to those two functions and results back out.

If you ever add a new AI feature, the pattern is always the same:
train a model → save it to a file → load that file in `backend/app.py`
→ add a new route that calls `.predict()` on it → call that route from
the dashboard.

---

## 7. From Simulation to Real Hardware

Everything above uses **simulated** sensor data. To go live with real
hardware:
1. Build the physical node using `docs/wiring_reference.md` and
   `docs/diagrams/esp32_wiring_diagram.png`
2. Flash the ESP32 to send real readings (see Firmware Notes in the
   wiring reference) to your backend's `/predict/sensors` endpoint
   instead of using the `/simulate/stream` demo route
3. Nothing else changes — same models, same dashboard, same cloud
   hosting. Only the origin of the data changes from simulated to real.

---

## 8. Quick Troubleshooting

| Problem | Likely fix |
|---|---|
| `pip install` fails | Make sure you're using Python 3.10+, and try adding `--break-system-packages` on Linux |
| Backend says "sensor models not loaded" | Run `python3 ml/train_model.py` first to generate the `.joblib` files |
| `InconsistentVersionWarning` or `XGBoostError: input stream corrupted` when starting the backend | **Version mismatch** — the saved `.joblib` files were created with specific scikit-learn/xgboost versions (pinned in `requirements.txt`). Either run `pip install -r requirements.txt` to match exactly, OR (more robust) regenerate the models yourself: `python3 data/generate_dataset.py` then `python3 ml/train_model.py` — this always matches whatever's installed on your machine |
| Dashboard shows "Connecting..." forever | Make sure `python3 app.py` is still running in its own terminal |
| `npm run dev` fails | Delete `frontend/node_modules` and run `npm install` again |
| CORS errors in browser console | Only happens with custom deployments — check `backend/app.py`'s `allow_origins` setting |

---

You now have everything: working code, a tested backend, a live
dashboard, a git repository, and a path to the cloud. Good luck.
