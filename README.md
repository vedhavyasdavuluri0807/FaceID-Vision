# FaceID Vision — v0.1.2

Offline-first facial recognition desktop application for **Windows 11** and **macOS (Apple Silicon ARM64 & Intel)** with AES-256-GCM encrypted Supabase synchronization.

> **Important Notice:** FaceID Vision is designed for local identification assistance and personalization. It is **not** security-grade authentication and does not enforce hardware depth/liveness anti-spoofing.

---

## Key Features

- **Offline-First CPU Inference:** Real-time 720p webcam detection and recognition using OpenCV **YuNet** (`face_detection_yunet_2023mar.onnx`) and **SFace** (`face_recognition_sface_2021dec.onnx`), with zero GPU dependency.
- **Responsive Multi-Face Tracking:** Dedicated camera capture (`CameraWorker`), inference (`InferenceWorker`), synchronization (`SyncWorker`), and UI threads using a single-slot `LatestFrameBuffer` that drops stale frames and tracks rapid head movements without bounding-box smoothing lag.
- **Privacy by Architecture:**
  - Zero raw plaintext facial photographs stored locally or in the cloud—embeddings and optional profile photos are encrypted locally with AES-256-GCM before caching or upload.
  - Explicit informed consent required before registration (`consent_records`), plus separate explicit consent for optional profile photos.
  - Unknown faces are labeled `Unknown` and are never automatically enrolled.
  - Zero cloud camera streaming, zero telemetry, and zero default recognition history logs.
  - Instant consent withdrawal and profile/photo deletion synced across devices.
- **Authenticated Encryption & OS Keystore:**
  - Facial embeddings and optional profile photos encrypted with **AES-256-GCM**, unique 96-bit nonces, and canonical AAD metadata binding (`user_id`, `profile_id`, `embedding_id`/`photo_id`).
  - Local Data Encryption Key (DEK), Supabase tokens, and device identity sealed with **Windows DPAPI** (`CryptProtectData`) on Windows or **Apple Keychain** (`/usr/bin/security`) on macOS.
  - Cross-device & cross-OS (Windows ↔ macOS) key provisioning and recovery via a zero-knowledge passphrase-wrapped DEK vault (`PBKDF2-HMAC-SHA256` 600,000 iterations + AES-256-GCM).
- **Supabase Integration (No Service-Role Key):**
  - Email & password authentication with strict Row Level Security (`auth.uid() = user_id`), JWT session-bound device authorization, and private `FaceID-Visionimages` Storage policies.

---

## Desktop Pages

1. **Login / Key Vault** — Supabase email/password sign-in, sign-up, offline local mode, and cross-device recovery key backup/restore.
2. **Dashboard** — Live Camera FPS, inference latency, detected face count, recognized names, cloud connection status, last sync time, registered profile count, and offline authorization status.
3. **Live Recognition** — 720p real-time preview with bounding boxes, track IDs, names/confidence, or `Unknown`.
4. **Register Face** — Explicit consent gate + 5-sample multi-angle capture with sharpness/face-size validation and UUID assignment.
5. **Registered Profiles** — Search/filter profiles, withdraw consent, or permanently delete profiles.
6. **Cloud Synchronization** — Manual sync, automatic background sync interval, offline change queue inspector, and model compatibility status.
7. **Authorized Devices** — Current OS keystore-sealed device identity, active devices list, and remote device revocation.
8. **Settings** — Camera index, SFace/YuNet thresholds, re-embedding interval, offline authorization window (`FACEID_OFFLINE_POLICY_HOURS`), and offline revocation documentation.

---

## Project Structure

```text
FaceID-Vision/
├── faceid_vision/
│   ├── app.py                   # Application bootstrapper
│   ├── config.py                # Environment & runtime config
│   ├── models_manager.py        # Official OpenCV Zoo ONNX downloader + SHA-256 check
│   ├── security/
│   │   ├── crypto.py            # AES-256-GCM embeddings + PBKDF2 wrapped DEK
│   │   └── keystore.py          # Windows DPAPI local keystore
│   ├── vision/
│   │   ├── detector.py          # YuNet CPU face detector
│   │   ├── recognizer.py        # SFace 128-D extractor & cosine matcher
│   │   ├── tracker.py           # Predictive IoU + velocity multi-face tracker
│   │   └── pipeline.py          # Unified recognition & registration pipeline
│   ├── storage/
│   │   └── database.py          # Thread-safe SQLite WAL store + offline sync queue
│   ├── cloud/
│   │   ├── supabase_client.py   # Supabase SDK gateway (publishable key + RLS)
│   │   └── sync_engine.py       # Bidirectional encrypted sync + key vault
│   ├── workers/
│   │   ├── camera_worker.py     # 720p capture + LatestFrameBuffer
│   │   ├── inference_worker.py  # Background CPU inference worker
│   │   └── sync_worker.py       # Background manual/auto sync worker
│   └── ui/
│       ├── main_window.py       # Navigation shell & worker orchestration
│       ├── theme.py             # Cobalt Blue, Black, White, Neutral Gray QSS
│       ├── widgets.py           # Metric tiles, status pills, vector video canvas
│       └── pages/               # 8 desktop UI pages
├── supabase/migrations/
│   └── 001_initial_schema.sql   # Complete Supabase SQL Editor migration + RLS
├── scripts/
│   ├── setup.ps1                # Windows automated setup script
│   ├── setup.sh                 # macOS (Apple Silicon & Intel) automated setup script
│   ├── download_models.py       # Download & verify YuNet + SFace ONNX models
│   ├── live_webcam_test.py      # Interactive live webcam telemetry test
│   └── benchmark.py             # Hardware CPU latency benchmark
├── docs/
│   ├── MODEL_LICENSES.md        # YuNet (MIT) & SFace (Apache-2.0) attribution
│   └── PRIVACY_AND_SECURITY.md  # Security architecture & offline revocation limits
├── tests/                       # Pytest + pytest-qt automated test suite
├── main.py                      # Application entry point
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE                      # MIT License (application code)
```

---

## Setup & Installation

### Windows 11

#### 1. Automated Setup

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

#### 2. Manual Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_models.py
```

---

### macOS (Apple Silicon ARM64 & Intel x86_64)

- Local secrets are stored in **Apple Keychain** (login Keychain via `/usr/bin/security`).
- Application data and encrypted caches are stored in `~/Library/Application Support/FaceID-Vision/`.
- Webcam capture uses **AVFoundation** (`CAP_AVFOUNDATION`).

#### 1. Automated Setup

```bash
chmod +x scripts/setup.sh
./scripts/setup.sh
```

#### 2. Manual Setup

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python scripts/download_models.py
```

#### 3. macOS Camera Permissions

On first camera launch, macOS prompts to allow camera access for your terminal app (Terminal / iTerm2 / VS Code) or Python bundle. If denied or skipped, enable access in **System Settings → Privacy & Security → Camera**, then restart the app.

---

### Configure `.env` (Windows & macOS)

Copy `.env.example` to `.env` and fill in your Supabase project details (never use a `service_role` key):

```env
SUPABASE_URL=https://your-project-ref.supabase.co
SUPABASE_PUBLISHABLE_KEY=sb_publishable_your_key_here
SUPABASE_STORAGE_BUCKET=FaceID-Visionimages
```

### Apply Supabase SQL Migrations

1. Open your Supabase Dashboard → **SQL Editor**.
2. Execute [`supabase/migrations/001_initial_schema.sql`](supabase/migrations/001_initial_schema.sql).
3. Execute [`supabase/migrations/002_profile_photo_storage.sql`](supabase/migrations/002_profile_photo_storage.sql) (adds encrypted profile photo metadata columns, JWT session-bound device authorization, and private `FaceID-Visionimages` storage policies).
4. In **Authentication → Providers → Email**, ensure Email/Password sign-in is enabled.

---

## Launch & Testing

### Launch Desktop Application

**Windows:**
```powershell
.\.venv\Scripts\python.exe main.py
```

**macOS:**
```bash
./.venv/bin/python main.py
```

### Run Automated Tests

```powershell
# Windows
.\.venv\Scripts\python.exe -m pytest -v
```

```bash
# macOS
./.venv/bin/python -m pytest -v
```

### Run Live Webcam Test (Interactive or Timed)

```powershell
# Windows
.\.venv\Scripts\python.exe scripts\live_webcam_test.py
.\.venv\Scripts\python.exe scripts\live_webcam_test.py --duration 10
```

```bash
# macOS
./.venv/bin/python scripts/live_webcam_test.py
./.venv/bin/python scripts/live_webcam_test.py --duration 10
```

### Measure Synthetic CPU Inference Latency

```powershell
.\.venv\Scripts\python.exe scripts\benchmark.py --frames 60
```

Measured on **Windows 11 · Intel Core Ultra 5 225U · 1280×720 CPU-only** (`scripts/benchmark.py --frames 60`):
- **YuNet detection:** `19.94 ms` mean (`24.32 ms` p95)
- **SFace embedding extraction:** `20.35 ms` mean (`26.87 ms` p95)
- **Combined single-face full frame:** `40.29 ms` (~`24.8 FPS`)
- **Amortized tracking pipeline (`embed_interval_frames = 3`):** `26.72 ms` (~`37.4 FPS`), decoupled from the 720p `CameraWorker` preview loop.

---

## Documentation & Licensing

- Application code: [MIT License](LICENSE)
- Pre-trained models: [docs/MODEL_LICENSES.md](docs/MODEL_LICENSES.md)
- Privacy, encryption, and offline revocation policy: [docs/PRIVACY_AND_SECURITY.md](docs/PRIVACY_AND_SECURITY.md)
