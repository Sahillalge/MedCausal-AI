# MedCausal AI

A multimodal clinical decision support prototype that combines medical image classification, patient context, LLM reasoning and a causal graph in a role-based web app.

> [!WARNING]
> **For education and research only.** This is not a medical device and has not been clinically validated. Do not use it for diagnosis or treatment, and do not load real patient data into it.

## Features

- **Chest X-ray analysis:** DenseNet121 with 14 NIH ChestX-ray14 labels and Grad-CAM heatmaps
- **Brain MRI analysis:** EfficientNet-B0 with 4 classes (glioma, meningioma, pituitary, no tumor)
- **LLM clinical reasoning:** Ollama (local), OpenAI or Google Gemini, with retries, provider fallback and a rule-based fallback
- **Agent pipeline:** 13 sequential LangGraph nodes, from patient intake to report generation
- **Causal view:** an illustrative DAG with "what-if" counterfactuals
- **Role-based dashboards:** Admin, Doctor and Radiologist
- **Administration:** account approval and suspension, password reset and audit logs

## Implementation status

Read this before interpreting any output.

| Component | Status |
|---|---|
| Chest X-ray | Real model. **Trained weights are not included.** |
| Brain MRI | Real model in the AI service. **Trained weights are not included.** See the routing issue below. |
| CT, ultrasound, ECG, skin, retinal, histopathology | Placeholders that return fixed, predetermined findings |
| Causal engine | Illustrative. Edge weights, effect estimates and counterfactual adjustments are hand-coded, not learned from data. |
| AI service unreachable | The Node backend **saves a simulated prediction** (for example, "Pneumonia", 91.2%) without marking it as simulated |

Without checkpoints, the models start from ImageNet weights with untrained medical classifiers, so their predictions are meaningless.

**MRI routing issue:** the web app stores the modality as `MRI`, but the AI pipeline expects `Brain MRI`. Unrecognised values default to Chest X-ray, so MRI cases submitted through the app go to the chest model.

## Architecture

```mermaid
flowchart LR
    UI[React + Vite<br/>:5173] -->|REST| API[Node + Express<br/>:5000]
    API --> DB[(MongoDB<br/>:27017)]
    API -->|/api/v1/diagnose| AI[FastAPI<br/>:8000]
    UI -->|what-if| AI
    AI --> M[PyTorch models]
    AI --> G[LangGraph pipeline]
    G --> L[Ollama / OpenAI / Gemini]
```

**Workflow:** a doctor registers a patient and creates a case, a radiologist uploads the scan, the AI service analyses it, the radiologist adds observations, and the doctor reviews the report.

## Tech stack

| Layer | Technologies |
|---|---|
| Frontend | React 19, Vite 8, Tailwind CSS 4, Redux Toolkit, Recharts, Chart.js |
| Backend | Node.js, Express, Mongoose, JWT, Multer, Socket.IO |
| AI service | FastAPI, PyTorch, torchvision, OpenCV, pydicom, LangGraph, NetworkX |
| Database | MongoDB |

## Project structure

```text
.
├── frontend/               React app
│   └── src/
│       ├── components/     Auth, Dashboard, Layout, UI, viewers
│       ├── services/
│       └── store/
├── backend/                Express API
│   ├── middleware/         Authentication and roles
│   ├── models/             Mongoose schemas
│   └── routes/             auth, patients, reports, analytics
├── ai_backend/             FastAPI service
│   ├── llm_engine/         LLM providers and prompts (has its own README)
│   ├── training/           Dataset download, training, Grad-CAM, metrics
│   ├── agents_workflow.py  LangGraph pipeline
│   ├── causal_engine.py
│   ├── models_hub.py       Routes each modality to a model
│   └── main.py             API entry point
├── docker-compose.yml
├── verify_apis.py
└── verify_llm_providers.py
```

## Getting started

### Prerequisites

- Node.js 20.19+ or 22.12+
- Python 3.10
- MongoDB running locally, or a connection string
- Optional: [Ollama](https://ollama.com) for local LLM reasoning
- Optional: an NVIDIA GPU for training

```bash
git clone https://github.com/Sahillalge/MedCausal-AI.git
cd MedCausal-AI
```

### 1. AI service

```bash
cd ai_backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt python-dotenv
cp .env.example .env              # Windows: copy .env.example .env
uvicorn main:app --reload --port 8000 --env-file .env
```

The `--env-file` flag is needed because the code does not load `.env` itself. Interactive API docs are at `http://localhost:8000/docs`.

For local LLM reasoning, pull the model named in `.env`:

```bash
ollama pull qwen2.5
```

### 2. Backend

Create `backend/.env`:

```env
PORT=5000
MONGO_URI=mongodb://127.0.0.1:27017/medcausal
JWT_SECRET=replace_with_a_long_random_string
AI_BACKEND_URL=http://127.0.0.1:8000
```

Then, from the project root:

```bash
cd backend
npm install
npm run dev
```

### 3. Frontend

From the project root:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Service URLs are hardcoded to local ports 5000 and 8000 in the frontend source.

### Demo accounts

For a **disposable local database only**:

```bash
curl -X POST http://localhost:5000/api/auth/seed
```

This **deletes all existing users** and creates demo accounts, all with the password `password123`:

| Role | Email |
|---|---|
| Admin | `admin@medcausal.com` |
| Doctor | `doctor@medcausal.com` |
| Radiologist | `radiologist@medcausal.com` |

## Docker

```bash
docker compose up --build
```

This starts MongoDB, the backend and the AI service. Run the frontend separately as above.

Known limitations of the current Docker setup:

- The AI image installs `libgl1-mesa-glx`, which newer Debian releases no longer provide, so the build may fail. Replacing it with `libgl1` should resolve this.
- No LLM settings are passed to the AI container, and `localhost:11434` inside it does not reach Ollama on your machine.
- Heatmap files are written outside the shared uploads volume.

## Models and training

Run these from `ai_backend/`. Dataset downloads require [Kaggle API credentials](https://www.kaggle.com/docs/api).

### Chest X-ray

Dataset: [NIH ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC) (112,120 images, about 45 GB).

```bash
python training/download_dataset.py --method kaggle --output_dir ./data/chestxray14
python training/train_chestxray.py --data_dir ./data/chestxray14
python evaluate.py --data_dir ./data/chestxray14 --split test
```

Expected checkpoint: `ai_backend/checkpoints/best_densenet121.pth`

### Brain MRI

Dataset: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset).

```bash
python training/download_mri_dataset.py
python training/train_mri.py --data_dir ./data/brain_tumor_mri
```

Expected checkpoint: `ai_backend/mri_checkpoints/best_mri_model.pth`

No performance figures are published here. Report them only from your own evaluation runs.

## API overview

### Backend (`:5000`)

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/auth/register`, `/api/auth/login` | Register and sign in |
| GET | `/api/auth/users` | List users (Admin) |
| GET, POST | `/api/patients` | List or register patients |
| POST | `/api/patients/:id/cases` | Create a case |
| POST | `/api/reports/upload` | Upload a scan (multipart field `file`) and run analysis |
| POST | `/api/reports/:id/run-ai` | Re-run analysis |
| POST | `/api/reports/:id/observation` | Add an observation |
| GET | `/api/analytics/dashboard` | Dashboard statistics |

LLM reasoning on these report endpoints runs only when the request includes `use_llm=true`.

### AI service (`:8000`)

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/v1/diagnose` | Run the diagnostic pipeline |
| POST | `/api/v1/causal/what-if` | Counterfactual simulation |
| GET | `/api/v1/llm/health` | LLM provider status |
| GET | `/api/v1/model/info` | Chest model information |

## Tests

From the project root, with the AI service's virtual environment active:

```bash
python verify_llm_providers.py   # LLM provider layer, uses mocks
python verify_apis.py            # Causal engine, models and pipeline
```

## Security

**Do not expose this application to a network in its current state.**

- `/api/auth/seed` and `/api/patients/seed` require no authentication and delete data.
- Public registration accepts the `Admin` role and approves it automatically.
- Any signed-in user can call `/api/patients/clear-all`.
- The source contains a default JWT secret and hardcoded seed credentials.
- Uploaded files are served publicly from `/uploads`.
- The AI service has no authentication, and both services allow any origin.
- Using OpenAI or Gemini sends patient context to a third party.

## Roadmap

- Fix MRI modality routing
- Remove or clearly label simulated and placeholder predictions
- Secure the seed, registration and delete endpoints
- Move service URLs and secrets into environment configuration
- Estimate causal effects from data
- Publish evaluation results and add external validation

## Author

**Sahil Lalge**, Computer Engineering student, D. Y. Patil College of Engineering, Akurdi, Pune

[GitHub](https://github.com/Sahillalge) · [LinkedIn](https://www.linkedin.com/in/sahil-lalge-8009222a4)