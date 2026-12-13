# GraphPilot Frontend (React + Vite + TypeScript)

Scientific experiment workbench connected to the verified Gate 7 FastAPI backend (`http://127.0.0.1:8000`).

## Local Development

1. Start the FastAPI backend from the repository root:
   ```bash
   source .venv/bin/activate
   uvicorn graphpilot.api.main:app --host 127.0.0.1 --port 8000
   ```
2. Start the Vite frontend:
   ```bash
   cd frontend
   cp .env.example .env   # optional; defaults to http://127.0.0.1:8000
   npm install
   npm run dev
   ```
3. Open `http://127.0.0.1:5173`.

## Verification Commands

```bash
cd frontend
npm run typecheck
npm test
npm run build
```

## Notes

- Zero mocked/fabricated quantum, ML, or benchmark data.
- Clearly distinguishes classical exact optima, ideal statevector QAOA expectations, finite-shot sampled Aer results, and offline ML predictions (`is_prediction=true`, `simulator_evaluated=false`).
