# Zero-Day IoT Network Flow Detection & Containment

A student research project implementing a zero-day (unseen attack) detection and containment pipeline for IoT network flows using NetFlow data (`NF-ToN-IoT-v3`).

## Project Structure

- `data/` — Raw, processed, and chronologically split datasets (gitignored)
- `configs/` — Experiment configuration (`experiment_config.yaml`)
- `scripts/` — Modular pipeline stages (one script per stage)
- `llm/` — LLM / RAG components for threat analysis
- `knowledge_base/threat_records/` — Threat intelligence records (excluding held-out family)
- `models/` — Trained model artifacts (gitignored)
- `results/` — Metrics (`metrics/*.csv`), plots, and logs

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
