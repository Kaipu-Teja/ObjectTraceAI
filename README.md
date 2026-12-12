# ObjectTrace AI — designed website

This is a responsive HTML/CSS/JavaScript website with a Python FastAPI backend. It searches sampled video frames for images visually similar to a reference photo using DINOv2. Similarity is an estimate, not identity verification.

## Run locally (Python 3.12 recommended)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn server:app --reload
```

Open http://127.0.0.1:8000. First search downloads the model and may take a few minutes. Search up to 10 videos, 100 MB and 5 minutes each. Temporary uploaded files are removed after processing.

For macOS/Linux, create/activate a venv with `python3 -m venv .venv` and `source .venv/bin/activate`, then install the requirements and run `python -m uvicorn server:app --reload`.

## Publish online

Deploy this folder to a Python-capable service (for example Render or Railway), with start command `uvicorn server:app --host 0.0.0.0 --port $PORT`. Static-only hosting cannot run the model; use a host with enough RAM and disk for PyTorch. Public uploads are processed by your host, so use a suitable privacy policy and do not upload sensitive footage.
