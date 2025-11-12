<img width="1919" height="1030" alt="image" src="https://github.com/user-attachments/assets/9c6fd5f8-8ee3-4431-bda2-f4739c94380f" /># Medical Imaging AI – Explainable Pneumonia Detection

## Overview

This project builds a transferable, explainable pneumonia detector for chest X-ray images. It follows an MVC architecture and respects SOLID principles, providing a clean separation between data/model logic, orchestration controllers, and user-facing views.

## Key Features

- Transfer learning with `torchvision` ResNet backbone, fine-tuned on the Kaggle Chest X-Ray dataset.
- Configurable data pipeline with augmentation and reproducible splits.
- Explainability via Grad-CAM heatmaps for each prediction.
- Evaluation suite capturing accuracy, AUROC, F1 score, confusion matrix, and training curves.
- Streamlit-based inference UI plus optional FastAPI endpoint for programmatic use.

## Project Structure

```
app/
  config/
  controllers/
  data/
  models/
  services/
  utils/
  views/
data/
tests/
```

Each module exposes abstractions so controllers depend on interfaces rather than concretions, aligning with SOLID principles.

## Dataset

This project uses the [Chest X-Ray Pneumonia dataset by Paul Timothy Mooney](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia?resource=download), downloaded from Kaggle. Place the extracted `train/`, `val/`, and `test/` folders under `data/chest_xray/`. Update `app/config/config.yaml` if you use a different path.

## Getting Started

1. **Create a virtual environment**
   - Windows (PowerShell): `python -m venv .venv` then `.\\.venv\\Scripts\\Activate.ps1`
   - macOS/Linux: `python -m venv .venv` then `source .venv/bin/activate`
2. **Install dependencies**: `pip install -r requirements.txt`
3. **Run unit tests**: `pytest`
4. **Train the model**: `python -m app.controllers.training_controller`
5. **Evaluate on the test split**: `python -m app.controllers.evaluation_controller`
6. **Launch the Streamlit UI**: `streamlit run app/views/ui.py`
7. **Run the FastAPI inference server**: `uvicorn app.views.api:app --reload --host 0.0.0.0 --port 8000`
8. **(Optional) Premium React UI**: 
   - `cd frontend`
   - `npm install`
   - `npm run dev` (proxies `/api` to `http://localhost:8000`)

## Results

- Best validation accuracy: **100%** (epoch 6)
- Final validation accuracy: **93.8%**
- Test set performance (`python -m app.controllers.evaluation_controller`):
  - Accuracy: **91.5%**
  - AUROC: **0.98**
  - Classification report:
    - Normal — precision 0.98, recall 0.79, F1 0.87
    - Pneumonia — precision 0.89, recall 0.99, F1 0.94
- Generated artifacts stored under `reports/`:
  - `confusion_matrix.png`
  - `roc_curve.png`
  - `pr_curve.png`

### Premium React Frontend

The `frontend/` directory contains a Vite + React + Tailwind CSS experience aligned with premium healthtech SaaS aesthetics (glassmorphism, gradients, framer-motion animations, lucide icons). Run `npm install && npm run dev` inside `frontend/` to preview the client at `http://localhost:5173`. It communicates with `uvicorn app.views.api:app` at `http://localhost:8000/api`.

## Usage Notes

- Run `streamlit run app/views/ui.py` and upload a chest X-ray (`.png`, `.jpg`, `.jpeg`) to receive a prediction with Grad-CAM overlay.
- Checkpoints are saved to `checkpoints/best_model.pt`. Update `config.yaml` to change paths or hyperparameters.
- Adjust data augmentations in `app/data/transforms.py` and trainer settings in `app/services/trainer.py` for further experimentation.

<img width="1919" height="1030" alt="image" src="https://github.com/user-attachments/assets/ea77a998-f74c-4979-b069-b41034277912" />
<img width="1600" height="853" alt="image" src="https://github.com/user-attachments/assets/ceed00b3-c125-4a2d-b740-2f65d041ed82" />
<img width="1600" height="858" alt="image" src="https://github.com/user-attachments/assets/f3d7a8b6-1eed-493a-9985-f217d5123307" />





