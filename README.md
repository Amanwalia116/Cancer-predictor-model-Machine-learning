# 🧬 OncoScan – Breast Cancer Prediction (ML + Flask)

Simple web app: enter 8 cell-nucleus measurements and get **Benign / Malignant**
prediction from a trained model saved in a pickle file (`model/model.pkl`).

> ⚠️ Educational project only – not a medical device.

## Run

```bash
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000**

## Files

| Path | What it does |
|---|---|
| `data/breast_cancer.csv` | Dataset |
| `train_model.py` | Trains the model and saves it to `model/model.pkl` |
| `model/model.pkl` | Pickle file: trained model + info used by the page |
| `app.py` | Flask app – loads `model.pkl`, shows the form and result |
| `templates/index.html`, `static/` | Web page (HTML, CSS, small JS) |

If you get a scikit-learn version error, run `python train_model.py` again
(the app also retrains automatically if `model.pkl` cannot be loaded).
