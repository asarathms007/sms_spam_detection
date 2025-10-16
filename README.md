# SMS Spam Detection Using Machine Learning

## What is included
- `train_model.py` : Script to download dataset, train a TF-IDF + LogisticRegression model, and save model/vectorizer.
- `app.py` : Flask web app to load trained model and provide a simple UI/API to predict single SMS messages.
- `requirements.txt` : Python dependencies.
- `project_report.md` : Full project report (follows the provided template).
- `sample_messages.txt` : Example messages to test the app after training.
- `run_demo.sh` : Helper script to create a venv, install requirements, train model, and run the app (Unix).

## Quick start (run locally)
1. Create a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Train the model (this will download the dataset from GitHub raw and create `model.joblib` and `vectorizer.joblib`):
   ```bash
   python train_model.py
   ```
4. Run the web app:
   ```bash
   python app.py
   ```
5. Open `http://127.0.0.1:5000` in your browser, type an SMS and press Predict.

## Notes
- The training script downloads the SMS Spam Collection dataset from a public GitHub raw URL. If you prefer, you can download the dataset manually and place it as `data/sms.tsv`.
- This project is packaged to allow you to reproduce results and extend the pipeline (e.g., try different models or add more preprocessing).
