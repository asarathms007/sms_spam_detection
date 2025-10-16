# app.py - simple Flask app to load the trained model and predict single messages
from flask import Flask, request, render_template_string, jsonify
import joblib
import os
import re

MODEL_PATH = "models/model.joblib"
VECT_PATH = "models/vectorizer.joblib"

app = Flask(__name__)

def preprocess_text(s):
    s = str(s).lower()
    s = re.sub(r'http\S+|www\S+', ' url ', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

# load model at startup if available
model = None
vect = None
if os.path.exists(MODEL_PATH) and os.path.exists(VECT_PATH):
    model = joblib.load(MODEL_PATH)
    vect = joblib.load(VECT_PATH)
    print("Loaded model and vectorizer.")
else:
    print("Model files not found. Run `python train_model.py` first to create models/")

HTML = """
<!doctype html>
<title>SMS Spam Detection</title>
<h1>SMS Spam Detection</h1>
<form method=post>
  <textarea name=message rows=6 cols=60 placeholder="Type an SMS message here..."></textarea><br>
  <input type=submit value=Predict>
</form>
{% if result %}
<h2>Prediction: {{ result.label }} (prob: {{ '%.3f'|format(result.prob) }})</h2>
{% endif %}
<p>Note: if model is not found, run <code>python train_model.py</code></p>
"""

@app.route('/', methods=['GET','POST'])
def index():
    result = None
    if request.method == 'POST':
        message = request.form.get('message','')
        text = preprocess_text(message)
        if model is None or vect is None:
            result = {'label': 'model-not-trained', 'prob': 0.0}
        else:
            X = vect.transform([text])
            prob = model.predict_proba(X)[0][1]
            label = 'spam' if prob >= 0.5 else 'ham'
            result = {'label': label, 'prob': float(prob)}
    return render_template_string(HTML, result=result)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.json or {}
    message = data.get('message','')
    text = preprocess_text(message)
    if model is None or vect is None:
        return jsonify({'error':'model-not-trained'}), 400
    X = vect.transform([text])
    prob = model.predict_proba(X)[0][1]
    label = 'spam' if prob >= 0.5 else 'ham'
    return jsonify({'label': label, 'probability': float(prob)})

if __name__ == '__main__':
    app.run(debug=True)
