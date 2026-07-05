from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Train Model
df = pd.read_csv('heart_disease_uci.csv')
df = df.dropna()
df['target'] = (df['num'] > 0).astype(int)
df = df.drop(['num', 'id', 'dataset'], axis=1, errors='ignore')

features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'thalch', 'exang']
df = df[features + ['target']].dropna()
df['sex'] = df['sex'].map({'Male': 1, 'Female': 0}).fillna(df['sex'])
df['cp'] = df['cp'].map({
    'typical angina': 0,
    'atypical angina': 1,
    'non-anginal': 2,
    'asymptomatic': 3
}).fillna(df['cp'])
df['fbs'] = pd.to_numeric(df['fbs'], errors='coerce')
df['exang'] = pd.to_numeric(df['exang'], errors='coerce')
df['sex'] = pd.to_numeric(df['sex'], errors='coerce')
df = df.dropna()

X = df[features]
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>Disease Prediction</title>
    <style>
        * { margin:0; padding:0; box-sizing:border-box; }
        body { font-family: Segoe UI; background: linear-gradient(135deg, #667eea, #764ba2); min-height:100vh; padding:30px; }
        .container { max-width:600px; margin:0 auto; background:white; border-radius:20px; padding:40px; box-shadow:0 20px 60px rgba(0,0,0,0.3); }
        h1 { text-align:center; color:#333; margin-bottom:10px; }
        .subtitle { text-align:center; color:#666; margin-bottom:30px; }
        .form-group { margin-bottom:20px; }
        label { display:block; color:#555; font-weight:600; margin-bottom:8px; }
        input { width:100%; padding:12px; border:2px solid #e0e0e0; border-radius:10px; font-size:16px; }
        input:focus { outline:none; border-color:#667eea; }
        .btn { width:100%; padding:15px; background:linear-gradient(135deg,#667eea,#764ba2); color:white; border:none; border-radius:10px; font-size:18px; font-weight:600; cursor:pointer; margin-top:10px; }
        .danger { background:#ffe0e0; border:2px solid #ff4444; color:#cc0000; padding:25px; border-radius:15px; text-align:center; margin-top:30px; }
        .success { background:#e0ffe0; border:2px solid #44bb44; color:#006600; padding:25px; border-radius:15px; text-align:center; margin-top:30px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🏥 Disease Prediction</h1>
        <p class="subtitle">Enter patient details</p>
        <form method="POST" action="/predict">
            <div class="form-group"><label>Age</label><input type="number" name="age" required></div>
            <div class="form-group"><label>Sex (1=Male, 0=Female)</label><input type="number" name="sex" min="0" max="1" required></div>
            <div class="form-group"><label>Chest Pain Type (0-3)</label><input type="number" name="cp" min="0" max="3" required></div>
            <div class="form-group"><label>Resting Blood Pressure</label><input type="number" name="trestbps" required></div>
            <div class="form-group"><label>Cholesterol</label><input type="number" name="chol" required></div>
            <div class="form-group"><label>Fasting Blood Sugar >120mg (1=Yes, 0=No)</label><input type="number" name="fbs" min="0" max="1" required></div>
            <div class="form-group"><label>Max Heart Rate</label><input type="number" name="thalch" required></div>
            <div class="form-group"><label>Exercise Angina (1=Yes, 0=No)</label><input type="number" name="exang" min="0" max="1" required></div>
            <button class="btn" type="submit">🔍 Predict</button>
        </form>
        {% result %}
    </div>
</body>
</html>
'''

@app.route('/')
def home():
    return HTML.replace('{% result %}', '')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return HTML.replace('{% result %}', '')

    try:
        data = [
            float(request.form['age']),
            float(request.form['sex']),
            float(request.form['cp']),
            float(request.form['trestbps']),
            float(request.form['chol']),
            float(request.form['fbs']),
            float(request.form['thalch']),
            float(request.form['exang'])
        ]
        input_data = scaler.transform([data])
        prediction = model.predict(input_data)[0]
        
        if prediction == 1:
            result = '<div class="danger"><h2>⚠️ Heart Disease Detected!</h2><p>Please consult a doctor immediately.</p></div>'
        else:
            result = '<div class="success"><h2>✅ No Heart Disease!</h2><p>You are healthy! Keep it up.</p></div>'
            
        return HTML.replace('{% result %}', result)
    except Exception as e:
        return HTML.replace('{% result %}', f'<div class="danger"><h2>Error: {str(e)}</h2></div>')

if __name__ == '__main__':
    app.run(debug=True)