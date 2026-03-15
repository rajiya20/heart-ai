"""
app.py – Flask backend for the Heart Risk Prediction System.
Run: python app.py
"""
import pickle
import numpy as np
import json
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, make_response

app = Flask(__name__)
app.secret_key = 'heart_risk_secret_key_123'

# Load model once at startup
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'thalach']

SEX_MAP      = {'male': 1, 'female': 0}
CP_MAP       = {
    'typical_angina': 0,
    'atypical_angina': 1,
    'non_anginal': 2,
    'asymptomatic': 3
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        age      = float(request.form['age'])
        sex      = SEX_MAP.get(request.form['sex'], 1)
        cp       = CP_MAP.get(request.form['cp'], 0)
        trestbps = float(request.form['trestbps'])
        chol     = float(request.form['chol'])
        thalach  = float(request.form['thalach'])

        features = np.array([[age, sex, cp, trestbps, chol, thalach]])

        # ── Use predict_proba() for probability-based classification ──
        probability = model.predict_proba(features)[0]
        risk_prob   = probability[1]           # probability of heart disease
        risk_percent = round(risk_prob * 100, 1)

        # ── 3-Tier Risk Classification ──
        if risk_prob < 0.40:
            result  = 'low'
            message = '🟢 Low Risk of Heart Disease'
        elif risk_prob < 0.70:
            result  = 'medium'
            message = '🟡 Medium Risk of Heart Disease'
        else:
            result  = 'high'
            message = '🔴 High Risk of Heart Disease'

        # ── 1. Health Suggestions Logic ──
        suggestions = []
        if trestbps > 130:
            suggestions.append({
                "icon": "bi-droplet-half",
                "color": "text-danger",
                "text": "Your blood pressure is elevated (>130 mmHg). Consider reducing sodium intake and managing stress."
            })
        if chol > 200:
            suggestions.append({
                "icon": "bi-moisture",
                "color": "text-warning",
                "text": "Your cholesterol is high (>200 mg/dl). Focus on a heart-healthy diet with fewer saturated fats."
            })
        if age > 50:
            suggestions.append({
                "icon": "bi-calendar-check",
                "color": "text-info",
                "text": "At your age, routine cardiovascular screenings are highly recommended every year."
            })
        if cp in [0, 1]:  # Typical or Atypical Angina
            suggestions.append({
                "icon": "bi-activity",
                "color": "text-danger",
                "text": "You reported chest pain symptoms. We strongly advise consulting a healthcare provider immediately."
            })
        if thalach < 140:
            suggestions.append({
                "icon": "bi-heart-pulse",
                "color": "text-warning",
                "text": "Your max heart rate is below 140 bpm. Regular aerobic exercise may improve cardiac performance."
            })

        if result == 'medium':
            suggestions.append({
                "icon": "bi-exclamation-triangle",
                "color": "text-warning",
                "text": "Medium risk detected. Monitor your vitals closely and schedule a check-up with your doctor."
            })

        if not suggestions:
            suggestions.append({
                "icon": "bi-star-fill",
                "color": "text-success",
                "text": "Your primary clinical parameters look stable. Maintain a healthy lifestyle and regular checkups."
            })

        # ── 2. Emergency Alert Logic — only for confirmed High Risk ──
        is_emergency = bool(result == 'high' and cp in [0, 1])

        # ── 3. Chart Data Preparation ──
        chart_data = {
            'labels': ['Blood Pressure', 'Cholesterol', 'Max Heart Rate'],
            'user_data': [trestbps, chol, thalach],
            'healthy_data': [120, 200, 150]
        }

        # Save to session (PRG pattern - prevents re-submission on refresh)
        session['prediction_data'] = {
            'prediction': message,
            'result': result,
            'risk_percent': risk_percent,
            'form_data': request.form.to_dict(),
            'suggestions': suggestions,
            'is_emergency': is_emergency,
            'chart_data': json.dumps(chart_data)
        }
        return redirect(url_for('result_page'))

    except Exception as e:
        session['prediction_data'] = {
            'prediction': f'⚠️ Error: {str(e)}',
            'result': 'error'
        }
        return redirect(url_for('result_page'))

@app.route('/result', methods=['GET'])
def result_page():
    data = session.get('prediction_data')
    if not data:
        return redirect(url_for('index'))

    # Clear session immediately so re-visiting /result always bounces back to home
    session.pop('prediction_data', None)

    # Build response and add no-cache headers so browser never serves a stale cached page
    response = make_response(render_template(
        'index.html',
        prediction=data.get('prediction'),
        result=data.get('result'),
        risk_percent=data.get('risk_percent'),
        form_data=data.get('form_data'),
        suggestions=data.get('suggestions'),
        is_emergency=data.get('is_emergency'),
        chart_data=data.get('chart_data')
    ))
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

if __name__ == '__main__':
    app.run(debug=True)
