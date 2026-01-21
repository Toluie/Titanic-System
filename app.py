from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the saved model
model = joblib.load('model/titanic_survival_model.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect inputs
        data = {
            'Pclass': [int(request.form['Pclass'])],
            'Sex': [request.form['Sex']],
            'Age': [float(request.form['Age'])],
            'SibSp': [int(request.form['SibSp'])],
            'Fare': [float(request.form['Fare'])]
        }
        
        input_df = pd.DataFrame(data)
        prediction = model.predict(input_df)[0]
        
        result = "Survived" if prediction == 1 else "Did Not Survive"
        color = "green" if prediction == 1 else "red"
        
        return render_template('index.html', prediction=result, color=color)
    except Exception as e:
        return render_template('index.html', prediction=f"Error: {e}")

if __name__ == '__main__':
    # CRITICAL: Render needs this to bind the port correctly
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
