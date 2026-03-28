from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)


model = pickle.load(open('linear_model.pkl', 'rb'))
columns = pickle.load(open('columns.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('PCUI.html')

@app.route('/predict', methods=['POST'])
def predict():
    form_data = request.form.to_dict()

    
    input_data = []

    for col in columns:
        value = form_data.get(col, 0)
        input_data.append(float(value))

    prediction = model.predict([input_data])[0]

    return render_template('PCUI.html',
                           prediction_text=f"Predicted Energy Consumption: {prediction:.2f}")

if __name__ == "__main__":
    app.run(debug=True)