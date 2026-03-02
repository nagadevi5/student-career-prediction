import matplotlib.pyplot as plt
import os
from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
le_interest = pickle.load(open("le_interest.pkl", "rb"))
le_career = pickle.load(open("le_career.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    math = int(request.form['math'])
    programming = int(request.form['programming'])
    communication = int(request.form['communication'])
    interest = request.form['interest']

    interest_encoded = le_interest.transform([interest])[0]

    input_data = np.array([[math, programming, communication, interest_encoded]])
    prediction = model.predict(input_data)
    career = le_career.inverse_transform(prediction)

    skills = ['Math', 'Programming', 'Communication']
    values = [math, programming, communication]

    plt.figure()
    plt.bar(skills, values)
    plt.title("Student Skill Analysis")
    plt.savefig("static/chart.png")
    plt.close()
    return render_template("index.html", result=career[0])

if __name__ == "__main__":
    app.run(debug=True)