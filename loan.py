from flask import Flask, render_template,request,url_for
import joblib
import pandas as pd


model = joblib.load("model//DecisionTreeClassifier_model.lb")

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/history")
def history():
    return render_template("history.html")

@app.route("/project", methods=["GET", "POST"])
def project():

    prediction = ""

    if request.method == "POST":

        income = float(request.form["income"])
        credit_score = float(request.form["credit_score"])
        loan_amount = float(request.form["loan_amount"])
        years_employed = float(request.form["years_employed"])
        points = float(request.form["points"])

        data = pd.DataFrame([[income,
                              credit_score,
                              loan_amount,
                              years_employed,
                              points]],
                            columns=[
                                "income",
                                "credit_score",
                                "loan_amount",
                                "years_employed",
                                "points"
                            ])

        result = model.predict(data)[0]

        prediction = "Loan Approved ✅" if result == 1 else "Loan Not Approved ❌"

    return render_template(
        "project.html",
        prediction=prediction
    )

if __name__ == "__main__":
    app.run(debug=True)